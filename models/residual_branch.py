"""
FedResLLM 残差分支（FRRAP机制）组件
Global Residual Branch: Federated Residual Representation Alignment and Prompting

功能：
1. 向量量化对齐（VQ Alignment）
2. 语义映射（Semantic Mapping）
3. 结构化提示构建（Structured Prompting）
4. 冻结LLM推理
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Tokenizer


class VectorQuantizer(nn.Module):
    """
    向量量化器（论文3.3.1节：Residual Representation Alignment）
    
    功能：
    - 将连续残差表示映射到离散码本原型
    - 使用直通估计器保持梯度流
    - 实现公式(6)的双向优化损失
    """
    
    def __init__(self, codebook_size, embedding_dim, logger=None):
        super().__init__()
        self.logger = logger
        self.codebook = nn.Embedding(codebook_size, embedding_dim)
        nn.init.uniform_(self.codebook.weight, -1 / codebook_size, 1 / codebook_size)
        
        self._log("初始化码本: size={}, dim={}".format(codebook_size, embedding_dim))
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[VectorQuantizer] " + msg)
    
    def forward(self, z):
        """
        向量量化 + 直通估计器
        
        输入:
            z: [batch*channels, num_patch, d_model] 连续潜在向量
        
        输出:
            z_q: [batch*channels, num_patch, d_model] 量化后向量（带直通估计）
            commit_loss: β·||Z - sg[C]||² 承诺损失
            codebook_loss: α·||sg[Z] - C||² 码本损失
        """
        original_shape = z.shape
        z_flat = z.reshape(-1, z.shape[-1])
        
        # 最近邻搜索（论文公式3）
        distances = torch.cdist(z_flat, self.codebook.weight)
        indices = torch.argmin(distances, dim=1)
        z_q = self.codebook(indices).view_as(z)
        #print(z_q)  
        # 计算码本利用率（监控指标）
        unique_codes = torch.unique(indices).numel()
        utilization = unique_codes / self.codebook.num_embeddings * 100
        
        # 论文公式(6)的双向损失
        commit_loss = F.mse_loss(z, z_q.detach())      # β项：约束编码器
        codebook_loss = F.mse_loss(z_q, z.detach())    # α项：更新码本
        
        # 直通估计器（Straight-Through Estimator）
        # 前向：使用量化值；反向：梯度直接传递
        z_q = z + (z_q - z).detach()
        
        self._log("✓ 量化完成: {}-> {}, 码本利用率={:.1f}%, commit_loss={:.4f}, codebook_loss={:.4f}".format(
            tuple(original_shape), tuple(z_q.shape), utilization, 
            commit_loss.item(), codebook_loss.item()))
        
        return z_q, commit_loss, codebook_loss


class ResidualEncoder(nn.Module):
    """
    残差编码器（论文3.3.1节：Local Residual Patching and Encoding）
    
    功能：
    - Patching：将残差序列分割为patch
    - Embedding：patch嵌入到潜在空间
    - Masking（可选）：自监督学习
    """
    
    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        self.patch_len = args.patch_len
        self.d_model = args.d_model
        self.mask_rate = args.mask_rate
        
        # Patch嵌入层
        self.feature_embedding = nn.Linear(args.patch_len, self.d_model)
        
        # Masking相关层（自监督学习）
        if self.mask_rate > 0:
            self.feature_projection = nn.Linear(self.d_model, self.d_model)
            self.binary_indicator_embedding = nn.Linear(args.patch_len, self.d_model)
            self.gate_w1 = nn.Linear(self.d_model, self.d_model)
            self.gate_w2 = nn.Linear(self.d_model, self.d_model)
            self.gate_sigmoid = nn.Sigmoid()
        
        self.ts_embed_dropout = nn.Dropout(args.ts_embed_dropout)
        
        self._log("初始化残差编码器: patch_len={}, d_model={}".format(
            self.patch_len, self.d_model))
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualEncoder] " + msg)
    
    def generate_patches(self, x_inp, seq_len, stride, mask):
        """
        将残差序列分割为patches
        
        输入:
            x_inp: [batch*channels, seq_len] 残差序列
            seq_len: 序列长度
            stride: patch步长
            mask: [batch*channels, seq_len] 掩码
        
        输出:
            x_embed: [batch*channels, num_patch, d_model] patch嵌入
            n_vars: 变量数量
        """
        # 计算padding
        if seq_len <= self.patch_len:
            ts_pad_num = self.patch_len - seq_len
        else:
            if seq_len % stride == 0:
                ts_pad_num = 0
            else:
                ts_pad_num = (seq_len // stride) * stride + self.patch_len - seq_len
        
        # Padding
        ts_padding = nn.ReplicationPad1d((0, ts_pad_num))
        x_inp = ts_padding(x_inp)
        mask = ts_padding(mask)
        
        # Unfold成patches
        x_inp = x_inp.unfold(dimension=-1, size=self.patch_len, step=stride)
        mask = mask.unfold(dimension=-1, size=self.patch_len, step=stride)
        
        b, f, p, h = x_inp.shape
        x_inp = x_inp.reshape(b * f, p, h)
        x_embed = self.feature_embedding(x_inp)
        
        self._log("✓ Patching: input=[{},{}] -> patches=[{},{},{}]".format(
            b*f, seq_len, b*f, p, self.d_model))
        
        # Masking机制
        if self.mask_rate > 0:
            mask = mask.reshape(b * f, p, h)
            mask_embed = self.binary_indicator_embedding(mask)
            gate = self.gate_sigmoid(self.gate_w1(x_embed) + self.gate_w2(mask_embed))
            x_embed = gate * x_embed + (1 - gate) * mask_embed
            x_embed = self.feature_projection(x_embed)
            self._log("✓ Masking应用完成")
        
        return self.ts_embed_dropout(x_embed), f
    
    def normalize_residual(self, residual_inp, mask):
        """
        残差归一化（零均值单位方差）
        
        输入:
            residual_inp: [batch, seq_len, channels] 残差输入
            mask: [batch, seq_len, channels] 掩码
        
        输出:
            residual_norm: 归一化后残差
            means: 均值（用于恢复）
            stdev: 标准差（用于恢复）
        """
        means = torch.sum(residual_inp, dim=1) / torch.sum(mask == 1, dim=1)
        means = means.unsqueeze(1).detach()
        residual_inp = residual_inp - means
        residual_inp = residual_inp.masked_fill(mask == 0, 0)
        
        stdev = torch.sqrt(torch.sum(residual_inp * residual_inp, dim=1) /
                          torch.sum(mask == 1, dim=1) + 1e-5)
        stdev = stdev.unsqueeze(1).detach()
        residual_norm = residual_inp / stdev
        
        self._log("✓ 归一化: mean={:.4f}, std={:.4f}".format(
            means.mean().item(), stdev.mean().item()))
        
        return residual_norm, means, stdev


class StructuredPrompt(nn.Module):
    """
    结构化提示构建器（论文3.3.2节：Discrete Prompting）
    
    功能：
    - 构建混合提示：[Instruction] + [Separator] + [Residual Tokens] + [Trigger]
    - 语义映射：将离散原型映射到LLM嵌入空间
    """
    
    def __init__(self, d_model, tokenizer, word_embeddings, logger=None):
        super().__init__()
        self.logger = logger
        self.d_model = d_model
        self.tokenizer = tokenizer
        self.word_embeddings = word_embeddings

        # 语义映射层（论文公式5）
        self.semantic_map = nn.Linear(d_model, d_model)
        self.mapping_layer = nn.Linear(d_model, d_model)

        # 提示嵌入（延迟构建）- 不要设置为None，让hasattr正确工作
        # self.prompt_instruction_embed 等会在 _build_prompt_embeddings 中注册

        # 如果tokenizer已提供，立即构建
        if tokenizer is not None:
            self._build_prompt_embeddings(word_embeddings)

        self._log("初始化结构化提示器")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[StructuredPrompt] " + msg)

    def _build_prompt_embeddings(self, word_embeddings=None):
        """构建固定提示的嵌入"""
        if self.tokenizer is None:
            self._log("⚠ Tokenizer未设置，跳过提示嵌入构建")
            return

        if word_embeddings is None:
            word_embeddings = self.word_embeddings

        instr = "Analyze the following sequence of encoded fluctuation patterns. "\
                "These patterns represent a time-series residual dynamic following "\
                "a universal syntactic structure."
        sep = "Input Sequence: "
        trig = "Prediction of the next patterns: "

        def embed_text(text):
            with torch.no_grad():
                ids = self.tokenizer.encode(text, add_special_tokens=False)
                emb = word_embeddings[ids]
            return emb.unsqueeze(0)

        # 构建嵌入
        instr_embed = embed_text(instr)
        sep_embed = embed_text(sep)
        trig_embed = embed_text(trig)

        # 检查是否已注册，如果未注册则注册，否则使用 copy_ 更新
        if not hasattr(self, 'prompt_instruction_embed'):
            self.register_buffer('prompt_instruction_embed', instr_embed)
            self.register_buffer('prompt_separator_embed', sep_embed)
            self.register_buffer('prompt_trigger_embed', trig_embed)
        else:
            # 已注册，使用 copy_ 更新值
            self.prompt_instruction_embed.copy_(instr_embed)
            self.prompt_separator_embed.copy_(sep_embed)
            self.prompt_trigger_embed.copy_(trig_embed)

        self._log("✓ 提示嵌入构建完成: Instruction({}) + Separator({}) + Trigger({})".format(
            self.prompt_instruction_embed.shape[1],
            self.prompt_separator_embed.shape[1],
            self.prompt_trigger_embed.shape[1]))

    def forward(self, residual_tokens):
        """
        构建完整的结构化提示序列

        输入:
            residual_tokens: [batch*channels, num_patch, d_model] 残差token

        输出:
            inputs_embeds: [batch*channels, total_len, d_model] 完整提示序列
                格式: [Instruction] + [Separator] + [Residual Tokens] + [Trigger]
        """
        batch_size = residual_tokens.shape[0]

        # 语义映射（论文公式5：E_res = M_φ(Z_q)）
        mapped_tokens = self.semantic_map(residual_tokens)
        mapped_tokens = self.mapping_layer(mapped_tokens)

        # 如果提示嵌入未构建，只返回映射后的tokens
        if self.prompt_instruction_embed is None:
            self._log("⚠ 提示嵌入未构建，返回简单映射")
            return mapped_tokens

        # 构建混合提示
        prefix = torch.cat([
            self.prompt_instruction_embed.repeat(batch_size, 1, 1),
            self.prompt_separator_embed.repeat(batch_size, 1, 1)
        ], dim=1)
        suffix = self.prompt_trigger_embed.repeat(batch_size, 1, 1)

        inputs_embeds = torch.cat((prefix, mapped_tokens, suffix), dim=1)

        self._log("✓ 提示构建: Residual({}) -> Total({}) = Prefix({}) + Tokens({}) + Suffix({})".format(
            tuple(residual_tokens.shape), tuple(inputs_embeds.shape),
            prefix.shape[1], mapped_tokens.shape[1], suffix.shape[1]))

        return inputs_embeds


class ResidualBranch(nn.Module):
    """
    完整的残差分支管线（FRRAP机制）

    包含：
    1. 残差编码（Patching + Embedding）
    2. 向量量化对齐（VQ Alignment）
    3. 结构化提示构建（Structured Prompting）
    """

    def __init__(self, args, word_embeddings, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger

        # 组件初始化
        self.residual_encoder = ResidualEncoder(args, logger)

        self.quantizer = VectorQuantizer(
            codebook_size=getattr(args, 'codebook_size', 128),
            embedding_dim=args.d_model,
            logger=logger
        )

        self.prompt_builder = StructuredPrompt(
            d_model=args.d_model,
            tokenizer=None,  # 稍后设置
            word_embeddings=word_embeddings,
            logger=logger
        )

        self._log("✓ 残差分支初始化完成 [全局参数，参与聚合]")

    def _log(self, msg):
        if self.logger:
            self.logger.info("[ResidualBranch] " + msg)

    def set_tokenizer(self, tokenizer):
        """设置tokenizer（延迟初始化）"""
        self.prompt_builder.tokenizer = tokenizer
        # 构建提示嵌入
        self.prompt_builder._build_prompt_embeddings()

    def forward(self, residual_inp, mask, seq_len, stride):
        """
        残差分支完整前向传播

        输入:
            residual_inp: [batch, seq_len, channels] 残差输入
            mask: [batch, seq_len, channels] 掩码
            seq_len: 序列长度
            stride: patch步长

        输出:
            inputs_embeds: [batch*channels, total_len, d_model] 提示序列（送入LLM）
            means: 均值（用于denormalize）
            stdev: 标准差
            n_vars: 变量数量
            vq_losses: (commit_loss, codebook_loss) VQ正则损失
        """
        self._log("开始前向传播: input={}".format(tuple(residual_inp.shape)))

        # Step 1: 归一化残差
        residual_norm, means, stdev = self.residual_encoder.normalize_residual(
            residual_inp, mask)

        # Step 2: Patching + Embedding
        residual_norm = residual_norm.transpose(1, 2)  # [batch, channels, seq_len]
        mask = mask.transpose(1, 2)

        residual_tokens, n_vars = self.residual_encoder.generate_patches(
            residual_norm, seq_len, stride, mask)

        # Step 3: 向量量化对齐
        residual_tokens_q, commit_loss, codebook_loss = self.quantizer(residual_tokens)

        # Step 4: 结构化提示构建
        inputs_embeds = self.prompt_builder(residual_tokens_q)
        # print(inputs_embeds)
        self._log("✓ 前向完成: output={}".format(tuple(inputs_embeds.shape)))

        return inputs_embeds, means, stdev, n_vars, (commit_loss, codebook_loss)

    def get_global_parameters(self):
        """返回全局参数（参与联邦聚合）"""
        return self.parameters()

