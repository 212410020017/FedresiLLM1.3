"""
FedResLLM 冻结LLM骨干网络组件
Frozen LLM Backbone: 作为固定特征桥接器

功能：
1. 加载预训练GPT2模型
2. 严格冻结所有参数
3. 仅进行前向推理，提供语义表示
"""

import torch
import torch.nn as nn
from models.unitimegpt2 import UniTimeGPT2
from transformers import GPT2Tokenizer
import transformers
transformers.logging.set_verbosity_error()


class FrozenLLMBackbone(nn.Module):
    """
    冻结的LLM骨干（论文3.3.2节：Frozen Backbone Reasoning）
    
    设计原理：
    - 完全冻结参数，避免灾难性遗忘
    - 仅进行前向推理，不计算梯度
    - 作为固定的语义特征提取器
    """
    
    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        
        # 加载预训练模型
        self.tokenizer = GPT2Tokenizer.from_pretrained(args.model_path)
        self.backbone = UniTimeGPT2.from_pretrained(args.model_path)
        
        # 只保留前N层（节省显存和计算）
        self.backbone.transformer.h = self.backbone.transformer.h[:args.lm_layer_num]
        
        # 获取模型配置
        config = self.backbone.config
        self.d_model = config.n_embd
        self.nhead = config.n_head
        
        # 【关键】强制冻结所有参数
        self._freeze_all_parameters()
        
        # 验证冻结状态
        self._verify_frozen()
        
        self._log("✓ 冻结LLM初始化完成 [参数完全冻结，不训练]")
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[FrozenLLM] " + msg)
    
    def _freeze_all_parameters(self):
        """冻结所有参数"""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False
        
        # 设置eval模式（禁用dropout等）
        self.backbone.eval()
        
        self._log("✓ 所有参数已冻结")
    
    def _verify_frozen(self):
        """验证所有参数确实被冻结"""
        trainable = 0
        frozen = 0
        
        for name, param in self.named_parameters():
            if param.requires_grad:
                trainable += param.numel()
                self._log("⚠️ 警告: 参数未冻结 - {}".format(name))
            else:
                frozen += param.numel()
        
        total = trainable + frozen
        
        self._log("参数统计: 可训练={:,} ({:.2f}%), 冻结={:,} ({:.2f}%)".format(
            trainable, trainable/total*100 if total > 0 else 0,
            frozen, frozen/total*100 if total > 0 else 0))
        
        if trainable > 0:
            raise RuntimeError("⚠️ LLM骨干存在未冻结参数！")
    
    def forward(self, inputs_embeds):
        """
        前向推理（无梯度计算）

        输入:
            inputs_embeds: [batch, seq_len, d_model] 提示嵌入序列

        输出:
            hidden_states: [batch, seq_len, d_model] LLM隐藏状态
        """
        # 确保在无梯度模式下运行
        with torch.no_grad():
            # UniTimeGPT2.forward() 直接返回 hidden_states (Tensor)，不是对象
            hidden_states = self.backbone(inputs_embeds=inputs_embeds)

        self._log("✓ LLM推理: input={} -> output={}".format(
            tuple(inputs_embeds.shape), tuple(hidden_states.shape)))

        return hidden_states
    
    def get_word_embeddings(self):
        """获取词嵌入权重（用于初始化提示）"""
        return self.backbone.get_input_embeddings().weight.clone().detach()


class PredictionHead(nn.Module):
    """
    预测头组件（论文3.3.2节：Prediction Projection）
    
    功能：
    - 将LLM隐藏状态投影到时间序列预测
    - Denormalize恢复原始尺度
    """
    
    def __init__(self, d_model, token_num, max_backcast_len, max_forecast_len, 
                 dec_head_dropout=0.1, logger=None):
        super().__init__()
        self.logger = logger
        self.d_model = d_model
        self.token_num = token_num
        self.max_backcast_len = max_backcast_len
        self.max_forecast_len = max_forecast_len
        
        # Flatten + Linear投影
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(d_model * token_num, max_backcast_len + max_forecast_len)
        self.dropout = nn.Dropout(dec_head_dropout)
        
        self._log("初始化预测头: token_num={}, output_len={}".format(
            token_num, max_backcast_len + max_forecast_len))
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[PredictionHead] " + msg)
    
    def forward(self, x_enc, means, stdev, n_vars, rescale=True, add_mean=True):
        """
        预测头前向传播 + Denormalize
        
        输入:
            x_enc: [batch*channels, seq_len, d_model] LLM输出
            means: [batch, 1, channels] 均值
            stdev: [batch, 1, channels] 标准差
            n_vars: 变量数量
            rescale: 是否恢复尺度
            add_mean: 是否加回均值
        
        输出:
            predictions: [batch, pred_len, channels] 最终预测
        """
        bs = x_enc.shape[0] // n_vars
        
        # Reshape: [batch*channels, seq_len, d_model] -> [batch, channels, d_model, seq_len]
        x_dec = torch.reshape(x_enc, (bs, n_vars, x_enc.shape[-2], x_enc.shape[-1]))
        x_dec = x_dec.permute(0, 1, 3, 2)  # [batch, channels, d_model, seq_len]
        
        # Flatten + Linear
        x_dec = self.flatten(x_dec)  # [batch, channels, d_model*seq_len]
        x_out = self.linear(x_dec)   # [batch, channels, total_len]
        x_out = self.dropout(x_out)
        x_out = x_out.transpose(2, 1)  # [batch, total_len, channels]
        
        # Denormalize
        if rescale:
            x_out = x_out * stdev.repeat(1, x_out.shape[1], 1)
            if add_mean:
                x_out = x_out + means.repeat(1, x_out.shape[1], 1)
        
        self._log("✓ 预测投影: enc={} -> pred={}, rescale={}, add_mean={}".format(
            tuple(x_enc.shape), tuple(x_out.shape), rescale, add_mean))
        
        return x_out

