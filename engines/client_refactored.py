"""
FedResLLM 客户端训练引擎（重构版）
使用重构后的组件化模型，实现显存优化训练

改进：
1. 使用FedResLLM主模型
2. 独立优化两个分支
3. 显存监控和优化
4. 详细日志输出
"""

import torch
import torch.nn as nn
import warnings
import numpy as np
from copy import deepcopy

from models.fedres_llm import FedResLLM
from utils.metrics import metric
from utils.memory_utils import MemoryOptimizer
from utils.tools import moving_average_decompose

warnings.filterwarnings('ignore')


class FedResLLMClient:
    """
    FedResLLM 客户端训练引擎
    
    功能：
    1. 本地训练（双分支独立优化）
    2. 验证和测试
    3. 显存管理
    4. 与服务器通信（上传/下载参数）
    """
    
    def __init__(self, args):
        self.args = args
        self.data_id = args.data_id + '_' + str(args.seq_len) + '_'
        self.logger = args.logger
        
        # 显存优化器
        self.memory_optimizer = MemoryOptimizer(args.device, self.logger)
        self.memory_optimizer.setup_memory_efficient_mode()
        
        self._log("="*60)
        self._log("初始化客户端: {}".format(self.data_id))
        self._log("="*60)
        
        # 初始化模型
        self.memory_optimizer.monitor.print_memory_summary("模型初始化前 ")
        
        self.model = FedResLLM(args, self.logger).to(args.device)
        
        self.memory_optimizer.monitor.print_memory_summary("模型初始化后 ")
        
        # 损失函数
        self.criterion = nn.MSELoss()
        
        # 优化器（分别为两个分支）
        self._setup_optimizers()
        
        # 数据加载器（延迟设置）
        self.train_loader = None
        self.valid_loader = None
        self.test_loaders = []
        
        self.train_batches = 0
        self.train_iter = None
        self.seen_batches = 0
        
        # 本地状态（趋势适配器）
        self.local_state = None
        
        self._log("✓ 客户端初始化完成")
        self._log("="*60)
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[Client-{}] {}".format(self.data_id, msg))
    
    def _setup_optimizers(self):
        """设置独立优化器"""
        # 非残差分支优化器（仅本地参数）
        self.optimizer_non_residual = torch.optim.AdamW(
            self.model.non_residual_branch.get_parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        self.scheduler_non_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_non_residual, T_max=20, eta_min=1e-6)
        
        # 残差分支优化器（全局参数）
        residual_params = list(self.model.residual_branch.parameters())
        if self.model.prediction_head is not None:
            residual_params += list(self.model.prediction_head.parameters())
        
        self.optimizer_residual = torch.optim.AdamW(
            residual_params,
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        self.scheduler_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_residual, T_max=20, eta_min=1e-6)
        
        self._log("✓ 优化器设置完成:")
        self._log("  - 非残差分支: AdamW(lr={})".format(self.args.learning_rate))
        self._log("  - 残差分支: AdamW(lr={})".format(self.args.learning_rate))
        
    def train_one_batch(self, global_state=None):
        """
        训练一个batch（双分支独立优化）
        
        输入:
            global_state: 服务器下发的全局参数
        
        输出:
            total_loss: 总损失
            global_state: 更新后的全局参数
        """
        # 引入工具函数用于分解
        from utils.tools import moving_average_decompose

        # 获取数据
        if self.seen_batches % self.train_batches == 0:
            self.train_iter = iter(self.train_loader)
        
        batch = next(self.train_iter)
        batch_x, batch_y = batch
        batch_x = batch_x.float().to(self.args.device)
        batch_y = batch_y.float().to(self.args.device)
        
        self._log("")
        self._log("-"*60)
        self._log("训练 Batch {}/{}: input={}, target={}".format(
            self.seen_batches + 1, self.train_batches,
            tuple(batch_x.shape), tuple(batch_y.shape)))
        
        # 显存检查
        self.memory_optimizer.monitor.print_memory_summary("训练前 ")
        
        # 加载全局参数
        if global_state is not None:
            self.model.load_global_state(global_state)
        
        # 设置训练模式
        self.model.train()
        self.model.frozen_llm.eval()  # LLM始终eval
        
        # 前向传播
        try:
            predictions, losses = self.model(batch_x, batch_y, mode='train')
        except RuntimeError as e:
            if "out of memory" in str(e):
                self.memory_optimizer.diagnose_oom(str(e))
                # 清理显存后重试
                self.memory_optimizer.clear_cache()
                raise
            else:
                raise
        
        # =========================================================================
        # 【修正】计算残差分支的任务损失 (使用真实数据分解作为Target)
        # =========================================================================
        # 1. 拼接完整序列以进行准确分解
        full_series = torch.cat([batch_x, batch_y], dim=1)
        
        # 2. 获取分解核大小 (默认25或从args获取)
        kernel_size = getattr(self.args, 'trend_kernel', 25)
        
        # 3. 对真实数据进行分解，获取 Ground Truth 残差
        _, residual_full = moving_average_decompose(full_series, kernel_size)
        
        # 4. 截取预测部分的残差作为目标
        f_dim = -1 if self.args.features == 'MS' else 0
        residual_target = residual_full[:, -self.args.pred_len:, f_dim:]
        
        # 5. 计算损失 (预测残差 vs 真实残差)
        residual_loss = self.criterion(predictions['residual'], residual_target)
        # =========================================================================
        
        self._log("损失详情:")
        self._log("  - 趋势损失: {:.6f}".format(losses['trend_loss'].item()))
        self._log("  - 残差任务损失: {:.6f}".format(residual_loss.item()))
        self._log("  - VQ承诺损失: {:.6f}".format(losses['vq_commit'].item()))
        self._log("  - VQ码本损失: {:.6f}".format(losses['vq_codebook'].item()))
        
        # Step 1: 优化残差分支（全局参数）
        self._log("→ 优化残差分支...")
        self.optimizer_residual.zero_grad()
        
        vq_alpha = getattr(self.args, 'vq_alpha', 1.0)
        vq_beta = getattr(self.args, 'vq_beta', 1.0)
        vq_lambda = getattr(self.args, 'vq_lambda', 0.1)
        vq_loss_total = vq_lambda * (vq_alpha * losses['vq_codebook'] + 
                                      vq_beta * losses['vq_commit'])
        
        residual_total_loss = residual_loss + vq_loss_total
        residual_total_loss.backward()
        
        if self.args.clip != 0:
            torch.nn.utils.clip_grad_norm_(self.model.residual_branch.parameters(), 
                                          self.args.clip)
            if self.model.prediction_head is not None:
                torch.nn.utils.clip_grad_norm_(self.model.prediction_head.parameters(), 
                                              self.args.clip)
        
        self.optimizer_residual.step()
        self._log("  ✓ 残差分支更新完成")
        
        # Step 2: 优化非残差分支（本地参数，独立）
        self._log("→ 优化非残差分支...")
        self.optimizer_non_residual.zero_grad()
        
        losses['trend_loss'].backward()
        
        if self.args.clip != 0:
            torch.nn.utils.clip_grad_norm_(
                self.model.non_residual_branch.parameters(), self.args.clip)
        
        self.optimizer_non_residual.step()
        self._log("  ✓ 非残差分支更新完成")

        # 总损失（用于监控）
        total_loss = losses['trend_loss'].item() + residual_total_loss.item()

        # 显存检查
        self.memory_optimizer.monitor.print_memory_summary("训练后 ")

        # 保存本地状态
        self.local_state = self.model.get_local_state()

        # 返回全局参数
        global_state_updated = self.model.get_global_state()

        self.seen_batches += 1

        self._log("✓ Batch训练完成: total_loss={:.6f}".format(total_loss))
        self._log("-"*60)

        return total_loss, global_state_updated
    
    def train_one_epoch(self):
        """训练一个完整的epoch（遍历所有batch），已同步修正残差分解逻辑"""
        # 引入工具函数
        from utils.tools import moving_average_decompose

        if self.train_loader is None:
            self._log("警告: 训练数据加载器为空")
            return 0.0
        
        # 训练模式
        self.model.train()
        self.model.frozen_llm.eval()  # LLM始终eval

        epoch_losses = []

        for batch in self.train_loader:
            # 解包数据
            batch_x, batch_y = batch

            # 移动到设备
            batch_x = batch_x.float().to(self.args.device)
            batch_y = batch_y.float().to(self.args.device)

            # 前向传播
            try:
                predictions, losses = self.model(batch_x, batch_y, mode='train')
            except RuntimeError as e:
                if "out of memory" in str(e):
                    self.memory_optimizer.clear_cache()
                    continue # 跳过该batch或报错
                else:
                    raise

            # =========================================================================
            # 【同步修正】计算残差分支的任务损失 (使用真实数据分解作为Target)
            # =========================================================================
            # 1. 拼接完整序列
            full_series = torch.cat([batch_x, batch_y], dim=1)
            
            # 2. 获取分解核大小
            kernel_size = getattr(self.args, 'trend_kernel', 25)
            
            # 3. 对真实数据进行分解
            _, residual_full = moving_average_decompose(full_series, kernel_size)
            
            # 4. 截取预测部分
            f_dim = -1 if self.args.features == 'MS' else 0
            residual_target = residual_full[:, -self.args.pred_len:, f_dim:]
            
            # 5. 计算损失
            residual_loss = self.criterion(predictions['residual'], residual_target)
            # =========================================================================

            # Step 1: 优化残差分支（全局参数）
            self.optimizer_residual.zero_grad()

            vq_alpha = getattr(self.args, 'vq_alpha', 1.0)
            vq_beta = getattr(self.args, 'vq_beta', 1.0)
            vq_lambda = getattr(self.args, 'vq_lambda', 0.1)
            vq_loss_total = vq_lambda * (vq_alpha * losses['vq_codebook'] +
                                          vq_beta * losses['vq_commit'])

            residual_total_loss = residual_loss + vq_loss_total
            residual_total_loss.backward()

            if self.args.clip != 0:
                torch.nn.utils.clip_grad_norm_(self.model.residual_branch.parameters(),
                                              self.args.clip)
                if self.model.prediction_head is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.prediction_head.parameters(),
                                                  self.args.clip)

            self.optimizer_residual.step()

            # Step 2: 优化非残差分支（本地参数，独立）
            self.optimizer_non_residual.zero_grad()

            losses['trend_loss'].backward()

            if self.args.clip != 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.non_residual_branch.parameters(), self.args.clip)

            self.optimizer_non_residual.step()

            # 总损失
            total_loss = losses['trend_loss'].item() + residual_total_loss.item()
            epoch_losses.append(total_loss)

        # 返回平均损失
        avg_loss = np.mean(epoch_losses) if epoch_losses else 0.0
        return avg_loss

    def validate(self):
        """验证集评估"""
        if self.valid_loader is None:
            return None

        self._log("")
        self._log("="*60)
        self._log("开始验证")
        self._log("="*60)

        self.model.eval()

        preds = []
        trues = []

        with torch.no_grad():
            for batch in self.valid_loader:
                batch_x, batch_y = batch
                batch_x = batch_x.float().to(self.args.device)
                batch_y = batch_y.float().to(self.args.device)

                predictions, _ = self.model(batch_x, batch_y, mode='inference')

                preds.append(predictions['combined'].detach().cpu())
                trues.append(batch_y.detach().cpu())

        preds = torch.cat(preds, dim=0).numpy()
        trues = torch.cat(trues, dim=0).numpy()

        mae, mse, rmse, mape, mspe = metric(preds, trues)

        self._log("验证结果: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(mae, mse, rmse))
        self._log("="*60)

        return {'mae': mae, 'mse': mse, 'rmse': rmse, 'mape': mape, 'mspe': mspe}

    def test(self):
        """测试集评估"""
        if not self.test_loaders:
            return []

        self._log("")
        self._log("="*60)
        self._log("开始测试")
        self._log("="*60)

        self.model.eval()
        results = []

        for test_loader in self.test_loaders:
            preds = []
            trues = []

            with torch.no_grad():
                for batch in test_loader:
                    batch_x, batch_y = batch
                    batch_x = batch_x.float().to(self.args.device)
                    batch_y = batch_y.float().to(self.args.device)

                    predictions, _ = self.model(batch_x, batch_y, mode='inference')

                    preds.append(predictions['combined'].detach().cpu())
                    trues.append(batch_y.detach().cpu())

            preds = torch.cat(preds, dim=0).numpy()
            trues = torch.cat(trues, dim=0).numpy()

            mae, mse, rmse, mape, mspe = metric(preds, trues)

            results.append({
                'mae': mae, 'mse': mse, 'rmse': rmse,
                'mape': mape, 'mspe': mspe
            })

            self._log("测试结果: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(
                mae, mse, rmse))

        self._log("="*60)

        return results

    def set_train_loader(self, train_loader):
        """设置训练数据加载器"""
        self.train_loader = train_loader
        self.train_batches = len(train_loader)
        self._log("✓ 训练数据加载器设置完成: {} batches".format(self.train_batches))

    def set_valid_loader(self, valid_loader):
        """设置验证数据加载器"""
        self.valid_loader = valid_loader
        self._log("✓ 验证数据加载器设置完成: {}batches".format(len(valid_loader)))

    def set_test_loaders(self, test_loaders):
        """设置测试数据加载器"""
        self.test_loaders = test_loaders
        self._log("✓ 测试数据加载器设置完成: {} loaders".format(len(test_loaders)))
