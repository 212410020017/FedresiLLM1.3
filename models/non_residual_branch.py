"""
FedResLLM 非残差分支（趋势建模）组件
Local Non-Residual Branch: 本地域特定趋势适配器

功能：
1. 通过平均池化提取低频趋势
2. 使用线性适配器预测未来趋势
3. 参数严格保持本地，不参与联邦聚合
"""

import torch
import torch.nn as nn
from utils.tools import moving_average_decompose


class LocalTrendAdapter(nn.Module):
    """
    本地趋势适配器（非残差分支核心组件）
    
    设计原理（论文3.2节）：
    - 使用平均池化捕获低频趋势和绝对幅度信息
    - 线性变换适应域特定的尺度和趋势特征
    - 严格本地优化，不参与全局聚合
    """
    
    def __init__(self, seq_len, pred_len, kernel_size, logger=None):
        super().__init__()
        self.logger = logger
        padding = kernel_size // 2
        self.pool = nn.AvgPool1d(kernel_size, stride=1, padding=padding)
        # LazyLinear 自动适应不同数据集的序列长度
        self.adapter = nn.LazyLinear(pred_len)
        
        self._log("初始化趋势适配器: kernel={}, pred_len={}".format(kernel_size, pred_len))
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[TrendAdapter] " + msg)
    
    def forward(self, x, trend_series=None):
        """
        前向传播
        
        输入:
            x: [batch_size, seq_len, channels] 原始输入序列
            trend_series: [batch_size, seq_len, channels] 预计算的趋势（可选）
        
        输出:
            trend_pred: [batch_size, pred_len, channels] 趋势预测
            trend_series: [batch_size, seq_len, channels] 提取的趋势分量
        """
        if trend_series is None:
            # 使用平均池化提取趋势（公式1: X_nr = AvgPool(X)）
            trend_series = self.pool(x.transpose(1, 2))  # bs, channels, pooled_len
            
            # 处理长度对齐问题（避免偶数核+padding导致长度漂移）
            if trend_series.shape[-1] > x.shape[1]:
                trend_series = trend_series[..., :x.shape[1]]
            elif trend_series.shape[-1] < x.shape[1]:
                pad_len = x.shape[1] - trend_series.shape[-1]
                trend_series = torch.nn.functional.pad(trend_series, (0, pad_len))
            
            trend_series = trend_series.transpose(1, 2)
            self._log("提取趋势: input={}-> trend={}".format(
                tuple(x.shape), tuple(trend_series.shape)))
        
        # 线性适配器预测未来趋势（公式1: Y_nr = W_l * X_nr）
        trend_pred = self.adapter(trend_series.transpose(1, 2)).transpose(1, 2)
        
        self._log("趋势预测: trend_series={} -> trend_pred={}".format(
            tuple(trend_series.shape), tuple(trend_pred.shape)))
        
        return trend_pred, trend_series


class NonResidualBranch(nn.Module):
    """
    完整的非残差分支管线
    
    包含：
    1. 趋势提取（移动平均）
    2. 趋势预测（本地线性适配器）
    3. 损失计算
    """
    
    def __init__(self, args, logger=None):
        super().__init__()
        self.args = args
        self.logger = logger
        self.criterion = nn.MSELoss()
        
        self.trend_adapter = LocalTrendAdapter(
            seq_len=args.seq_len,
            pred_len=args.pred_len,
            kernel_size=getattr(args, 'trend_kernel', args.patch_len),
            logger=logger
        )
        
        # 标记为本地参数（不参与联邦聚合）
        self._is_local = True
        
        self._log("✓ 非残差分支初始化完成 [本地参数，不聚合]")
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[NonResidualBranch] " + msg)
    
    def extract_trend(self, full_series, kernel_size=None):
        """
        使用移动平均分解提取趋势
        
        输入:
            full_series: [batch_size, total_len, channels] 完整序列
            kernel_size: 平滑核大小
        
        输出:
            trend: [batch_size, total_len, channels] 趋势分量
            residual: [batch_size, total_len, channels] 残差分量
        """
        if kernel_size is None:
            kernel_size = getattr(self.args, 'trend_kernel', self.args.patch_len)
        
        trend, residual = moving_average_decompose(full_series, kernel_size)
        
        self._log("✓ 序列分解: input={}-> trend={}, residual={}".format(
            tuple(full_series.shape), tuple(trend.shape), tuple(residual.shape)))
        
        return trend, residual
    
    def forward(self, batch_x, trend_series=None):
        """
        非残差分支前向传播（独立运行，不依赖残差分支）
        
        输入:
            batch_x: [batch_size, seq_len, channels] 输入序列
            trend_series: [batch_size, seq_len, channels] 预提取趋势（可选）
        
        输出:
            trend_pred: [batch_size, pred_len, channels] 趋势预测
            trend_series: [batch_size, seq_len, channels] 趋势分量
        """
        self._log("开始前向传播: input={}".format(tuple(batch_x.shape)))
        
        trend_pred, trend_series = self.trend_adapter(batch_x, trend_series)
        
        self._log("✓ 前向完成: pred={}".format(tuple(trend_pred.shape)))
        
        return trend_pred, trend_series
    
    def compute_loss(self, trend_pred, trend_target, features='MS'):
        """
        计算趋势预测损失
        
        输入:
            trend_pred: [batch_size, pred_len, channels] 趋势预测
            trend_target: [batch_size, pred_len, channels] 趋势目标
            features: 'MS'（多变量）或其他
        
        输出:
            loss: 标量损失
        """
        f_dim = -1 if features == 'MS' else 0
        
        # 切片到目标长度
        if trend_pred.shape[1] > trend_target.shape[1]:
            trend_pred = trend_pred[:, :trend_target.shape[1], :]
        
        # 选择特征维度
        trend_pred_slice = trend_pred[..., f_dim:]
        trend_target_slice = trend_target[..., f_dim:]
        
        loss = self.criterion(trend_pred_slice, trend_target_slice)
        
        self._log("✓ 损失计算: pred={}, target={}, loss={:.6f}".format(
            tuple(trend_pred_slice.shape), tuple(trend_target_slice.shape), loss.item()))
        
        return loss
    
    def get_parameters(self):
        """返回本地参数（用于单独优化）"""
        return self.trend_adapter.parameters()

