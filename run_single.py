"""
单客户端训练脚本 - ETTh1数据集（修复版）
修复内容：
1. 添加趋势-残差分解
2. 修复双分支梯度隔离
3. 调整VQ损失权重
4. 修复学习率调度器
5. 添加详细诊断信息
"""

import os
import sys
import random
import torch
import numpy as np
import argparse
import configparser
from tqdm import tqdm
import logging

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from engines.client_refactored import FedResLLMClient
from data_provider.data_factory import data_provider
from utils.logger import get_logger
from utils.tools import moving_average_decompose


def create_quiet_logger(log_dir, name, log_filename):
    """创建只写文件不输出到控制台的日志器"""
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    file_formatter = logging.Formatter('%(asctime)s - %(message)s')
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename))
    file_handler.setFormatter(file_formatter)
    
    logger.addHandler(file_handler)
    
    return logger


def create_args():
    """创建参数配置"""
    parser = argparse.ArgumentParser(description='Single Client Training - ETTh1 (Fixed)')
    
    # ==================== 基础配置 ====================
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID')
    parser.add_argument('--seed', type=int, default=2036, help='随机种子')
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/single_client_ETTh1_fixed',
                       help='检查点保存路径')
    
    # ==================== 模型配置 ====================
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2',
                       help='预训练LLM模型')
    parser.add_argument('--lm_layer_num', type=int, default=3,
                       help='LLM层数 (建议3-6，节省显存)')
    parser.add_argument('--lm_ft_type', type=str, default='freeze',
                       help='LLM微调类型')
    parser.add_argument('--d_ff', type=int, default=128, help='FFN隐藏层维度')
    parser.add_argument('--patch_len', type=int, default=16, help='Patch长度')
    
    # ==================== 架构参数 ====================
    parser.add_argument('--mask_rate', type=float, default=0.25, 
                       help='掩码率（自监督学习）')
    parser.add_argument('--max_backcast_len', type=int, default=0, 
                       help='最大回溯长度（0表示不回溯）')
    parser.add_argument('--max_forecast_len', type=int, default=96, 
                       help='最大预测长度')
    parser.add_argument('--ts_embed_dropout', type=float, default=0.3, 
                       help='时间序列嵌入dropout')
    parser.add_argument('--dec_head_dropout', type=float, default=0.1, 
                       help='解码头dropout')
    parser.add_argument('--n_heads', type=int, default=8, 
                       help='注意力头数')
    parser.add_argument('--dynamic_prompt', type=int, default=0, 
                       help='使用动态提示')
    parser.add_argument('--num_tokens', type=int, default=100, 
                       help='动态提示token数量')
    parser.add_argument('--topk', type=int, default=12, 
                       help='词嵌入选择数量')
    parser.add_argument('--local_batches', type=str, default='set', 
                       help='批次模式: stable/set')
    parser.add_argument('--trend_kernel', type=int, default=16,
                       help='趋势分解核大小')
    
    # ==================== VQ配置（修复：降低权重）====================
    parser.add_argument('--codebook_size', type=int, default=128, help='码本大小')
    parser.add_argument('--vq_alpha', type=float, default=1.0, help='VQ码本损失权重')
    parser.add_argument('--vq_beta', type=float, default=1.0, help='VQ承诺损失权重')
    parser.add_argument('--vq_lambda', type=float, default=0.05, help='VQ总损失权重（降低到0.05）')
    
    # ==================== 训练配置 ====================
    parser.add_argument('--train_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--clip', type=float, default=1.0, help='梯度裁剪')
    parser.add_argument('--patience', type=int, default=10, help='早停耐心值')
    parser.add_argument('--num_workers', type=int, default=0, help='数据加载线程数')
    parser.add_argument('--pred_len', type=int, default=96, help='预测长度')
    parser.add_argument('--target', type=str, default='OT', help='目标特征')
    parser.add_argument('--label_len', type=int, default=0, help='标签长度')
    parser.add_argument('--percent', type=int, default=100, help='训练数据百分比')
    
    args = parser.parse_args()
    
    # 从ETTh1配置文件读取数据配置
    config = configparser.ConfigParser()
    config_file = 'data_configs/ETTh1.conf'
    
    if os.path.exists(config_file):
        config.read(config_file)
        data_config = config['config']
        
        args.data_path = data_config['data_path']
        args.data_reader = data_config['data_reader']
        args.data_id = data_config['data_id']
        args.features = data_config['features']
        args.seq_len = int(data_config['seq_len'])
        args.stride = int(data_config['stride'])
        args.batch_size = int(data_config['batch_size'])
    else:
        args.data_path = 'dataset/ETT-small/ETTh1.csv'
        args.data_reader = 'ETTh'
        args.data_id = 'ETTh1'
        args.features = 'M'
        args.seq_len = 96
        args.stride = 16
        args.batch_size = 32
    
    args.data = 'ETTh1'
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    
    model_path = os.path.join(os.getcwd(), 'gpt2_local')
    if os.path.exists(model_path):
        args.model_path = model_path
    else:
        args.model_path = args.lm_pretrain_model
    
    args.d_model = 768
    
    return args


class SilentClient(FedResLLMClient):
    """静默版客户端 - 禁用控制台输出，只记录到文件"""
    def _log(self, msg):
        if self.logger:
            self.logger.info(f"[Client-{self.data_id}] {msg}")
    
    def _setup_optimizers(self):
        """重写优化器设置，修复学习率调度器"""
        # 非残差分支优化器（本地参数 - 趋势分支）
        self.optimizer_non_residual = torch.optim.AdamW(
            self.model.non_residual_branch.get_parameters(),
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        # ✅ 修复：T_max设为总训练轮数
        self.scheduler_non_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_non_residual, T_max=self.args.train_epochs, eta_min=1e-6
        )
        
        # 残差分支优化器（全局参数）
        residual_params = list(self.model.residual_branch.parameters())
        if self.model.prediction_head is not None:
            residual_params += list(self.model.prediction_head.parameters())
        
        self.optimizer_residual = torch.optim.AdamW(
            residual_params,
            lr=self.args.learning_rate,
            weight_decay=self.args.weight_decay
        )
        # ✅ 修复：T_max设为总训练轮数
        self.scheduler_residual = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer_residual, T_max=self.args.train_epochs, eta_min=1e-6
        )
        
        self._log("✓ 优化器设置完成 (T_max={})".format(self.args.train_epochs))


def train_one_epoch_with_progress(client, epoch, total_epochs, epoch_bar, batch_bar, debug=False):
    """
    带固定位置进度条的训练函数（修复版）
    
    修复内容：
    1. 添加趋势-残差分解
    2. 修复梯度隔离问题
    3. 使用正确的残差目标
    4. 添加调试信息
    """
    client.model.train()
    client.model.frozen_llm.eval()
    
    epoch_losses = []
    trend_losses = []
    residual_losses = []
    vq_losses = []
    
    batch_bar.reset(total=len(client.train_loader))
    batch_bar.set_description(f'Epoch {epoch+1}/{total_epochs} - Training')
    
    for batch_idx, batch in enumerate(client.train_loader):# 迭代训练数据
        batch_x, batch_y = batch
        batch_x = batch_x.float().to(client.args.device)
        batch_y = batch_y.float().to(client.args.device)
        print(batch_x.shape, batch_y.shape)
        
        # ✅ 修复1: 添加趋势-残差分解
        full_series = torch.cat([batch_x, batch_y], dim=1)
        trend_full, residual_full = moving_average_decompose(
            full_series, 
            getattr(client.args, 'trend_kernel', client.args.patch_len)
        )
        trend_future = trend_full[:, batch_x.shape[1]:, :]
        residual_future = residual_full[:, batch_x.shape[1]:, :]
        
        # ✅ 修复2: 提前清空所有梯度
        client.optimizer_residual.zero_grad()
        client.optimizer_non_residual.zero_grad()
        
        # 前向传播
        predictions, losses = client.model(batch_x, batch_y, mode='train')
        
        # ✅ 修复3: 使用分解后的残差作为目标
        f_dim = -1 if client.args.features == 'MS' else 0
        residual_target = residual_future[..., f_dim:]
        
        # 确保形状匹配
        pred_len = min(predictions['residual'].shape[1], residual_target.shape[1])
        residual_loss = client.criterion(
            predictions['residual'][:, :pred_len, :], 
            residual_target[:, :pred_len, :]
        )
        
        # ✅ 修复4: 降低VQ损失权重
        vq_alpha = getattr(client.args, 'vq_alpha', 1.0)
        vq_beta = getattr(client.args, 'vq_beta', 1.0)
        vq_lambda = getattr(client.args, 'vq_lambda', 0.05)  # 从0.1降到0.05
        vq_loss_total = vq_lambda * (vq_alpha * losses['vq_codebook'] + 
                                      vq_beta * losses['vq_commit'])
        
        # Step 1: 优化残差分支
        residual_total_loss = residual_loss + vq_loss_total
        residual_total_loss.backward(retain_graph=True)  # ✅ 修复5: 保留计算图
        
        if client.args.clip != 0:
            torch.nn.utils.clip_grad_norm_(client.model.residual_branch.parameters(), 
                                          client.args.clip)
            if client.model.prediction_head is not None:
                torch.nn.utils.clip_grad_norm_(client.model.prediction_head.parameters(), 
                                              client.args.clip)
        
        client.optimizer_residual.step()
        
        # Step 2: 优化非残差分支（独立优化）
        client.optimizer_non_residual.zero_grad()  # ✅ 修复6: 再次清空梯度确保独立
        losses['trend_loss'].backward()
        
        if client.args.clip != 0:
            torch.nn.utils.clip_grad_norm_(
                client.model.non_residual_branch.parameters(), client.args.clip)
        
        client.optimizer_non_residual.step()
        
        # 记录损失
        total_loss = losses['trend_loss'].item() + residual_total_loss.item()
        epoch_losses.append(total_loss)
        trend_losses.append(losses['trend_loss'].item())
        residual_losses.append(residual_loss.item())
        vq_losses.append(vq_loss_total.item())
        
        # ✅ 调试：第一个batch输出详细信息
        if debug and epoch == 0 and batch_idx == 0:
            client.logger.info("\n" + "="*80)
            client.logger.info("🔍 第一个batch的详细诊断信息")
            client.logger.info("="*80)
            client.logger.info(f"数据形状:")
            client.logger.info(f"  batch_x: {batch_x.shape}, range: [{batch_x.min():.4f}, {batch_x.max():.4f}]")
            client.logger.info(f"  batch_y: {batch_y.shape}, range: [{batch_y.min():.4f}, {batch_y.max():.4f}]")
            client.logger.info(f"  trend_future: {trend_future.shape}, range: [{trend_future.min():.4f}, {trend_future.max():.4f}]")
            client.logger.info(f"  residual_future: {residual_future.shape}, range: [{residual_future.min():.4f}, {residual_future.max():.4f}]")
            client.logger.info(f"\n预测形状:")
            client.logger.info(f"  trend prediction: {predictions['trend'].shape}")
            client.logger.info(f"  residual prediction: {predictions['residual'].shape}")
            client.logger.info(f"  combined prediction: {predictions['combined'].shape}")
            client.logger.info(f"\n损失值:")
            client.logger.info(f"  trend_loss: {losses['trend_loss'].item():.6f}")
            client.logger.info(f"  residual_loss: {residual_loss.item():.6f}")
            client.logger.info(f"  vq_commit: {losses['vq_commit'].item():.6f}")
            client.logger.info(f"  vq_codebook: {losses['vq_codebook'].item():.6f}")
            client.logger.info(f"  vq_total (weighted): {vq_loss_total.item():.6f}")
            client.logger.info(f"  total_loss: {total_loss:.6f}")
            client.logger.info("="*80 + "\n")
        
        # 更新进度条
        batch_bar.set_postfix({
            'loss': f'{total_loss:.4f}',
            'trend': f'{losses["trend_loss"].item():.4f}',
            'resid': f'{residual_loss.item():.4f}',
            'vq': f'{vq_loss_total.item():.4f}'
        })
        batch_bar.update(1)
    
    # 学习率调度
    client.scheduler_non_residual.step()
    client.scheduler_residual.step()
    
    # 返回平均损失和详细统计
    return {
        'total': np.mean(epoch_losses),
        'trend': np.mean(trend_losses),
        'residual': np.mean(residual_losses),
        'vq': np.mean(vq_losses)
    }


def validate_with_progress(client, val_bar):
    """带固定位置进度条的验证函数"""
    client.model.eval()
    
    preds = []
    trues = []
    
    val_bar.reset(total=len(client.valid_loader))
    val_bar.set_description('Validating')
    
    with torch.no_grad():
        for batch in client.valid_loader:
            batch_x, batch_y = batch
            batch_x = batch_x.float().to(client.args.device)
            batch_y = batch_y.float().to(client.args.device)
            
            predictions, _ = client.model(batch_x, batch_y, mode='inference')
            
            preds.append(predictions['combined'].detach().cpu())
            trues.append(batch_y.detach().cpu())
            
            val_bar.update(1)
    
    preds = torch.cat(preds, dim=0).numpy()
    trues = torch.cat(trues, dim=0).numpy()
    
    from utils.metrics import metric
    mae, mse, rmse, mape, mspe = metric(preds, trues)
    
    return {
        'mae': mae,
        'mse': mse,
        'rmse': rmse,
        'mape': mape,
        'mspe': mspe
    }


def test_with_progress(client, test_bar):
    """带固定位置进度条的测试函数"""
    client.model.eval()
    results = []
    
    for test_loader in client.test_loaders:
        preds = []
        trues = []
        
        test_bar.reset(total=len(test_loader))
        test_bar.set_description('Testing')
        
        with torch.no_grad():
            for batch in test_loader:
                batch_x, batch_y = batch
                batch_x = batch_x.float().to(client.args.device)
                batch_y = batch_y.float().to(client.args.device)
                
                predictions, _ = client.model(batch_x, batch_y, mode='inference')
                
                preds.append(predictions['combined'].detach().cpu())
                trues.append(batch_y.detach().cpu())
                
                test_bar.update(1)
        
        preds = torch.cat(preds, dim=0).numpy()
        trues = torch.cat(trues, dim=0).numpy()
        
        from utils.metrics import metric
        mae, mse, rmse, mape, mspe = metric(preds, trues)
        
        results.append({
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'mape': mape,
            'mspe': mspe
        })
    
    return results


def main():
    """主函数"""
    print("\n" + "="*100)
    print("单客户端训练 - ETTh1数据集（修复版）".center(100))
    print("="*100 + "\n")
    
    # 创建参数
    args = create_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
    
    # 创建检查点目录
    os.makedirs(args.checkpoint, exist_ok=True)
    
    # 创建静默日志
    args.logger = create_quiet_logger(
        log_dir=args.checkpoint,
        name='single_client_ETTh1_fixed',
        log_filename=f'train_s{args.seed}.log'
    )
    
    # 打印配置
    print("📋 配置（修复版）:")
    print(f"  数据: {args.data_id} | 序列: {args.seq_len}→{args.pred_len} | "
          f"批量: {args.batch_size} | 学习率: {args.learning_rate:.0e}")
    print(f"  轮数: {args.train_epochs} | LLM层: {args.lm_layer_num} | "
          f"VQ权重: {args.vq_lambda} (降低) | 趋势核: {args.trend_kernel}")
    print()
    
    # 记录配置到日志
    args.logger.info("="*80)
    args.logger.info("训练配置（修复版）")
    args.logger.info("="*80)
    args.logger.info(f"vq_lambda: {args.vq_lambda} (从0.1降到0.05)")
    args.logger.info(f"scheduler T_max: {args.train_epochs} (修复为总轮数)")
    args.logger.info(f"trend_kernel: {args.trend_kernel}")
    args.logger.info("="*80)
    
    # ==================== 初始化（静默模式）====================
    print("🔧 初始化模型和数据...")
    
    old_stdout = sys.stdout
    sys.stdout = open(os.devnull, 'w')
    
    try:
        client = SilentClient(args)
        
        _, train_loader = data_provider(args, 'train')
        client.set_train_loader(train_loader)
        
        _, valid_loader = data_provider(args, 'val')
        client.set_valid_loader(valid_loader)
        
        _, test_loader = data_provider(args, 'test')
        client.set_test_loaders([test_loader])
    finally:
        sys.stdout.close()
        sys.stdout = old_stdout
    
    print("✅ 初始化完成\n")
    
    # ==================== 创建固定位置的进度条 ====================
    print("="*100)
    print("开始训练 - 进度条固定在底部".center(100))
    print("="*100 + "\n")
    
    epoch_bar = tqdm(
        total=args.train_epochs,
        desc='Overall Progress',
        position=0,
        leave=True,
        ncols=100,
        bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
    )
    
    batch_bar = tqdm(
        total=1,
        desc='Training',
        position=1,
        leave=True,
        ncols=100,
        bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {postfix}]'
    )
    
    val_bar = tqdm(
        total=1,
        desc='Validating',
        position=2,
        leave=True,
        ncols=100,
        bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt}'
    )
    
    info_bar = tqdm(
        total=0,
        position=3,
        leave=True,
        bar_format='{desc}',
        ncols=100
    )
    
    best_val_loss = float('inf')
    patience_counter = 0
    
    for epoch in range(args.train_epochs):
        # 训练（第一个epoch启用调试）
        train_metrics = train_one_epoch_with_progress(
            client, epoch, args.train_epochs, 
            epoch_bar, batch_bar, 
            debug=(epoch == 0)
        )
        
        # 验证
        val_metrics = validate_with_progress(client, val_bar)
        
        if val_metrics is None:
            continue
        
        # 更新信息栏
        info_str = (f"Epoch {epoch+1}/{args.train_epochs} | "
                   f"Loss: {train_metrics['total']:.4f} "
                   f"(T:{train_metrics['trend']:.4f} R:{train_metrics['residual']:.4f} "
                   f"VQ:{train_metrics['vq']:.4f}) | "
                   f"Val MSE: {val_metrics['mse']:.4f} | "
                   f"Best: {best_val_loss:.4f} | ")
        
        # 保存最佳模型
        if val_metrics['mse'] < best_val_loss:
            best_val_loss = val_metrics['mse']
            patience_counter = 0
            
            checkpoint_path = os.path.join(args.checkpoint, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': client.model.state_dict(),
                'optimizer_non_residual': client.optimizer_non_residual.state_dict(),
                'optimizer_residual': client.optimizer_residual.state_dict(),
                'val_metrics': val_metrics,
                'train_metrics': train_metrics,
            }, checkpoint_path)
            
            info_str += "✅ Saved"
        else:
            patience_counter += 1
            info_str += f"⚠️ No improve ({patience_counter}/{args.patience})"
        
        info_bar.set_description_str(info_str)
        epoch_bar.update(1)
        
        # 记录到日志
        args.logger.info(
            f"Epoch {epoch+1}: "
            f"train_loss={train_metrics['total']:.6f} "
            f"(trend={train_metrics['trend']:.6f}, "
            f"residual={train_metrics['residual']:.6f}, "
            f"vq={train_metrics['vq']:.6f}), "
            f"val_mse={val_metrics['mse']:.6f}, "
            f"best_mse={best_val_loss:.6f}"
        )
        
        # 早停
        if patience_counter >= args.patience:
            info_bar.set_description_str(f"Early stopping at epoch {epoch+1}")
            args.logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    epoch_bar.close()
    batch_bar.close()
    val_bar.close()
    info_bar.close()
    
    # ==================== 测试 ====================
    print("\n" + "="*100)
    print("测试最佳模型".center(100))
    print("="*100 + "\n")
    
    checkpoint_path = os.path.join(args.checkpoint, 'best_model.pth')
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        client.model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ 加载最佳模型 (Epoch {checkpoint['epoch']+1})")
        print(f"   训练指标: Loss={checkpoint['train_metrics']['total']:.4f}")
        print(f"   验证指标: MSE={checkpoint['val_metrics']['mse']:.4f}\n")
    
    test_bar = tqdm(total=1, desc='Testing', ncols=100)
    test_results = test_with_progress(client, test_bar)
    test_bar.close()
    
    if test_results:
        test_metrics = test_results[0]
        
        print(f"\n📊 最终测试结果:")
        print(f"  MAE:  {test_metrics['mae']:.6f}")
        print(f"  MSE:  {test_metrics['mse']:.6f}")
        print(f"  RMSE: {test_metrics['rmse']:.6f}")
        print(f"  MAPE: {test_metrics['mape']:.6f}%")
        print(f"  MSPE: {test_metrics['mspe']:.6f}%")
        
        args.logger.info(f"Final test: MAE={test_metrics['mae']:.6f}, "
                        f"MSE={test_metrics['mse']:.6f}, RMSE={test_metrics['rmse']:.6f}")
        
        # 保存结果
        result_file = os.path.join(args.checkpoint, 'results.txt')
        with open(result_file, 'w') as f:
            f.write(f"Single Client Training - ETTh1 (Fixed Version)\n")
            f.write(f"{'='*60}\n\n")
            f.write(f"Fixes Applied:\n")
            f.write(f"  1. Added trend-residual decomposition\n")
            f.write(f"  2. Fixed gradient isolation between branches\n")
            f.write(f"  3. Reduced VQ loss weight: 0.1 -> 0.05\n")
            f.write(f"  4. Fixed learning rate scheduler T_max\n")
            f.write(f"  5. Added detailed diagnostics\n\n")
            f.write(f"Configuration:\n")
            f.write(f"  - seq_len: {args.seq_len}\n")
            f.write(f"  - pred_len: {args.pred_len}\n")
            f.write(f"  - batch_size: {args.batch_size}\n")
            f.write(f"  - learning_rate: {args.learning_rate}\n")
            f.write(f"  - vq_lambda: {args.vq_lambda}\n")
            f.write(f"  - trend_kernel: {args.trend_kernel}\n")
            f.write(f"  - epochs: {epoch+1}\n\n")
            f.write(f"Test Results:\n")
            f.write(f"  - MAE:  {test_metrics['mae']:.6f}\n")
            f.write(f"  - MSE:  {test_metrics['mse']:.6f}\n")
            f.write(f"  - RMSE: {test_metrics['rmse']:.6f}\n")
            f.write(f"  - MAPE: {test_metrics['mape']:.6f}%\n")
            f.write(f"  - MSPE: {test_metrics['mspe']:.6f}%\n")
        
        print(f"\n✅ 结果已保存到: {result_file}")
        print(f"✅ 日志已保存到: {os.path.join(args.checkpoint, f'train_s{args.seed}.log')}")
    
    print("\n" + "="*100)
    print("训练完成!".center(100))
    print("="*100 + "\n")


if __name__ == '__main__':
    main()