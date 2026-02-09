"""
残差分支单独训练 - ETTh1数据集 (带诊断探针版) - 修复版
用于诊断残差分支的预测能力，并验证 VQ/LLM 是否有效工作

流程：
1. 使用移动平均分解提取残差序列
2. 只训练残差分支（冻结趋势分支）
3. 实时监控 LLM 输出活性和 VQ 梯度
4. 在残差序列上验证和测试
"""

import os
import sys
import random
import torch
import torch.nn as nn
import numpy as np
import argparse
import configparser
from tqdm import tqdm
import logging

# 确保能找到项目根目录
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.fedres_llm import FedResLLM
from data_provider.data_factory import data_provider
from utils.logger import get_logger
from utils.tools import moving_average_decompose
from utils.metrics import metric


def create_quiet_logger(log_dir, name, log_filename):
    os.makedirs(log_dir, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    file_handler = logging.FileHandler(os.path.join(log_dir, log_filename))
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    logger.addHandler(file_handler)
    # 添加 StreamHandler 以便在控制台也能看到关键日志
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(console_handler)
    return logger


def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--seed', type=int, default=2036)
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/residual_only')
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2')
    # 建议层数改为 6 或 12 以获得更强能力
    parser.add_argument('--lm_layer_num', type=int, default=6) 
    parser.add_argument('--lm_ft_type', type=str, default='freeze')
    parser.add_argument('--d_ff', type=int, default=128)
    parser.add_argument('--patch_len', type=int, default=16)
    parser.add_argument('--mask_rate', type=float, default=0.25)
    parser.add_argument('--max_backcast_len', type=int, default=0)
    parser.add_argument('--max_forecast_len', type=int, default=96)
    parser.add_argument('--ts_embed_dropout', type=float, default=0.3)
    parser.add_argument('--dec_head_dropout', type=float, default=0.1)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--dynamic_prompt', type=int, default=0)
    parser.add_argument('--num_tokens', type=int, default=100)
    parser.add_argument('--topk', type=int, default=12)
    parser.add_argument('--local_batches', type=str, default='set')
    parser.add_argument('--trend_kernel', type=int, default=25)
    parser.add_argument('--codebook_size', type=int, default=512)
    parser.add_argument('--vq_alpha', type=float, default=1.0)
    parser.add_argument('--vq_beta', type=float, default=1.0)
    parser.add_argument('--vq_lambda', type=float, default=0.1, help='VQ损失权重（残差分支需要）')
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-4, help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=10)
    
    # 【修复】添加 batch_size 参数定义
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--percent', type=int, default=100)
    
    args = parser.parse_args()
    
    # 读取ETTh1配置 (您修改后的 batch_size 将在这里生效)
    config = configparser.ConfigParser()
    if os.path.exists('data_configs/ETTh1.conf'):
        config.read('data_configs/ETTh1.conf')
        data_config = config['config']
        args.data_path = data_config['data_path']
        args.data_reader = data_config['data_reader']
        args.data_id = data_config['data_id']
        args.features = data_config['features']
        args.seq_len = int(data_config['seq_len'])
        args.stride = int(data_config['stride'])
        # 这里会读取配置文件中的 batch_size，如果配置文件没写，则使用 args.batch_size (32)
        args.batch_size = int(data_config.get('batch_size', args.batch_size))
        print(f"从配置文件/参数加载 batch_size: {args.batch_size}")
    else:
        args.data_path = 'dataset/ETT-small/ETTh1.csv'
        args.data_reader = 'ETTh'
        args.data_id = 'ETTh1'
        args.features = 'M'
        args.seq_len = 96
        args.stride = 16
        # args.batch_size 默认为 32
        print(f"使用默认 batch_size: {args.batch_size}")
    
    args.data = 'ETTh1'
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    args.model_path = 'gpt2_local' if os.path.exists('gpt2_local') else 'gpt2'
    args.d_model = 768
    
    return args


def main():
    print("\n" + "="*80)
    print("残差分支单独训练 - ETTh1数据集 (诊断模式)".center(80))
    print("="*80 + "\n")
    
    args = create_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    os.makedirs(args.checkpoint, exist_ok=True)
    # logger 输出到文件同时也输出到控制台
    args.logger = create_quiet_logger(args.checkpoint, 'residual_only', f'train_s{args.seed}.log')
    
    args.logger.info("="*80)
    args.logger.info("残差分支单独训练配置")
    args.logger.info(f"trend_kernel: {args.trend_kernel}")
    args.logger.info(f"learning_rate: {args.learning_rate}")
    args.logger.info(f"vq_lambda: {args.vq_lambda}")
    args.logger.info(f"Batch Size: {args.batch_size}")
    args.logger.info("="*80)
    
    # 初始化模型
    print("初始化模型...")
    model = FedResLLM(args, args.logger).to(args.device)
    
    # 只优化残差分支（包括prediction_head）
    residual_params = list(model.residual_branch.parameters())
    if model.prediction_head is not None:
        residual_params += list(model.prediction_head.parameters())
    
    optimizer = torch.optim.AdamW(
        residual_params,
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_epochs, eta_min=1e-6
    )
    criterion = nn.MSELoss()
    
    # 冻结趋势分支（非残差分支）
    for param in model.non_residual_branch.parameters():
        param.requires_grad = False
    
    print(f"✓ 优化器设置完成")
    print(f"  - 残差分支参数: {sum(p.numel() for p in residual_params):,}")
    print(f"  - 趋势分支: 冻结\n")
    
    # 加载数据
    print("加载数据...")
    _, train_loader = data_provider(args, 'train')
    _, valid_loader = data_provider(args, 'val')
    _, test_loader = data_provider(args, 'test')
    print(f"训练: {len(train_loader)} batches, 验证: {len(valid_loader)} batches\n")
    
    # 训练
    print("="*80)
    print("开始训练".center(80))
    print("="*80 + "\n")
    
    best_val_mse = float('inf')
    patience_counter = 0
    
    for epoch in range(args.train_epochs):
        # 训练
        model.train()
        model.frozen_llm.eval()  # LLM保持eval
        model.non_residual_branch.eval()  # 趋势分支也保持eval
        epoch_losses = []
        residual_losses = []
        vq_losses = []
        
        # 用于诊断统计
        epoch_pred_stds = []
        epoch_grad_norms = []
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train_epochs}")
        
        for batch_idx, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            # 残差分解
            full_series = torch.cat([batch_x, batch_y], dim=1)
            _, residual_full = moving_average_decompose(full_series, args.trend_kernel)
            residual_x = residual_full[:, :args.seq_len, :]
            residual_y = residual_full[:, args.seq_len:, :]
            
            # 前向传播（输入残差序列）
            optimizer.zero_grad()
            predictions, losses = model(residual_x, residual_y, mode='train')
            
            # 计算残差损失
            f_dim = -1 if args.features == 'MS' else 0
            residual_pred = predictions['residual'][..., f_dim:]
            residual_target = residual_y[..., f_dim:]
            residual_loss = criterion(residual_pred, residual_target)
            
            # --- 诊断探针 1: LLM 活跃度检查 ---
            # 记录预测值的标准差，防止输出"死值"（直线）
            with torch.no_grad():
                pred_std = residual_pred.std().item()
                epoch_pred_stds.append(pred_std)
            # --------------------------------
            
            # VQ损失
            vq_loss_total = args.vq_lambda * (
                args.vq_alpha * losses['vq_codebook'] + 
                args.vq_beta * losses['vq_commit']
            )
            
            # 总损失
            total_loss = residual_loss + vq_loss_total
            
            total_loss.backward()
            
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(residual_params, args.clip)
            
            # --- 诊断探针 2: VQ 梯度检查 ---
            # 抽查 VQ 相关参数的梯度，确保有更新
            if batch_idx % 50 == 0:  # 每50个batch检查一次
                grad_norm = 0.0
                for name, param in model.residual_branch.named_parameters():
                    if param.grad is not None and "codebook" in name:
                        grad_norm += param.grad.data.norm(2).item()
                epoch_grad_norms.append(grad_norm)
            # -----------------------------
            
            optimizer.step()
            
            epoch_losses.append(total_loss.item())
            residual_losses.append(residual_loss.item())
            vq_losses.append(vq_loss_total.item())
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{total_loss.item():.4f}',
                'res': f'{residual_loss.item():.4f}',
                'vq': f'{vq_loss_total.item():.4f}'
            })
            
            # 第一个epoch输出详细诊断日志
            if epoch == 0 and batch_idx == 0:
                args.logger.info("\n" + "="*80)
                args.logger.info("🔍 [启动诊断] 初始Batch详情")
                args.logger.info(f"  Res Target Range: [{residual_target.min():.4f}, {residual_target.max():.4f}]")
                args.logger.info(f"  Res Pred Range:   [{residual_pred.min():.4f}, {residual_pred.max():.4f}]")
                args.logger.info(f"  Pred StdDev:      {pred_std:.6f} (若接近0则说明LLM无效)")
                args.logger.info(f"  Loss Components:  Task={residual_loss.item():.4f}, VQ={vq_loss_total.item():.4f}")
                args.logger.info("="*80 + "\n")
        
        scheduler.step()
        train_loss = np.mean(epoch_losses)
        avg_residual = np.mean(residual_losses)
        avg_vq = np.mean(vq_losses)
        avg_pred_std = np.mean(epoch_pred_stds)
        
        # --- 诊断报告: 每个Epoch结束 ---
        if epoch_grad_norms:
            avg_grad = np.mean(epoch_grad_norms)
            if avg_grad < 1e-6:
                args.logger.warning(f"⚠️ 警告: Epoch {epoch+1} VQ Codebook 平均梯度接近 0! 可能发生了 Codebook Collapse.")
            else:
                args.logger.info(f"🔍 [VQ状态] Avg Codebook Grad Norm: {avg_grad:.6f}")
        
        if avg_pred_std < 1e-3:
            args.logger.warning(f"⚠️ 警告: Epoch {epoch+1} LLM 输出标准差过小 ({avg_pred_std:.6f})，模型可能已坍塌为均值预测.")
        else:
            args.logger.info(f"🔍 [LLM状态] Avg Pred StdDev: {avg_pred_std:.4f}")
        # ----------------------------

        # --- 诊断探针 3: 输入敏感度测试 (在验证前进行) ---
        model.eval()
        with torch.no_grad():
            # 取验证集第一个batch做测试
            try:
                test_batch = next(iter(valid_loader))
                tb_x, tb_y = test_batch
                tb_x = tb_x.float().to(args.device)
                tb_y = tb_y.float().to(args.device)
                
                # 分解
                full_s = torch.cat([tb_x, tb_y], dim=1)
                _, res_full = moving_average_decompose(full_s, args.trend_kernel)
                res_x = res_full[:, :args.seq_len, :]
                res_y = res_full[:, args.seq_len:, :]
                
                # 原始预测
                out_orig, _ = model(res_x, res_y, mode='inference')
                
                # 加噪预测
                noise = torch.randn_like(res_x) * 0.5  # 加入明显噪声
                out_noise, _ = model(res_x + noise, res_y, mode='inference')
                
                # 计算差异
                diff = (out_orig['residual'] - out_noise['residual']).abs().mean().item()
                args.logger.info(f"🔍 [敏感度测试] 输入加噪后输出平均变化: {diff:.6f}")
                if diff < 1e-5:
                    args.logger.warning("⚠️ 严重警告: 模型对输入噪声完全不敏感！LLM 可能断连或只输出了 Bias。")
            except Exception as e:
                args.logger.warning(f"⚠️ 敏感度测试跳过: {e}")
        # -----------------------------------------------

        # 验证
        val_preds, val_trues = [], []
        
        with torch.no_grad():
            for batch_x, batch_y in valid_loader:
                batch_x = batch_x.float().to(args.device)
                batch_y = batch_y.float().to(args.device)
                
                full_series = torch.cat([batch_x, batch_y], dim=1)
                _, residual_full = moving_average_decompose(full_series, args.trend_kernel)
                residual_x = residual_full[:, :args.seq_len, :]
                residual_y = residual_full[:, args.seq_len:, :]
                
                predictions, _ = model(residual_x, residual_y, mode='inference')
                val_preds.append(predictions['residual'].cpu())
                val_trues.append(residual_y.cpu())
        
        val_preds = torch.cat(val_preds, 0).numpy()
        val_trues = torch.cat(val_trues, 0).numpy()
        mae, mse, rmse, mape, mspe = metric(val_preds, val_trues)
        
        print(f"Epoch {epoch+1} Valid: MSE: {mse:.4f}, MAE: {mae:.4f}")
        
        args.logger.info(
            f"Epoch {epoch+1}: train_loss={train_loss:.6f}, val_mse={mse:.6f}"
        )
        
        # 保存最佳模型
        if mse < best_val_mse:
            best_val_mse = mse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': {'mae': mae, 'mse': mse, 'rmse': rmse},
                'train_metrics': {'total': train_loss, 'residual': avg_residual, 'vq': avg_vq}
            }, os.path.join(args.checkpoint, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (MSE={mse:.4f})")
        else:
            patience_counter += 1
            print(f"  ⚠️  无改善 ({patience_counter}/{args.patience})")
            if patience_counter >= args.patience:
                print(f"\n早停于epoch {epoch+1}")
                break
    
    # 测试
    print("\n" + "="*80)
    print("测试".center(80))
    print("="*80 + "\n")
    
    checkpoint = torch.load(os.path.join(args.checkpoint, 'best_model.pth'), weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ 加载最佳模型 (Epoch {checkpoint['epoch']+1})")
    
    test_preds, test_trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="Testing"):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            full_series = torch.cat([batch_x, batch_y], dim=1)
            _, residual_full = moving_average_decompose(full_series, args.trend_kernel)
            residual_x = residual_full[:, :args.seq_len, :]
            residual_y = residual_full[:, args.seq_len:, :]
            
            predictions, _ = model(residual_x, residual_y, mode='inference')
            test_preds.append(predictions['residual'].cpu())
            test_trues.append(residual_y.cpu())
    
    test_preds = torch.cat(test_preds, 0).numpy()
    test_trues = torch.cat(test_trues, 0).numpy()
    mae, mse, rmse, mape, mspe = metric(test_preds, test_trues)
    
    print(f"\n测试结果 (残差序列):")
    print(f"  MAE:  {mae:.6f}")
    print(f"  MSE:  {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    
    args.logger.info(f"Final test: MAE={mae:.6f}, MSE={mse:.6f}, RMSE={rmse:.6f}")
    
    # 保存结果
    with open(os.path.join(args.checkpoint, 'results.txt'), 'w') as f:
        f.write(f"Test Results (on Residual Sequence):\n")
        f.write(f"  - MAE:  {mae:.6f}\n")
        f.write(f"  - MSE:  {mse:.6f}\n")
        f.write(f"  - RMSE: {rmse:.6f}\n")
    
    print(f"\n✅ 完成! 结果保存在 {args.checkpoint}/")
    print(f"✅ 日志保存在 {os.path.join(args.checkpoint, f'train_s{args.seed}.log')}")
    print("\n" + "="*80)


if __name__ == '__main__':
    main()