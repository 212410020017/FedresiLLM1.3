"""
趋势分支单独训练 - 最简化版本
直接使用模型返回的 trend_loss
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
    return logger


def create_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--seed', type=int, default=2036)
    parser.add_argument('--checkpoint', type=str, default='./checkpoints/trend_only')
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2')
    parser.add_argument('--lm_layer_num', type=int, default=3)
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
    parser.add_argument('--codebook_size', type=int, default=128)
    parser.add_argument('--vq_alpha', type=float, default=1.0)
    parser.add_argument('--vq_beta', type=float, default=1.0)
    parser.add_argument('--vq_lambda', type=float, default=0.0)
    parser.add_argument('--train_epochs', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--clip', type=float, default=1.0)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--target', type=str, default='OT')
    parser.add_argument('--label_len', type=int, default=0)
    parser.add_argument('--percent', type=int, default=100)
    
    args = parser.parse_args()
    
    # 读取ETTh1配置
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
    args.model_path = 'gpt2_local' if os.path.exists('gpt2_local') else 'gpt2'
    args.d_model = 768
    
    return args


def main():
    print("\n" + "="*80)
    print("趋势分支单独训练 - 使用模型返回的trend_loss".center(80))
    print("="*80 + "\n")
    
    args = create_args()
    
    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    
    os.makedirs(args.checkpoint, exist_ok=True)
    args.logger = create_quiet_logger(args.checkpoint, 'trend_only', f'train_s{args.seed}.log')
    
    print(f"配置: seq_len={args.seq_len}, pred_len={args.pred_len}, batch_size={args.batch_size}")
    print(f"      lr={args.learning_rate}, epochs={args.train_epochs}, trend_kernel={args.trend_kernel}\n")
    
    # 初始化模型
    print("初始化模型...")
    model = FedResLLM(args, args.logger).to(args.device)
    
    # 只优化非残差分支
    optimizer = torch.optim.AdamW(
        model.non_residual_branch.get_parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.train_epochs, eta_min=1e-6
    )
    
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
        model.train()  # 整个模型设为train模式
        model.frozen_llm.eval()  # LLM保持eval
        epoch_losses = []
        
        for batch_x, batch_y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.train_epochs}"):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            # 趋势分解
            full_series = torch.cat([batch_x, batch_y], dim=1)
            trend_full, _ = moving_average_decompose(full_series, args.trend_kernel)
            trend_x = trend_full[:, :args.seq_len, :]
            trend_y = trend_full[:, args.seq_len:, :]
            
            # 前向传播
            optimizer.zero_grad()
            predictions, losses = model(trend_x, trend_y, mode='train')
            
            # ✅ 关键：直接使用模型返回的 trend_loss（已经连接到梯度图）
            trend_loss = losses['trend_loss']
            
            trend_loss.backward()
            if args.clip > 0:
                torch.nn.utils.clip_grad_norm_(model.non_residual_branch.parameters(), args.clip)
            optimizer.step()
            
            epoch_losses.append(trend_loss.item())
        
        scheduler.step()
        train_loss = np.mean(epoch_losses)
        
        # 验证
        model.eval()
        val_preds, val_trues = [], []
        
        with torch.no_grad():
            for batch_x, batch_y in valid_loader:
                batch_x = batch_x.float().to(args.device)
                batch_y = batch_y.float().to(args.device)
                
                full_series = torch.cat([batch_x, batch_y], dim=1)
                trend_full, _ = moving_average_decompose(full_series, args.trend_kernel)
                trend_x = trend_full[:, :args.seq_len, :]
                trend_y = trend_full[:, args.seq_len:, :]
                
                predictions, _ = model(trend_x, trend_y, mode='inference')
                val_preds.append(predictions['trend'].cpu())
                val_trues.append(trend_y.cpu())
        
        val_preds = torch.cat(val_preds, 0).numpy()
        val_trues = torch.cat(val_trues, 0).numpy()
        mae, mse, rmse, mape, mspe = metric(val_preds, val_trues)
        
        print(f"Epoch {epoch+1}: Train Loss={train_loss:.4f}, Val MSE={mse:.4f}, MAE={mae:.4f}")
        
        # 保存最佳模型
        if mse < best_val_mse:
            best_val_mse = mse
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'val_metrics': {'mae': mae, 'mse': mse, 'rmse': rmse}
            }, os.path.join(args.checkpoint, 'best_model.pth'))
            print(f"  ✅ 保存最佳模型 (MSE={mse:.4f})")
        else:
            patience_counter += 1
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
    
    test_preds, test_trues = [], []
    with torch.no_grad():
        for batch_x, batch_y in tqdm(test_loader, desc="Testing"):
            batch_x = batch_x.float().to(args.device)
            batch_y = batch_y.float().to(args.device)
            
            full_series = torch.cat([batch_x, batch_y], dim=1)
            trend_full, _ = moving_average_decompose(full_series, args.trend_kernel)
            trend_x = trend_full[:, :args.seq_len, :]
            trend_y = trend_full[:, args.seq_len:, :]
            
            predictions, _ = model(trend_x, trend_y, mode='inference')
            test_preds.append(predictions['trend'].cpu())
            test_trues.append(trend_y.cpu())
    
    test_preds = torch.cat(test_preds, 0).numpy()
    test_trues = torch.cat(test_trues, 0).numpy()
    mae, mse, rmse, mape, mspe = metric(test_preds, test_trues)
    
    print(f"\n测试结果 (趋势序列):")
    print(f"  MAE:  {mae:.6f}")
    print(f"  MSE:  {mse:.6f}")
    print(f"  RMSE: {rmse:.6f}")
    print(f"  MAPE: {mape:.6f}%")
    print(f"  MSPE: {mspe:.6f}%")
    
    # 保存结果
    with open(os.path.join(args.checkpoint, 'results.txt'), 'w') as f:
        f.write(f"Trend-Only Training\n{'='*50}\n\n")
        f.write(f"Test Results (on Trend Sequence):\n")
        f.write(f"  MAE:  {mae:.6f}\n")
        f.write(f"  MSE:  {mse:.6f}\n")
        f.write(f"  RMSE: {rmse:.6f}\n")
        f.write(f"  MAPE: {mape:.6f}%\n")
        f.write(f"  MSPE: {mspe:.6f}%\n")
    
    print(f"\n✅ 完成! 结果保存在 {args.checkpoint}/")


if __name__ == '__main__':
    main()