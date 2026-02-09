"""
FedResLLM 重构版训练脚本
使用组件化架构 + 共享LLM + 美观终端输出
"""

import os
import random
import torch
import numpy as np
import argparse
from engines.engine_refactored import EngineRefactored
from utils.logger import get_logger

torch.set_num_threads(3)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FedResLLM - Refactored Version')

    # ==================== 基础配置 ====================
    parser.add_argument('--gpu', type=int, default=1, help='GPU设备ID')
    parser.add_argument('--training_list', type=str, default='execute_list/train_all.csv', 
                       help='训练任务列表')
    parser.add_argument('--inference_list', type=str, default='execute_list/inference_all.csv', 
                       help='推理任务列表')
    parser.add_argument('--eval_model_path', type=str, default='', 
                       help='预训练模型路径（用于评估）')
    parser.add_argument('--is_training', type=int, default=1, help='训练(1)或推理(0)')
    parser.add_argument('--seed', type=int, default=2036, help='随机种子')
    parser.add_argument('--target', type=str, default='OT', help='目标特征')
    parser.add_argument('--label_len', type=int, default=0, help='标签长度')

    # ==================== 模型配置 ====================
    parser.add_argument('--lm_pretrain_model', type=str, default='gpt2', 
                       help='预训练模型名称')
    parser.add_argument('--lm_layer_num', type=int, default=3, 
                       help='LLM层数 (推荐3-6，节省显存)')
    parser.add_argument('--lm_ft_type', type=str, default='freeze', 
                       help='微调类型: freeze(冻结)/fpt(部分)/full(全部)')
    parser.add_argument('--local_batches', type=str, default='set', 
                       help='批次模式: stable/set')

    # 提示相关
    parser.add_argument('--dynamic_prompt', type=int, default=0, 
                       help='使用动态提示')
    parser.add_argument('--num_tokens', type=int, default=100, 
                       help='动态提示token数量')
    parser.add_argument('--topk', type=int, default=12, 
                       help='词嵌入选择数量')
    parser.add_argument('--n_heads', type=int, default=8, 
                       help='注意力头数')
    parser.add_argument('--percent', type=float, default=100, 
                       help='训练样本比例（少样本学习）')

    # 架构参数
    parser.add_argument('--mask_rate', type=float, default=0.25, 
                       help='掩码率（自监督学习）')
    parser.add_argument('--patch_len', type=int, default=16, 
                       help='Patch长度')
    parser.add_argument('--stride', type=int, default=16, 
                       help='Patch步长')
    parser.add_argument('--max_backcast_len', type=int, default=0, 
                       help='最大回溯长度（0表示不回溯）')
    parser.add_argument('--max_forecast_len', type=int, default=96, 
                       help='最大预测长度')
    parser.add_argument('--ts_embed_dropout', type=float, default=0.3, 
                       help='时间序列嵌入dropout')
    parser.add_argument('--dec_head_dropout', type=float, default=0.1, 
                       help='解码头dropout')
    
    # 重构版新增参数
    parser.add_argument('--trend_kernel', type=int, default=16, 
                       help='趋势提取平滑核大小')
    parser.add_argument('--codebook_size', type=int, default=128, 
                       help='VQ码本大小')
    parser.add_argument('--vq_lambda', type=float, default=0.1, 
                       help='VQ损失权重')
    parser.add_argument('--vq_alpha', type=float, default=1.0, 
                       help='码本对齐损失权重 α·||sg[Z]-C||²')
    parser.add_argument('--vq_beta', type=float, default=1.0, 
                       help='承诺损失权重 β·||Z-sg[C]||²')

    # ==================== 优化配置 ====================
    parser.add_argument('--num_workers', type=int, default=0, 
                       help='数据加载器工作进程数')
    parser.add_argument('--batch_size', type=int, default=8, 
                       help='批量大小')
    parser.add_argument('--train_epochs', type=int, default=100, 
                       help='训练轮数')
    parser.add_argument('--patience', type=int, default=10, 
                       help='早停耐心值')
    parser.add_argument('--learning_rate', type=float, default=1e-4, 
                       help='学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, 
                       help='权重衰减')
    parser.add_argument('--clip', type=float, default=1.0, 
                       help='梯度裁剪阈值')

    # ==================== 联邦学习配置 ====================
    parser.add_argument('--num_clients_per_round', type=int, default=3,
                       help='每轮参与训练的客户端数量 (关键显存优化)')
    parser.add_argument('--share_llm', type=int, default=1,
                       help='是否共享LLM骨干 (1=共享, 0=独立)')
    parser.add_argument('--global_rounds', type=int, default=5,
                       help='全局聚合轮次')
    parser.add_argument('--local_epochs', type=int, default=10,
                       help='每个客户端本地训练轮次')
    
    # ==================== 显存优化配置 ====================
    parser.add_argument('--use_amp', type=int, default=0, 
                       help='使用混合精度训练 (FP16)')
    parser.add_argument('--gradient_checkpointing', type=int, default=0, 
                       help='启用梯度检查点')

    args = parser.parse_args()

    # ==================== 环境设置 ====================
    # 显存优化环境变量
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 设置默认值
    args.seq_len = getattr(args, 'max_backcast_len', 96)
    if args.seq_len == 0:
        args.seq_len = 512  # 默认输入长度
    args.pred_len = getattr(args, 'max_forecast_len', 96)
    
    # 设置设备
    args.device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')

    # 设置随机种子
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)

    # ==================== 日志设置 ====================
    args.checkpoint = 'checkpoint_refactored_{}_{}_{}_{}_{}'.format(
        args.lm_pretrain_model.lower(), 
        args.lm_ft_type, 
        args.training_list.split('/')[1].split('.')[0], 
        args.lm_layer_num, 
        args.pred_len
    )

    if not os.path.exists(args.checkpoint):
        os.makedirs(args.checkpoint)
    
    logger = get_logger(args.checkpoint, __name__, 'record_s' + str(args.seed) + '.log')
    args.logger = logger

    # ==================== 启动引擎 ====================
    engine = EngineRefactored(args)
    
    if args.is_training:
        engine.train()
    else:
        engine.test()

