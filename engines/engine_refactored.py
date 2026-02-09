"""
FedResLLM 重构版训练引擎
实现: 共享LLM + 美观终端输出 + 组件化架构
"""

import os
import time
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from colorama import Fore, Back, Style, init

from data_provider.data_factory import data_provider
from engines.client_refactored import FedResLLMClient
from engines.server_refactored import FedResLLMServer
from models.frozen_llm import FrozenLLMBackbone
from utils.memory_utils import MemoryOptimizer

# 初始化colorama
init(autoreset=True)


class BeautifulLogger:
    """美观的终端输出管理器"""
    
    def __init__(self, logger):
        self.logger = logger
        self.start_time = time.time()
    
    def print_header(self, title, width=80):
        """打印标题头"""
        line = "═" * width
        msg = f"\n{Fore.CYAN}{line}\n{title.center(width)}\n{line}{Style.RESET_ALL}\n"
        print(msg)
        self.logger.info(title)
    
    def print_section(self, title, width=80):
        """打印章节"""
        line = "─" * width
        msg = f"\n{Fore.YELLOW}{line}\n{title}\n{line}{Style.RESET_ALL}"
        print(msg)
        self.logger.info(title)
    
    def print_success(self, msg):
        """打印成功信息"""
        print(f"{Fore.GREEN}✓ {msg}{Style.RESET_ALL}")
        self.logger.info(f"✓ {msg}")
    
    def print_info(self, msg, indent=0):
        """打印普通信息"""
        prefix = "  " * indent
        print(f"{prefix}{Fore.WHITE}{msg}{Style.RESET_ALL}")
        self.logger.info(f"{prefix}{msg}")
    
    def print_warning(self, msg):
        """打印警告"""
        print(f"{Fore.YELLOW}⚠ {msg}{Style.RESET_ALL}")
        self.logger.warning(msg)
    
    def print_error(self, msg):
        """打印错误"""
        print(f"{Fore.RED}✗ {msg}{Style.RESET_ALL}")
        self.logger.error(msg)
    
    def print_metric(self, name, value, unit="", good_threshold=None):
        """打印指标"""
        color = Fore.WHITE
        if good_threshold is not None:
            color = Fore.GREEN if value < good_threshold else Fore.RED
        
        print(f"  {Fore.CYAN}{name:20}{Style.RESET_ALL}: {color}{value:.4f}{unit}{Style.RESET_ALL}")
        self.logger.info(f"  {name:20}: {value:.4f}{unit}")
    
    def print_progress_bar(self, current, total, prefix="", suffix="", length=50):
        """打印进度条"""
        percent = current / total
        filled = int(length * percent)
        bar = "█" * filled + "░" * (length - filled)
        
        print(f"\r{prefix} {Fore.CYAN}[{bar}]{Style.RESET_ALL} {percent*100:.1f}% {suffix}", end="")
        if current == total:
            print()
    
    def print_table(self, headers, rows):
        """打印表格"""
        # 计算列宽
        col_widths = [max(len(str(h)), max(len(str(row[i])) for row in rows)) + 2 
                     for i, h in enumerate(headers)]
        
        # 打印表头
        header_line = "│".join(f"{h:^{col_widths[i]}}" for i, h in enumerate(headers))
        separator = "─" * (sum(col_widths) + len(headers) - 1)
        
        print(f"\n{Fore.CYAN}{separator}{Style.RESET_ALL}")
        print(f"{Fore.YELLOW}{header_line}{Style.RESET_ALL}")
        print(f"{Fore.CYAN}{separator}{Style.RESET_ALL}")
        
        # 打印数据行
        for row in rows:
            row_line = "│".join(f"{str(row[i]):^{col_widths[i]}}" for i in range(len(row)))
            print(f"{Fore.WHITE}{row_line}{Style.RESET_ALL}")
        
        print(f"{Fore.CYAN}{separator}{Style.RESET_ALL}\n")
    
    def print_elapsed_time(self):
        """打印已用时间"""
        elapsed = time.time() - self.start_time
        hours = int(elapsed // 3600)
        minutes = int((elapsed % 3600) // 60)
        seconds = int(elapsed % 60)
        
        msg = f"已用时间: {hours:02d}:{minutes:02d}:{seconds:02d}"
        print(f"\n{Fore.MAGENTA}{msg}{Style.RESET_ALL}")
        self.logger.info(msg)


class EngineRefactored:
    """
    FedResLLM 重构版训练引擎
    
    特性:
    1. 共享LLM骨干（节省显存）
    2. 美观的终端输出
    3. 组件化架构
    4. 显存监控
    """
    
    def __init__(self, args):
        self.args = args
        self.logger = BeautifulLogger(args.logger)

        # 【修复】先设置模型路径
        self._setup_model_path()

        # 显存优化器
        self.memory_optimizer = MemoryOptimizer(args.device, args.logger)

        # 打印启动信息
        self.logger.print_header("🚀 FedResLLM 重构版训练引擎启动")
        self._print_config()

        # 初始化组件
        self._initialize_components()
    
    def _print_config(self):
        """打印配置信息"""
        self.logger.print_section("📋 配置信息")
        
        config_table = [
            ["模型", self.args.lm_pretrain_model],
            ["LLM层数", f"{self.args.lm_layer_num} (优化后)"],
            ["输入长度", self.args.seq_len],
            ["预测长度", self.args.pred_len],
            ["Patch长度", self.args.patch_len],
            ["码本大小", self.args.codebook_size],
            ["批量大小", self.args.batch_size],
            ["学习率", f"{self.args.learning_rate:.0e}"],
            ["训练轮数", self.args.train_epochs],
        ]
        
        for name, value in config_table:
            self.logger.print_info(f"{name:15}: {Fore.CYAN}{value}{Style.RESET_ALL}", indent=1)
        
        # 显存优化配置
        self.logger.print_section("💾 显存优化配置")
        opt_table = [
            ["每轮客户端数", f"{self.args.num_clients_per_round} (关键优化)"],
            ["共享LLM", "✓ 启用" if self.args.share_llm else "✗ 禁用"],
            ["混合精度", "✓ 启用" if self.args.use_amp else "✗ 禁用"],
            ["碎片优化", "✓ 启用 (expandable_segments)"],
        ]
        
        for name, value in opt_table:
            color = Fore.GREEN if "✓" in str(value) else Fore.YELLOW
            self.logger.print_info(f"{name:15}: {color}{value}{Style.RESET_ALL}", indent=1)
        
        # 显存状态
        self.memory_optimizer.monitor.print_memory_summary("初始化前 ")

    def _setup_model_path(self):
        """设置模型路径"""
        model_map_dict = {
            'gpt2': os.path.join(os.getcwd(), 'gpt2_local')
        }

        # 设置模型路径
        if self.args.lm_pretrain_model in model_map_dict:
            self.args.model_path = model_map_dict[self.args.lm_pretrain_model]
        else:
            self.args.model_path = self.args.lm_pretrain_model

        # 如果本地路径不存在，使用在线模型
        if not os.path.exists(self.args.model_path):
            self.args.model_path = self.args.lm_pretrain_model
            self.logger.print_warning(f"本地模型不存在，使用在线模型: {self.args.model_path}")
        else:
            self.logger.print_info(f"使用本地模型: {self.args.model_path}", indent=1)

    def _initialize_components(self):
        """初始化组件"""
        self.logger.print_section("🔧 初始化组件")

        # 数据域映射（每个数据域1个客户端）
        self.data_name_map = {
            'ETTh1': 0,
            'ETTh2': 1,
            'ETTm1': 2,
            'ETTm2': 3,
            'Electricity': 4,
            'Weather': 5,
            'Exchange': 6,
            'Illness': 7
        }

        # 读取任务列表
        self.logger.print_info("读取任务列表...", indent=1)
        if self.args.is_training:
            self.task_list = pd.read_csv(self.args.training_list)
        else:
            self.task_list = pd.read_csv(self.args.inference_list)

        self.logger.print_success(f"加载 {len(self.task_list)} 个任务")

        # 创建客户端
        self.logger.print_info("创建客户端...", indent=1)

        # 预分配客户端数组（每个数据域1个）
        self.clients = [None] * len(self.data_name_map)
        self.client_train_set = []
        self.client_valid_set = []
        self.client_test_set = []

        # 【关键】创建共享的冻结LLM骨干
        self.shared_llm = None
        if self.args.share_llm:
            self.logger.print_info("创建共享LLM骨干...", indent=2)
            self.shared_llm = FrozenLLMBackbone(self.args, self.args.logger).to(self.args.device)

            # 设置 d_model 到 args（其他组件需要）
            self.args.d_model = self.shared_llm.d_model

            self.logger.print_success("共享LLM创建完成 (节省显存)")
            self.memory_optimizer.monitor.print_memory_summary("共享LLM加载后 ")
        else:
            # 不共享LLM时，也需要设置 d_model（从配置获取）
            # GPT2-base 的 d_model = 768
            self.args.d_model = 768
            self.logger.print_warning("未启用共享LLM，每个客户端将独立加载")

        # 遍历任务，为每个数据域创建客户端（只创建一次）
        for idx, row in self.task_list.iterrows():
            data_name = row['Data']
            train_flag = row['Train']
            valid_flag = row['Valid']
            test_flag = row['Test']

            # 获取客户端索引
            client_idx = self.data_name_map[data_name]

            # 只在第一次遇到该数据域时创建客户端
            if self.clients[client_idx] is None:
                # 设置任务参数
                task_args = self._create_task_args(row)

                # 创建客户端
                client = FedResLLMClient(task_args)

                # 【关键】如果启用共享LLM，替换客户端的LLM
                if self.args.share_llm and self.shared_llm is not None:
                    client.model.frozen_llm = self.shared_llm  # 引用，不复制
                    self.logger.print_info(f"客户端 {client_idx} ({data_name}) 使用共享LLM", indent=2)

                self.clients[client_idx] = client

            # 记录训练/验证/测试集
            if self.args.is_training:
                if train_flag and client_idx not in self.client_train_set:
                    self.client_train_set.append(client_idx)
                if valid_flag and client_idx not in self.client_valid_set:
                    self.client_valid_set.append(client_idx)
            if test_flag and client_idx not in self.client_test_set:
                self.client_test_set.append(client_idx)

        # 移除未创建的客户端（None）
        self.clients = [c for c in self.clients if c is not None]

        self.logger.print_success(f"创建 {len(self.clients)} 个客户端 (每个数据域1个)")
        self.logger.print_info(f"训练集客户端: {len(self.client_train_set)} 个", indent=2)
        self.logger.print_info(f"验证集客户端: {len(self.client_valid_set)} 个", indent=2)
        self.logger.print_info(f"测试集客户端: {len(self.client_test_set)} 个", indent=2)

        # 创建服务器
        self.logger.print_info("创建联邦服务器...", indent=1)
        self.server = FedResLLMServer(self.args, self.clients)
        self.logger.print_success("服务器创建完成")

        # 最终显存状态
        self.memory_optimizer.monitor.print_memory_summary("所有组件初始化后 ")

        self.logger.print_success("所有组件初始化完成")

    def _create_task_args(self, row):
        """为任务创建参数副本"""
        import copy
        import configparser

        task_args = copy.deepcopy(self.args)

        # 从CSV行读取基本信息
        data_name = row['Data']

        # 【修复】pred_len 应该使用命令行参数，而不是CSV中的值
        # CSV中的Prediction列是最大预测长度，实际使用命令行指定的pred_len
        # task_args.pred_len 已经从 self.args 复制过来了，保持不变

        # 从配置文件读取详细配置
        config = configparser.ConfigParser()
        config_file = f'data_configs/{data_name}.conf'

        if os.path.exists(config_file):
            config.read(config_file)
            data_config = config['config']

            task_args.data_path = data_config['data_path']
            task_args.data_reader = data_config.get('data_reader', 'csv')
            task_args.data_id = data_config['data_id']
            task_args.features = data_config['features']
            task_args.seq_len = int(data_config['seq_len'])
            task_args.stride = int(data_config.get('stride', 16))
            task_args.batch_size = int(data_config.get('batch_size', self.args.batch_size))
        else:
            # 如果配置文件不存在，使用默认值
            self.logger.print_warning(f"配置文件 {config_file} 不存在，使用默认值")
            task_args.data_path = f'dataset/{data_name}.csv'
            task_args.data_reader = 'csv'
            task_args.data_id = data_name
            task_args.features = 'M'
            task_args.seq_len = self.args.seq_len
            task_args.stride = self.args.stride

        # 设置数据名称
        task_args.data = data_name

        # 设置模型路径（已经在 __init__ 中设置，这里继承）
        # task_args.model_path 已经从 self.args 复制过来了

        return task_args

    def train(self):
        """联邦训练流程（顺序训练 + 定期聚合）"""
        self.logger.print_header("🎯 开始联邦训练")

        # 为每个客户端加载数据
        self._load_data_for_clients()

        # 联邦训练参数
        global_rounds = getattr(self.args, 'global_rounds', 50)  # 全局聚合轮次
        local_epochs = getattr(self.args, 'local_epochs', 100)   # 每个客户端本地训练轮次

        self.logger.print_info(f"联邦训练配置:", indent=1)
        self.logger.print_info(f"  全局聚合轮次: {global_rounds}", indent=2)
        self.logger.print_info(f"  本地训练轮次: {local_epochs}", indent=2)
        self.logger.print_info(f"  客户端数量: {len(self.clients)}", indent=2)

        # 全局训练循环
        best_val_loss = float('inf')
        patience_counter = 0

        for global_round in range(global_rounds):#全局
            self.logger.print_header(f"🌐 全局轮次 {global_round + 1}/{global_rounds}")

            # 每个客户端依次进行本地训练
            round_losses = []

            for client_idx, client in enumerate(self.clients):#逐个训练每个客户端
                self.logger.print_section(f"👤 客户端 {client_idx + 1}/{len(self.clients)} 本地训练")

                # 下载全局模型
                print("全局模型状态:", self.server.global_state)  # 调试输出全局模型状态
                if self.server.global_state is not None:
                    client.model.load_global_state(self.server.global_state)#加载全局模型到客户端
                    self.logger.print_info("✓ 下载全局模型", indent=1)#

                # 本地训练多个epoch
                client_losses = self._train_client_local(client, client_idx, local_epochs)
                round_losses.extend(client_losses)

                # 上传本地更新
                local_state = client.model.get_global_state()
                self.server.receive_update(client_idx, local_state)
                self.logger.print_info("✓ 上传本地更新", indent=1)

            # 联邦聚合
            self.logger.print_section("🔄 联邦聚合")
            self.server.aggregate()
            avg_loss = np.mean(round_losses)
            self.logger.print_metric("本轮平均损失", avg_loss)

            # 验证
            val_metrics = self._validate_all_clients()

            # 早停检查
            if val_metrics and val_metrics['mse'] < best_val_loss:
                best_val_loss = val_metrics['mse']
                patience_counter = 0
                self._save_checkpoint(global_round, val_metrics)
                self.logger.print_success(f"新的最佳模型! MSE={best_val_loss:.4f}")
            else:
                patience_counter += 1
                if patience_counter >= self.args.patience:
                    self.logger.print_warning(f"早停触发 (patience={self.args.patience})")
                    break

            # 显存监控
            if (global_round + 1) % 10 == 0:
                self.memory_optimizer.monitor.print_memory_summary(f"全局轮次 {global_round+1} ")

        self.logger.print_header("✅ 联邦训练完成")
        self.logger.print_elapsed_time()

    def _train_client_local(self, client, client_idx, local_epochs):
        """单个客户端本地训练"""
        import numpy as np

        epoch_losses = []

        # 使用tqdm显示本地训练进度
        pbar = tqdm(range(local_epochs),
                   desc=f"{Fore.CYAN}客户端{client_idx}训练{Style.RESET_ALL}",
                   ncols=100,
                   bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')

        for local_epoch in pbar:
            try:
                # 训练一个epoch（遍历所有batch）
                epoch_loss = client.train_one_epoch()
                epoch_losses.append(epoch_loss)

                pbar.set_postfix({'loss': f'{epoch_loss:.4f}'})

            except RuntimeError as e:
                if "out of memory" in str(e):
                    self.logger.print_error(f"客户端 {client_idx} OOM!")
                    self.memory_optimizer.diagnose_oom(str(e))
                    raise
                else:
                    raise

        avg_loss = np.mean(epoch_losses)
        self.logger.print_metric(f"客户端{client_idx}平均损失", avg_loss)

        return epoch_losses

    def _load_data_for_clients(self):
        """为所有客户端加载数据"""
        self.logger.print_section("📦 加载数据")

        for idx, client in enumerate(self.clients):
            task_row = self.task_list.iloc[idx]
            data_name = task_row['Data']
            train_flag = task_row['Train']
            valid_flag = task_row['Valid']
            test_flag = task_row['Test']

            self.logger.print_info(f"客户端 {idx}: {data_name}", indent=1)

            # 获取客户端的任务参数
            task_args = client.args if hasattr(client, 'args') else self.args

            # 根据标志加载数据
            if self.args.is_training:
                if train_flag:
                    _, train_loader = data_provider(task_args, 'train')
                    client.set_train_loader(train_loader)
                    self.logger.print_info(f"训练={len(train_loader)} batches", indent=2)

                if valid_flag:
                    _, valid_loader = data_provider(task_args, 'val')
                    client.set_valid_loader(valid_loader)
                    self.logger.print_info(f"验证={len(valid_loader)} batches", indent=2)

            if test_flag:
                _, test_loader = data_provider(task_args, 'test')
                client.set_test_loaders([test_loader])
                self.logger.print_info(f"测试={len(test_loader)} batches", indent=2)

        self.logger.print_success(f"所有客户端数据加载完成")

    def _validate_all_clients(self):
        """验证所有客户端"""
        self.logger.print_info("验证中...", indent=1)

        all_metrics = []

        for idx, client in enumerate(self.clients):
            # 加载全局状态
            if self.server.global_state is not None:
                client.model.load_global_state(self.server.global_state)

            # 验证
            metrics = client.validate()
            if metrics:
                all_metrics.append(metrics)
                self.logger.print_info(
                    f"客户端{idx}: MSE={metrics['mse']:.4f}, MAE={metrics['mae']:.4f}",
                    indent=2
                )

        if not all_metrics:
            return None

        # 计算平均指标
        avg_metrics = {
            'mae': np.mean([m['mae'] for m in all_metrics]),
            'mse': np.mean([m['mse'] for m in all_metrics]),
            'rmse': np.mean([m['rmse'] for m in all_metrics]),
        }

        self.logger.print_metric("平均 MSE", avg_metrics['mse'])
        self.logger.print_metric("平均 MAE", avg_metrics['mae'])
        self.logger.print_metric("平均 RMSE", avg_metrics['rmse'])

        return avg_metrics

    def _save_checkpoint(self, epoch, metrics):
        """保存检查点"""
        checkpoint_path = os.path.join(
            self.args.checkpoint,
            f'best_model_epoch{epoch}_mse{metrics["mse"]:.4f}.pth'
        )

        torch.save({
            'epoch': epoch,
            'global_state': self.server.global_state,
            'metrics': metrics,
            'args': self.args,
        }, checkpoint_path)

        self.logger.print_info(f"保存检查点: {checkpoint_path}", indent=1)

    def test(self):
        """测试流程"""
        self.logger.print_header("🧪 开始测试")

        # 加载数据
        self._load_data_for_clients()

        # 加载模型（如果指定）
        if self.args.eval_model_path:
            self.logger.print_info(f"加载模型: {self.args.eval_model_path}", indent=1)
            checkpoint = torch.load(self.args.eval_model_path)
            self.server.global_state = checkpoint['global_state']
            self.logger.print_success("模型加载完成")

        # 测试所有客户端
        all_results = []

        self.logger.print_section("📊 测试结果")

        for idx, client in enumerate(self.clients):
            task_row = self.task_list.iloc[idx]

            self.logger.print_info(f"\n客户端 {idx}: {task_row['data_id']}", indent=1)

            # 加载全局状态
            if self.server.global_state is not None:
                client.model.load_global_state(self.server.global_state)

            # 测试
            results = client.test()

            if results:
                for i, r in enumerate(results):
                    all_results.append({
                        'client': idx,
                        'data_id': task_row['data_id'],
                        'test_set': i,
                        **r
                    })

                    self.logger.print_info(f"测试集 {i}:", indent=2)
                    self.logger.print_metric("MAE", r['mae'])
                    self.logger.print_metric("MSE", r['mse'])
                    self.logger.print_metric("RMSE", r['rmse'])

        # 打印汇总表格
        if all_results:
            self.logger.print_section("📈 测试汇总")

            headers = ["客户端", "数据集", "MAE", "MSE", "RMSE"]
            rows = [
                [
                    r['client'],
                    r['data_id'],
                    f"{r['mae']:.4f}",
                    f"{r['mse']:.4f}",
                    f"{r['rmse']:.4f}"
                ]
                for r in all_results
            ]

            self.logger.print_table(headers, rows)

            # 计算平均
            avg_mae = np.mean([r['mae'] for r in all_results])
            avg_mse = np.mean([r['mse'] for r in all_results])
            avg_rmse = np.mean([r['rmse'] for r in all_results])

            self.logger.print_info("\n全局平均:", indent=1)
            self.logger.print_metric("MAE", avg_mae)
            self.logger.print_metric("MSE", avg_mse)
            self.logger.print_metric("RMSE", avg_rmse)

        self.logger.print_header("✅ 测试完成")
        self.logger.print_elapsed_time()

        return all_results

