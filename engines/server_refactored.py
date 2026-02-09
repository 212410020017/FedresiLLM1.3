"""
FedResLLM 服务器引擎（重构版）
负责联邦聚合和全局协调

功能：
1. 选择性参数聚合（排除本地参数）
2. 协调多客户端训练
3. 全局验证
"""

import torch
import numpy as np
from copy import deepcopy


class FedResLLMServer:
    """
    FedResLLM 服务器引擎
    
    功能：
    - 选择性聚合全局参数（排除非残差分支）
    - 分发全局参数给客户端
    - 全局性能监控
    """
    
    def __init__(self, args, clients):
        self.args = args
        self.logger = args.logger
        self.clients = clients
        self.num_clients = len(clients)

        # 全局状态
        self.global_state = None

        # 收集的客户端更新（用于聚合）
        self.client_updates = {}

        self._log("="*60)
        self._log("初始化服务器")
        self._log("  - 客户端数量: {}".format(self.num_clients))
        self._log("="*60)
    
    def _log(self, msg):
        if self.logger:
            self.logger.info("[Server] " + msg)

    def receive_update(self, client_idx, local_state):
        """
        接收客户端的本地更新

        输入:
            client_idx: 客户端索引
            local_state: 客户端的本地状态字典
        """
        self.client_updates[client_idx] = local_state
        self._log(f"✓ 接收客户端 {client_idx} 的更新")

    def aggregate(self):
        """
        聚合所有收集到的客户端更新
        """
        if not self.client_updates:
            self._log("警告: 没有客户端更新可聚合")
            return

        self._log(f"开始聚合 {len(self.client_updates)} 个客户端的更新...")

        # 提取所有客户端状态
        client_states = list(self.client_updates.values())

        # 使用选择性聚合
        self.global_state = self.selective_aggregate(client_states)

        # 清空更新缓存
        self.client_updates = {}

        self._log("✓ 聚合完成")
    
    def selective_aggregate(self, client_states):
        """
        选择性聚合（仅聚合全局参数）
        
        输入:
            client_states: List[Dict] 各客户端的状态字典
        
        输出:
            aggregated_state: Dict 聚合后的全局状态
        """
        if not client_states:
            return None
        
        self._log("开始选择性聚合...")
        self._log("  - 客户端数量: {}".format(len(client_states)))
        
        # 过滤出全局参数（排除 'non_residual_branch.' 前缀）
        global_only_states = []
        for state in client_states:
            filtered = {k: v for k, v in state.items() 
                       if not k.startswith('non_residual_branch.')}
            global_only_states.append(filtered)
        
        # 统计参数数量
        if global_only_states:
            total_params = len(global_only_states[0])
            excluded_params = len(client_states[0]) - total_params
            
            self._log("  - 全局参数: {} 个".format(total_params))
            self._log("  - 排除本地参数: {} 个".format(excluded_params))
        
        # 联邦平均
        aggregated = {}
        for key in global_only_states[0].keys():
            # 简单平均
            stacked = torch.stack([state[key].float() for state in global_only_states])
            aggregated[key] = stacked.mean(dim=0)
        
        self._log("✓ 聚合完成")
        
        return aggregated
    
    def train_round(self, round_idx, client_indices=None):
        """
        执行一轮联邦训练
        
        输入:
            round_idx: 轮次索引
            client_indices: 参与客户端索引（None表示全部）
        
        输出:
            avg_loss: 平均损失
        """
        self._log("")
        self._log("="*60)
        self._log("联邦训练轮次 {}".format(round_idx + 1))
        self._log("="*60)
        
        if client_indices is None:
            client_indices = range(self.num_clients)
        
        # 收集各客户端更新
        client_states = []
        losses = []
        
        for idx in client_indices:
            client = self.clients[idx]
            
            self._log("→ 训练客户端 {}...".format(idx))
            
            # 客户端本地训练
            loss, updated_state = client.train_one_batch(self.global_state)
            
            client_states.append(updated_state)
            losses.append(loss)
            
            self._log("  ✓ 客户端 {} 完成, loss={:.6f}".format(idx, loss))
        
        # 选择性聚合
        self.global_state = self.selective_aggregate(client_states)
        
        avg_loss = np.mean(losses)
        
        self._log("="*60)
        self._log("✓ 轮次 {} 完成, 平均损失={:.6f}".format(round_idx + 1, avg_loss))
        self._log("="*60)
        
        return avg_loss
    
    def validate_global(self):
        """全局验证（在所有客户端验证集上）"""
        self._log("")
        self._log("="*60)
        self._log("全局验证")
        self._log("="*60)
        
        all_results = []
        
        for idx, client in enumerate(self.clients):
            self._log("→ 验证客户端 {}...".format(idx))
            
            # 加载全局状态
            if self.global_state is not None:
                client.model.load_global_state(self.global_state)
            
            # 验证
            results = client.validate()
            
            if results is not None:
                all_results.append(results)
                self._log("  ✓ 客户端 {}: MAE={:.4f}, MSE={:.4f}".format(
                    idx, results['mae'], results['mse']))
        
        # 计算平均性能
        if all_results:
            avg_mae = np.mean([r['mae'] for r in all_results])
            avg_mse = np.mean([r['mse'] for r in all_results])
            avg_rmse = np.mean([r['rmse'] for r in all_results])
            
            self._log("="*60)
            self._log("✓ 全局验证结果: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(
                avg_mae, avg_mse, avg_rmse))
            self._log("="*60)
            
            return {'mae': avg_mae, 'mse': avg_mse, 'rmse': avg_rmse}
        
        return None
    
    def test_global(self):
        """全局测试（在所有客户端测试集上）"""
        self._log("")
        self._log("="*60)
        self._log("全局测试")
        self._log("="*60)
        
        all_results = []
        
        for idx, client in enumerate(self.clients):
            self._log("→ 测试客户端 {}...".format(idx))
            
            # 加载全局状态
            if self.global_state is not None:
                client.model.load_global_state(self.global_state)
            
            # 测试
            results = client.test()
            
            if results:
                all_results.extend(results)
                for i, r in enumerate(results):
                    self._log("  ✓ 客户端 {} 测试集{}: MAE={:.4f}, MSE={:.4f}".format(
                        idx, i, r['mae'], r['mse']))
        
        # 计算平均性能
        if all_results:
            avg_mae = np.mean([r['mae'] for r in all_results])
            avg_mse = np.mean([r['mse'] for r in all_results])
            avg_rmse = np.mean([r['rmse'] for r in all_results])
            
            self._log("="*60)
            self._log("✓ 全局测试结果: MAE={:.4f}, MSE={:.4f}, RMSE={:.4f}".format(
                avg_mae, avg_mse, avg_rmse))
            self._log("="*60)
            
            return {'mae': avg_mae, 'mse': avg_mse, 'rmse': avg_rmse}
        
        return None

