"""联邦学习服务器：管理多客户端、多轮训练循环"""
import json
import math
import os
import random
from typing import List, Optional

import numpy as np

from ..models.dfer_model import DFERModel
from ..utils.metrics import evaluate_model
from .aggregator import fedavg
from .client import FederatedClient


class FederatedServer:
    """
    联邦学习服务器。

    职责：
    1. 初始化全局模型
    2. 将数据集分发给各客户端
    3. 每轮：选取客户端子集 → 广播全局参数 → 收集本地更新 → FedAvg 聚合
    4. 评估全局模型，记录日志
    """

    def __init__(
        self,
        dataset_train,
        dataset_val,
        num_clients: int = 5,
        batch_size: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = 'cpu',
        num_classes: int = 7,
        results_dir: str = 'results',
    ):
        self.num_clients = num_clients
        self.device = device
        self.num_classes = num_classes
        self.results_dir = results_dir
        os.makedirs(results_dir, exist_ok=True)

        # 初始化全局模型
        self.global_model = DFERModel(num_classes=num_classes, pretrained=False)
        self.global_model.to(device)

        # 将训练数据均匀分配给各客户端
        N = len(dataset_train)
        indices = list(range(N))
        random.shuffle(indices)
        chunk_size = math.ceil(N / num_clients)

        self.clients: List[FederatedClient] = []
        for i in range(num_clients):
            start = i * chunk_size
            end = min(start + chunk_size, N)
            client_indices = indices[start:end]
            if not client_indices:
                continue
            client_dataset = dataset_train.subset(client_indices)
            client = FederatedClient(
                client_id=i,
                dataset=client_dataset,
                batch_size=batch_size,
                lr=lr,
                weight_decay=weight_decay,
                device=device,
            )
            self.clients.append(client)

        self.dataset_val = dataset_val
        self.training_log = []

    def train(
        self,
        num_rounds: int = 20,
        local_epochs: int = 5,
        fraction_fit: float = 1.0,
    ) -> List[dict]:
        """
        执行多轮联邦训练。

        Args:
            num_rounds:    联邦训练总轮次
            local_epochs:  每轮客户端本地训练 epoch 数
            fraction_fit:  每轮参与训练的客户端比例（0 < fraction_fit <= 1）

        Returns:
            training_log: 每轮的 {round, loss, war, uar} 字典列表
        """
        num_selected = max(1, math.ceil(len(self.clients) * fraction_fit))

        for r in range(1, num_rounds + 1):
            # 随机选取客户端子集
            selected = random.sample(self.clients, min(num_selected, len(self.clients)))

            # 广播当前全局参数
            global_params = self.global_model.get_parameters()

            # 客户端本地训练
            client_results = []
            total_loss = 0.0
            for client in selected:
                updated_params, n = client.local_train(
                    global_params=global_params,
                    local_epochs=local_epochs,
                    num_classes=self.num_classes,
                )
                client_results.append((updated_params, n))

            # FedAvg 聚合
            aggregated_params = fedavg(client_results)
            self.global_model.set_parameters(aggregated_params)

            # 评估全局模型
            war, uar = evaluate_model(
                self.global_model,
                self.dataset_val,
                device=self.device,
                num_classes=self.num_classes,
            )

            log_entry = {
                'round': r,
                'war': round(war, 4),
                'uar': round(uar, 4),
                'num_clients': len(selected),
            }
            self.training_log.append(log_entry)

            print(f"Round {r:3d}/{num_rounds} | "
                  f"WAR={war:.4f}  UAR={uar:.4f} | "
                  f"clients={len(selected)}")

        # 保存日志
        log_path = os.path.join(self.results_dir, 'training_log.json')
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_log, f, indent=2)
        print(f"\nTraining log saved to {log_path}")

        return self.training_log

    def save_model(self, path: str = 'results/global_model.pth') -> None:
        """保存全局模型权重。"""
        import torch
        torch.save(self.global_model.state_dict(), path)
        print(f"Global model saved to {path}")
