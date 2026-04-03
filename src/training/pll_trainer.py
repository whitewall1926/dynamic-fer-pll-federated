"""PLL 训练器"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Optional

from .pll_loss import partial_softmax_loss
from .confidence_update import ConfidenceMatrix


class PLLTrainer:
    """
    部分标签学习训练器。

    负责：前向传播 → partial loss 计算 → 反向传播 → 置信度更新。
    """

    def __init__(
        self,
        model: nn.Module,
        dataset,
        batch_size: int = 8,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        device: str = 'cpu',
        num_workers: int = 0,
    ):
        self.model = model.to(device)
        self.device = device
        self.dataset = dataset

        self.dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            drop_last=False,
        )

        self.optimizer = optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

        # 置信度矩阵（用数据集的候选掩码初始化）
        import numpy as np
        masks = dataset.candidate_masks  # (N, C)
        self.conf_matrix = ConfidenceMatrix(masks, device=device)

    def train_epoch(self) -> float:
        """
        运行一个 epoch 的训练。

        Returns:
            该 epoch 的平均 loss（float）
        """
        self.model.train()
        total_loss = 0.0
        total_samples = 0

        for frames, candidate_mask, sample_idx in self.dataloader:
            frames = frames.to(self.device)           # (B, T, 3, H, W)
            candidate_mask = candidate_mask.to(self.device)  # (B, C)
            sample_idx = sample_idx.to(self.device)   # (B,)

            # 取当前置信度
            confidence = self.conf_matrix.get_batch_confidence(sample_idx)  # (B, C)

            # 前向传播
            logits = self.model(frames)               # (B, C)

            # 计算 partial loss
            loss = partial_softmax_loss(logits, candidate_mask, confidence)

            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            # 更新置信度
            with torch.no_grad():
                probs = torch.softmax(logits, dim=1)
                self.conf_matrix.update_batch(sample_idx, probs)

            B = frames.size(0)
            total_loss += loss.item() * B
            total_samples += B

        return total_loss / max(total_samples, 1)

    def get_confidence_matrix(self):
        """返回当前置信度矩阵（用于跨客户端传递）。"""
        return self.conf_matrix

    def set_optimizer_lr(self, lr: float) -> None:
        for pg in self.optimizer.param_groups:
            pg['lr'] = lr
