"""置信度矩阵动态更新模块"""
import torch
import numpy as np


class ConfidenceMatrix:
    """
    管理整个训练集的置信度矩阵 W: (N, C)。

    初始化：候选标签均匀分配，非候选标签为 0。
    更新规则：w_y <- w_y * p_y / Z，其中 Z 为候选标签范围内的归一化因子。
    """

    def __init__(self, candidate_masks: np.ndarray, device: str = 'cpu'):
        """
        Args:
            candidate_masks: (N, C) numpy float array，候选标签为 1
            device: torch device 字符串
        """
        self.device = device
        N, C = candidate_masks.shape
        self.N = N
        self.C = C

        # 初始化：候选标签内均匀分配
        masks = candidate_masks.astype(np.float32)
        row_sums = masks.sum(axis=1, keepdims=True).clip(min=1e-8)
        init_w = masks / row_sums  # (N, C)

        self.W = torch.from_numpy(init_w).to(device)          # (N, C)
        self.masks = torch.from_numpy(masks).to(device)        # (N, C)

    def get_batch_confidence(self, indices: torch.Tensor) -> torch.Tensor:
        """
        取出一个 batch 的置信度。

        Args:
            indices: (B,) long tensor，样本在数据集中的索引

        Returns:
            (B, C) float tensor
        """
        return self.W[indices]  # (B, C)

    @torch.no_grad()
    def update_batch(self, indices: torch.Tensor, probs: torch.Tensor) -> None:
        """
        用模型预测概率更新一个 batch 的置信度。

        w_y <- w_y * p_y（仅候选标签），再在候选标签范围内归一化。

        Args:
            indices: (B,) long tensor
            probs:   (B, C) float tensor，softmax 后的预测概率
        """
        w = self.W[indices]                           # (B, C)
        new_w = w * probs * self.masks[indices]       # (B, C)，非候选位为 0
        row_sums = new_w.sum(dim=1, keepdim=True).clamp(min=1e-8)
        new_w = new_w / row_sums
        self.W[indices] = new_w

    def get_numpy(self) -> np.ndarray:
        """返回 numpy 格式的置信度矩阵（用于客户端间传递）。"""
        return self.W.cpu().numpy()

    def set_from_numpy(self, w: np.ndarray) -> None:
        """从 numpy 数组恢复置信度矩阵。"""
        self.W = torch.from_numpy(w.astype(np.float32)).to(self.device)
