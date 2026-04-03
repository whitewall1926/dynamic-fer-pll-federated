"""WAR / UAR 评估指标"""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Tuple, Optional


def compute_war_uar(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 7,
) -> Tuple[float, float]:
    """
    计算 WAR（加权准确率）和 UAR（非加权准确率）。

    WAR = 总体准确率（按样本数加权）
    UAR = 各类准确率的宏平均（每类权重相同）

    Args:
        y_true: (N,) 真实标签
        y_pred: (N,) 预测标签
        num_classes: 类别数

    Returns:
        (WAR, UAR) tuple of floats in [0, 1]
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    # WAR
    war = float(np.mean(y_true == y_pred))

    # UAR：每类单独计算准确率后取均值
    class_accs = []
    for c in range(num_classes):
        mask = y_true == c
        if mask.sum() == 0:
            continue
        class_acc = float(np.mean(y_pred[mask] == c))
        class_accs.append(class_acc)

    uar = float(np.mean(class_accs)) if class_accs else 0.0
    return war, uar


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    dataset,
    batch_size: int = 8,
    device: str = 'cpu',
    num_classes: int = 7,
) -> Tuple[float, float]:
    """
    在数据集上评估模型，返回 (WAR, UAR)。

    Args:
        model: DFERModel 实例
        dataset: PLLDataset 或 SyntheticPLLDataset
        batch_size: DataLoader batch size
        device: 计算设备
        num_classes: 类别数

    Returns:
        (WAR, UAR)
    """
    model.eval()
    model.to(device)

    loader = DataLoader(dataset, batch_size=batch_size,
                        shuffle=False, num_workers=0)
    true_labels = dataset.get_true_labels()

    all_preds = []
    for frames, _, _ in loader:
        frames = frames.to(device)
        logits = model(frames)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.append(preds)

    all_preds = np.concatenate(all_preds, axis=0)
    return compute_war_uar(true_labels, all_preds, num_classes)
