"""部分标签学习损失函数"""
import torch
import torch.nn.functional as F


def partial_softmax_loss(logits: torch.Tensor, candidate_mask: torch.Tensor,
                         confidence: torch.Tensor) -> torch.Tensor:
    """
    置信度加权的 partial softmax loss。

    公式: loss = -sum_y  w_y * mask_y * log(softmax(logits)_y)

    仅在候选标签（mask_y=1）上求和，非候选标签不贡献梯度。

    Args:
        logits:        (B, C) 模型输出 logits
        candidate_mask:(B, C) 0/1 float tensor，候选标签位置为 1
        confidence:    (B, C) float tensor，当前置信度权重（已归一化到候选标签内）

    Returns:
        scalar loss（batch 均值）
    """
    log_probs = F.log_softmax(logits, dim=1)          # (B, C)
    # 有效权重 = confidence * candidate_mask
    weighted = confidence * candidate_mask             # (B, C)
    # 归一化（防止全零行导致 NaN）
    row_sum = weighted.sum(dim=1, keepdim=True).clamp(min=1e-8)
    weighted = weighted / row_sum                      # (B, C)，行和为 1

    loss = -(weighted * log_probs).sum(dim=1).mean()  # scalar
    return loss
