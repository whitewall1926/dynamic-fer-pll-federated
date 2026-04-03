"""GRU 时序模型"""
import torch
import torch.nn as nn


class TemporalGRU(nn.Module):
    """
    双层 GRU 处理帧序列特征，输出最后时刻的隐状态作为视频表示。

    输入: (B, T, input_size)
    输出: (B, hidden_size)
    """

    def __init__(self, input_size: int = 512, hidden_size: int = 256,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.hidden_size = hidden_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, input_size) 帧特征序列
        Returns:
            (B, hidden_size) 最后时刻输出
        """
        out, _ = self.gru(x)   # out: (B, T, hidden_size)
        return out[:, -1, :]   # 取最后时刻: (B, hidden_size)
