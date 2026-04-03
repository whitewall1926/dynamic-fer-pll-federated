"""DFER 完整模型：ResNet18 + GRU + FC 分类器"""
import copy
from collections import OrderedDict
from typing import Dict

import torch
import torch.nn as nn

from .feature_extractor import ResNet18FeatureExtractor
from .temporal_model import TemporalGRU


class DFERModel(nn.Module):
    """
    动态人脸表情识别模型。

    架构: ResNet18（逐帧特征提取）→ GRU（时序建模）→ FC（分类）

    输入: (B, T, 3, H, W)
    输出: (B, num_classes) logits
    """

    def __init__(
        self,
        num_classes: int = 7,
        pretrained: bool = True,
        hidden_size: int = 256,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.feature_extractor = ResNet18FeatureExtractor(pretrained=pretrained)
        self.temporal = TemporalGRU(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, num_classes),
        )
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 3, H, W) 视频帧张量
        Returns:
            (B, num_classes) logits
        """
        B, T, C, H, W = x.shape
        # 将 T 帧展开成 batch 维度，逐帧提取特征
        x_flat = x.view(B * T, C, H, W)             # (B*T, 3, H, W)
        frame_feats = self.feature_extractor(x_flat) # (B*T, 512)
        frame_feats = frame_feats.view(B, T, -1)     # (B, T, 512)

        # 时序建模
        temporal_feat = self.temporal(frame_feats)   # (B, 256)

        # 分类
        logits = self.classifier(temporal_feat)      # (B, num_classes)
        return logits

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """返回预测类别（argmax）。"""
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)

    def get_parameters(self) -> OrderedDict:
        """导出模型参数字典（深拷贝），用于联邦学习参数传递。"""
        return copy.deepcopy(OrderedDict(
            {k: v.cpu() for k, v in self.state_dict().items()}
        ))

    def set_parameters(self, params: Dict[str, torch.Tensor]) -> None:
        """从参数字典加载模型权重。"""
        self.load_state_dict(OrderedDict(params), strict=True)
