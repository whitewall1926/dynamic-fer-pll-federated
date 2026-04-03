"""ResNet18 空间特征提取器"""
import torch
import torch.nn as nn
from torchvision import models


class ResNet18FeatureExtractor(nn.Module):
    """
    ResNet18 backbone，去掉原始 FC 层，输出 512 维空间特征。
    输入: (B, 3, H, W)
    输出: (B, 512)
    """

    def __init__(self, pretrained: bool = True):
        super().__init__()
        resnet = models.resnet18(pretrained=pretrained)
        # 去掉最后的 avgpool 和 fc，保留卷积部分
        self.backbone = nn.Sequential(*list(resnet.children())[:-1])  # 输出 (B, 512, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 3, H, W)
        Returns:
            (B, 512)
        """
        feat = self.backbone(x)  # (B, 512, 1, 1)
        return feat.flatten(1)   # (B, 512)
