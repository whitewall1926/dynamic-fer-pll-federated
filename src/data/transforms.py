"""图像预处理变换：BGR→RGB, resize, ImageNet 标准化"""
import numpy as np
import torch
from typing import List


# ImageNet 均值和标准差
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def frame_to_tensor(frame_bgr: np.ndarray) -> torch.Tensor:
    """
    将单帧 BGR numpy 图像转换为标准化的 float32 张量。

    Args:
        frame_bgr: (H, W, 3) uint8 BGR numpy array

    Returns:
        (3, H, W) float32 tensor，已标准化
    """
    # BGR -> RGB
    frame_rgb = frame_bgr[:, :, ::-1].astype(np.float32) / 255.0
    # 标准化
    frame_norm = (frame_rgb - IMAGENET_MEAN) / IMAGENET_STD
    # HWC -> CHW
    tensor = torch.from_numpy(frame_norm.transpose(2, 0, 1))
    return tensor


def frames_to_tensor(frames: List[np.ndarray]) -> torch.Tensor:
    """
    将帧列表转换为视频张量。

    Args:
        frames: List of (H, W, 3) BGR numpy arrays, length T

    Returns:
        (T, 3, H, W) float32 tensor
    """
    tensors = [frame_to_tensor(f) for f in frames]
    return torch.stack(tensors, dim=0)  # (T, 3, H, W)
