"""部分标签学习数据集（PLLDataset）"""
import os
import math
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Optional

from .video_loader import load_video_frames, load_frames_from_dir
from .face_detector import FaceDetector, process_frames
from .transforms import frames_to_tensor

# 7 种基本表情
EXPRESSION_CLASSES = ['happy', 'sad', 'angry', 'disgust', 'fear', 'surprise', 'neutral']
NUM_CLASSES = len(EXPRESSION_CLASSES)

# 支持的视频/图片扩展名
VIDEO_EXTS = ('.avi', '.mp4', '.mov', '.mkv')
IMG_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')


def _build_samples(data_dir: str, split: str) -> List[Tuple[str, int]]:
    """
    扫描目录结构，返回 (path, label_idx) 列表。

    目录结构支持两种格式：
      1. data/{split}/{expression_class}/{video.avi}
      2. data/{split}/{expression_class}/{frames_dir}/  (子目录包含图片帧)
    """
    split_dir = os.path.join(data_dir, split)
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"Split directory not found: {split_dir}")

    samples = []
    for cls_name in sorted(os.listdir(split_dir)):
        cls_dir = os.path.join(split_dir, cls_name)
        if not os.path.isdir(cls_dir):
            continue

        # 类别名映射（不区分大小写）
        cls_lower = cls_name.lower()
        if cls_lower in EXPRESSION_CLASSES:
            label = EXPRESSION_CLASSES.index(cls_lower)
        elif cls_lower.isdigit():
            label = int(cls_lower)
        else:
            # 尝试前缀匹配
            matched = [i for i, c in enumerate(EXPRESSION_CLASSES) if c.startswith(cls_lower)]
            if not matched:
                continue
            label = matched[0]

        for item in sorted(os.listdir(cls_dir)):
            item_path = os.path.join(cls_dir, item)
            # 视频文件
            if item.lower().endswith(VIDEO_EXTS):
                samples.append((item_path, label))
            # 帧目录
            elif os.path.isdir(item_path):
                has_imgs = any(f.lower().endswith(IMG_EXTS)
                               for f in os.listdir(item_path))
                if has_imgs:
                    samples.append((item_path, label))

    return samples


def _generate_candidate_labels(true_label: int, noise_rate: float,
                                num_classes: int = NUM_CLASSES) -> np.ndarray:
    """
    生成候选标签掩码（0/1 向量）。
    候选集 = {true_label} ∪ 随机采样的噪声标签。

    Args:
        true_label: 真实标签索引
        noise_rate: 噪声比例，决定额外噪声标签数 = floor((num_classes-1) * noise_rate)
        num_classes: 类别总数

    Returns:
        (num_classes,) 0/1 numpy array，候选位置为 1
    """
    mask = np.zeros(num_classes, dtype=np.float32)
    mask[true_label] = 1.0

    num_noise = math.floor((num_classes - 1) * noise_rate)
    if num_noise > 0:
        other_classes = [c for c in range(num_classes) if c != true_label]
        noise_labels = random.sample(other_classes, min(num_noise, len(other_classes)))
        for nl in noise_labels:
            mask[nl] = 1.0

    return mask


class PLLDataset(Dataset):
    """
    部分标签学习数据集。

    每个样本返回:
        frames_tensor: (T, 3, 112, 112) float32 tensor
        candidate_mask: (num_classes,) float32 tensor，候选标签为 1
        sample_idx: int，用于置信度矩阵索引
    """

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        num_frames: int = 16,
        noise_rate: float = 0.3,
        use_face_detector: bool = False,
        samples: Optional[List[Tuple[str, int]]] = None,
    ):
        """
        Args:
            data_dir: 数据根目录
            split: 'train' / 'val' / 'test'
            num_frames: 每个样本采样的帧数
            noise_rate: PLL 噪声率（0 = 无噪声，即普通分类任务）
            use_face_detector: 是否启用人脸检测裁剪
            samples: 直接传入 (path, label) 列表（用于联邦学习数据分割）
        """
        self.num_frames = num_frames
        self.noise_rate = noise_rate
        self.face_detector = FaceDetector() if use_face_detector else None

        if samples is not None:
            self.samples = samples
        else:
            self.samples = _build_samples(data_dir, split)

        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {data_dir}/{split}")

        # 生成候选标签掩码（固定随机种子保证可复现）
        rng_state = random.getstate()
        random.seed(42)
        self.candidate_masks = np.stack([
            _generate_candidate_labels(label, noise_rate)
            for _, label in self.samples
        ], axis=0)  # (N, num_classes)
        random.setstate(rng_state)

        self.true_labels = np.array([label for _, label in self.samples], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, _ = self.samples[idx]

        # 加载帧
        if os.path.isdir(path):
            frames = load_frames_from_dir(path, self.num_frames)
        else:
            frames = load_video_frames(path, self.num_frames)

        # 人脸检测（可选）
        frames = process_frames(frames, self.face_detector)

        # 转换为张量
        frames_tensor = frames_to_tensor(frames)  # (T, 3, 112, 112)

        candidate_mask = torch.from_numpy(self.candidate_masks[idx])  # (num_classes,)
        sample_idx = torch.tensor(idx, dtype=torch.long)

        return frames_tensor, candidate_mask, sample_idx

    def get_true_labels(self) -> np.ndarray:
        """返回所有样本的真实标签（仅用于评估，训练时不可见）。"""
        return self.true_labels.copy()

    def subset(self, indices: List[int]) -> 'PLLDataset':
        """返回指定索引的子集，用于联邦学习数据分割。"""
        sub_samples = [self.samples[i] for i in indices]
        ds = PLLDataset.__new__(PLLDataset)
        ds.num_frames = self.num_frames
        ds.noise_rate = self.noise_rate
        ds.face_detector = self.face_detector
        ds.samples = sub_samples
        ds.candidate_masks = self.candidate_masks[indices]
        ds.true_labels = self.true_labels[indices]
        return ds


class SyntheticPLLDataset(Dataset):
    """
    合成 PLL 数据集，用于无真实视频时的快速验证。
    随机生成视频帧张量和候选标签。
    """

    def __init__(self, num_samples: int = 200, num_frames: int = 16,
                 noise_rate: float = 0.3, num_classes: int = NUM_CLASSES):
        self.num_samples = num_samples
        self.num_frames = num_frames
        self.num_classes = num_classes

        rng = np.random.RandomState(42)
        self.true_labels = rng.randint(0, num_classes, size=num_samples)
        self.candidate_masks = np.stack([
            _generate_candidate_labels(int(l), noise_rate, num_classes)
            for l in self.true_labels
        ], axis=0)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        # 随机生成帧（固定种子保证可复现）
        rng = np.random.RandomState(idx)
        frames = rng.randn(self.num_frames, 3, 112, 112).astype(np.float32)
        frames_tensor = torch.from_numpy(frames)
        candidate_mask = torch.from_numpy(self.candidate_masks[idx])
        sample_idx = torch.tensor(idx, dtype=torch.long)
        return frames_tensor, candidate_mask, sample_idx

    def get_true_labels(self) -> np.ndarray:
        return self.true_labels.copy()

    def subset(self, indices: List[int]) -> 'SyntheticPLLDataset':
        ds = SyntheticPLLDataset.__new__(SyntheticPLLDataset)
        ds.num_samples = len(indices)
        ds.num_frames = self.num_frames
        ds.num_classes = self.num_classes
        ds.true_labels = self.true_labels[indices]
        ds.candidate_masks = self.candidate_masks[indices]
        return ds
