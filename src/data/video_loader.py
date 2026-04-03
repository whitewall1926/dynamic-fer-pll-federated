"""视频帧均匀采样模块"""
import cv2
import numpy as np
from typing import List


def load_video_frames(video_path: str, num_frames: int = 16) -> List[np.ndarray]:
    """
    从视频文件均匀采样固定数量的帧。

    Args:
        video_path: 视频文件路径
        num_frames: 采样帧数，默认 16

    Returns:
        List of BGR frames (H, W, 3) numpy arrays, length == num_frames
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total_frames = max(total_frames, 1)

    # 均匀采样帧索引
    if total_frames >= num_frames:
        indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    else:
        # 帧数不足，先读取所有帧，再填充
        indices = list(range(total_frames))

    frames = []
    frame_idx = 0
    idx_set = set(indices)

    for i in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break
        if i in idx_set:
            frames.append(frame)

    cap.release()

    # 短视频：重复最后一帧补足
    if len(frames) == 0:
        raise IOError(f"No frames read from video: {video_path}")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    # 确保精确 num_frames 帧
    frames = frames[:num_frames]
    return frames


def load_frames_from_dir(frames_dir: str, num_frames: int = 16) -> List[np.ndarray]:
    """
    从图片目录加载帧（目录内为按序排列的图片文件）。

    Args:
        frames_dir: 包含帧图片的目录路径
        num_frames: 采样帧数

    Returns:
        List of BGR frames
    """
    import os
    exts = ('.jpg', '.jpeg', '.png', '.bmp')
    files = sorted([
        os.path.join(frames_dir, f)
        for f in os.listdir(frames_dir)
        if f.lower().endswith(exts)
    ])

    if len(files) == 0:
        raise IOError(f"No image files found in: {frames_dir}")

    total = len(files)
    if total >= num_frames:
        indices = np.linspace(0, total - 1, num_frames, dtype=int)
    else:
        indices = list(range(total))

    frames = [cv2.imread(files[i]) for i in indices]

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return frames[:num_frames]
