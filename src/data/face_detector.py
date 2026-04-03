"""人脸检测与裁剪模块（OpenCV Haar Cascade，fallback 到全帧）"""
import cv2
import numpy as np
from typing import Optional, Tuple


class FaceDetector:
    """使用 OpenCV Haar Cascade 进行人脸检测与裁剪。"""

    def __init__(self, scale_factor: float = 1.1, min_neighbors: int = 5,
                 min_size: Tuple[int, int] = (30, 30)):
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_size = min_size

    def detect_and_crop(self, frame: np.ndarray,
                        target_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
        """
        检测人脸并裁剪，resize 到 target_size。
        若检测失败则 fallback 到全帧 resize。

        Args:
            frame: BGR 图像 (H, W, 3)
            target_size: 输出尺寸 (W, H)，默认 (112, 112)

        Returns:
            裁剪并 resize 后的 BGR 图像 (112, 112, 3)
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=self.min_size
        )

        if len(faces) > 0:
            # 取面积最大的人脸
            x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
            # 适当扩展边界（20%），防止裁切过紧
            margin = int(min(w, h) * 0.2)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(frame.shape[1], x + w + margin)
            y2 = min(frame.shape[0], y + h + margin)
            face_crop = frame[y1:y2, x1:x2]
        else:
            # 检测失败：使用全帧
            face_crop = frame

        resized = cv2.resize(face_crop, target_size)
        return resized


def process_frames(frames, detector: Optional[FaceDetector] = None,
                   target_size: Tuple[int, int] = (112, 112)):
    """
    对帧列表批量做人脸检测裁剪。

    Args:
        frames: List of BGR frames
        detector: FaceDetector 实例，None 则只做 resize
        target_size: 输出尺寸

    Returns:
        List of resized BGR frames
    """
    if detector is None:
        return [cv2.resize(f, target_size) for f in frames]
    return [detector.detect_and_crop(f, target_size) for f in frames]
