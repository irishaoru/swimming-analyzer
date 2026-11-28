"""Invertible frame preprocessing for pose estimation.

Pipeline applied to each original frame (in this order):

    crop (optional ROI)  ->  rotate (0/90/180/270)  ->  resize  ->  contrast

Crop, rotate and resize are geometric and are tracked as a single 3x3 affine
matrix ``forward`` that maps *original* pixel coordinates to *processed*
pixel coordinates. Landmarks predicted on the processed frame are mapped back
with ``forward``'s inverse so every measurement and overlay is expressed in
original-video pixels. Contrast enhancement is photometric only and does not
move pixels.

Coordinates are continuous (pixel edges): the image spans [0, W] x [0, H],
which matches how MediaPipe's normalized coordinates are defined.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

VALID_ROTATIONS = (0, 90, 180, 270)


@dataclass(frozen=True)
class PreprocessConfig:
    crop: Optional[tuple[int, int, int, int]] = None  # x, y, w, h in original px
    rotate: int = 0  # degrees clockwise; one of VALID_ROTATIONS
    target_long_side: Optional[int] = None  # resize so max(w,h) == this
    clahe: bool = False  # contrast-limited adaptive histogram equalization
    clahe_clip: float = 2.0

    def __post_init__(self) -> None:
        if self.rotate not in VALID_ROTATIONS:
            raise ValueError(f"rotate must be one of {VALID_ROTATIONS}, got {self.rotate}")
        if self.crop is not None and (self.crop[2] <= 0 or self.crop[3] <= 0):
            raise ValueError("crop width and height must be positive")
        if self.target_long_side is not None and self.target_long_side <= 0:
            raise ValueError("target_long_side must be positive")

    def label(self) -> str:
        parts = [f"rot{self.rotate}"]
        if self.crop:
            parts.append("crop")
        if self.target_long_side:
            parts.append(f"long{self.target_long_side}")
        if self.clahe:
            parts.append("clahe")
        return "+".join(parts)


@dataclass
class PreparedFrame:
    image: np.ndarray  # processed BGR image fed to the model
    forward: np.ndarray = field(repr=False)  # 3x3: original px -> processed px
    inverse: np.ndarray = field(repr=False)  # 3x3: processed px -> original px

    @property
    def size(self) -> tuple[int, int]:
        h, w = self.image.shape[:2]
        return w, h

    def processed_norm_to_original_px(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        w, h = self.size
        return apply_affine(self.inverse, x_norm * w, y_norm * h)


def apply_affine(m: np.ndarray, x: float, y: float) -> tuple[float, float]:
    v = m @ np.array([x, y, 1.0])
    return float(v[0]), float(v[1])


def _translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], dtype=float)


def _scale(sx: float, sy: float) -> np.ndarray:
    return np.array([[sx, 0, 0], [0, sy, 0], [0, 0, 1]], dtype=float)


def rotation_matrix(rotate: int, w: int, h: int) -> np.ndarray:
    """Matrix matching cv2.rotate for an image of size (w, h), continuous coords."""
    if rotate == 0:
        return np.eye(3)
    if rotate == 90:  # clockwise: (x, y) -> (h - y, x)
        return np.array([[0, -1, h], [1, 0, 0], [0, 0, 1]], dtype=float)
    if rotate == 180:  # (x, y) -> (w - x, h - y)
        return np.array([[-1, 0, w], [0, -1, h], [0, 0, 1]], dtype=float)
    if rotate == 270:  # counter-clockwise: (x, y) -> (y, w - x)
        return np.array([[0, 1, 0], [-1, 0, w], [0, 0, 1]], dtype=float)
    raise ValueError(rotate)


_CV2_ROTATE = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


def clamp_crop(crop: tuple[int, int, int, int], w: int, h: int) -> tuple[int, int, int, int]:
    x, y, cw, ch = crop
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w, x + cw), min(h, y + ch)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"crop {crop} does not overlap a {w}x{h} frame")
    return x0, y0, x1 - x0, y1 - y0


def prepare_frame(frame_bgr: np.ndarray, cfg: PreprocessConfig) -> PreparedFrame:
    img = frame_bgr
    h, w = img.shape[:2]
    m = np.eye(3)

    if cfg.crop is not None:
        x, y, cw, ch = clamp_crop(cfg.crop, w, h)
        img = img[y : y + ch, x : x + cw]
        m = _translation(-x, -y) @ m
        w, h = cw, ch

    if cfg.rotate:
        m = rotation_matrix(cfg.rotate, w, h) @ m
        img = cv2.rotate(img, _CV2_ROTATE[cfg.rotate])
        h, w = img.shape[:2]

    if cfg.target_long_side and max(w, h) != cfg.target_long_side:
        s = cfg.target_long_side / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        interp = cv2.INTER_CUBIC if s > 1 else cv2.INTER_AREA
        img = cv2.resize(img, (nw, nh), interpolation=interp)
        m = _scale(nw / w, nh / h) @ m  # exact per-axis scale after rounding
        w, h = nw, nh

    if cfg.clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_ch = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(8, 8)).apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_ch, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    return PreparedFrame(image=np.ascontiguousarray(img), forward=m, inverse=np.linalg.inv(m))
