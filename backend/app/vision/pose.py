"""MediaPipe Pose Landmarker wrapper that reports landmarks in original-video pixels.

Nothing here interpolates, smooths or fills in missing landmarks. If the model
does not detect a pose, or a landmark falls below the configured thresholds,
it is reported as such and downstream measurements are left empty (None).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .geometry import angle_at_vertex
from .preprocess import PreparedFrame

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{v}/float16/latest/pose_landmarker_{v}.task"
)
DEFAULT_MODEL_DIR = Path(__file__).resolve().parents[2] / "models"

# All 33 BlazePose landmarks by name, e.g. "left_knee" -> 25.
LANDMARKS: dict[str, int] = {lm.name.lower(): lm.value for lm in vision.PoseLandmark}

POSE_CONNECTIONS: list[tuple[int, int]] = [
    (c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
]


def ensure_model(variant: str = "full", model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
    """Return path to the .task model, downloading it on first use."""
    if variant not in ("lite", "full", "heavy"):
        raise ValueError("model variant must be lite, full or heavy")
    path = model_dir / f"pose_landmarker_{variant}.task"
    if not path.exists():
        model_dir.mkdir(parents=True, exist_ok=True)
        url = MODEL_URL.format(v=variant)
        print(f"Downloading {url} -> {path}")
        tmp = path.with_suffix(".part")
        _download(url, tmp)
        tmp.rename(path)
    return path


def _download(url: str, dest: Path) -> None:
    # python.org macOS builds often lack root certs ("Install Certificates.command"),
    # so fall back to certifi's bundle, then to curl.
    try:
        urllib.request.urlretrieve(url, dest)
        return
    except urllib.error.URLError as e:
        if "CERTIFICATE_VERIFY_FAILED" not in str(e):
            raise
    try:
        import ssl

        import certifi

        ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(url, context=ctx) as r, open(dest, "wb") as f:
            shutil.copyfileobj(r, f)
        return
    except ImportError:
        pass
    if shutil.which("curl"):
        subprocess.run(["curl", "-fsSL", "-o", str(dest), url], check=True)
        return
    raise RuntimeError(f"Could not download model; fetch {url} manually into {dest.parent}")


@dataclass(frozen=True)
class Thresholds:
    # Model-internal gates (passed to MediaPipe).
    min_detection_confidence: float = 0.5
    min_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    # Per-landmark gates applied by us.
    min_visibility: float = 0.5
    min_landmark_presence: float = 0.5


@dataclass
class LandmarkObs:
    index: int
    x_px: float  # original-video pixel coordinates
    y_px: float
    z_rel: float  # MediaPipe relative depth (unitless, hip-centred); not metric
    visibility: Optional[float]
    presence: Optional[float]
    reliable: bool


@dataclass
class FrameResult:
    frame_index: int
    timestamp_ms: int
    pose_detected: bool
    landmarks: list[LandmarkObs]  # all 33 when detected, else empty

    def get(self, name: str) -> Optional[LandmarkObs]:
        return self.landmarks[LANDMARKS[name]] if self.pose_detected else None

    def point(self, name: str) -> Optional[tuple[float, float]]:
        """Pixel position of a landmark, or None if missing / below threshold."""
        lm = self.get(name)
        return (lm.x_px, lm.y_px) if lm is not None and lm.reliable else None

    def visibility(self, name: str) -> float:
        lm = self.get(name)
        if lm is None or lm.visibility is None:
            return 0.0
        return lm.visibility

    def distance(self, a: str, b: str) -> Optional[float]:
        pa, pb = self.point(a), self.point(b)
        if pa is None or pb is None:
            return None
        return math.hypot(pa[0] - pb[0], pa[1] - pb[1])

    def angle(self, a: str, vertex: str, c: str) -> Optional[float]:
        """2D projected angle (degrees) in original-video pixels; None unless all 3 reliable."""
        pa, pv, pc = self.point(a), self.point(vertex), self.point(c)
        if pa is None or pv is None or pc is None:
            return None
        return angle_at_vertex(pa, pv, pc)


def _score(v) -> Optional[float]:
    return None if v is None else float(v)


def _passes(vis: Optional[float], pres: Optional[float], th: Thresholds) -> bool:
    # A missing score is treated as failing: we don't assume reliability.
    if vis is None or vis < th.min_visibility:
        return False
    if pres is not None and pres < th.min_landmark_presence:
        return False
    return True


class PoseEstimator:
    def __init__(self, model_path: Path, thresholds: Thresholds, video_mode: bool = True):
        self.th = thresholds
        self.video_mode = video_mode
        opts = vision.PoseLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=thresholds.min_detection_confidence,
            min_pose_presence_confidence=thresholds.min_presence_confidence,
            min_tracking_confidence=thresholds.min_tracking_confidence,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(opts)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def process(self, prepared: PreparedFrame, frame_index: int, timestamp_ms: int) -> FrameResult:
        rgb = prepared.image[:, :, ::-1].copy()  # BGR -> RGB, contiguous
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video_mode:
            res = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            res = self._landmarker.detect(image)
        return build_frame_result(res, prepared, frame_index, timestamp_ms, self.th)


def build_frame_result(res, prepared: PreparedFrame, frame_index: int, timestamp_ms: int,
                       th: Thresholds) -> FrameResult:
    if not res.pose_landmarks:
        return FrameResult(frame_index, timestamp_ms, False, [])
    lms: list[LandmarkObs] = []
    for i, lm in enumerate(res.pose_landmarks[0]):
        x, y = prepared.processed_norm_to_original_px(lm.x, lm.y)
        vis, pres = _score(lm.visibility), _score(lm.presence)
        lms.append(LandmarkObs(i, x, y, float(lm.z), vis, pres, _passes(vis, pres, th)))
    return FrameResult(frame_index, timestamp_ms, True, lms)
