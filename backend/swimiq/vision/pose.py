"""MediaPipe Pose Landmarker wrapper that reports landmarks in original-video pixels.

Nothing here interpolates, smooths or fills in missing landmarks. If the model
does not detect a pose, or a landmark falls below the configured thresholds,
it is reported as such and downstream measurements are left empty (None).
"""

from __future__ import annotations

import shutil
import subprocess
import urllib.error
import urllib.request
from dataclasses import dataclass, field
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

# Landmarks relevant to freestyle analysis (MediaPipe BlazePose indices).
KEY_LANDMARKS: dict[str, int] = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

# Angles computed only when all three landmarks are reliable: (a, vertex, c).
ANGLES: dict[str, tuple[str, str, str]] = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
}

POSE_CONNECTIONS: list[tuple[int, int]] = [
    (c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS
]


def ensure_model(variant: str = "heavy", model_dir: Path = DEFAULT_MODEL_DIR) -> Path:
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
    # Per-landmark gates applied by SwimIQ.
    min_visibility: float = 0.5
    min_landmark_presence: float = 0.5
    # A frame is "reliable" if at least this fraction of KEY_LANDMARKS pass.
    min_key_fraction: float = 0.6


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
    world: Optional[list[tuple[float, float, float]]]  # model-estimated metres
    reliable_key_fraction: float
    frame_reliable: bool
    angles_2d_projected: dict[str, Optional[float]]
    angles_3d_model_estimate: dict[str, Optional[float]]
    # angle name -> reason it was rejected by a plausibility check (see plausibility.py)
    rejections: dict[str, str] = field(default_factory=dict)

    def key(self, name: str) -> Optional[LandmarkObs]:
        if not self.pose_detected:
            return None
        return self.landmarks[KEY_LANDMARKS[name]]


def _score(v) -> Optional[float]:
    return None if v is None else float(v)


def _passes(lm_vis: Optional[float], lm_pres: Optional[float], th: Thresholds) -> bool:
    # A missing score is treated as failing: we don't assume reliability.
    if lm_vis is None or lm_vis < th.min_visibility:
        return False
    if lm_pres is not None and lm_pres < th.min_landmark_presence:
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
    empty = {k: None for k in ANGLES}
    if not res.pose_landmarks:
        return FrameResult(frame_index, timestamp_ms, False, [], None, 0.0, False, dict(empty), dict(empty))

    lms: list[LandmarkObs] = []
    for i, lm in enumerate(res.pose_landmarks[0]):
        x, y = prepared.processed_norm_to_original_px(lm.x, lm.y)
        vis, pres = _score(lm.visibility), _score(lm.presence)
        lms.append(LandmarkObs(i, x, y, float(lm.z), vis, pres, _passes(vis, pres, th)))

    world = None
    if res.pose_world_landmarks:
        world = [(w.x, w.y, w.z) for w in res.pose_world_landmarks[0]]

    n_ok = sum(lms[i].reliable for i in KEY_LANDMARKS.values())
    frac = n_ok / len(KEY_LANDMARKS)

    a2d: dict[str, Optional[float]] = {}
    a3d: dict[str, Optional[float]] = {}
    for name, (a, v, c) in ANGLES.items():
        ia, iv, ic = KEY_LANDMARKS[a], KEY_LANDMARKS[v], KEY_LANDMARKS[c]
        if all(lms[i].reliable for i in (ia, iv, ic)):
            # Original-video pixel space: aspect ratio and any preprocessing undone.
            a2d[name] = angle_at_vertex(
                (lms[ia].x_px, lms[ia].y_px), (lms[iv].x_px, lms[iv].y_px), (lms[ic].x_px, lms[ic].y_px)
            )
            a3d[name] = angle_at_vertex(world[ia], world[iv], world[ic]) if world else None
        else:
            a2d[name] = None
            a3d[name] = None

    return FrameResult(frame_index, timestamp_ms, True, lms, world, frac, frac >= th.min_key_fraction, a2d, a3d)
