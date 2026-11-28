"""Shared building blocks for exercise analyzers.

All angles are 2D projected angles in the original video's pixel space (see
vision/geometry.py). They're only meaningful when the movement happens roughly
in the plane facing the camera, which is why each exercise tells the user
which camera view to film from.
"""

from __future__ import annotations

import math
import statistics
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Callable, Literal, Optional, Sequence

from ..vision.plausibility import JointSample, PlausibilityConfig, filter_collapsed
from ..vision.pose import FrameResult
from .reps import Rep, RepConfig, detect_reps, median_smooth

Side = Literal["left", "right"]


@dataclass
class Flag:
    code: str  # stable identifier, e.g. "above_parallel"
    severity: Literal["info", "warning"]
    message: str  # plain-English description with the measured numbers
    value: Optional[float] = None
    threshold: Optional[float] = None


@dataclass
class RepReport:
    index: int  # 1-based rep number
    start_ms: int
    bottom_ms: int  # deepest point of the rep (or top of a press)
    end_ms: int
    metrics: dict[str, Optional[float | str]]
    flags: list[Flag] = field(default_factory=list)


@dataclass
class ExerciseResult:
    exercise: str
    camera_view: str
    side_used: Optional[str]
    reps: list[RepReport]
    set_flags: list[Flag]  # flags about the whole set (e.g. inconsistent depth)
    series: dict[str, list[list[float]]]  # chart data: name -> [[t_ms, value], ...]
    tracking: dict
    notes: list[str]
    # Per-frame angles to draw on the video: {label: (angle, (x, y) of the joint)}. Not serialized.
    overlay: list[dict] = field(default_factory=list, repr=False)

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("overlay")
        return d


class Exercise(ABC):
    id: str
    name: str
    camera_view: Literal["side", "front"]
    instructions: str

    @abstractmethod
    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig) -> ExerciseResult: ...

    def info(self) -> dict:
        return {"id": self.id, "name": self.name, "camera_view": self.camera_view,
                "instructions": self.instructions}


# --------------------------------------------------------------------------- helpers
def choose_side(frames: Sequence[FrameResult], parts: Sequence[str]) -> Side:
    """Side facing the camera = higher mean visibility of the given parts."""
    def score(side: str) -> float:
        vals = [f.visibility(f"{side}_{p}") for f in frames if f.pose_detected for p in parts]
        return statistics.mean(vals) if vals else 0.0
    return "left" if score("left") >= score("right") else "right"


def torso_length(f: FrameResult) -> Optional[float]:
    """Shoulder-midpoint to hip-midpoint, or one side's shoulder-hip if only that is reliable."""
    pts = {n: f.point(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")}
    if all(pts.values()):
        sx = (pts["left_shoulder"][0] + pts["right_shoulder"][0]) / 2
        sy = (pts["left_shoulder"][1] + pts["right_shoulder"][1]) / 2
        hx = (pts["left_hip"][0] + pts["right_hip"][0]) / 2
        hy = (pts["left_hip"][1] + pts["right_hip"][1]) / 2
        d = math.hypot(sx - hx, sy - hy)
    else:
        ds = [f.distance(f"{s}_shoulder", f"{s}_hip") for s in ("left", "right")]
        ds = [d for d in ds if d]
        d = statistics.mean(ds) if ds else 0.0
    return d if d > 1e-6 else None


def lean_from_vertical(f: FrameResult, side: Side) -> Optional[float]:
    """Angle (deg) between hip->shoulder and straight up in the image.

    Assumes the camera is level (not tilted/rolled).
    """
    hip, sh = f.point(f"{side}_hip"), f.point(f"{side}_shoulder")
    if hip is None or sh is None:
        return None
    dx, dy = sh[0] - hip[0], sh[1] - hip[1]  # image y points down, so "up" is (0, -1)
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return None
    return math.degrees(math.acos(max(-1.0, min(1.0, -dy / length))))


def joint_series(frames: Sequence[FrameResult], a: str, v: str, c: str,
                 plaus: PlausibilityConfig, names: tuple[str, str]) -> tuple[list[JointSample], dict]:
    """Per-frame angle a-v-c with collapsed-segment frames rejected."""
    samples = [
        JointSample(angle=f.angle(a, v, c), seg_a=f.distance(v, a), seg_b=f.distance(v, c), torso=torso_length(f))
        for f in frames
    ]
    report = filter_collapsed(samples, plaus, names)
    return samples, report


def median_around(frames: Sequence[FrameResult], idx: int, fn: Callable[[FrameResult], Optional[float]],
                  window: int = 2) -> Optional[float]:
    """Median of fn over frames idx-window..idx+window where fn is available (no filling)."""
    vals = [fn(f) for f in frames[max(0, idx - window): idx + window + 1]]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def median_at(values: Sequence[Optional[float]], idx: int, window: int = 2) -> Optional[float]:
    """Median of the available values within idx +/- window (no filling)."""
    vals = [v for v in values[max(0, idx - window): idx + window + 1] if v is not None]
    return statistics.median(vals) if vals else None


def to_series(times: Sequence[int], values: Sequence[Optional[float]], max_points: int = 400) -> list[list[float]]:
    pts = [[t, round(v, 1)] for t, v in zip(times, values) if v is not None]
    step = max(1, math.ceil(len(pts) / max_points))
    return pts[::step]


def find_reps(frames: Sequence[FrameResult], values: Sequence[Optional[float]], cfg: RepConfig
              ) -> tuple[list[Optional[float]], list[Rep]]:
    smooth = median_smooth(values)
    times = [f.timestamp_ms for f in frames]
    return smooth, detect_reps(times, smooth, cfg)


def tracking_stats(frames: Sequence[FrameResult], samples: Sequence[JointSample], label: str) -> dict:
    n = len(frames) or 1
    return {
        "frames_analyzed": len(frames),
        "pose_detected_pct": round(100 * sum(f.pose_detected for f in frames) / n, 1),
        f"{label}_measured_pct": round(100 * sum(s.angle is not None for s in samples) / n, 1),
        f"{label}_rejected_collapsed": sum(s.rejected is not None for s in samples),
    }


def build_overlay(frames: Sequence[FrameResult],
                  joints: dict[str, tuple[Sequence[JointSample], str]]) -> list[dict]:
    """joints: label -> (filtered samples, vertex landmark name). Rejected angles are not drawn."""
    out = []
    for i, f in enumerate(frames):
        out.append({label: (samples[i].angle, f.point(vertex)) for label, (samples, vertex) in joints.items()})
    return out


def fmt(v: Optional[float], digits: int = 0) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"
