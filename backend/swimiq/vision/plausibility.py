"""Anatomical plausibility checks applied after pose estimation.

Why this exists: MediaPipe's visibility score can be high even when the model
has collapsed an arm onto the torso (common when a swimmer rolls onto their
side). Those frames produce confident but meaningless elbow angles such as
"60 degrees" on a straight arm.

Segment-length check: a person's upper arm and forearm don't change length,
so if a segment appears much shorter than that swimmer's typical length in
the same clip, the elbow angle is rejected (set to None, with a reason).

Lengths are compared relative to torso length (shoulder->hip) when the torso
is reliable, which cancels out the swimmer moving nearer to or farther from
the camera. Otherwise raw pixel lengths are used.

Note: a short segment can also be *real* foreshortening (e.g. an overhead
camera looking down a forearm that points at the pool floor during the
catch). Rejecting those frames is still correct for a *2D projected* angle,
because a near-zero-length projected segment gives an unstable,
uninformative angle.

This check only removes measurements; it never alters or invents landmarks.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Optional

from .pose import ANGLES, KEY_LANDMARKS, FrameResult


@dataclass(frozen=True)
class PlausibilityConfig:
    # Reject an elbow angle if upper arm or forearm is shorter than this
    # fraction of the clip's typical length. 0 disables the check.
    min_segment_ratio: float = 0.4
    # Need at least this many measurements to establish a typical length;
    # with fewer, the check is skipped rather than guessed.
    min_reference_samples: int = 10


def _dist(r: FrameResult, a: str, b: str) -> float:
    p, q = r.key(a), r.key(b)
    return math.hypot(p.x_px - q.x_px, p.y_px - q.y_px)


def torso_length(r: FrameResult) -> Optional[float]:
    """Shoulder-midpoint to hip-midpoint distance, or one side if only it is reliable."""
    if not r.pose_detected:
        return None
    ok = {n: r.key(n).reliable for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip")}
    if all(ok.values()):
        ls, rs, lh, rh = (r.key(n) for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
        length = math.hypot((ls.x_px + rs.x_px - lh.x_px - rh.x_px) / 2, (ls.y_px + rs.y_px - lh.y_px - rh.y_px) / 2)
    else:
        sides = [s for s in ("left", "right") if ok[f"{s}_shoulder"] and ok[f"{s}_hip"]]
        if not sides:
            return None
        length = statistics.mean(_dist(r, f"{s}_shoulder", f"{s}_hip") for s in sides)
    return length if length > 1e-6 else None


def _segments(r: FrameResult, angle_name: str) -> tuple[float, float]:
    a, v, c = ANGLES[angle_name]
    return _dist(r, a, v), _dist(r, v, c)  # (upper arm, forearm)


def apply_segment_check(results: list[FrameResult], cfg: PlausibilityConfig) -> dict:
    """Reject elbow angles with implausibly short arm segments. Mutates ``results``.

    Returns a report (typical lengths used, rejection counts) for summary.json.
    """
    report: dict = {"min_segment_ratio": cfg.min_segment_ratio, "enabled": cfg.min_segment_ratio > 0}
    if cfg.min_segment_ratio <= 0:
        return report

    # Collect typical lengths from frames whose angle passed the confidence
    # thresholds. Left and right arms are pooled: same person, same arm length.
    samples: dict[str, dict[str, list[float]]] = {"upper_arm": {"px": [], "ratio": []},
                                                 "forearm": {"px": [], "ratio": []}}
    for r in results:
        torso = torso_length(r)
        for name in ANGLES:
            if r.angles_2d_projected[name] is None:
                continue
            for seg, length in zip(("upper_arm", "forearm"), _segments(r, name)):
                samples[seg]["px"].append(length)
                if torso:
                    samples[seg]["ratio"].append(length / torso)

    def median(xs: list[float]) -> Optional[float]:
        return statistics.median(xs) if len(xs) >= cfg.min_reference_samples else None

    ref = {seg: {k: median(v) for k, v in d.items()} for seg, d in samples.items()}
    report["typical_length"] = {
        seg: {"px": None if r["px"] is None else round(r["px"], 1),
              "fraction_of_torso": None if r["ratio"] is None else round(r["ratio"], 3)}
        for seg, r in ref.items()
    }
    counts = {name: 0 for name in ANGLES}
    skipped_no_reference = 0

    for r in results:
        torso = torso_length(r)
        for name in ANGLES:
            if r.angles_2d_projected[name] is None:
                continue
            for seg, length in zip(("upper_arm", "forearm"), _segments(r, name)):
                if torso and ref[seg]["ratio"] is not None:
                    too_short = length / torso < cfg.min_segment_ratio * ref[seg]["ratio"]
                elif ref[seg]["px"] is not None:
                    too_short = length < cfg.min_segment_ratio * ref[seg]["px"]
                else:
                    skipped_no_reference += 1
                    continue
                if too_short:
                    r.angles_2d_projected[name] = None
                    r.angles_3d_model_estimate[name] = None
                    r.rejections[name] = f"{seg}_too_short"
                    counts[name] += 1
                    break

    report["rejected_angles"] = counts
    if skipped_no_reference:
        report["checks_skipped_insufficient_reference"] = skipped_no_reference
    return report
