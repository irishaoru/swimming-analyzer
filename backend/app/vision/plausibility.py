"""Anatomical plausibility check applied after pose estimation.

MediaPipe's visibility score can be high even when the model has collapsed a
limb (e.g. folded a forearm onto the upper arm, or a shin onto the thigh when
the far leg is hidden). Those frames produce confident but meaningless angles.

Segment-length check: limbs don't change length, so if either segment of a
joint appears much shorter than its typical length in the same clip, the
joint angle for that frame is rejected (set to None, with a reason).

Lengths are compared relative to torso length when available, which cancels
out the person moving closer to / farther from the camera. Otherwise raw
pixel lengths are used.

A short segment can also be *real* foreshortening (a limb pointing at the
camera). Rejecting those frames is still correct for a *2D projected* angle,
because a near-zero-length projected segment gives an unstable angle.

This check only removes measurements; it never alters or invents landmarks.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class PlausibilityConfig:
    # Reject if a segment is shorter than this fraction of its typical length. 0 disables.
    min_segment_ratio: float = 0.4
    # Need at least this many measurements to establish a typical length;
    # with fewer, the check is skipped rather than guessed.
    min_reference_samples: int = 10


@dataclass
class JointSample:
    """One frame's measurement of a joint angle a-vertex-c."""
    angle: Optional[float]
    seg_a: Optional[float] = None  # pixel length vertex->a (e.g. knee->hip = thigh)
    seg_b: Optional[float] = None  # pixel length vertex->c (e.g. knee->ankle = shin)
    torso: Optional[float] = None  # pixel torso length in the same frame, if known
    rejected: Optional[str] = None


def filter_collapsed(samples: list[JointSample], cfg: PlausibilityConfig,
                     segment_names: tuple[str, str] = ("seg_a", "seg_b")) -> dict:
    """Reject angles whose segments look collapsed. Mutates ``samples``; returns a report."""
    report: dict = {"enabled": cfg.min_segment_ratio > 0, "rejected": 0}
    if cfg.min_segment_ratio <= 0:
        return report

    valid = [s for s in samples if s.angle is not None and s.seg_a and s.seg_b]

    def ref(values: list[float]) -> Optional[float]:
        return statistics.median(values) if len(values) >= cfg.min_reference_samples else None

    refs = {}
    for attr in ("seg_a", "seg_b"):
        refs[attr] = {
            "px": ref([getattr(s, attr) for s in valid]),
            "ratio": ref([getattr(s, attr) / s.torso for s in valid if s.torso]),
        }
    report["typical_length"] = {
        name: {k: None if v is None else round(v, 3) for k, v in refs[attr].items()}
        for attr, name in zip(("seg_a", "seg_b"), segment_names)
    }

    for s in valid:
        for attr, name in zip(("seg_a", "seg_b"), segment_names):
            length = getattr(s, attr)
            r = refs[attr]
            if s.torso and r["ratio"] is not None:
                too_short = length / s.torso < cfg.min_segment_ratio * r["ratio"]
            elif r["px"] is not None:
                too_short = length < cfg.min_segment_ratio * r["px"]
            else:
                continue  # not enough data to judge: keep, don't guess
            if too_short:
                s.angle = None
                s.rejected = f"{name}_too_short"
                report["rejected"] += 1
                break
    return report
