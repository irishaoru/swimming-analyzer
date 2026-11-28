"""Squat analysis from a SIDE view.

Measured per rep (2D, side facing the camera):
* bottom knee angle (hip-knee-ankle)
* depth: how far the hip ends up below/above the knee, as a fraction of thigh length
  (>= 0 means hip at or below knee level, i.e. roughly parallel or deeper)
* torso lean from vertical at the bottom
* descent / ascent time

Not measurable from a side view: knees caving in (valgus) and left/right shifts.
"""

from __future__ import annotations

from typing import Optional

from ..vision.plausibility import PlausibilityConfig
from ..vision.pose import FrameResult
from .base import (Exercise, build_overlay, ExerciseResult, Flag, RepReport, choose_side, find_reps, fmt,
                   joint_series, lean_from_vertical, median_around, to_series, tracking_stats)
from .reps import RepConfig

# Tunable thresholds. Defaults are conservative starting points, not medical advice.
THRESHOLDS = {
    "rep_start_knee_deg": 145,  # knee bends below this -> rep started
    "rep_end_knee_deg": 160,  # knee straightens above this -> rep finished
    "depth_shallow_ratio": -0.15,  # hip more than 15% of thigh length above knee -> shallow
    "max_torso_lean_deg": 50,  # forward lean at bottom beyond this is flagged
    "fast_descent_ms": 500,  # descending faster than this -> "controlled descent" cue
    "depth_inconsistency_ratio": 0.25,  # spread of depth across reps
}
MAX_TRACKING_GAP_MS = 1250  # Allows a brief dropout plus one sampling interval.
BOTTOM_WINDOW_FRAMES = 2  # Matches the window used to measure depth.


class Squat(Exercise):
    id = "squat"
    name = "Squat"
    camera_view = "side"
    instructions = ("Film from the side at hip height, about 3 m away. Keep your whole body in "
                    "frame and your hips, knees, ankles, and feet visible throughout each rep. "
                    "Move any gear that blocks the camera's view of your feet. Keep the phone still.")

    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig) -> ExerciseResult:
        side = choose_side(frames, ["shoulder", "hip", "knee", "ankle"])
        knee, knee_rep = joint_series(frames, f"{side}_hip", f"{side}_knee", f"{side}_ankle", plaus,
                                      ("thigh", "shin"))
        knee_vals = [s.angle for s in knee]
        smooth, reps = find_reps(frames, knee_vals, RepConfig(
            "below", THRESHOLDS["rep_start_knee_deg"], THRESHOLDS["rep_end_knee_deg"],
            max_gap_ms=MAX_TRACKING_GAP_MS))

        def depth(f: FrameResult) -> Optional[float]:
            hip, kn, thigh = f.point(f"{side}_hip"), f.point(f"{side}_knee"), f.distance(f"{side}_hip", f"{side}_knee")
            if hip is None or kn is None or not thigh:
                return None
            return (hip[1] - kn[1]) / thigh  # image y grows downward

        lean = [lean_from_vertical(f, side) for f in frames]
        reports: list[RepReport] = []
        for r in reps:
            observed = [i for i in range(r.start_idx, r.end_idx + 1) if knee_vals[i] is not None]
            gaps = [(before, after) for before, after in zip(observed, observed[1:])
                    if after > before + 1]
            # For a long gap, require bent knees on both sides so a return directly
            # to standing cannot complete an unobserved squat.
            if any(frames[after].timestamp_ms - frames[before].timestamp_ms > RepConfig.max_gap_ms
                   and max(smooth[before], smooth[after]) >= THRESHOLDS["rep_start_knee_deg"]
                   for before, after in gaps):
                continue
            bottom_missing = any(before < r.peak_idx + BOTTOM_WINDOW_FRAMES
                                 for before, _ in gaps)
            ascent_missing = any(after > r.peak_idx + 1 for _, after in gaps)
            d = None if bottom_missing else median_around(frames, r.peak_idx, depth)
            tl = None if bottom_missing else median_around(
                frames, r.peak_idx, lambda f: lean_from_vertical(f, side))
            metrics = {
                "bottom_knee_angle_deg": None if bottom_missing else round(r.peak_value, 1),
                "depth_ratio": None if d is None else round(d, 2),
                "torso_lean_deg": None if tl is None else round(tl, 1),
                "descent_ms": None if bottom_missing else r.peak_ms - r.start_ms,
                "ascent_ms": None if bottom_missing or ascent_missing else r.end_ms - r.peak_ms,
            }
            flags = rep_flags(metrics)
            if bottom_missing:
                flags.append(Flag("depth_unavailable", "info",
                                  "Depth unavailable because tracking dropped out before or near the bottom."))
            if ascent_missing:
                flags.append(Flag("ascent_tracking_incomplete", "info",
                                  "Tracking dropped out during the ascent. Ascent form could not be assessed."))
            reports.append(RepReport(len(reports) + 1, r.start_ms, r.peak_ms, r.end_ms, metrics, flags))

        set_flags = []
        depths = [rp.metrics["depth_ratio"] for rp in reports if rp.metrics["depth_ratio"] is not None]
        if len(depths) >= 2 and max(depths) - min(depths) > THRESHOLDS["depth_inconsistency_ratio"]:
            set_flags.append(Flag("inconsistent_depth", "info",
                                  f"Depth varied between reps (hip-to-knee ratio from {min(depths):.2f} "
                                  f"to {max(depths):.2f}).", round(max(depths) - min(depths), 2),
                                  THRESHOLDS["depth_inconsistency_ratio"]))
        times = [f.timestamp_ms for f in frames]
        return ExerciseResult(
            exercise=self.id, camera_view=self.camera_view, side_used=side, reps=reports,
            set_flags=set_flags,
            series={"knee_angle": to_series(times, smooth), "torso_lean": to_series(times, lean)},
            tracking={**tracking_stats(frames, knee, "knee_angle"), "plausibility": knee_rep},
            notes=["Angles are 2D projections from a side view, not true 3D joint angles.",
                   "Knee cave-in (valgus) can't be judged from a side view."],
            overlay=build_overlay(frames, {"knee": (knee, f"{side}_knee")}),
        )


def rep_flags(m: dict) -> list[Flag]:
    flags = []
    d = m["depth_ratio"]
    if d is not None and d < THRESHOLDS["depth_shallow_ratio"]:
        flags.append(Flag("above_parallel", "warning",
                          f"Hip stayed above knee level (depth ratio {d:.2f}; 0 = parallel).",
                          d, THRESHOLDS["depth_shallow_ratio"]))
    tl = m["torso_lean_deg"]
    if tl is not None and tl > THRESHOLDS["max_torso_lean_deg"]:
        flags.append(Flag("excessive_forward_lean", "warning",
                          f"Torso leaned {fmt(tl)} deg from vertical at the bottom.",
                          tl, THRESHOLDS["max_torso_lean_deg"]))
    if m["descent_ms"] is not None and m["descent_ms"] < THRESHOLDS["fast_descent_ms"]:
        flags.append(Flag("fast_descent", "info",
                          f"Descent took {m['descent_ms']} ms; a slower, controlled descent helps consistency.",
                          m["descent_ms"], THRESHOLDS["fast_descent_ms"]))
    return flags
