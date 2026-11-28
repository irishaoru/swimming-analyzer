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
from .base import (Exercise, build_overlay, ExerciseResult, Flag, RepReport, choose_side, find_reps,
                   joint_series, lean_from_vertical, median_around, to_series, tracking_stats)
from .reps import Rep, RepConfig

# Knee-angle thresholds for rep detection.
THRESHOLDS = {
    "rep_start_knee_deg": 145,  # knee bends below this -> rep started
    "rep_end_knee_deg": 160,  # knee straightens above this -> rep finished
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

    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig, *,
                planned_reps: Optional[list[Rep]] = None) -> ExerciseResult:
        side = choose_side(frames, ["shoulder", "hip", "knee", "ankle"])
        knee, knee_rep = joint_series(frames, f"{side}_hip", f"{side}_knee", f"{side}_ankle", plaus,
                                      ("thigh", "shin"))
        knee_vals = [s.angle for s in knee]
        smooth, default_reps = find_reps(frames, knee_vals, RepConfig(
            "below", THRESHOLDS["rep_start_knee_deg"], THRESHOLDS["rep_end_knee_deg"],
            max_gap_ms=MAX_TRACKING_GAP_MS))
        reps = default_reps if planned_reps is None else planned_reps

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
            bottom_missing = knee_vals[r.peak_idx] is None or any(
                before < r.peak_idx + BOTTOM_WINDOW_FRAMES for before, _ in gaps)
            ascent_missing = any(after > r.peak_idx + 1 for _, after in gaps)
            d = None if bottom_missing else median_around(frames, r.peak_idx, depth)
            tl = None if bottom_missing else median_around(
                frames, r.peak_idx, lambda f: lean_from_vertical(f, side))
            metrics = {
                "bottom_knee_angle_deg": None if bottom_missing else round(smooth[r.peak_idx], 1),
                "depth_ratio": None if d is None else round(d, 2),
                "torso_lean_deg": None if tl is None else round(tl, 1),
                "descent_ms": None if bottom_missing else r.peak_ms - r.start_ms,
                "ascent_ms": None if bottom_missing or ascent_missing else r.end_ms - r.peak_ms,
            }
            flags = []
            if bottom_missing:
                flags.append(Flag("depth_unavailable", "info",
                                  "Depth unavailable because tracking dropped out before or near the bottom."))
            if ascent_missing:
                flags.append(Flag("ascent_tracking_incomplete", "info",
                                  "Tracking dropped out during the ascent. Ascent form could not be assessed."))
            reports.append(RepReport(len(reports) + 1, r.start_ms, r.peak_ms, r.end_ms, metrics, flags))

        times = [f.timestamp_ms for f in frames]
        return ExerciseResult(
            exercise=self.id, camera_view=self.camera_view, side_used=side, reps=reports,
            set_flags=[],
            series={"knee_angle": to_series(times, smooth), "torso_lean": to_series(times, lean)},
            tracking={**tracking_stats(frames, knee, "knee_angle"), "plausibility": knee_rep},
            notes=["Angles are 2D projections from a side view, not true 3D joint angles.",
                   "Knee cave-in (valgus) can't be judged from a side view."],
            overlay=build_overlay(frames, {"knee": (knee, f"{side}_knee")}),
        )
