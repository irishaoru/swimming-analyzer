"""Lunge analysis from a SIDE view (forward, reverse or static lunges).

Measured per rep:
* front knee angle at the bottom
* back knee angle at the bottom, when the far leg is visible
* which leg was in front (the one whose thigh is closer to horizontal)
* torso lean from vertical at the bottom
* descent / ascent time
"""

from __future__ import annotations

import math
from typing import Optional

from ..vision.plausibility import PlausibilityConfig
from ..vision.pose import FrameResult
from .base import (Exercise, build_overlay, ExerciseResult, RepReport, choose_side, find_reps,
                   joint_series, lean_from_vertical, median_around, median_at, to_series, tracking_stats)
from .reps import Rep, RepConfig

THRESHOLDS = {
    "rep_start_knee_deg": 140,
    "rep_end_knee_deg": 155,
}


def thigh_from_horizontal(f: FrameResult, side: str) -> Optional[float]:
    hip, knee = f.point(f"{side}_hip"), f.point(f"{side}_knee")
    if hip is None or knee is None:
        return None
    dx, dy = knee[0] - hip[0], knee[1] - hip[1]
    if math.hypot(dx, dy) < 1e-6:
        return None
    return math.degrees(math.atan2(abs(dy), abs(dx)))  # 0 = horizontal thigh, 90 = vertical


class Lunge(Exercise):
    id = "lunge"
    name = "Lunge"
    camera_view = "side"
    instructions = ("Film from the side at hip height. Keep your whole body in frame and "
                    "both knees, ankles, and feet visible throughout each rep, including at the bottom. "
                    "Move any gear that blocks the camera's view of your feet. Keep the phone still.")

    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig, *,
                planned_reps: Optional[list[Rep]] = None) -> ExerciseResult:
        side = choose_side(frames, ["hip", "knee", "ankle"])
        knees = {}
        reports_plaus = {}
        for s in ("left", "right"):
            knees[s], reports_plaus[s] = joint_series(frames, f"{s}_hip", f"{s}_knee", f"{s}_ankle", plaus,
                                                      ("thigh", "shin"))
        # Both knees bend in a lunge; drive rep detection with the better-visible one.
        drive = [x.angle for x in knees[side]]
        smooth, default_reps = find_reps(frames, drive, RepConfig(
            "below", THRESHOLDS["rep_start_knee_deg"], THRESHOLDS["rep_end_knee_deg"]))
        reps = default_reps if planned_reps is None else planned_reps

        reports = []
        for n, r in enumerate(reps, 1):
            # Plausibility-filtered knee angles around the bottom of the rep.
            angle = {s: median_at([x.angle for x in knees[s]], r.peak_idx) for s in ("left", "right")}
            thigh = {s: median_around(frames, r.peak_idx, lambda f, s=s: thigh_from_horizontal(f, s))
                     for s in ("left", "right")}
            known = [s for s in ("left", "right") if thigh[s] is not None and angle[s] is not None]
            if len(known) == 2:
                front = min(known, key=lambda s: thigh[s])
                back: Optional[str] = "right" if front == "left" else "left"
            elif len(known) == 1:
                # Only one leg visible: a near-horizontal thigh means it's the front leg.
                s = known[0]
                front, back = (s, None) if thigh[s] < 45 else (None, s)
            else:
                front = back = None
            tl = median_around(frames, r.peak_idx, lambda f: lean_from_vertical(f, side))
            metrics = {
                "front_leg": front or "unknown",
                "front_knee_angle_deg": None if front is None else round(angle[front], 1),
                "back_knee_angle_deg": None if back is None else round(angle[back], 1),
                "torso_lean_deg": None if tl is None else round(tl, 1),
                "descent_ms": r.peak_ms - r.start_ms,
                "ascent_ms": r.end_ms - r.peak_ms,
            }
            reports.append(RepReport(n, r.start_ms, r.peak_ms, r.end_ms, metrics))

        times = [f.timestamp_ms for f in frames]
        return ExerciseResult(
            exercise=self.id, camera_view=self.camera_view, side_used=side, reps=reports, set_flags=[],
            series={"left_knee_angle": to_series(times, [x.angle for x in knees["left"]]),
                    "right_knee_angle": to_series(times, [x.angle for x in knees["right"]])},
            tracking={**tracking_stats(frames, knees[side], "knee_angle"), "plausibility": reports_plaus},
            notes=["Angles are 2D projections from a side view, not true 3D joint angles.",
                   "The far leg is often partly hidden from the side, so the back knee may be unmeasured."],
            overlay=build_overlay(frames, {"L knee": (knees["left"], "left_knee"),
                                           "R knee": (knees["right"], "right_knee")}),
        )
