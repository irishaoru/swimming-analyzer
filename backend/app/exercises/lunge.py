"""Lunge analysis from a SIDE view (forward, reverse or static lunges).

Measured per rep:
* front knee angle at the bottom (aim ~90 deg)
* back knee angle at the bottom, when the far leg is visible
* which leg was in front (the one whose thigh is closer to horizontal)
* torso lean from vertical at the bottom (lunges should stay fairly upright)
* descent / ascent time
"""

from __future__ import annotations

import math
from typing import Optional

from ..vision.plausibility import PlausibilityConfig
from ..vision.pose import FrameResult
from .base import (Exercise, build_overlay, ExerciseResult, Flag, RepReport, choose_side, find_reps, fmt,
                   joint_series, lean_from_vertical, median_around, median_at, to_series, tracking_stats)
from .reps import RepConfig

THRESHOLDS = {
    "rep_start_knee_deg": 140,
    "rep_end_knee_deg": 155,
    "shallow_front_knee_deg": 110,  # front knee more open than this at bottom -> not deep enough
    "closed_front_knee_deg": 70,  # much tighter than this -> knee shooting far forward
    "max_torso_lean_deg": 25,
    "back_knee_straight_deg": 130,  # back knee barely bending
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

    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig) -> ExerciseResult:
        side = choose_side(frames, ["hip", "knee", "ankle"])
        knees = {}
        reports_plaus = {}
        for s in ("left", "right"):
            knees[s], reports_plaus[s] = joint_series(frames, f"{s}_hip", f"{s}_knee", f"{s}_ankle", plaus,
                                                      ("thigh", "shin"))
        # Both knees bend in a lunge; drive rep detection with the better-visible one.
        drive = [x.angle for x in knees[side]]
        smooth, reps = find_reps(frames, drive, RepConfig(
            "below", THRESHOLDS["rep_start_knee_deg"], THRESHOLDS["rep_end_knee_deg"]))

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
            reports.append(RepReport(n, r.start_ms, r.peak_ms, r.end_ms, metrics, rep_flags(metrics)))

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


def rep_flags(m: dict) -> list[Flag]:
    flags = []
    fk = m["front_knee_angle_deg"]
    if fk is not None and fk > THRESHOLDS["shallow_front_knee_deg"]:
        flags.append(Flag("shallow_lunge", "warning",
                          f"Front knee only bent to {fmt(fk)} deg; aim for about 90.", fk,
                          THRESHOLDS["shallow_front_knee_deg"]))
    if fk is not None and fk < THRESHOLDS["closed_front_knee_deg"]:
        flags.append(Flag("front_knee_too_closed", "warning",
                          f"Front knee closed to {fmt(fk)} deg; the knee may be travelling far forward.",
                          fk, THRESHOLDS["closed_front_knee_deg"]))
    bk = m["back_knee_angle_deg"]
    if bk is not None and bk > THRESHOLDS["back_knee_straight_deg"]:
        flags.append(Flag("back_knee_not_bending", "info",
                          f"Back knee stayed at {fmt(bk)} deg; let it drop toward the floor.", bk,
                          THRESHOLDS["back_knee_straight_deg"]))
    tl = m["torso_lean_deg"]
    if tl is not None and tl > THRESHOLDS["max_torso_lean_deg"]:
        flags.append(Flag("torso_leaning_forward", "warning",
                          f"Torso leaned {fmt(tl)} deg forward at the bottom.", tl,
                          THRESHOLDS["max_torso_lean_deg"]))
    return flags
