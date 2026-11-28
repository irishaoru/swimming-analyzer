"""Standing or seated overhead/shoulder press from a FRONT view.

Measured per rep:
* lockout: largest elbow angle reached on each side (aim ~170+ deg)
* bottom: smallest elbow angle before the rep (did the weight come down to the shoulders?)
* left/right symmetry: wrist height difference at the top, relative to shoulder width

Not measurable from the front: lower-back arching and bar path front-to-back.
"""

from __future__ import annotations

import statistics
from typing import Optional

from ..vision.plausibility import PlausibilityConfig
from ..vision.pose import FrameResult
from .base import (Exercise, build_overlay, ExerciseResult, Flag, RepReport, find_reps, fmt, joint_series,
                   median_around, to_series, tracking_stats)
from .reps import RepConfig

THRESHOLDS = {
    "rep_start_elbow_deg": 130,  # arms extend past this -> rep started
    "rep_end_elbow_deg": 115,  # arms come back below this -> rep finished
    "min_lockout_deg": 160,
    "max_bottom_deg": 105,  # elbows never bending past this -> partial range
    "max_wrist_height_diff": 0.15,  # fraction of shoulder width
    "max_lockout_diff_deg": 15,
}


class ShoulderPress(Exercise):
    id = "shoulder_press"
    name = "Shoulder Press"
    camera_view = "front"
    instructions = ("Film from directly in front at chest height. Keep your hips, head, shoulders, "
                    "elbows, and wrists visible throughout each rep, including at full overhead extension. "
                    "Keep the phone still.")

    def analyze(self, frames: list[FrameResult], plaus: PlausibilityConfig) -> ExerciseResult:
        elbows, plaus_rep = {}, {}
        for s in ("left", "right"):
            elbows[s], plaus_rep[s] = joint_series(frames, f"{s}_shoulder", f"{s}_elbow", f"{s}_wrist", plaus,
                                                   ("upper_arm", "forearm"))
        # Drive reps with the mean of whichever elbows are measured in each frame.
        drive: list[Optional[float]] = []
        for left, right in zip(elbows["left"], elbows["right"]):
            vals = [x.angle for x in (left, right) if x.angle is not None]
            drive.append(statistics.mean(vals) if vals else None)
        smooth, reps = find_reps(frames, drive, RepConfig(
            "above", THRESHOLDS["rep_start_elbow_deg"], THRESHOLDS["rep_end_elbow_deg"]))

        def side_max(s: str, a: int, b: int) -> Optional[float]:
            vals = [x.angle for x in elbows[s][a:b + 1] if x.angle is not None]
            return max(vals) if vals else None

        def wrist_diff(f: FrameResult) -> Optional[float]:
            lw, rw, sw = f.point("left_wrist"), f.point("right_wrist"), f.distance("left_shoulder", "right_shoulder")
            if lw is None or rw is None or not sw:
                return None
            return abs(lw[1] - rw[1]) / sw

        reports = []
        prev_end = 0
        for n, r in enumerate(reps, 1):
            lock_l, lock_r = side_max("left", r.start_idx, r.end_idx), side_max("right", r.start_idx, r.end_idx)
            before = [v for v in smooth[prev_end: r.start_idx + 1] if v is not None]
            bottom = min(before) if before else None
            wd = median_around(frames, r.peak_idx, wrist_diff)
            metrics = {
                "lockout_left_deg": None if lock_l is None else round(lock_l, 1),
                "lockout_right_deg": None if lock_r is None else round(lock_r, 1),
                "bottom_elbow_deg": None if bottom is None else round(bottom, 1),
                "wrist_height_diff_ratio": None if wd is None else round(wd, 2),
                "press_ms": r.peak_ms - r.start_ms,
                "lower_ms": r.end_ms - r.peak_ms,
            }
            reports.append(RepReport(n, r.start_ms, r.peak_ms, r.end_ms, metrics, rep_flags(metrics)))
            prev_end = r.end_idx

        times = [f.timestamp_ms for f in frames]
        return ExerciseResult(
            exercise=self.id, camera_view=self.camera_view, side_used=None, reps=reports, set_flags=[],
            series={"left_elbow_angle": to_series(times, [x.angle for x in elbows["left"]]),
                    "right_elbow_angle": to_series(times, [x.angle for x in elbows["right"]])},
            tracking={**tracking_stats(frames, elbows["left"], "left_elbow"),
                      "right_elbow_measured_pct": round(100 * sum(x.angle is not None for x in elbows["right"])
                                                        / max(1, len(frames)), 1),
                      "plausibility": plaus_rep},
            notes=["Angles are 2D projections from a front view, not true 3D joint angles.",
                   "Lower-back arching can't be judged from the front; film from the side to check it."],
            overlay=build_overlay(frames, {"L elbow": (elbows["left"], "left_elbow"),
                                           "R elbow": (elbows["right"], "right_elbow")}),
        )


def rep_flags(m: dict) -> list[Flag]:
    flags = []
    for s in ("left", "right"):
        v = m[f"lockout_{s}_deg"]
        if v is not None and v < THRESHOLDS["min_lockout_deg"]:
            flags.append(Flag(f"incomplete_lockout_{s}", "warning",
                              f"{s.title()} arm reached {fmt(v)} deg at the top; finish with arms fully extended.",
                              v, THRESHOLDS["min_lockout_deg"]))
    b = m["bottom_elbow_deg"]
    if b is not None and b > THRESHOLDS["max_bottom_deg"]:
        flags.append(Flag("partial_range", "warning",
                          f"Elbows only bent to {fmt(b)} deg before pressing; lower the weight to shoulder level.",
                          b, THRESHOLDS["max_bottom_deg"]))
    wd = m["wrist_height_diff_ratio"]
    if wd is not None and wd > THRESHOLDS["max_wrist_height_diff"]:
        flags.append(Flag("uneven_press", "warning",
                          f"One hand was higher than the other at the top ({wd:.2f} x shoulder width).",
                          wd, THRESHOLDS["max_wrist_height_diff"]))
    ll, lr = m["lockout_left_deg"], m["lockout_right_deg"]
    if ll is not None and lr is not None and abs(ll - lr) > THRESHOLDS["max_lockout_diff_deg"]:
        flags.append(Flag("uneven_lockout", "info",
                          f"Arms locked out unevenly (left {fmt(ll)} deg, right {fmt(lr)} deg).",
                          round(abs(ll - lr), 1), THRESHOLDS["max_lockout_diff_deg"]))
    return flags
