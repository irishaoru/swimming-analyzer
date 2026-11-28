"""Apply a validated exercise plan to measured pose frames."""

from ..planning import ANGLE_LANDMARKS, ExercisePlan
from .base import (
    ExerciseResult, Flag, RepReport, build_overlay, find_reps, joint_series,
    median_at, to_series, tracking_stats,
)
from .reps import RepConfig
from .squat import MAX_TRACKING_GAP_MS


def supports_squat_rep(frames, signal, rep, rule):
    observed = [i for i in range(rep.start_idx, rep.end_idx + 1) if signal[i] is not None]
    turning_point_gap = False
    for before, after in zip(observed, observed[1:]):
        if after == before + 1:
            continue
        bent_on_both_sides = (max(signal[before], signal[after]) < rule.start_deg
                              if rule.direction == "below"
                              else min(signal[before], signal[after]) > rule.start_deg)
        if frames[after].timestamp_ms - frames[before].timestamp_ms > RepConfig.max_gap_ms and not bent_on_both_sides:
            return False
        turning_point_gap |= bent_on_both_sides and before < rep.peak_idx + 2
    reached_peak = (rep.peak_value <= rule.peak_deg if rule.direction == "below"
                    else rep.peak_value >= rule.peak_deg)
    return reached_peak or turning_point_gap


def analyze_plan(frames, plaus, exercise_name, plan: ExercisePlan, built_in):
    angles = {}
    tracking = {}
    for joint in plan.joints:
        for side in ("left", "right"):
            names = [f"{side}_{part}" for part in ANGLE_LANDMARKS[joint]]
            label = f"{side}_{joint}_angle"
            samples, _ = joint_series(frames, *names, plaus, ("proximal", "distal"))
            angles[label] = (samples, names[1])
            tracking.update(tracking_stats(frames, samples, label))

    values = {label: [sample.angle for sample in samples] for label, (samples, _) in angles.items()}
    rule = plan.rep_rule
    reps = []
    signal_label = None
    if rule:
        candidates = [f"{side}_{rule.joint}_angle" for side in ("left", "right")]
        signal_label = max(candidates, key=lambda label: sum(v is not None for v in values[label]))
        is_squat = exercise_name == "squat"
        signal, reps = find_reps(frames, values[signal_label], RepConfig(
            rule.direction, rule.start_deg, rule.end_deg,
            max_gap_ms=MAX_TRACKING_GAP_MS if is_squat else RepConfig.max_gap_ms,
            required_peak=None if is_squat else rule.peak_deg))
        if is_squat:
            reps = [rep for rep in reps if supports_squat_rep(frames, signal, rep, rule)]

    if built_in:
        result = built_in.analyze(frames, plaus, planned_reps=reps)
    else:
        reports = [RepReport(i, rep.start_ms, rep.peak_ms, rep.end_ms, {
            "duration_ms": rep.end_ms - rep.start_ms,
        }) for i, rep in enumerate(reps, 1)]
        result = ExerciseResult(exercise_name, plan.camera_view, None, reports, [], {}, {}, [
            "Angles are 2D projections. The recommended camera view was not verified.",
        ])

    times = [frame.timestamp_ms for frame in frames]
    result.series.update({label: to_series(times, samples) for label, samples in values.items()})
    result.overlay = build_overlay(frames, angles)
    result.tracking.update(tracking)
    result.tracking["rep_signal"] = signal_label
    indices_by_start = {rep.start_ms: rep for rep in reps}
    for report in result.reps:
        segment = indices_by_start[report.start_ms]
        signal = values[signal_label]
        window_end = min(segment.peak_idx + 3, segment.end_idx + 1)
        peak_covered = all(v is not None for v in signal[segment.start_idx:window_end])
        if not peak_covered:
            report.flags.append(Flag("peak_tracking_incomplete", "info",
                                     "Tracking dropped out before or near the rep's turning point."))
        if exercise_name == "squat":
            if not peak_covered and report.metrics["depth_ratio"] is not None:
                report.flags.append(Flag("depth_unavailable", "info",
                                         "Depth unavailable because tracking dropped out near the bottom."))
                for key in ("depth_ratio", "bottom_knee_angle_deg", "torso_lean_deg", "descent_ms", "ascent_ms"):
                    report.metrics[key] = None
            if any(v is None for v in signal[segment.peak_idx:segment.end_idx]) and not any(
                flag.code == "ascent_tracking_incomplete" for flag in report.flags
            ):
                report.flags.append(Flag("ascent_tracking_incomplete", "info",
                                         "Tracking dropped out during the ascent. Ascent form could not be assessed."))
                report.metrics["ascent_ms"] = None
        for label, samples in values.items():
            angle = None
            if peak_covered and samples[segment.peak_idx] is not None:
                angle = median_at(samples, segment.peak_idx)
            report.metrics[f"peak_{label}_deg"] = None if angle is None else round(angle, 1)
    return result
