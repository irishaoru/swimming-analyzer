import pytest

from app.analysis import summarize
from app.exercises import get_exercise
from app.vision.plausibility import PlausibilityConfig
from app.vision.pose import FrameResult
from fakes import frame, squat_pose, squat_set

SQUAT = get_exercise("squat")


def codes(rep):
    return {f.code for f in rep.flags}


def test_counts_reps_and_measures_depth():
    res = SQUAT.analyze(squat_set(bottoms=(85, 85, 85)), PlausibilityConfig())
    assert len(res.reps) == 3
    assert res.side_used == "left"
    for rep in res.reps:
        assert rep.metrics["bottom_knee_angle_deg"] == pytest.approx(85, abs=3)
        assert rep.metrics["depth_ratio"] >= 0  # hip at/below knee
        assert rep.metrics["torso_lean_deg"] == pytest.approx(20, abs=1)
        assert "above_parallel" not in codes(rep)


def test_flags_shallow_rep_only():
    res = SQUAT.analyze(squat_set(bottoms=(85, 125, 85)), PlausibilityConfig())
    assert ["above_parallel" in codes(r) for r in res.reps] == [False, True, False]
    assert any(f.code == "inconsistent_depth" for f in res.set_flags)


def test_flags_forward_lean():
    res = SQUAT.analyze(squat_set(bottoms=(85,), lean_deg=60), PlausibilityConfig())
    assert "excessive_forward_lean" in codes(res.reps[0])


def test_no_pose_gives_no_reps_not_a_crash():
    frames = [FrameResult(i, i * 66, False, []) for i in range(30)]
    res = SQUAT.analyze(frames, PlausibilityConfig())
    assert res.reps == [] and res.tracking["pose_detected_pct"] == 0


def test_bottom_dropout_counts_rep_without_grading_reacquired_angle():
    frames = squat_set(bottoms=(85,), rep_s=3)
    for i in range(24, 39):
        frames[i] = FrameResult(i, frames[i].timestamp_ms, False, [])
    frames[39] = frame(39, frames[39].timestamp_ms, squat_pose(25, lean_deg=65))

    result = SQUAT.analyze(frames, PlausibilityConfig())
    rep, = result.reps
    assert all(value is None for value in rep.metrics.values())
    assert codes(rep) == {"depth_unavailable"}
    assert summarize(result)["clean_reps"] == 0


def test_dropout_late_in_ascent_keeps_measured_depth():
    frames = squat_set(bottoms=(85,), rep_s=3)
    for i in range(42, 46):
        frames[i] = FrameResult(i, frames[i].timestamp_ms, False, [])

    result = SQUAT.analyze(frames, PlausibilityConfig())
    rep, = result.reps
    assert rep.metrics["bottom_knee_angle_deg"] == pytest.approx(85, abs=3)
    assert rep.metrics["ascent_ms"] is None
    assert codes(rep) == {"ascent_tracking_incomplete"}
    assert summarize(result)["clean_reps"] == 0


def test_long_dropout_that_returns_to_standing_does_not_complete_rep():
    frames = squat_set(bottoms=(85,), rep_s=3)
    for i in range(35, 52):
        frames[i] = FrameResult(i, frames[i].timestamp_ms, False, [])

    assert SQUAT.analyze(frames, PlausibilityConfig()).reps == []


def test_unknown_exercise():
    with pytest.raises(ValueError):
        get_exercise("deadlift")
