import json
from types import SimpleNamespace

import pytest

from app.exercises import get_exercise
from app.exercises.planned import analyze_plan
from app.planning import ExercisePlan, request_plan
from app.vision.plausibility import PlausibilityConfig
from app.vision.pose import FrameResult
from fakes import frame, squat_pose, squat_set


@pytest.mark.parametrize("changes", [
    {"joint": "wrist"},
    {"joint": "hip"},
    {"end_deg": 135},
])
def test_invalid_openai_rep_rule_is_rejected(changes):
    payload = {
        "joints": ["knee"],
        "camera_view": "side",
        "rep_rule": {"joint": "knee", "direction": "below", "start_deg": 145,
                     "end_deg": 160, "peak_deg": 110, **changes},
    }
    client = SimpleNamespace(responses=SimpleNamespace(
        create=lambda **kwargs: SimpleNamespace(output_text=json.dumps(payload))))
    assert request_plan("Squat", client=client) is None


def test_plan_selects_measurements_and_requires_a_peak_for_counting():
    plan = ExercisePlan(joints=["knee", "hip"], camera_view="side", rep_rule={
        "joint": "knee", "direction": "below", "start_deg": 145, "end_deg": 160, "peak_deg": 110,
    })
    result = analyze_plan(squat_set(bottoms=(85, 125)), PlausibilityConfig(), "custom squat", plan, None)
    assert len(result.reps) == 1
    assert result.tracking["rep_signal"] == "left_knee_angle"
    assert result.series["left_hip_angle"]
    assert result.reps[0].metrics["peak_left_knee_angle_deg"] == pytest.approx(85, abs=3)


def test_openai_squat_rule_preserves_dropout_handling():
    plan = ExercisePlan(joints=["knee"], camera_view="side", rep_rule={
        "joint": "knee", "direction": "below", "start_deg": 145, "end_deg": 160, "peak_deg": 110,
    })
    frames = squat_set(bottoms=(85,), rep_s=3)
    for i in range(24, 39):
        frames[i] = FrameResult(i, frames[i].timestamp_ms, False, [])
    frames[39] = frame(39, frames[39].timestamp_ms, squat_pose(25))
    result = analyze_plan(frames, PlausibilityConfig(), "squat", plan, get_exercise("squat"))
    rep, = result.reps
    assert rep.metrics["depth_ratio"] is None
    assert rep.metrics["peak_left_knee_angle_deg"] is None
    assert "depth_unavailable" in {flag.code for flag in rep.flags}
