import json
from types import SimpleNamespace as NS

from app.feedback import generate_feedback

ANALYSIS = {
    "exercise": "squat", "camera_view": "side", "summary": {"rep_count": 2},
    "reps": [
        {"index": 1, "bottom_ms": 1200, "metrics": {"depth_ratio": 0.05}, "flags": []},
        {"index": 2, "bottom_ms": 3400, "metrics": {"depth_ratio": -0.3},
         "flags": [{"code": "above_parallel", "severity": "warning", "message": "Hip stayed above knee",
                    "value": -0.3, "threshold": -0.15}]},
    ],
    "set_flags": [], "tracking": {"pose_detected_pct": 98}, "notes": ["2D only"],
}


class FakeClient:
    def __init__(self, payload=None, error=None):
        self.payload, self.error, self.calls = payload, error, []
        self.models = NS(generate_content=self._gen)

    def _gen(self, **kw):
        self.calls.append(kw)
        if self.error:
            raise self.error
        return NS(text=json.dumps(self.payload))


def test_gemini_reps_mapped_to_timestamps_and_invented_reps_dropped():
    client = FakeClient({"summary": "ok", "strengths": [], "next_focus": "depth",
                         "issues": [{"title": "Depth", "severity": "medium", "explanation": "x",
                                     "reps": [2, 7], "cue": "c", "drill": "d"}]})
    fb = generate_feedback(ANALYSIS, client=client)
    assert fb["source"] == "gemini"
    assert fb["issues"][0]["reps"] == [2]  # rep 7 doesn't exist
    assert fb["issues"][0]["timestamps_ms"] == [3400]
    sent = client.calls[0]["contents"]
    assert "above_parallel" in sent and "bottom_ms" not in sent  # model sees measurements, not timestamps


def test_api_failure_falls_back_to_rules():
    fb = generate_feedback(ANALYSIS, client=FakeClient(error=RuntimeError("quota")))
    assert fb["source"] == "rules" and "unavailable" in fb["note"]
    assert fb["issues"][0]["reps"] == [2] and fb["issues"][0]["timestamps_ms"] == [3400]


def test_no_key_uses_rules(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    fb = generate_feedback(ANALYSIS)
    assert fb["source"] == "rules" and "not set" in fb["note"]
