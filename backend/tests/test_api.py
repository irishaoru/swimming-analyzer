from fastapi.testclient import TestClient

import app.main as main

client = TestClient(main.app)


def test_health_reports_analysis_availability():
    ready = client.get("/api/health")
    assert ready.json() == {"status": "ok", "analysis_busy": False}
    assert ready.headers["cache-control"] == "no-store"

    with main.ANALYSIS_LOCK:
        busy = client.get("/api/health")
    assert busy.status_code == 200
    assert busy.json() == {"status": "ok", "analysis_busy": True}


def test_exercises_listed():
    ids = {e["id"] for e in client.get("/api/exercises").json()}
    assert ids == {"squat", "lunge", "shoulder_press"}


def test_blank_exercise_rejected():
    r = client.post("/api/analyze", data={"exercise": " "},
                    files={"video": ("a.mp4", b"x", "video/mp4")})
    assert r.status_code == 422


def test_non_video_rejected():
    r = client.post("/api/analyze", data={"exercise": "squat"},
                    files={"video": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_analyze_happy_path(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    def fake_analyze(src, exercise, out_dir):
        (out_dir / "annotated.mp4").write_bytes(b"video")
        return {"exercise": exercise, "camera_view": "side", "summary": {"rep_count": 0}, "reps": [],
                "set_flags": [], "tracking": {}, "notes": []}
    monkeypatch.setattr(main, "analyze_video", fake_analyze)
    monkeypatch.setattr(main, "generate_feedback", lambda res: {"source": "rules", "summary": "s"})
    r = client.post("/api/analyze", data={"exercise": "Romanian deadlift"},
                    files={"video": ("clip.mov", b"fake", "video/quicktime")})
    assert r.status_code == 200
    body = r.json()
    assert body["feedback"]["source"] == "rules"
    assert client.get(body["annotated_video_url"]).content == b"video"
    assert client.get(f"/api/jobs/{body['job_id']}").json()["exercise"] == "Romanian deadlift"
    assert not any(tmp_path.glob("*/input.*"))  # original upload deleted


def test_bad_video_returns_400(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "JOBS_DIR", tmp_path)
    r = client.post("/api/analyze", data={"exercise": "squat"},
                    files={"video": ("clip.mp4", b"not a real video", "video/mp4")})
    assert r.status_code == 400


def test_job_id_validated():
    assert client.get("/api/jobs/../../etc/video").status_code == 404
    assert client.get("/api/jobs/notanid/video").status_code == 404
