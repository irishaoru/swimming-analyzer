"""FastAPI server for the form-analysis app.

Run (from backend/):  uvicorn app.main:app --host 0.0.0.0 --port 8000
--host 0.0.0.0 lets a phone on the same Wi-Fi reach it at http://<laptop-ip>:8000.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .analysis import analyze_video
from .exercises import EXERCISES
from .feedback import generate_feedback
from .planning import MAX_EXERCISE_NAME
from .vision.video import VideoError

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")  # OPENAI_API_KEY etc.; .env is gitignored

JOBS_DIR = Path(__file__).resolve().parents[1] / "data" / "jobs"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
JOB_ID = re.compile(r"^[0-9a-f]{32}$")
ANALYSIS_LOCK = Lock()

app = FastAPI(title="Form Analyzer API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/api/health")
async def health(response: Response) -> dict:
    response.headers["Cache-Control"] = "no-store"
    return {"status": "ok", "analysis_busy": ANALYSIS_LOCK.locked()}


@app.get("/api/exercises")
def list_exercises() -> list[dict]:
    return [e.info() for e in EXERCISES.values()]


@app.post("/api/analyze")
def analyze(exercise: str = Form(...), video: UploadFile = File(...)) -> dict:
    # Plain `def`: FastAPI runs it in a worker thread, so slow CV work doesn't block the server.
    exercise = exercise.strip()
    if not 1 <= len(exercise) <= MAX_EXERCISE_NAME:
        raise HTTPException(422, "Enter an exercise name of 1–100 characters.")
    if video.content_type and not (video.content_type.startswith("video/")
                                   or video.content_type == "application/octet-stream"):
        raise HTTPException(415, "Please upload a video file (MP4 or MOV).")

    job_id = uuid.uuid4().hex
    job_dir = JOBS_DIR / job_id
    job_dir.mkdir(parents=True)
    suffix = Path(video.filename or "").suffix.lower() if Path(video.filename or "").suffix.lower() in (
        ".mp4", ".mov", ".m4v") else ".mp4"
    src = job_dir / f"input{suffix}"
    size = 0
    with open(src, "wb") as f:
        while chunk := video.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_BYTES:
                shutil.rmtree(job_dir, ignore_errors=True)
                raise HTTPException(413, "Video is too large (max 200 MB). Try a shorter clip.")
            f.write(chunk)

    if not ANALYSIS_LOCK.acquire(blocking=False):
        shutil.rmtree(job_dir, ignore_errors=True)
        raise HTTPException(503, "Another video is being analyzed. Try again shortly.")
    try:
        result = analyze_video(src, exercise, job_dir)
    except Exception as e:
        shutil.rmtree(job_dir, ignore_errors=True)
        if isinstance(e, VideoError):
            raise HTTPException(400, str(e)) from e
        raise
    finally:
        ANALYSIS_LOCK.release()

    result["feedback"] = generate_feedback(result)
    result["job_id"] = job_id
    result["annotated_video_url"] = f"/api/jobs/{job_id}/video"
    (job_dir / "result.json").write_text(json.dumps(result))
    src.unlink(missing_ok=True)  # don't keep the user's original upload
    return result


def _job_dir(job_id: str) -> Path:
    if not JOB_ID.match(job_id):
        raise HTTPException(404, "Not found")
    d = JOBS_DIR / job_id
    if not d.is_dir():
        raise HTTPException(404, "Not found")
    return d


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    p = _job_dir(job_id) / "result.json"
    if not p.exists():
        raise HTTPException(404, "Not found")
    return json.loads(p.read_text())


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str) -> FileResponse:
    p = _job_dir(job_id) / "annotated.mp4"
    if not p.exists():
        raise HTTPException(404, "Not found")
    return FileResponse(p, media_type="video/mp4")
