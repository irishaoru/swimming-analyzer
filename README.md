# Form Analyzer (working title)

<!-- STUDENT-WRITTEN SECTIONS: the assignment requires you to write these yourself. -->

## What it does

_TODO (write yourself): one paragraph on the app and who it's for._

## How to use it

_TODO (write yourself)._

## Features I'm proudest of

_TODO (write yourself)._

## How secrets are handled

_TODO (write yourself). Facts to cover: the Gemini key lives in `.env` (gitignored), with
`.env.example` as the template; the key is only used on the backend, never sent to the phone._

## Project history

This started as **SwimIQ**, a swimming technique analyzer. A feasibility experiment
(commit "Phase 1: CV feasibility (swimming)") showed MediaPipe tracks swimmers poorly:
it collapses arms during body roll, can't see the hand under the elbow from overhead, and
mistakes the recovering arm for a whole person in above-water side views. The project
pivoted to gym exercises, where people are upright, on land and fully visible.

---

## AI-generated technical documentation

> The sections below were written by Claude (Anthropic) as reference documentation.

### Architecture

```
phone app (Expo)  --upload video + exercise-->  FastAPI backend
                                                  1. MediaPipe Pose Landmarker (per frame)
                                                  2. exercise algorithm: joint angles, rep detection, rule-based flags
                                                  3. annotated H.264 video
                                                  4. Gemini turns the measurements into coaching feedback
                  <--JSON results + video URL--
```

Supported exercises and the camera view each one needs:

| Exercise | View | Measured per rep |
|---|---|---|
| Squat | side | bottom knee angle, depth (hip vs knee height), torso lean, descent/ascent time |
| Lunge | side | front/back knee angle, which leg is in front, torso lean, tempo |
| Shoulder press | front | lockout angle per arm, bottom elbow angle, left/right wrist height difference |

Keep the joints being measured visible throughout each rep. For squats and lunges,
keep your whole body in frame and move any gear that blocks the camera's view of
your feet or ankles. For shoulder presses, leave enough room above your head to
keep both wrists visible at full extension.

Thresholds for each rule are in the `THRESHOLDS` table at the top of
`backend/app/exercises/<exercise>.py`.

### Measurement honesty

- All angles are **2D projected** angles in the original video's pixels (aspect-ratio
  corrected), not true 3D joint angles, so the camera view matters.
- Landmarks below the visibility threshold are never used, and nothing is interpolated.
- A **collapsed-limb check** rejects frames where a thigh, shin or arm segment looks much
  shorter than its typical length in the clip. This catches confident-but-wrong poses.
- Rep detection uses hysteresis (separate start and end thresholds), needs the lifter to start from
  rest, and discards a rep if tracking drops out for more than 0.5 s.
- **Gemini sees only the measurements and flags**, and is told not to invent anything. It
  refers to reps by number, and the server maps rep numbers to timestamps from its own rep
  detection, so feedback can't point at moments that don't exist. Without an API key, or
  if the call fails, the app falls back to rule-based feedback.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cp .env.example .env        # then put your Gemini API key in .env
```

The MediaPipe model (~10 MB) downloads into `backend/models/` on first run.

### Run the API

```bash
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` lets a phone on the same Wi-Fi reach it at `http://<your-laptop-ip>:8000`.

| Endpoint | Purpose |
|---|---|
| `GET /api/exercises` | List of exercises with filming instructions |
| `POST /api/analyze` | Form fields `exercise` and `video`; returns metrics, reps, flags, feedback and `annotated_video_url` |
| `GET /api/jobs/{id}` | A previous result |
| `GET /api/jobs/{id}/video` | The annotated H.264 video |

Uploads are capped at 200 MB and analyzed for up to 60 s. The original upload is deleted
after processing.

### Analyze a video without the app

```bash
python backend/scripts/analyze_video.py squat "path/to/video.mov" --out out/squat1 --feedback
```

### Tests

```bash
cd backend && pytest -q
```

They cover the angle math, coordinate transforms, rep detection, the collapsed-limb check, the squat
rules, the Gemini integration (with a fake client) and the API endpoints. GitHub Actions runs them
on every push.
