# Form Analyzer (working title)

<!-- STUDENT-WRITTEN SECTIONS: the assignment requires you to write these yourself. -->

## What it does

_TODO (write yourself): one paragraph on the app and who it's for._

## How to use it

_TODO (write yourself)._

## Features I'm proudest of

_TODO (write yourself)._

## How secrets are handled

_TODO (write yourself). Facts to cover: the OpenAI key lives in `.env` (gitignored), with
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
                                                  1. OpenAI chooses joint angles and a rep rule
                                                  2. MediaPipe tracks pose and the app applies the plan
                                                  3. The app renders an annotated H.264 video
                                                  4. OpenAI turns the measurements into coaching feedback
                  <--JSON results + video URL--
```

Built-in exercises also report these exercise-specific measurements:

| Exercise | View | Measured per rep |
|---|---|---|
| Squat | side | bottom knee angle, depth (hip vs knee height), torso lean, descent/ascent time |
| Lunge | side | front/back knee angle, which leg is in front, torso lean, tempo |
| Shoulder press | front | lockout angle per arm, bottom elbow angle, left/right wrist height difference |

Keep the joints being measured visible throughout each rep. For squats and lunges,
keep your whole body in frame and move any gear that blocks the camera's view of
your feet or ankles. For shoulder presses, leave enough room above your head to
keep both wrists visible at full extension.

Enter an exercise name such as `Romanian deadlift` to try an OpenAI-generated plan.
The response includes `exercise_plan` so you can see the selected joints and rep rule.
Generated counts are estimates and should be checked against the video. If planning
fails, the built-in exercises use their existing rules. Other exercises still get
angle measurements, with `summary.rep_count` set to `null` when counting is unavailable.

### Measurement honesty

- All angles are **2D projected** angles in the original video's pixels (aspect-ratio
  corrected), not true 3D joint angles, so the camera view matters.
- Landmarks below the visibility threshold are never used, and nothing is interpolated.
- A **collapsed-limb check** rejects frames where a thigh, shin or arm segment looks much
  shorter than its typical length in the clip. This catches confident-but-wrong poses.
- Rep detection uses separate start and end thresholds. Start the clip with a short
  pause in the exercise's starting position. Generated rules also require the angle to
  reach a turning-point threshold. Tracking gaps can make measurements unavailable.
- **OpenAI receives the exercise name for planning and measured data for coaching.** It
  refers to reps by number, and the server maps rep numbers to timestamps from its own rep
  detection, so feedback can't point at moments that don't exist. Without an API key, or
  if the call fails, the app falls back to rule-based feedback.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cp .env.example .env        # then put your OpenAI API key in .env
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
| `POST /api/analyze` | Form fields `exercise` (free text) and `video`. Returns the plan, measurements, reps, tracking notices, feedback and `annotated_video_url`. |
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
rules, the OpenAI integration (with a fake client) and the API endpoints. GitHub Actions runs them
on every push.
