# SwimIQ — AI-Powered Swimming Technique Analyzer

15-113 Project 3. Upload freestyle video → pose tracking, quantitative measurements,
and timestamped coaching feedback (computer vision + deterministic math + Gemini).

**Status: Phase 1 — computer-vision feasibility experiment.** No frontend yet.

## Phase 1: does MediaPipe track swimmers?

A standalone script runs MediaPipe Pose Landmarker on a local MP4 and reports how
much of the footage can be tracked reliably.

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements-dev.txt
```

The pose model (~30 MB, `heavy` by default) downloads automatically on first run
into `backend/models/` (gitignored).

### Run

```bash
# 1. Find the preprocessing that tracks best on YOUR footage (samples every 10th frame)
python backend/scripts/pose_feasibility.py sweep my_swim.mp4 --out out/sweep

# 2. Full analysis with the chosen settings
python backend/scripts/pose_feasibility.py analyze my_swim.mp4 --out out/run1 \
    --rotate 90 --long-side 1280 --clahe

# Optional: restrict to the swimmer's lane (x,y,w,h in original pixels), first 10 s only
python backend/scripts/pose_feasibility.py analyze my_swim.mp4 --crop 0,300,1920,500 --max-seconds 10
```

Outputs in `--out`:

| File | Contents |
|---|---|
| `annotated.mp4` | Skeleton overlay. Green = landmark passes thresholds, red/grey = below threshold. Elbow angles drawn only when shoulder, elbow, and wrist all pass. |
| `measurements.csv` / `.json` | Per frame: timestamp, pixel coordinates, visibility, presence, and reliability for nose, ears, shoulders, elbows, wrists, hips, plus elbow angles |
| `summary.json` | Settings, % frames with a pose, % reliable frames, % per landmark, elbow-angle ranges |

Note: `annotated.mp4` uses the `mp4v` codec. It plays in VLC and QuickTime but may not play in browsers. The web app will re-encode to H.264 in a later phase.

### Thresholds (all configurable)

| Flag | Default | Meaning |
|---|---|---|
| `--det-conf`, `--presence-conf`, `--track-conf` | 0.5 | MediaPipe's own pose-level gates |
| `--min-visibility` | 0.5 | A landmark's visibility score must reach this |
| `--min-landmark-presence` | 0.5 | A landmark's presence score must reach this |
| `--min-key-fraction` | 0.6 | A frame counts as **reliable** if at least this fraction of the 11 key landmarks pass |
| `--min-segment-ratio` | 0.4 | Reject an elbow angle if the upper arm or forearm looks shorter than this fraction of its typical length in the clip (`0` turns this off) |

### Plausibility check (collapsed arms)

MediaPipe can be confident but wrong. When a swimmer rolls onto their side, it often
squashes the arm onto the torso and reports a confident, meaningless elbow angle.
After tracking the whole clip, the script works out the swimmer's typical upper-arm and
forearm length, measured relative to torso length so that moving nearer to or farther from the camera
doesn't matter. It then rejects elbow angles where a segment is much shorter than that.
Rejected arms are drawn **orange** in `annotated.mp4`, and the reason is saved in
`*_angle_rejected_reason` / `angle_rejections`. Landmarks themselves are never changed.

A short segment can also be real foreshortening, for example an overhead camera looking down a forearm that
points at the pool floor during the catch. Rejecting those frames is still correct,
because a 2D angle from a nearly zero-length projected segment is not meaningful.

Limitation: this check only catches *shortened* arms. It cannot tell whether a
full-length arm has its wrist on the wrong side of the elbow. With one camera, a folded arm
during a high-elbow recovery and a mislabelled wrist can look identical.

### Measurement honesty

- **2D projected angle** (`*_angle_2d_projected_deg`): the angle in the image plane,
  computed in the original video's pixel coordinates. Normalized coordinates are
  scaled by width and height first, so a 16:9 frame does not distort the angle.
  It depends on camera angle: an arm bent toward the camera can look straight.
- **3D model estimate** (`*_angle_3d_model_estimate_deg`): computed from MediaPipe's
  3D "world" landmarks, whose depth is the model's guess. This is experimental and is
  **not** an anatomical joint angle.
- Nothing is interpolated or smoothed. If a landmark is below threshold, its angle
  is left empty.

### Preprocessing

The steps run in this order: crop → rotate → resize → CLAHE contrast. The crop, rotation, and resize are combined into one transform. Its inverse maps every landmark back to the original video's pixels, so the overlay and measurements always use the original frame (see `backend/swimiq/vision/preprocess.py`, tested in `backend/tests/test_preprocess.py`).

Rotating can help because MediaPipe's detector was mostly trained on upright people, while swimmers are horizontal. Upscaling helps when the swimmer is small in the frame. CLAHE (contrast-limited adaptive histogram equalization) can help with low-contrast or hazy underwater footage. Use `sweep` to measure which settings help your footage rather than assuming.

### Tests

```bash
cd backend && pytest -q
```

### Known challenges to evaluate with real footage

Splashing and bubbles, surface reflections, the far arm hidden behind the body in side views,
limbs crossing the waterline (above-water and underwater views break up), and motion blur.

## Configuration

Copy `.env.example` to `.env` (gitignored). `GEMINI_API_KEY` is only needed from Phase 2.
