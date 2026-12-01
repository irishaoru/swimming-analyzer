"""End-to-end video analysis: pose estimation -> exercise metrics -> annotated video."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .exercises import EXERCISES
from .exercises.base import ExerciseResult
from .exercises.planned import analyze_plan
from .planning import ANGLE_LANDMARKS, ExercisePlan, MAX_EXERCISE_NAME, request_plan
from .vision.plausibility import PlausibilityConfig
from .vision.pose import FrameResult, PoseEstimator, Thresholds, ensure_model
from .vision.preprocess import PreprocessConfig, prepare_frame
from .vision.video import VideoError, VideoWriter, draw_pose, iter_frames, video_info

MAX_SECONDS = 60  # longer uploads are analyzed up to this point
DEFAULT_ANALYSIS_FPS = 10.0
MAX_FRAME_LONG_SIDE = 1280


def analyze_video(video_path: Path, exercise_id: str, out_dir: Path, *, model: str = "full",
                  target_fps: float = DEFAULT_ANALYSIS_FPS, max_seconds: float = MAX_SECONDS,
                  thresholds: Thresholds = Thresholds(),
                  plaus: PlausibilityConfig = PlausibilityConfig(),
                  preprocess: Optional[PreprocessConfig] = None,
                  annotate: bool = True) -> dict:
    exercise_name = exercise_id.strip()
    if not 1 <= len(exercise_name) <= MAX_EXERCISE_NAME:
        raise ValueError("Enter an exercise name of 1–100 characters.")
    canonical_id = "_".join(exercise_name.casefold().split())
    exercise = EXERCISES.get(canonical_id)
    info = video_info(video_path)
    width, height = info["width"], info["height"]
    longest_side = max(width, height)
    if preprocess is None:
        preprocess = PreprocessConfig(
            target_long_side=MAX_FRAME_LONG_SIDE if longest_side > MAX_FRAME_LONG_SIDE else None)
    stride = max(1, round(info["fps"] / target_fps))
    plan = request_plan(exercise_name)

    # Pass 1: pose estimation (VIDEO mode uses temporal tracking between frames).
    frames: list[FrameResult] = []
    with PoseEstimator(ensure_model(model), thresholds, video_mode=True) as est:
        for idx, ts, img in iter_frames(video_path, stride, max_seconds):
            frames.append(est.process(prepare_frame(img, preprocess), idx, ts))
    if not frames:
        raise VideoError("No frames could be read from the video.")

    # Exercise-specific metrics, rep detection and tracking notices.
    if plan:
        result = analyze_plan(frames, plaus, canonical_id if exercise else exercise_name, plan, exercise)
        plan_info = {"source": "openai", **plan.model_dump()}
    elif exercise:
        result = exercise.analyze(frames, plaus)
        plan_info = {"source": "built_in"}
    else:
        fallback = ExercisePlan(joints=list(ANGLE_LANDMARKS), camera_view="side", rep_rule=None)
        result = analyze_plan(frames, plaus, exercise_name, fallback, None)
        result.camera_view = "unknown"
        plan_info = {"source": "measurements_only", "joints": fallback.joints, "rep_rule": None}
    can_count = bool(plan.rep_rule) if plan else exercise is not None
    summary = summarize(result)
    if not can_count:
        summary.update(rep_count=None, clean_reps=None)
        result.notes.append("Rep counting is unavailable for this exercise plan.")

    out: dict = {
        "video": {**info, "analyzed_seconds": round(frames[-1].timestamp_ms / 1000, 2),
                  "processed_fps": round(info["fps"] / stride, 2)},
        **result.to_dict(),
        "summary": summary,
        "exercise_plan": plan_info,
    }
    if annotate:
        out_dir.mkdir(parents=True, exist_ok=True)
        scale = min(1.0, MAX_FRAME_LONG_SIDE / longest_side)
        # H.264 with yuv420p needs even dimensions.
        size = tuple(max(2, round(side * scale / 2) * 2) for side in (width, height))
        render(video_path, frames, result, out_dir / "annotated.mp4", info["fps"] / stride, stride, max_seconds,
               exercise.name if exercise else exercise_name, size=size, can_count=can_count)
    return out


UNASSESSED_REP_FLAGS = {"depth_unavailable", "ascent_tracking_incomplete", "peak_tracking_incomplete"}


def summarize(r: ExerciseResult) -> dict:
    counts: dict[str, int] = {}
    for rep in r.reps:
        for f in rep.flags:
            counts[f.code] = counts.get(f.code, 0) + 1
    return {"rep_count": len(r.reps), "flag_counts": counts,
            "clean_reps": sum(1 for rep in r.reps if not any(
                f.severity == "warning" or f.code in UNASSESSED_REP_FLAGS for f in rep.flags))}


def render(video_path: Path, frames: list[FrameResult], result: ExerciseResult, out_path: Path,
           fps: float, stride: int, max_seconds: Optional[float], title: str, *,
           size: tuple[int, int], can_count: bool = True) -> Path:
    writer = VideoWriter(out_path, fps, size)
    for i, (f, (idx, ts, img)) in enumerate(zip(frames, iter_frames(video_path, stride, max_seconds))):
        done = [rep for rep in result.reps if rep.end_ms <= ts]
        current = next((rep for rep in result.reps if rep.start_ms <= ts < rep.end_ms), None)
        hud = [f"{title}   reps: {len(done)}" if can_count else title]
        shown = current or (done[-1] if done and ts - done[-1].end_ms < 1500 else None)
        if shown:
            notices = [flag.code.replace("_", " ") for flag in shown.flags]
            label = f"rep {shown.index}"
            hud.append(f"{label}: {', '.join(notices)}" if notices else label)
        overlay = result.overlay[i] if i < len(result.overlay) else {}
        writer.write(draw_pose(img, f, {k: v[0] for k, v in overlay.items()},
                               {k: v[1] for k, v in overlay.items()}, hud, size=size))
    return writer.close()
