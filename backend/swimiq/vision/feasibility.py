"""Phase 1 feasibility experiment: can MediaPipe track a swimmer reliably?

Usage (from the backend/ directory):

    python -m swimiq.vision.feasibility analyze path/to/swim.mp4 --out out/run1
    python -m swimiq.vision.feasibility sweep   path/to/swim.mp4 --out out/sweep

`analyze` processes the video with one preprocessing configuration and writes:
    annotated.mp4      skeleton overlay + 2D projected elbow angles
    measurements.csv   one row per processed frame (flat)
    measurements.json  same data, nested (for the future API/frontend)
    summary.json       config + reliability statistics

`sweep` samples frames and compares several preprocessing configurations
(rotation, upscaling, contrast) to find what tracks best on this footage.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .pose import (
    ANGLES,
    KEY_LANDMARKS,
    POSE_CONNECTIONS,
    FrameResult,
    PoseEstimator,
    Thresholds,
    ensure_model,
)
from .plausibility import PlausibilityConfig, apply_segment_check
from .preprocess import PreprocessConfig, prepare_frame

GREEN, RED, GREY, WHITE, YELLOW = (80, 220, 80), (60, 60, 230), (150, 150, 150), (255, 255, 255), (0, 220, 255)
ORANGE = (0, 140, 255)


# --------------------------------------------------------------------------- video I/O
def iter_frames(path: Path, stride: int = 1, max_seconds: Optional[float] = None
                ) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (frame_index, timestamp_ms, frame_bgr).

    Timestamps are derived from frame index / FPS so they are strictly
    increasing (required by MediaPipe VIDEO mode). For variable-frame-rate
    phone video this is an approximation of the container timestamps.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            ts = int(round(idx * 1000.0 / fps))
            if max_seconds is not None and ts > max_seconds * 1000:
                break
            if idx % stride == 0:
                yield idx, ts, frame
            idx += 1
    finally:
        cap.release()


def video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {path}")
    info = {
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": cap.get(cv2.CAP_PROP_FPS) or 30.0,
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    cap.release()
    return info


# --------------------------------------------------------------------------- drawing
def draw_overlay(frame: np.ndarray, r: FrameResult, cfg: PreprocessConfig, th: Thresholds) -> np.ndarray:
    out = frame.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(w, h) / 720)
    thick = max(1, int(round(2 * scale)))

    if cfg.crop:
        x, y, cw, ch = cfg.crop
        cv2.rectangle(out, (x, y), (x + cw, y + ch), YELLOW, 1)

    if r.pose_detected:
        pts = [(int(round(l.x_px)), int(round(l.y_px))) for l in r.landmarks]
        rejected_pairs = set()
        for name in r.rejections:
            ia, iv, ic = (KEY_LANDMARKS[n] for n in ANGLES[name])
            rejected_pairs |= {frozenset((ia, iv)), frozenset((iv, ic))}
        for a, b in POSE_CONNECTIONS:
            ok = r.landmarks[a].reliable and r.landmarks[b].reliable
            if frozenset((a, b)) in rejected_pairs:
                # Model was confident but the arm failed the plausibility check.
                cv2.line(out, pts[a], pts[b], ORANGE, thick, cv2.LINE_AA)
                continue
            # Unreliable segments are drawn thin/grey so viewers can see what the
            # model guessed without mistaking it for a trusted measurement.
            cv2.line(out, pts[a], pts[b], GREEN if ok else GREY, thick if ok else 1, cv2.LINE_AA)
        for i, l in enumerate(r.landmarks):
            if i in KEY_LANDMARKS.values() or i < 11:
                cv2.circle(out, pts[i], int(4 * scale), GREEN if l.reliable else RED, -1, cv2.LINE_AA)
        for name, angle in r.angles_2d_projected.items():
            if angle is None:
                continue
            p = pts[KEY_LANDMARKS[ANGLES[name][1]]]
            cv2.putText(out, f"{angle:.0f}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7 * scale, WHITE, thick + 1, cv2.LINE_AA)
            cv2.putText(out, f"{angle:.0f}", (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7 * scale, (0, 0, 0), thick, cv2.LINE_AA)

    def fmt(name):
        if name in r.rejections:
            return "rejected (arm collapsed)"
        a = r.angles_2d_projected[name]
        return "--" if a is None else f"{a:.0f} deg"

    status = ("RELIABLE" if r.frame_reliable else "low confidence") if r.pose_detected else "NO POSE"
    lines = [
        f"t={r.timestamp_ms / 1000:.2f}s  frame {r.frame_index}  [{status}]  key lm ok {r.reliable_key_fraction:.0%}",
        "elbow (2D projected, not anatomical)",
        f"  L {fmt('left_elbow')}   R {fmt('right_elbow')}",
    ]
    y0 = int(28 * scale)
    for i, text in enumerate(lines):
        y = y0 + i * int(26 * scale)
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
        cv2.putText(out, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, WHITE, thick, cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- serialisation
def frame_to_row(r: FrameResult) -> dict:
    row = {
        "frame_index": r.frame_index,
        "timestamp_ms": r.timestamp_ms,
        "pose_detected": int(r.pose_detected),
        "frame_reliable": int(r.frame_reliable),
        "reliable_key_fraction": round(r.reliable_key_fraction, 3),
    }
    for name in ANGLES:
        a2 = r.angles_2d_projected[name]
        a3 = r.angles_3d_model_estimate[name]
        row[f"{name}_angle_2d_projected_deg"] = "" if a2 is None else round(a2, 2)
        row[f"{name}_angle_3d_model_estimate_deg"] = "" if a3 is None else round(a3, 2)
        row[f"{name}_angle_rejected_reason"] = r.rejections.get(name, "")
    for name, i in KEY_LANDMARKS.items():
        lm = r.landmarks[i] if r.pose_detected else None
        row[f"{name}_x_px"] = "" if lm is None else round(lm.x_px, 2)
        row[f"{name}_y_px"] = "" if lm is None else round(lm.y_px, 2)
        row[f"{name}_visibility"] = "" if lm is None or lm.visibility is None else round(lm.visibility, 4)
        row[f"{name}_presence"] = "" if lm is None or lm.presence is None else round(lm.presence, 4)
        row[f"{name}_reliable"] = "" if lm is None else int(lm.reliable)
    return row


def frame_to_json(r: FrameResult) -> dict:
    return {
        "frame_index": r.frame_index,
        "timestamp_ms": r.timestamp_ms,
        "pose_detected": r.pose_detected,
        "frame_reliable": r.frame_reliable,
        "reliable_key_fraction": round(r.reliable_key_fraction, 4),
        "angles_2d_projected_deg": {k: None if v is None else round(v, 2) for k, v in r.angles_2d_projected.items()},
        "angles_3d_model_estimate_deg": {k: None if v is None else round(v, 2)
                                         for k, v in r.angles_3d_model_estimate.items()},
        "angle_rejections": dict(r.rejections),
        "landmarks": {
            name: None if not r.pose_detected else {
                "x_px": round(r.landmarks[i].x_px, 2),
                "y_px": round(r.landmarks[i].y_px, 2),
                "visibility": r.landmarks[i].visibility,
                "presence": r.landmarks[i].presence,
                "reliable": r.landmarks[i].reliable,
            }
            for name, i in KEY_LANDMARKS.items()
        },
    }


def summarize(results: list[FrameResult]) -> dict:
    n = len(results)

    def pct(k: int) -> float:
        return round(100.0 * k / n, 1) if n else 0.0

    detected = [r for r in results if r.pose_detected]
    per_lm = {name: pct(sum(1 for r in detected if r.landmarks[i].reliable)) for name, i in KEY_LANDMARKS.items()}
    angles = {}
    for name in ANGLES:
        vals = [r.angles_2d_projected[name] for r in results if r.angles_2d_projected[name] is not None]
        angles[name] = {
            "frames_with_angle_pct": pct(len(vals)),
            "min_deg": round(min(vals), 1) if vals else None,
            "median_deg": round(float(np.median(vals)), 1) if vals else None,
            "max_deg": round(max(vals), 1) if vals else None,
        }
    either_elbow = sum(1 for r in results if any(v is not None for v in r.angles_2d_projected.values()))
    return {
        "frames_processed": n,
        "pose_detected_pct": pct(len(detected)),
        "reliable_frames_pct": pct(sum(r.frame_reliable for r in results)),
        "either_elbow_angle_pct": pct(either_elbow),
        "landmark_reliable_pct_of_all_frames": per_lm,
        "elbow_angle_2d_projected": angles,
    }


# --------------------------------------------------------------------------- commands
def run_analyze(args) -> dict:
    video = Path(args.video)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    info = video_info(video)
    cfg = PreprocessConfig(crop=args.crop, rotate=args.rotate, target_long_side=args.long_side, clahe=args.clahe)
    th = thresholds_from_args(args)
    model = ensure_model(args.model)
    pcfg = PlausibilityConfig(min_segment_ratio=args.min_segment_ratio)

    # Pass 1: pose estimation on every frame.
    results: list[FrameResult] = []
    with PoseEstimator(model, th, video_mode=True) as est:
        for idx, ts, frame in iter_frames(video, args.stride, args.max_seconds):
            results.append(est.process(prepare_frame(frame, cfg), idx, ts))
            if len(results) % 100 == 0:
                print(f"  processed {len(results)} frames (t={ts / 1000:.1f}s)", file=sys.stderr)

    # Plausibility needs the whole clip to learn the swimmer's typical arm lengths.
    plaus_report = apply_segment_check(results, pcfg)

    # Pass 2: draw the overlay (re-reads frames; no inference).
    out_fps = info["fps"] / args.stride
    writer = cv2.VideoWriter(str(out_dir / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                             out_fps, (info["width"], info["height"]))
    for r, (idx, _, frame) in zip(results, iter_frames(video, args.stride, args.max_seconds)):
        assert r.frame_index == idx
        writer.write(draw_overlay(frame, r, cfg, th))
    writer.release()

    rows = [frame_to_row(r) for r in results]
    if rows:
        with open(out_dir / "measurements.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
    (out_dir / "measurements.json").write_text(json.dumps([frame_to_json(r) for r in results], indent=1))

    summary = {
        "video": str(video),
        "video_info": info,
        "model": args.model,
        "preprocess": {**asdict(cfg), "label": cfg.label()},
        "thresholds": asdict(th),
        "plausibility": plaus_report,
        "stride": args.stride,
        "notes": [
            "Elbow angles are 2D projections in the image plane of the ORIGINAL video "
            "(aspect ratio corrected); they are not anatomical joint angles.",
            "3D 'model estimate' angles come from MediaPipe world landmarks, whose depth is "
            "learned and unvalidated for swimming; treat as experimental.",
            "No landmarks or angles are interpolated; empty values mean the data did not pass thresholds.",
            "Elbow angles are also rejected when the upper arm or forearm looks much shorter than the "
            "swimmer's typical length in this clip (collapsed arm or strong foreshortening); see "
            "*_angle_rejected_reason.",
        ],
        **summarize(results),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print_summary(summary)
    print(f"\nOutputs written to {out_dir.resolve()}")
    return summary


def run_sweep(args) -> list[dict]:
    """Compare preprocessing configurations on sampled frames (IMAGE mode, no tracking)."""
    video = Path(args.video)
    th = thresholds_from_args(args)
    model = ensure_model(args.model)
    base = PreprocessConfig(crop=args.crop)
    configs = [replace(base, rotate=rot, target_long_side=ls, clahe=cl)
               for rot in (0, 90, 270, 180)
               for ls in (None, 1280)
               for cl in (False, True)]
    frames = list(iter_frames(video, args.sample_every, args.max_seconds))
    print(f"Sweeping {len(configs)} configs over {len(frames)} sampled frames...", file=sys.stderr)

    report = []
    with PoseEstimator(model, th, video_mode=False) as est:
        for cfg in configs:
            res = [est.process(prepare_frame(f, cfg), i, ts) for i, ts, f in frames]
            apply_segment_check(res, PlausibilityConfig(min_segment_ratio=args.min_segment_ratio))
            s = summarize(res)
            report.append({"config": cfg.label(), "rotate": cfg.rotate, "long_side": cfg.target_long_side,
                           "clahe": cfg.clahe, **{k: s[k] for k in
                           ("pose_detected_pct", "reliable_frames_pct", "either_elbow_angle_pct")}})
    report.sort(key=lambda r: (r["reliable_frames_pct"], r["either_elbow_angle_pct"]), reverse=True)

    print(f"\n{'config':<28}{'pose%':>8}{'reliable%':>11}{'elbow%':>9}")
    for r in report:
        print(f"{r['config']:<28}{r['pose_detected_pct']:>8}{r['reliable_frames_pct']:>11}"
              f"{r['either_elbow_angle_pct']:>9}")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sweep.json").write_text(json.dumps({"thresholds": asdict(th), "frames_sampled": len(frames),
                                                    "results": report}, indent=2))
    best = report[0]
    print(f"\nBest: {best['config']}  -> try: analyze --rotate {best['rotate']}"
          + (f" --long-side {best['long_side']}" if best["long_side"] else "")
          + (" --clahe" if best["clahe"] else ""))
    return report


def print_summary(s: dict) -> None:
    print("\n=== Pose tracking feasibility ===")
    print(f"frames processed            {s['frames_processed']}")
    print(f"pose detected               {s['pose_detected_pct']}%")
    print(f"reliable frames             {s['reliable_frames_pct']}%   "
          f"(>= {s['thresholds']['min_key_fraction']:.0%} of key landmarks pass thresholds)")
    print(f"frames with >=1 elbow angle {s['either_elbow_angle_pct']}%   (after plausibility check)")
    p = s.get("plausibility", {})
    if p.get("enabled"):
        rej = p.get("rejected_angles", {})
        print(f"elbow angles rejected as collapsed/foreshortened: "
              + ", ".join(f"{k} {v}" for k, v in rej.items()))
    print("per-landmark reliable %:")
    for k, v in s["landmark_reliable_pct_of_all_frames"].items():
        print(f"  {k:<16}{v:>6}%")


# --------------------------------------------------------------------------- CLI
def thresholds_from_args(a) -> Thresholds:
    return Thresholds(
        min_detection_confidence=a.det_conf,
        min_presence_confidence=a.presence_conf,
        min_tracking_confidence=a.track_conf,
        min_visibility=a.min_visibility,
        min_landmark_presence=a.min_landmark_presence,
        min_key_fraction=a.min_key_fraction,
    )


def _crop(s: str) -> tuple[int, int, int, int]:
    parts = [int(p) for p in s.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("crop must be x,y,w,h")
    return tuple(parts)  # type: ignore[return-value]


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("video", help="input MP4")
    common.add_argument("--model", choices=["lite", "full", "heavy"], default="heavy")
    common.add_argument("--crop", type=_crop, help="ROI in original pixels: x,y,w,h")
    common.add_argument("--max-seconds", type=float, help="only process the first N seconds")
    g = common.add_argument_group("thresholds")
    g.add_argument("--det-conf", type=float, default=0.5, help="MediaPipe min pose detection confidence")
    g.add_argument("--presence-conf", type=float, default=0.5, help="MediaPipe min pose presence confidence")
    g.add_argument("--track-conf", type=float, default=0.5, help="MediaPipe min tracking confidence")
    g.add_argument("--min-visibility", type=float, default=0.5, help="per-landmark visibility gate")
    g.add_argument("--min-landmark-presence", type=float, default=0.5, help="per-landmark presence gate")
    g.add_argument("--min-key-fraction", type=float, default=0.6,
                   help="fraction of key landmarks that must pass for a frame to count as reliable")
    g.add_argument("--min-segment-ratio", type=float, default=0.4,
                   help="reject an elbow angle if upper arm or forearm is shorter than this fraction "
                        "of its typical length in the clip (0 disables)")

    p = argparse.ArgumentParser(description="SwimIQ Phase 1: MediaPipe pose feasibility on swim video")
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze", parents=[common], help="annotate a video and export measurements")
    a.add_argument("--out", default="out/analyze")
    a.add_argument("--rotate", type=int, choices=[0, 90, 180, 270], default=0,
                   help="rotate clockwise before pose estimation (landmarks mapped back)")
    a.add_argument("--long-side", type=int, help="resize so the longer side is this many px")
    a.add_argument("--clahe", action="store_true", help="apply CLAHE contrast enhancement")
    a.add_argument("--stride", type=int, default=1, help="process every Nth frame")
    s = sub.add_parser("sweep", parents=[common], help="compare preprocessing configs on sampled frames")
    s.add_argument("--out", help="optional directory for sweep.json")
    s.add_argument("--sample-every", type=int, default=10, help="sample every Nth frame")
    return p


def main(argv: Optional[list[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "analyze":
        run_analyze(args)
    else:
        run_sweep(args)


if __name__ == "__main__":
    main()
