"""Video I/O: frame iteration, overlay drawing, and H.264 export for phones."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from .pose import POSE_CONNECTIONS, FrameResult

GREEN, GREY, RED, WHITE, ORANGE = (80, 220, 80), (150, 150, 150), (60, 60, 230), (255, 255, 255), (0, 140, 255)


class VideoError(ValueError):
    pass


def open_video(path: Path) -> cv2.VideoCapture:
    # A single decoder thread keeps the number of full-size frames buffered small.
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        cap.release()
        raise VideoError("Could not open the video file. Is it an MP4/MOV video?")
    return cap


def video_info(path: Path) -> dict:
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()  # read one frame: dimensions after auto-rotation
    cap.release()
    if not ok:
        raise VideoError("The video has no readable frames.")
    h, w = frame.shape[:2]
    return {"width": w, "height": h, "fps": round(fps, 3), "frame_count": count,
            "duration_ms": int(count * 1000 / fps) if fps else None}


def iter_frames(path: Path, stride: int = 1, max_seconds: Optional[float] = None
                ) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield (frame_index, timestamp_ms, frame_bgr) for every ``stride``-th frame.

    Timestamps come from frame index / FPS so they're strictly increasing (required
    by MediaPipe VIDEO mode); for variable-frame-rate phone video this is an approximation.
    """
    cap = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx = 0
    try:
        while cap.grab():
            ts = int(round(idx * 1000.0 / fps))
            if max_seconds is not None and ts > max_seconds * 1000:
                break
            if idx % stride == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield idx, ts, frame
            idx += 1
    finally:
        cap.release()


def draw_pose(img: np.ndarray, f: FrameResult, highlight: dict[str, Optional[float]],
              joint_positions: dict[str, Optional[tuple[float, float]]], hud: list[str],
              *, size: tuple[int, int]) -> np.ndarray:
    """Skeleton (green = trusted, grey = below threshold), joint angle labels, and HUD text."""
    source_h, source_w = img.shape[:2]
    out = (img.copy() if size == (source_w, source_h)
           else cv2.resize(img, size, interpolation=cv2.INTER_AREA))
    h, w = out.shape[:2]
    sx, sy = w / source_w, h / source_h
    scale = max(0.6, min(w, h) / 720)
    thick = max(1, int(round(2 * scale)))
    if f.pose_detected:
        pts = [(round(l.x_px * sx), round(l.y_px * sy)) for l in f.landmarks]
        for a, b in POSE_CONNECTIONS:
            if a < 11 or b < 11:
                continue  # skip face mesh lines; they add clutter for lifting
            ok = f.landmarks[a].reliable and f.landmarks[b].reliable
            cv2.line(out, pts[a], pts[b], GREEN if ok else GREY, thick if ok else 1, cv2.LINE_AA)
        for i in range(11, 33):
            cv2.circle(out, pts[i], int(4 * scale), GREEN if f.landmarks[i].reliable else RED, -1, cv2.LINE_AA)
    for name, angle in highlight.items():
        pos = joint_positions.get(name)
        if angle is None or pos is None:
            continue
        p = (round(pos[0] * sx) + 10, round(pos[1] * sy) - 10)
        _text(out, f"{angle:.0f}", p, 0.8 * scale, thick)
    for i, line in enumerate(hud):
        _text(out, line, (12, int(30 * scale) + i * int(30 * scale)), 0.7 * scale, thick)
    return out


def _text(img, text, org, size, thick):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size, WHITE, thick, cv2.LINE_AA)


class VideoWriter:
    """Writes frames with OpenCV, then re-encodes to H.264 so iOS/Android/browsers can play it."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]):
        self.path = path
        self.raw = path.with_suffix(".raw.mp4")
        self._w = cv2.VideoWriter(str(self.raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        self._w.write(frame)

    def close(self) -> Path:
        self._w.release()
        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-threads", "1", "-i", str(self.raw),
                            "-filter_threads", "1", "-vf", "setsar=1", "-c:v", "libx264",
                            "-threads", "1", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                            "-crf", "26", "-movflags", "+faststart", str(self.path)], check=True)
            self.raw.unlink(missing_ok=True)
        except Exception:
            # Fall back to the mp4v file (plays on desktop, maybe not on phones).
            self.raw.replace(self.path)
        return self.path
