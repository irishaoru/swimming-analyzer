"""Pure geometry helpers for pose measurements.

IMPORTANT terminology used throughout SwimIQ:

* **2D projected angle** – the angle measured in the *image plane* between the
  projected segments (e.g. shoulder->elbow and wrist->elbow). It depends on
  camera viewpoint. An arm bent 90 degrees pointing toward the camera can
  appear almost straight in 2D. This is what we can measure robustly from a
  single camera.
* **Anatomical joint angle** – the true 3D angle between body segments. It
  cannot be recovered from one 2D view. MediaPipe's "world landmarks" give a
  *model-estimated* 3D pose, but its depth is a learned guess, especially
  unreliable underwater, so we label it as an estimate and never present it as
  the anatomical angle.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

Point = Sequence[float]


def normalized_to_pixels(x_norm: float, y_norm: float, width: int, height: int) -> tuple[float, float]:
    """Convert MediaPipe normalized image coordinates to pixel coordinates.

    Normalized x is scaled by image *width* and y by image *height*. Because
    width != height for most video, computing angles directly on normalized
    coordinates would distort them (a 16:9 frame stretches x by 1.78x).
    """
    return x_norm * width, y_norm * height


def angle_at_vertex(a: Point, vertex: Point, c: Point) -> Optional[float]:
    """Angle ABC (degrees, 0..180) at ``vertex`` formed by points a and c.

    Works for 2D or 3D points. Returns None if either segment has ~zero length
    (angle undefined), rather than inventing a value.
    """
    if len(a) != len(vertex) or len(c) != len(vertex):
        raise ValueError("points must have the same dimensionality")
    v1 = [ai - bi for ai, bi in zip(a, vertex)]
    v2 = [ci - bi for ci, bi in zip(c, vertex)]
    n1 = math.sqrt(sum(x * x for x in v1))
    n2 = math.sqrt(sum(x * x for x in v2))
    if n1 < 1e-9 or n2 < 1e-9:
        return None
    cos_theta = sum(x * y for x, y in zip(v1, v2)) / (n1 * n2)
    cos_theta = max(-1.0, min(1.0, cos_theta))  # guard float error
    return math.degrees(math.acos(cos_theta))


def projected_angle_from_normalized(
    a: tuple[float, float],
    vertex: tuple[float, float],
    c: tuple[float, float],
    width: int,
    height: int,
) -> Optional[float]:
    """2D projected angle from normalized coords, corrected for aspect ratio."""
    pa = normalized_to_pixels(*a, width, height)
    pb = normalized_to_pixels(*vertex, width, height)
    pc = normalized_to_pixels(*c, width, height)
    return angle_at_vertex(pa, pb, pc)
