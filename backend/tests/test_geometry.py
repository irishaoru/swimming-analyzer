import math

import pytest

from swimiq.vision.geometry import angle_at_vertex, projected_angle_from_normalized


def test_right_angle():
    assert angle_at_vertex((1, 0), (0, 0), (0, 1)) == pytest.approx(90)


def test_straight_and_folded():
    assert angle_at_vertex((-1, 0), (0, 0), (1, 0)) == pytest.approx(180)
    assert angle_at_vertex((1, 0), (0, 0), (2, 0)) == pytest.approx(0)


def test_3d():
    assert angle_at_vertex((1, 0, 0), (0, 0, 0), (0, 0, 1)) == pytest.approx(90)


def test_degenerate_segment_returns_none():
    assert angle_at_vertex((0, 0), (0, 0), (1, 1)) is None


def test_aspect_ratio_matters():
    # In a 1920x1080 frame, normalized (0.1,0) and (0,0.1) are NOT perpendicular-equal
    # lengths, but they ARE perpendicular; a 45-degree pixel line is not 45 in normalized.
    w, h = 1920, 1080
    # pixel points: vertex (0,0), a=(100,0), c=(100,100) -> 45 deg in pixels
    a = (100 / w, 0.0)
    c = (100 / w, 100 / h)
    assert projected_angle_from_normalized(a, (0, 0), c, w, h) == pytest.approx(45)
    naive = angle_at_vertex(a, (0, 0), c)
    assert abs(naive - 45) > 10  # computing on raw normalized coords is wrong


def test_mismatched_dims():
    with pytest.raises(ValueError):
        angle_at_vertex((0, 0), (0, 0, 0), (1, 1))
