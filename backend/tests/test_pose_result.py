"""build_frame_result with fake MediaPipe output: thresholds gate angles, no fabrication."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from swimiq.vision.pose import KEY_LANDMARKS, Thresholds, build_frame_result
from swimiq.vision.preprocess import PreprocessConfig, prepare_frame


def fake_result(vis=0.9, overrides=None):
    lms = [NS(x=0.5, y=0.5, z=0.0, visibility=vis, presence=0.99) for _ in range(33)]
    # left arm: shoulder (0.2,0.2), elbow (0.4,0.2), wrist (0.4,0.6) in a 2:1 frame
    lms[11] = NS(x=0.2, y=0.2, z=0, visibility=vis, presence=0.99)
    lms[13] = NS(x=0.4, y=0.2, z=0, visibility=vis, presence=0.99)
    lms[15] = NS(x=0.4, y=0.6, z=0, visibility=vis, presence=0.99)
    for i, v in (overrides or {}).items():
        lms[i] = NS(**{**vars(lms[i]), "visibility": v})
    world = [NS(x=0.0, y=0.0, z=0.0) for _ in range(33)]
    world[11], world[13], world[15] = NS(x=0, y=0, z=0), NS(x=1, y=0, z=0), NS(x=1, y=1, z=0)
    return NS(pose_landmarks=[lms], pose_world_landmarks=[world])


def prepared(w=200, h=100):
    return prepare_frame(np.zeros((h, w, 3), np.uint8), PreprocessConfig())


def test_angle_in_pixel_space():
    r = build_frame_result(fake_result(), prepared(), 0, 0, Thresholds())
    assert r.angles_2d_projected["left_elbow"] == pytest.approx(90)
    assert r.angles_3d_model_estimate["left_elbow"] == pytest.approx(90)
    assert r.landmarks[13].x_px == pytest.approx(80)
    assert r.frame_reliable


def test_low_visibility_wrist_blocks_angle():
    r = build_frame_result(fake_result(overrides={15: 0.2}), prepared(), 0, 0, Thresholds())
    assert r.angles_2d_projected["left_elbow"] is None
    assert r.angles_3d_model_estimate["left_elbow"] is None
    assert not r.landmarks[15].reliable


def test_threshold_is_configurable():
    r = build_frame_result(fake_result(vis=0.4), prepared(), 0, 0, Thresholds(min_visibility=0.3))
    assert r.angles_2d_projected["left_elbow"] is not None
    r = build_frame_result(fake_result(vis=0.4), prepared(), 0, 0, Thresholds(min_visibility=0.5))
    assert r.angles_2d_projected["left_elbow"] is None
    assert r.reliable_key_fraction == 0 and not r.frame_reliable


def test_no_pose():
    r = build_frame_result(NS(pose_landmarks=[], pose_world_landmarks=[]), prepared(), 3, 100, Thresholds())
    assert not r.pose_detected and r.landmarks == []
    assert all(v is None for v in r.angles_2d_projected.values())
