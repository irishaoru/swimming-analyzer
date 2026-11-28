"""Segment-length plausibility check: rejects collapsed arms, never invents data."""
import pytest

from swimiq.vision.plausibility import PlausibilityConfig, apply_segment_check, torso_length
from swimiq.vision.pose import ANGLES, KEY_LANDMARKS, FrameResult, LandmarkObs


def make_frame(i, upper=100.0, fore=90.0, torso=200.0, scale=1.0, vis=0.9, torso_ok=True):
    """Swimmer seen from above: shoulders at y=0, hips at y=torso; left arm reaches up."""
    pos = {
        "left_shoulder": (0, 0), "right_shoulder": (80, 0),
        "left_hip": (0, torso), "right_hip": (80, torso),
        "left_elbow": (0, -upper), "left_wrist": (fore, -upper),  # 90-degree bend
        "right_elbow": (80, -100), "right_wrist": (80, -190),
        "nose": (40, -20), "left_ear": (30, -20), "right_ear": (50, -20),
    }
    lms = [LandmarkObs(k, 0, 0, 0, 0.0, 0.0, False) for k in range(33)]
    for name, (x, y) in pos.items():
        ok = vis >= 0.5 and (torso_ok or "hip" not in name)
        lms[KEY_LANDMARKS[name]] = LandmarkObs(KEY_LANDMARKS[name], x * scale, y * scale, 0, vis, 0.99, ok)
    r = FrameResult(i, i * 33, True, lms, None, 1.0, True,
                    {n: 90.0 for n in ANGLES}, {n: None for n in ANGLES})
    for name in ANGLES:  # only frames whose 3 arm landmarks are reliable carry an angle
        a, v, c = ANGLES[name]
        if not all(r.key(n).reliable for n in (a, v, c)):
            r.angles_2d_projected[name] = None
    return r


def clip(n=20, **bad):
    frames = [make_frame(i) for i in range(n)]
    if bad:
        frames[5] = make_frame(5, **bad)
    return frames


def test_normal_clip_keeps_all_angles():
    frames = clip()
    rep = apply_segment_check(frames, PlausibilityConfig())
    assert rep["rejected_angles"] == {"left_elbow": 0, "right_elbow": 0}
    assert all(f.angles_2d_projected["left_elbow"] == 90.0 for f in frames)


def test_collapsed_upper_arm_rejected():
    frames = clip(upper=20)
    rep = apply_segment_check(frames, PlausibilityConfig())
    assert frames[5].angles_2d_projected["left_elbow"] is None
    assert frames[5].rejections["left_elbow"] == "upper_arm_too_short"
    assert frames[5].angles_2d_projected["right_elbow"] == 90.0  # other arm untouched
    assert rep["rejected_angles"]["left_elbow"] == 1


def test_collapsed_forearm_rejected():
    frames = clip(fore=10)
    apply_segment_check(frames, PlausibilityConfig())
    assert frames[5].rejections["left_elbow"] == "forearm_too_short"


def test_landmarks_never_modified():
    frames = clip(upper=20)
    before = [(l.x_px, l.y_px, l.reliable) for l in frames[5].landmarks]
    apply_segment_check(frames, PlausibilityConfig())
    assert [(l.x_px, l.y_px, l.reliable) for l in frames[5].landmarks] == before


def test_swimmer_farther_from_camera_not_rejected():
    # Whole body half size: torso normalisation means this is NOT a collapsed arm.
    frames = clip(scale=0.5)
    apply_segment_check(frames, PlausibilityConfig())
    assert frames[5].angles_2d_projected["left_elbow"] == 90.0


def test_falls_back_to_pixels_without_torso():
    frames = clip()
    frames[5] = make_frame(5, upper=20, torso_ok=False)
    assert torso_length(frames[5]) is None
    apply_segment_check(frames, PlausibilityConfig())
    assert frames[5].rejections["left_elbow"] == "upper_arm_too_short"


def test_disabled():
    frames = clip(upper=20)
    rep = apply_segment_check(frames, PlausibilityConfig(min_segment_ratio=0))
    assert not rep["enabled"]
    assert frames[5].angles_2d_projected["left_elbow"] == 90.0


def test_too_few_samples_skips_instead_of_guessing():
    frames = [make_frame(i) for i in range(3)] + [make_frame(3, upper=20)]  # 8 samples < 10
    rep = apply_segment_check(frames, PlausibilityConfig())
    assert all(not f.rejections for f in frames)
    assert rep["typical_length"]["upper_arm"]["px"] is None
