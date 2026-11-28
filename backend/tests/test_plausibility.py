"""Segment-length plausibility check: rejects collapsed limbs, never invents data."""
from app.vision.plausibility import JointSample, PlausibilityConfig, filter_collapsed


def clip(n=20, bad=None):
    s = [JointSample(angle=90.0, seg_a=100.0, seg_b=90.0, torso=200.0) for _ in range(n)]
    if bad:
        s[5] = JointSample(angle=10.0, **bad)
    return s


def test_normal_clip_keeps_everything():
    s = clip()
    assert filter_collapsed(s, PlausibilityConfig())["rejected"] == 0
    assert all(x.angle == 90.0 for x in s)


def test_collapsed_segment_rejected_with_reason():
    s = clip(bad=dict(seg_a=20.0, seg_b=90.0, torso=200.0))
    rep = filter_collapsed(s, PlausibilityConfig(), ("thigh", "shin"))
    assert s[5].angle is None and s[5].rejected == "thigh_too_short"
    assert rep["rejected"] == 1


def test_whole_body_farther_away_is_not_collapse():
    s = clip(bad=dict(seg_a=50.0, seg_b=45.0, torso=100.0))  # everything half size
    filter_collapsed(s, PlausibilityConfig())
    assert s[5].angle == 10.0


def test_falls_back_to_pixels_without_torso():
    s = clip(bad=dict(seg_a=100.0, seg_b=10.0, torso=None))
    filter_collapsed(s, PlausibilityConfig(), ("thigh", "shin"))
    assert s[5].rejected == "shin_too_short"


def test_too_few_samples_skips_instead_of_guessing():
    s = clip(n=6, bad=dict(seg_a=20.0, seg_b=90.0, torso=200.0))
    filter_collapsed(s, PlausibilityConfig())
    assert s[5].angle == 10.0


def test_disabled():
    s = clip(bad=dict(seg_a=20.0, seg_b=90.0, torso=200.0))
    assert not filter_collapsed(s, PlausibilityConfig(min_segment_ratio=0))["enabled"]
    assert s[5].angle == 10.0
