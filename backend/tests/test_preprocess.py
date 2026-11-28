import cv2
import numpy as np
import pytest

from swimiq.vision.preprocess import PreprocessConfig, apply_affine, prepare_frame


def marker_frame(w=640, h=360, pt=(500, 100)):
    img = np.zeros((h, w, 3), np.uint8)
    img[pt[1], pt[0]] = 255  # single bright pixel at pt
    return img


def locate(img):
    ys, xs = np.nonzero(img[:, :, 0])
    return xs[0] + 0.5, ys[0] + 0.5  # continuous centre of the pixel


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
@pytest.mark.parametrize("crop", [None, (300, 50, 300, 200)])
def test_forward_matches_pixels(rot, crop):
    pt = (500, 100)
    pf = prepare_frame(marker_frame(pt=pt), PreprocessConfig(crop=crop, rotate=rot))
    expected = apply_affine(pf.forward, pt[0] + 0.5, pt[1] + 0.5)
    assert locate(pf.image) == pytest.approx(expected)


@pytest.mark.parametrize("rot", [0, 90, 180, 270])
def test_round_trip_through_normalized(rot):
    cfg = PreprocessConfig(crop=(100, 20, 500, 300), rotate=rot, target_long_side=1000, clahe=True)
    pf = prepare_frame(marker_frame(), cfg)
    orig = (321.7, 88.2)
    px, py = apply_affine(pf.forward, *orig)
    w, h = pf.size
    back = pf.processed_norm_to_original_px(px / w, py / h)
    assert back == pytest.approx(orig)


def test_rotation_output_shape():
    pf = prepare_frame(marker_frame(640, 360), PreprocessConfig(rotate=90))
    assert pf.size == (360, 640)


def test_resize_long_side():
    pf = prepare_frame(marker_frame(640, 360), PreprocessConfig(target_long_side=1280))
    assert pf.size == (1280, 720)


def test_clahe_does_not_move_geometry():
    pf = prepare_frame(marker_frame(), PreprocessConfig(clahe=True))
    assert np.allclose(pf.forward, np.eye(3))


def test_invalid_config():
    with pytest.raises(ValueError):
        PreprocessConfig(rotate=45)
    with pytest.raises(ValueError):
        prepare_frame(marker_frame(), PreprocessConfig(crop=(5000, 5000, 10, 10)))
