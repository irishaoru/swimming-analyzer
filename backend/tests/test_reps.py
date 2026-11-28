import pytest

from app.exercises.reps import RepConfig, detect_reps, median_smooth

CFG = RepConfig("below", start=145, end=160, min_rep_ms=400, max_gap_ms=500)


def series(values, dt=100):
    return [i * dt for i in range(len(values))], values


def test_counts_two_reps_and_finds_bottom():
    t, v = series([175, 170, 150, 120, 90, 120, 150, 165, 175, 140, 100, 80, 110, 150, 170])
    reps = detect_reps(t, v, CFG)
    assert len(reps) == 2
    assert reps[0].peak_value == 90 and reps[1].peak_value == 80


def test_hysteresis_ignores_jitter_near_threshold():
    # Wobbling across the start threshold (145) without returning to rest (160) is ONE rep, not three.
    t, v = series([175, 144, 150, 144, 150, 144, 150, 175])
    assert len(detect_reps(t, v, CFG)) == 1


def test_requires_starting_from_rest():
    t, v = series([120, 100, 120, 170])  # video starts mid-rep: don't count a half rep
    assert detect_reps(t, v, CFG) == []


def test_long_tracking_gap_discards_rep():
    t, v = series([175, 140, 100, None, None, None, None, None, None, None, 140, 170])
    assert detect_reps(t, v, CFG) == []


def test_above_mode_for_press():
    cfg = RepConfig("above", start=130, end=115)
    t, v = series([80, 90, 120, 150, 170, 150, 120, 100, 85])
    reps = detect_reps(t, v, cfg)
    assert len(reps) == 1 and reps[0].peak_value == 170


def test_bad_thresholds_rejected():
    with pytest.raises(ValueError):
        RepConfig("below", start=160, end=145) and detect_reps([0], [1.0], RepConfig("below", 160, 145))


def test_median_smooth_keeps_gaps():
    assert median_smooth([1, None, 3, 100, 5]) == [2, None, 4, 5, 5]  # spike of 100 removed
