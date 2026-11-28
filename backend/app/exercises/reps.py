"""Rep segmentation from a joint-angle time series.

A rep is an excursion of the driving angle away from its resting position,
detected with hysteresis so jitter near a threshold doesn't create fake reps:

* mode "below" (squat/lunge knee): rest is standing (~170 deg). A rep starts
  when the angle drops below ``start`` and ends when it rises above ``end``.
* mode "above" (shoulder press elbow): rest is the rack position (~80 deg). A rep
  starts when the angle rises above ``start`` and ends when it falls below ``end``.

Missing samples (None) are skipped, never filled in. If tracking is lost for
longer than ``max_gap_ms`` during a rep, the rep is discarded as unmeasurable.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Literal, Optional, Sequence


@dataclass(frozen=True)
class RepConfig:
    mode: Literal["below", "above"]
    start: float  # threshold that begins a rep
    end: float  # threshold that ends it (hysteresis: further toward rest than start)
    min_rep_ms: int = 400  # shorter excursions are treated as noise
    max_gap_ms: int = 500  # longer tracking dropouts invalidate the rep
    required_peak: Optional[float] = None


@dataclass
class Rep:
    start_idx: int  # indices into the series
    peak_idx: int  # deepest point (min for "below", max for "above")
    end_idx: int
    start_ms: int
    peak_ms: int
    end_ms: int
    peak_value: float


def median_smooth(values: Sequence[Optional[float]], window: int = 5) -> list[Optional[float]]:
    """Median of the valid neighbours within +/- window//2. None stays None."""
    half = window // 2
    out: list[Optional[float]] = []
    for i, v in enumerate(values):
        if v is None:
            out.append(None)
            continue
        neigh = [x for x in values[max(0, i - half): i + half + 1] if x is not None]
        out.append(statistics.median(neigh))
    return out


def detect_reps(times_ms: Sequence[int], values: Sequence[Optional[float]], cfg: RepConfig) -> list[Rep]:
    if cfg.mode == "below" and not cfg.end > cfg.start:
        raise ValueError("for mode 'below', end must be greater than start")
    if cfg.mode == "above" and not cfg.end < cfg.start:
        raise ValueError("for mode 'above', end must be less than start")

    def in_rep(v: float) -> bool:
        return v < cfg.start if cfg.mode == "below" else v > cfg.start

    def at_rest(v: float) -> bool:
        return v > cfg.end if cfg.mode == "below" else v < cfg.end

    def deeper(a: float, b: float) -> bool:
        return a < b if cfg.mode == "below" else a > b

    reps: list[Rep] = []
    start: Optional[int] = None
    peak: Optional[int] = None
    last_valid: Optional[int] = None
    seen_rest = False  # require a resting position before the first rep starts

    for i, v in enumerate(values):
        if v is None:
            continue
        if start is not None and last_valid is not None and times_ms[i] - times_ms[last_valid] > cfg.max_gap_ms:
            start = peak = None  # tracking lost mid-rep: discard
            seen_rest = False
        last_valid = i

        if start is None:
            if at_rest(v):
                seen_rest = True
            elif seen_rest and in_rep(v):
                start, peak = i, i
            continue

        if deeper(v, values[peak]):  # type: ignore[arg-type]
            peak = i
        if at_rest(v):
            reached_peak = cfg.required_peak is None or not deeper(cfg.required_peak, values[peak])
            if reached_peak and times_ms[i] - times_ms[start] >= cfg.min_rep_ms:
                reps.append(Rep(start, peak, i, times_ms[start], times_ms[peak], times_ms[i], values[peak]))  # type: ignore[arg-type]
            start = peak = None
    return reps
