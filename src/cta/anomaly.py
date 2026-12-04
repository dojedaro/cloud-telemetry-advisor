"""Anomaly detectors and event-level evaluation against labeled windows.

Detectors return a non-negative anomaly score per point. A point is flagged when
its score exceeds the detector's threshold; consecutive flagged points (with
small gaps) are merged into events. Events are what we evaluate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from statsmodels.tsa.seasonal import STL

from .data import STEP_MINUTES, STEPS_PER_DAY

WARMUP = STEPS_PER_DAY  # ignore the first day: rolling baselines need history
MERGE_GAP = 6  # merge flagged runs separated by <= 6 steps (30 min)
MAD_SCALE = 1.4826  # makes MAD comparable to a standard deviation under normality

# Thresholds are fixed a priori (not tuned on the labels); sweep() reports sensitivity.
# rule ("z", x): flag score > x.  rule ("q", x): flag the top (1-x) fraction of scores
# (a per-series alert budget, so methods can be compared at equal alert volume).
METHOD_SPECS: dict[str, tuple[str, tuple[str, float]]] = {
    "mad": ("mad", ("z", 5.0)),
    "stl": ("stl", ("z", 5.0)),
    "iforest": ("iforest", ("q", 0.995)),
    "mad_q995": ("mad", ("q", 0.995)),
    "stl_q995": ("stl", ("q", 0.995)),
}
METHODS = tuple(METHOD_SPECS)
SWEEP_GRIDS = {
    "mad": ("z", [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]),
    "stl": ("z", [3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 15.0]),
    "iforest": ("q", [0.98, 0.99, 0.995, 0.998]),
}


def _mad(x: np.ndarray) -> float:
    return float(np.median(np.abs(x - np.median(x))))


def robust_z_scores(s: pd.Series, window: int = STEPS_PER_DAY) -> np.ndarray:
    """Trailing rolling robust z-score |x - median| / (1.4826 * MAD).

    The baseline uses only the previous `window` points (shifted by one), so a point
    never contributes to its own baseline. A floor on the MAD prevents division by ~0 on
    flat series.
    """
    x = s.to_numpy(dtype=float)
    prev = pd.Series(x).shift(1)
    med = prev.rolling(window, min_periods=window // 4).median().to_numpy()
    mad = prev.rolling(window, min_periods=window // 4).apply(_mad, raw=True).to_numpy()
    floor = max(0.1 * _mad(x), 1e-9)
    scale = MAD_SCALE * np.maximum(mad, floor)
    z = np.abs(x - med) / scale
    return np.nan_to_num(z, nan=0.0)


def stl_scores(s: pd.Series, period: int = STEPS_PER_DAY) -> np.ndarray:
    """Robust z-score of the STL residual (daily seasonality, robust fitting)."""
    x = s.to_numpy(dtype=float)
    if len(x) < 2 * period + 1:
        return robust_z_scores(s)
    # A seasonal smoothing window longer than the number of cycles makes the daily profile a
    # robust average. With statsmodels' default (7) a recurring-free spike is largely absorbed
    # into the seasonal component on two-week series and the residual shows nothing.
    seasonal = 2 * (len(x) // period) + 1
    res = STL(x, period=period, seasonal=seasonal, robust=True).fit()
    r = np.asarray(res.resid)
    med = np.median(r)
    scale = MAD_SCALE * max(_mad(r), 1e-9, 0.01 * np.std(r))
    return np.abs(r - med) / scale


def engineer_features(s: pd.Series) -> pd.DataFrame:
    """Feature table for IsolationForest: level, change, local deviation, time of day."""
    x = s.astype(float)
    f = pd.DataFrame(index=s.index)
    f["value"] = x
    f["diff1"] = x.diff().fillna(0.0)
    f["diff12"] = x.diff(12).fillna(0.0)
    for w in (12, 72):
        roll = x.rolling(w, min_periods=2)
        f[f"dev_mean_{w}"] = (x - roll.mean()).fillna(0.0)
        f[f"std_{w}"] = roll.std().fillna(0.0)
    daily = x.rolling(STEPS_PER_DAY, min_periods=24)
    f["dev_day_median"] = (x - daily.median()).fillna(0.0)
    tod = (s.index.hour * 60 + s.index.minute) / (24 * 60)
    f["tod_sin"] = np.sin(2 * np.pi * tod)
    f["tod_cos"] = np.cos(2 * np.pi * tod)
    return f


def iforest_scores(s: pd.Series, seed: int = 0) -> np.ndarray:
    """IsolationForest anomaly score (higher = more anomalous), fit unsupervised per series."""
    feats = engineer_features(s)
    mu, sd = feats.mean(), feats.std().replace(0, 1.0)
    X = ((feats - mu) / sd).to_numpy()
    model = IsolationForest(n_estimators=200, random_state=seed, n_jobs=1)
    model.fit(X)
    return -model.score_samples(X)


def score(method: str, s: pd.Series) -> np.ndarray:
    if method == "mad":
        return robust_z_scores(s)
    if method == "stl":
        return stl_scores(s)
    if method == "iforest":
        return iforest_scores(s)
    raise ValueError(f"unknown method {method!r}")


def flag_points(scores: np.ndarray, rule: tuple[str, float]) -> np.ndarray:
    """Boolean flags from scores under a rule: ("z", x) absolute cut or ("q", x) quantile cut."""
    kind, x = rule
    sc = np.asarray(scores, dtype=float)
    if kind == "q":
        valid = sc[WARMUP:] if len(sc) > WARMUP else sc
        cut = float(np.quantile(valid, x))
    elif kind == "z":
        cut = float(x)
    else:
        raise ValueError(f"unknown rule kind {kind!r}")
    flags = sc > cut
    flags[:WARMUP] = False
    return flags


@dataclass(frozen=True)
class Event:
    start: pd.Timestamp
    end: pd.Timestamp
    n_points: int
    peak_score: float


def to_events(
    index: pd.DatetimeIndex, flags: np.ndarray, scores: np.ndarray, gap: int = MERGE_GAP
) -> list[Event]:
    """Merge flagged points into events, bridging gaps of up to `gap` unflagged steps."""
    pos = np.flatnonzero(flags)
    if len(pos) == 0:
        return []
    events: list[Event] = []
    start = prev = pos[0]
    for p in pos[1:]:
        if p - prev > gap + 1:
            events.append(_mk(index, flags, scores, start, prev))
            start = p
        prev = p
    events.append(_mk(index, flags, scores, start, prev))
    return events


def _mk(index, flags, scores, a, b) -> Event:
    seg = flags[a : b + 1]
    return Event(index[a], index[b], int(seg.sum()), float(np.max(scores[a : b + 1])))


@dataclass
class EventEval:
    n_windows: int
    windows_detected: int
    n_events: int
    tp_events: int
    delays_min: list[float]
    window_fracs: list[float]

    @property
    def fp_events(self) -> int:
        return self.n_events - self.tp_events


def evaluate_events(
    events: list[Event],
    flag_times: pd.DatetimeIndex,
    windows: list[tuple[pd.Timestamp, pd.Timestamp]],
) -> EventEval:
    """Event-level evaluation.

    - A window is *detected* if any flagged point falls inside it (recall numerator).
    - An event is a *true positive* if its span overlaps any window (precision numerator).
    - Detection delay: minutes from the window start to the first flagged point inside it.
      NAB windows are centred on the true anomaly, so a delay of half the window width means
      "detected at the labeled anomaly"; `window_frac` reports the position in [0, 1].
    """
    tp = 0
    for e in events:
        if any(e.start <= w1 and e.end >= w0 for w0, w1 in windows):
            tp += 1
    detected = 0
    delays: list[float] = []
    fracs: list[float] = []
    for w0, w1 in windows:
        inside = flag_times[(flag_times >= w0) & (flag_times <= w1)]
        if len(inside):
            detected += 1
            delays.append((inside[0] - w0).total_seconds() / 60.0)
            width = (w1 - w0).total_seconds()
            fracs.append(float((inside[0] - w0).total_seconds() / width) if width > 0 else 0.0)
    return EventEval(len(windows), detected, len(events), tp, delays, fracs)


def prf(tp_events: int, n_events: int, detected: int, n_windows: int) -> dict:
    """Precision / recall / F1 from event counts (None where undefined)."""
    precision = tp_events / n_events if n_events else None
    recall = detected / n_windows if n_windows else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    elif precision is not None and recall is not None:
        f1 = 0.0
    else:
        f1 = None
    return {"precision": precision, "recall": recall, "f1": f1}


def run_detector(
    method: str, s: pd.Series, windows, scores: np.ndarray | None = None
) -> tuple[list[Event], np.ndarray, np.ndarray, EventEval]:
    """Run a named method spec (see METHOD_SPECS). Pass precomputed `scores` to reuse them."""
    base, rule = METHOD_SPECS[method]
    sc = score(base, s) if scores is None else scores
    flags = flag_points(sc, rule)
    events = to_events(s.index, flags, sc)
    ev = evaluate_events(events, s.index[flags], windows)
    return events, sc, flags, ev


def sweep(base: str, s: pd.Series, windows, scores: np.ndarray | None = None) -> list[dict]:
    """Event counts for one base detector across its threshold grid."""
    kind, grid = SWEEP_GRIDS[base]
    sc = score(base, s) if scores is None else scores
    rows = []
    for x in grid:
        flags = flag_points(sc, (kind, x))
        ev = evaluate_events(to_events(s.index, flags, sc), s.index[flags], windows)
        rows.append({"param": x, "kind": kind, "ev": ev})
    return rows


def random_baseline(
    s: pd.Series, windows, n_flags: int, n_draws: int = 50, seed: int = 0
) -> list[EventEval]:
    """Chance reference: flag the same number of random points (post-warmup) as a detector."""
    rng = np.random.default_rng(seed)
    n = len(s)
    out = []
    for _ in range(n_draws):
        flags = np.zeros(n, dtype=bool)
        k = min(n_flags, n - WARMUP)
        if k > 0:
            flags[rng.choice(np.arange(WARMUP, n), size=k, replace=False)] = True
        events = to_events(s.index, flags, flags.astype(float))
        out.append(evaluate_events(events, s.index[flags], windows))
    return out


def step_minutes() -> int:
    return STEP_MINUTES
