"""End-to-end pipeline: telemetry source -> detectors / forecasts / capacity -> results store.

Nothing is stored until every series has been processed; the rows are then written in one go
(one transaction on PostgreSQL), so a failed run never leaves a half-filled store behind.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import anomaly as A
from . import capacity as C
from . import forecast as F
from . import sources
from .data import SERIES_FILES, daily_percentile, describe_series, load_windows, safe_float, to_hourly
from .db import Database, create

ISO = "%Y-%m-%dT%H:%M:%S"
Windows = list[tuple[pd.Timestamp, pd.Timestamp]]
SWEEP_BASES = ("mad", "stl", "iforest")


def iso_ts(x) -> str:
    return pd.Timestamp(x).strftime(ISO)


def metric_row(series_id: str, method: str, evals: list[A.EventEval]) -> dict:
    """Average a list of EventEval (len 1 for real detectors, many for the random reference)."""
    k = len(evals)
    n_win = sum(e.n_windows for e in evals) / k
    det = sum(e.windows_detected for e in evals) / k
    n_ev = sum(e.n_events for e in evals) / k
    tp = sum(e.tp_events for e in evals) / k
    delays = [d for e in evals for d in e.delays_min]
    fracs = [d for e in evals for d in e.window_fracs]
    m = A.prf(tp, n_ev, det, n_win)
    return {
        "series_id": series_id,
        "method": method,
        "n_windows": n_win,
        "windows_detected": det,
        "n_events": n_ev,
        "tp_events": tp,
        "fp_events": n_ev - tp,
        "precision": m["precision"],
        "recall": m["recall"],
        "f1": m["f1"],
        "mean_delay_min": float(np.mean(delays)) if delays else None,
        "mean_window_frac": float(np.mean(fracs)) if fracs else None,
    }


def pooled_row(method: str, per_series: dict[str, list[A.EventEval]]) -> dict:
    """Pool event counts over all series (micro average)."""
    k = len(next(iter(per_series.values())))
    out = []
    for i in range(k):
        e = A.EventEval(0, 0, 0, 0, [], [])
        for evs in per_series.values():
            x = evs[i]
            e.n_windows += x.n_windows
            e.windows_detected += x.windows_detected
            e.n_events += x.n_events
            e.tp_events += x.tp_events
            e.delays_min += x.delays_min
            e.window_fracs += x.window_fracs
        out.append(e)
    return metric_row("ALL", method, out)


@dataclass
class Results:
    """Every row to store, one list per table, plus the accumulators for the pooled tables."""

    series: list[dict] = field(default_factory=list)
    label_windows: list[dict] = field(default_factory=list)
    hourly: list[dict] = field(default_factory=list)
    anomaly_events: list[dict] = field(default_factory=list)
    anomaly_metrics: list[dict] = field(default_factory=list)
    forecast_metrics: list[dict] = field(default_factory=list)
    forecast_points: list[dict] = field(default_factory=list)
    capacity_estimates: list[dict] = field(default_factory=list)
    evals: dict[str, dict[str, list[A.EventEval]]] = field(default_factory=lambda: {m: {} for m in A.METHODS})
    random_evals: dict[str, list[A.EventEval]] = field(default_factory=dict)
    sweep_acc: dict[tuple[str, str, float], list[A.EventEval]] = field(default_factory=dict)


def _detect(res: Results, sid: str, s: pd.Series, wins: Windows, window_ids: list[int]) -> None:
    """Anomaly events and event-level metrics for every method, the random reference and the sweep."""
    base_scores = {b: A.score(b, s) for b in SWEEP_BASES}
    n_flags_ref = 0
    for method, (base, _rule) in A.METHOD_SPECS.items():
        events, _sc, flags, ev = A.run_detector(method, s, wins, scores=base_scores[base])
        res.evals[method][sid] = [ev]
        res.anomaly_metrics.append(metric_row(sid, method, [ev]))
        if method == "iforest":
            n_flags_ref = int(flags.sum())
        for e in events:
            matched = next((wid for wid, (w0, w1) in zip(window_ids, wins, strict=True) if e.start <= w1 and e.end >= w0), None)
            res.anomaly_events.append(
                {
                    "event_id": len(res.anomaly_events) + 1,
                    "series_id": sid,
                    "method": method,
                    "start_ts": iso_ts(e.start),
                    "end_ts": iso_ts(e.end),
                    "n_points": e.n_points,
                    "peak_score": e.peak_score,
                    "matched_window_id": matched,
                }
            )
    random_evals = A.random_baseline(s, wins, n_flags_ref)
    res.random_evals[sid] = random_evals
    res.anomaly_metrics.append(metric_row(sid, "random", random_evals))
    for base in SWEEP_BASES:
        for row in A.sweep(base, s, wins, scores=base_scores[base]):
            res.sweep_acc.setdefault((base, row["kind"], row["param"]), []).append(row["ev"])


def _forecast(res: Results, sid: str, hourly: pd.Series) -> None:
    """Holdout metrics and points of every forecaster (nothing is stored for series too short to fit)."""
    try:
        results, test = F.compare_forecasters(hourly)
    except ValueError:
        return
    if not results:
        return
    best = F.best_method(results)
    order = sorted(results, key=lambda r: r.mase if r.mase is not None else 1e18)
    ranks = {r.method: i + 1 for i, r in enumerate(order)}
    for r in results:
        res.forecast_metrics.append(
            {
                "series_id": sid,
                "method": r.method,
                "holdout_hours": len(test),
                "mae": float(r.mae),
                "mase": safe_float(r.mase),
                "rank_in_series": ranks[r.method],
                "is_best": int(r.method == best.method),
            }
        )
        for t_, a_, y_ in zip(test.index, test.to_numpy(), r.yhat, strict=True):
            res.forecast_points.append({"series_id": sid, "method": r.method, "ts": iso_ts(t_), "actual": float(a_), "yhat": float(y_)})


def _capacity(res: Results, sid: str, s: pd.Series, metric: str) -> None:
    est = C.estimate_capacity(daily_percentile(s), metric, s)
    res.capacity_estimates.append(
        {
            "series_id": sid,
            "status": est.status,
            "n_days": est.n_days,
            "fitted_level": safe_float(est.fitted_level),
            "last_daily_p95": safe_float(est.last_daily_p95),
            "slope_per_day": safe_float(est.slope_per_day),
            "slope_p_value": safe_float(est.slope_p_value),
            "capacity_limit": est.capacity_limit,
            "threshold": est.threshold,
            "threshold_basis": est.threshold_basis,
            "days_to_threshold": safe_float(est.days_to_threshold),
            "days_optimistic": safe_float(est.days_lo),
            "days_pessimistic": safe_float(est.days_hi),
            "required_capacity_30d": safe_float(est.required_capacity_30d),
            "sizing_factor_30d": safe_float(est.sizing_factor_30d),
        }
    )


def _sweep_rows(sweep_acc: dict[tuple[str, str, float], list[A.EventEval]]) -> list[dict]:
    rows = []
    for (base, kind, param), evs in sorted(sweep_acc.items()):
        tp = sum(e.tp_events for e in evs)
        n_ev = sum(e.n_events for e in evs)
        det = sum(e.windows_detected for e in evs)
        nw = sum(e.n_windows for e in evs)
        rows.append(
            {
                "method": base,
                "rule": kind,
                "param": param,
                "n_events": n_ev,
                "tp_events": tp,
                "windows_detected": det,
                "n_windows": nw,
                **A.prf(tp, n_ev, det, nw),
            }
        )
    return rows


def compute(source: sources.SeriesSource, label_path: Path, series_ids: list[str], verbose: bool = False) -> tuple[Results, list[dict]]:
    """Run all statistics over the series. Returns the rows per table and the sweep rows."""
    res = Results()
    window_id = 0
    for sid in series_ids:
        s = source.load_series(sid)
        wins = load_windows(label_path, sid)
        meta = describe_series(sid)
        res.series.append(
            {
                "series_id": sid,
                "service": meta.service,
                "metric": meta.metric,
                "unit": meta.unit,
                "host": meta.host,
                "n_points": len(s),
                "start_ts": iso_ts(s.index[0]),
                "end_ts": iso_ts(s.index[-1]),
                "n_label_windows": len(wins),
            }
        )
        window_ids = []
        for w0, w1 in wins:
            window_id += 1
            window_ids.append(window_id)
            res.label_windows.append({"window_id": window_id, "series_id": sid, "start_ts": iso_ts(w0), "end_ts": iso_ts(w1)})
        hourly = to_hourly(s)
        res.hourly += [{"series_id": sid, "ts": iso_ts(i), "value": float(v)} for i, v in hourly.items()]
        _detect(res, sid, s, wins, window_ids)
        _forecast(res, sid, hourly)
        _capacity(res, sid, s, meta.metric)
        if verbose:
            print(f"done {sid}")
    for method in A.METHODS:
        res.anomaly_metrics.append(pooled_row(method, res.evals[method]))
    res.anomaly_metrics.append(pooled_row("random", res.random_evals))
    return res, _sweep_rows(res.sweep_acc)


def store(db: Database, res: Results, sweep_rows: list[dict], n_series: int) -> None:
    """Write all rows (tables in foreign-key order) and commit once."""
    db.insert_many("series", res.series)
    db.insert_many("label_windows", res.label_windows)
    db.insert_many("hourly", res.hourly)
    db.insert_many("anomaly_events", res.anomaly_events)
    db.insert_many("anomaly_metrics", res.anomaly_metrics)
    db.insert_many("anomaly_sweep", sweep_rows)
    db.insert_many("forecast_metrics", res.forecast_metrics)
    db.insert_many("forecast_points", res.forecast_points)
    db.insert_many("capacity_estimates", res.capacity_estimates)
    db.insert_many(
        "run_info",
        [
            {"key": "generated_at", "value": datetime.now(timezone.utc).strftime(ISO + "Z")},
            {"key": "n_series", "value": str(n_series)},
            {"key": "source", "value": "Numenta Anomaly Benchmark realAWSCloudwatch (MIT)"},
        ],
    )
    db.commit()


def run(
    source: sources.SeriesSource,
    db_url: str | Path,
    label_path: Path,
    series_ids: list[str] | None = None,
    verbose: bool = False,
) -> None:
    """Run everything and write the results store (a SQLite file or a PostgreSQL database)."""
    warnings.filterwarnings("ignore")
    ids = series_ids or SERIES_FILES
    # Compute first: the old results stay untouched (and unlocked) until there is a full new set.
    res, sweep_rows = compute(source, Path(label_path), ids, verbose)
    db = create(db_url)
    try:
        store(db, res, sweep_rows, len(ids))
    finally:
        db.close()
