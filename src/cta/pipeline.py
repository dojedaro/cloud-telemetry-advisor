"""End-to-end pipeline: raw NAB csv -> detectors / forecasts / capacity -> SQLite."""

from __future__ import annotations

import sqlite3
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import anomaly as A
from . import capacity as C
from . import forecast as F
from .data import (
    SERIES_FILES,
    daily_percentile,
    describe_series,
    load_series,
    load_windows,
    to_hourly,
)
from .db import create_db, insert_many

ISO = "%Y-%m-%dT%H:%M:%S"


def ts(x) -> str:
    return pd.Timestamp(x).strftime(ISO)


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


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
        "series_id": series_id, "method": method, "n_windows": n_win, "windows_detected": det,
        "n_events": n_ev, "tp_events": tp, "fp_events": n_ev - tp,
        "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
        "mean_delay_min": float(np.mean(delays)) if delays else None,
        "mean_window_frac": float(np.mean(fracs)) if fracs else None,
    }


def pooled_row(method: str, per_series: dict[str, list[A.EventEval]]) -> dict:
    """Pool event counts over all series (micro average)."""
    pooled = A.EventEval(0, 0, 0, 0, [], [])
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
    del pooled
    return metric_row("ALL", method, out)


def run(
    raw_dir: Path,
    db_path: Path,
    series_ids: list[str] | None = None,
    label_path: Path | None = None,
    verbose: bool = False,
) -> Path:
    """Run everything and write the results database. Returns db_path."""
    warnings.filterwarnings("ignore")
    raw_dir = Path(raw_dir)
    label_path = Path(label_path) if label_path else raw_dir / "labels" / "combined_windows.json"
    ids = series_ids or SERIES_FILES
    conn = create_db(db_path)

    series_rows, win_rows, hourly_rows, event_rows = [], [], [], []
    metrics_rows, fc_metric_rows, fc_point_rows, cap_rows = [], [], [], []
    evals: dict[str, dict[str, list[A.EventEval]]] = {m: {} for m in A.METHODS}
    rand_evals: dict[str, list[A.EventEval]] = {}
    sweep_acc: dict[tuple[str, str, float], list[A.EventEval]] = {}
    win_id = 0
    event_id = 0

    for sid in ids:
        s = load_series(raw_dir / f"{sid}.csv")
        wins = load_windows(label_path, sid)
        meta = describe_series(sid)
        series_rows.append({
            "series_id": sid, "service": meta.service, "metric": meta.metric, "unit": meta.unit,
            "host": meta.host, "n_points": len(s), "start_ts": ts(s.index[0]),
            "end_ts": ts(s.index[-1]), "n_label_windows": len(wins),
        })
        ids_for_wins = []
        for w0, w1 in wins:
            win_id += 1
            ids_for_wins.append(win_id)
            win_rows.append({"window_id": win_id, "series_id": sid, "start_ts": ts(w0), "end_ts": ts(w1)})

        hourly = to_hourly(s)
        hourly_rows += [{"series_id": sid, "ts": ts(i), "value": float(v)} for i, v in hourly.items()]

        # ---- anomaly detection
        base_scores = {b: A.score(b, s) for b in ("mad", "stl", "iforest")}
        n_flags_ref = 0
        for method, (base, _rule) in A.METHOD_SPECS.items():
            events, sc, flags, ev = A.run_detector(method, s, wins, scores=base_scores[base])
            evals[method][sid] = [ev]
            metrics_rows.append(metric_row(sid, method, [ev]))
            if method == "iforest":
                n_flags_ref = int(flags.sum())
            for e in events:
                event_id += 1
                matched = None
                for wid, (w0, w1) in zip(ids_for_wins, wins, strict=True):
                    if e.start <= w1 and e.end >= w0:
                        matched = wid
                        break
                event_rows.append({
                    "event_id": event_id, "series_id": sid, "method": method,
                    "start_ts": ts(e.start), "end_ts": ts(e.end), "n_points": e.n_points,
                    "peak_score": e.peak_score, "matched_window_id": matched,
                })
        rev = A.random_baseline(s, wins, n_flags_ref)
        rand_evals[sid] = rev
        metrics_rows.append(metric_row(sid, "random", rev))
        for base in ("mad", "stl", "iforest"):
            for row in A.sweep(base, s, wins, scores=base_scores[base]):
                sweep_acc.setdefault((base, row["kind"], row["param"]), []).append(row["ev"])

        # ---- forecasting
        try:
            results, test = F.compare_forecasters(hourly)
        except ValueError:
            results, test = [], None
        if results:
            best = F.best_method(results)
            order = sorted(results, key=lambda r: (r.mase if r.mase is not None else 1e18))
            ranks = {r.method: i + 1 for i, r in enumerate(order)}
            for r in results:
                fc_metric_rows.append({
                    "series_id": sid, "method": r.method, "holdout_hours": len(test),
                    "mae": float(r.mae), "mase": _f(r.mase), "rank_in_series": ranks[r.method],
                    "is_best": int(r.method == best.method),
                })
                for t_, a_, y_ in zip(test.index, test.to_numpy(), r.yhat, strict=True):
                    fc_point_rows.append({"series_id": sid, "method": r.method, "ts": ts(t_),
                                          "actual": float(a_), "yhat": float(y_)})

        # ---- capacity
        est = C.estimate_capacity(daily_percentile(s), meta.metric, s)
        cap_rows.append({
            "series_id": sid, "status": est.status, "n_days": est.n_days,
            "current_p95": _f(est.current_p95), "slope_per_day": _f(est.slope_per_day),
            "slope_p_value": _f(est.slope_p_value), "capacity_limit": est.capacity_limit,
            "threshold": est.threshold, "threshold_basis": est.threshold_basis,
            "days_to_threshold": _f(est.days_to_threshold), "days_optimistic": _f(est.days_lo),
            "days_pessimistic": _f(est.days_hi),
            "required_capacity_30d": _f(est.required_capacity_30d),
            "sizing_factor_30d": _f(est.sizing_factor_30d),
        })
        if verbose:
            print(f"done {sid}")

    for method in A.METHODS:
        metrics_rows.append(pooled_row(method, evals[method]))
    metrics_rows.append(pooled_row("random", rand_evals))

    sweep_rows = []
    for (base, kind, param), evs in sorted(sweep_acc.items()):
        tp = sum(e.tp_events for e in evs)
        n_ev = sum(e.n_events for e in evs)
        det = sum(e.windows_detected for e in evs)
        nw = sum(e.n_windows for e in evs)
        m = A.prf(tp, n_ev, det, nw)
        sweep_rows.append({"method": base, "rule": kind, "param": param, "n_events": n_ev,
                           "tp_events": tp, "windows_detected": det, "n_windows": nw, **m})

    insert_many(conn, "series", series_rows)
    insert_many(conn, "label_windows", win_rows)
    insert_many(conn, "hourly", hourly_rows)
    insert_many(conn, "anomaly_events", event_rows)
    insert_many(conn, "anomaly_metrics", metrics_rows)
    insert_many(conn, "anomaly_sweep", sweep_rows)
    insert_many(conn, "forecast_metrics", fc_metric_rows)
    insert_many(conn, "forecast_points", fc_point_rows)
    insert_many(conn, "capacity_estimates", cap_rows)
    insert_many(conn, "run_info", [
        {"key": "generated_at", "value": datetime.now(timezone.utc).strftime(ISO + "Z")},
        {"key": "n_series", "value": str(len(ids))},
        {"key": "source", "value": "Numenta Anomaly Benchmark realAWSCloudwatch (MIT)"},
    ])
    conn.commit()
    conn.close()
    return Path(db_path)


def summarize(db_path: Path) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    out = {
        "anomaly": [dict(r) for r in conn.execute(
            "SELECT * FROM anomaly_metrics WHERE series_id='ALL' ORDER BY f1 DESC")],
    }
    conn.close()
    return out
