"""Export the precomputed results as docs/data.js for the static dashboard."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path


def export(db_path: Path, out_path: Path) -> dict:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    def rows(sql, *a):
        return [dict(r) for r in conn.execute(sql, a)]

    data: dict = {
        "generated_at": conn.execute("SELECT value FROM run_info WHERE key='generated_at'").fetchone()[0],
        "anomaly_overall": rows("SELECT * FROM anomaly_metrics WHERE series_id='ALL' ORDER BY f1 DESC"),
        "anomaly_sweep": rows("SELECT * FROM anomaly_sweep ORDER BY method, rule, param"),
        "forecast_summary": rows(
            "SELECT method, COUNT(*) AS n_series, AVG(mase) AS mean_mase, SUM(is_best) AS n_best "
            "FROM forecast_metrics GROUP BY method ORDER BY mean_mase"),
        "series": [],
    }
    for s in rows("SELECT * FROM series ORDER BY series_id"):
        sid = s["series_id"]
        hourly = rows("SELECT ts, value FROM hourly WHERE series_id=? ORDER BY ts", sid)
        s["t"] = [h["ts"] for h in hourly]
        s["v"] = [round(h["value"], 4) for h in hourly]
        s["windows"] = rows("SELECT start_ts, end_ts FROM label_windows WHERE series_id=?", sid)
        s["events"] = {
            m: rows("SELECT start_ts, end_ts, matched_window_id IS NOT NULL AS tp FROM anomaly_events "
                    "WHERE series_id=? AND method=? ORDER BY start_ts", sid, m)
            for m in ("mad", "stl", "iforest", "stl_q995")
        }
        s["anomaly_metrics"] = rows("SELECT * FROM anomaly_metrics WHERE series_id=?", sid)
        s["forecast_metrics"] = rows(
            "SELECT * FROM forecast_metrics WHERE series_id=? ORDER BY rank_in_series", sid)
        pts: dict[str, dict] = {}
        for p in rows("SELECT * FROM forecast_points WHERE series_id=? ORDER BY ts", sid):
            d = pts.setdefault(p["method"], {"t": [], "actual": [], "yhat": []})
            d["t"].append(p["ts"])
            d["actual"].append(round(p["actual"], 4))
            d["yhat"].append(round(p["yhat"], 4))
        s["forecast_points"] = pts
        cap = rows("SELECT * FROM capacity_estimates WHERE series_id=?", sid)
        s["capacity"] = cap[0] if cap else None
        data["series"].append(s)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("window.CTA_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n",
                        encoding="utf-8")
    conn.close()
    return data
