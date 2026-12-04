"""Fill the README results block from the results DB so every number comes from a run."""

import re
import sqlite3
import sys
from pathlib import Path

db = Path(sys.argv[1] if len(sys.argv) > 1 else "data/out/results.db")
readme = Path("README.md")
c = sqlite3.connect(db)
c.row_factory = sqlite3.Row


def pv(p):
    return "n/a" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}" if p < 0.01 else f"{p:.2f}")


def f(v, d=2):
    return "n/a" if v is None else f"{v:.{d}f}"


out = [
    "**Anomaly detection (event level, 17 series, 30 labeled windows, pooled):**",
    "",
    "| method | events | precision | recall | F1 | windows found | mean delay (min) | mean position in window |",
    "|---|---:|---:|---:|---:|---:|---:|---:|",
]
for r in c.execute("SELECT * FROM anomaly_metrics WHERE series_id='ALL' ORDER BY f1 DESC"):
    out.append(
        f"| {r['method']} | {r['n_events']:.0f} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} | "
        f"{r['windows_detected']:.0f}/{r['n_windows']:.0f} | {f(r['mean_delay_min'], 0)} | {f(r['mean_window_frac'])} |"
    )
out += [
    "",
    "**Threshold sensitivity (pooled):**",
    "",
    "| detector | rule | param | events | precision | recall | F1 |",
    "|---|---|---:|---:|---:|---:|---:|",
]
for r in c.execute("SELECT * FROM anomaly_sweep ORDER BY method, rule, param"):
    out.append(
        f"| {r['method']} | {r['rule']} | {r['param']:g} | {r['n_events']} | {f(r['precision'])} | {f(r['recall'])} | {f(r['f1'])} |"
    )
out += [
    "",
    "**Forecasting (last 24 h held out, 17 series):**",
    "",
    "| method | mean MASE | median MASE | series where best |",
    "|---|---:|---:|---:|",
]
for r in c.execute("SELECT method, COUNT(*) n, SUM(is_best) b FROM forecast_metrics GROUP BY method"):
    vals = sorted(x[0] for x in c.execute("SELECT mase FROM forecast_metrics WHERE method=? AND mase IS NOT NULL", (r["method"],)))
    mean = sum(vals) / len(vals)
    med = vals[len(vals) // 2] if len(vals) % 2 else (vals[len(vals) // 2 - 1] + vals[len(vals) // 2]) / 2
    out.append((mean, f"| {r['method']} | {mean:.2f} | {med:.2f} | {r['b']} of {r['n']} |"))
head = out[: out.index(next(x for x in out if isinstance(x, tuple)))]
rows = sorted([x for x in out if isinstance(x, tuple)])
out = head + [x[1] for x in rows]
out += [
    "",
    "**Capacity / time to threshold (trend of daily p95, 80% band on the trend line):**",
    "",
    "| series | status | days to threshold | band (days) | slope p-value | 30-day sizing factor |",
    "|---|---|---:|---|---:|---:|",
]
for r in c.execute("SELECT * FROM capacity_estimates ORDER BY series_id"):
    if r["status"] in ("insufficient_data", "no_significant_growth", "declining"):
        band = "n/a"
    elif r["days_pessimistic"] is None:
        band = "none within 365"
    else:
        opt = f(r["days_optimistic"], 0) if r["days_optimistic"] is not None else ">365"
        band = f"{f(r['days_pessimistic'], 0)} to {opt}"
    out.append(
        f"| {r['series_id']} | {r['status']} | {f(r['days_to_threshold'], 0)} | {band} | "
        f"{pv(r['slope_p_value'])} | {f(r['sizing_factor_30d'])} |"
    )
block = "\n".join(out)
text = readme.read_text(encoding="utf-8")
new = re.sub(r"(<!-- RESULTS:START -->).*?(<!-- RESULTS:END -->)", lambda m: f"{m.group(1)}\n{block}\n{m.group(2)}", text, flags=re.S)
readme.write_text(new, encoding="utf-8")
print("README updated")
