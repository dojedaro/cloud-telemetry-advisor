"""Check that the PromQL source reproduces the CSV results, and show useful PromQL on the backfilled data.

Prerequisite: a Prometheus holding the NAB series (see README, "Prometheus / PromQL source").

    python scripts/promql_check.py --prom-url http://localhost:9090            # samples + pipeline + queries
    python scripts/promql_check.py --prom-url http://localhost:9090 --skip-pipeline

1. Samples: for each of the 17 series, the 5-minute series read through /api/v1/query_range is compared
   with the one read from the csv (same index? largest absolute difference?).
2. Pipeline: the whole pipeline is run once from csv and once from PromQL into two temporary SQLite
   files, and every table is compared with scripts/dump_results.py (row counts and hashes).
3. Queries: max_over_time, quantile_over_time, predict_linear and a rate-style query, evaluated at the
   end of one series (the data is from 2014, so "now" is the last sample, not the wall clock).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from cta import pipeline
from cta.data import SERIES_FILES, daily_percentile
from cta.db import connect_ro
from cta.sources import CsvSource, PromQLSource, http_get_json, selector

ROOT = Path(__file__).resolve().parent.parent


def check_samples(csv: CsvSource, prom: PromQLSource) -> bool:
    print("1. Samples: csv vs query_range (avg_over_time(m[5m]) at step 300 s)")
    print(f"   {'series':38s} {'points':>6s} {'same index':>10s} {'max |diff|':>11s} {'values differing':>16s}")
    ok = True
    for sid in SERIES_FILES:
        a, b = csv.load_series(sid), prom.load_series(sid)
        same = a.index.equals(b.index)
        diff = np.abs(a.to_numpy() - b.to_numpy()) if same else np.array([np.inf])
        ok &= same and diff.max() == 0.0
        print(f"   {sid:38s} {len(a):6d} {str(same):>10s} {diff.max():11.3g} {int((diff > 0).sum()):16d}")
    return ok


def check_pipeline(raw_dir: Path, prom_url: str) -> bool:
    print("\n2. Pipeline: full run from csv vs from PromQL (SQLite, every table)")
    labels = raw_dir / "labels" / "combined_windows.json"
    dumps = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name, source in (("csv", CsvSource(raw_dir)), ("promql", PromQLSource(prom_url))):
            db = Path(tmp) / f"{name}.db"
            pipeline.run(source, db, labels)
            dumps[name] = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "dump_results.py"), str(db)], capture_output=True, text=True, check=True
            ).stdout
    for line in dumps["promql"].splitlines():
        print(f"   promql  {line}")
    same = dumps["csv"] == dumps["promql"]
    print(f"   csv and promql dumps identical: {same}")
    return same


def instant(prom_url: str, expr: str, at: float) -> list[tuple[dict, float]]:
    body = http_get_json(f"{prom_url}/api/v1/query", {"query": expr, "time": f"{at:.3f}"})
    return [(r["metric"], float(r["value"][1])) for r in body["data"]["result"]]


def show_queries(csv: CsvSource, prom: PromQLSource, prom_url: str, db_path: Path) -> None:
    sid, net = "rds_cpu_utilization_e47b3b", "ec2_network_in_5abac7"
    end = prom.extent(sid)[1]
    print(f"\n3. PromQL on the backfilled data, evaluated at the last sample of {sid}")
    sel = selector(sid)
    queries = [
        ("highest CPU in the last day", f"max_over_time({sel}[1d])"),
        ("95th percentile of the last day", f"quantile_over_time(0.95, {sel}[1d])"),
        (
            "predicted CPU in 30 days, naive: linear fit on the raw last 3 days (dominated by the daily swing, do not use)",
            f"predict_linear({sel}[3d], 30 * 86400)",
        ),
        (
            "predicted daily p95 in 30 days: linear fit on 13 trailing daily p95 values (what the capacity model does, in PromQL)",
            f"predict_linear(quantile_over_time(0.95, {sel}[1d])[13d:1d], 30 * 86400)",
        ),
        (
            "network bytes per second over the last hour (rate-style: the series is a per-5-min sum, not a counter)",
            f"sum_over_time({selector(net)}[1h]) / 3600",
        ),
    ]
    for label, expr in queries:
        t = end if net not in expr else prom.extent(net)[1]
        for _metric, v in instant(prom_url, expr, t):
            print(f"   {label}\n     {expr}\n     -> {v:.6g}")
    last_day = csv.load_series(sid).iloc[-288:]
    print(f"   cross-check with pandas, p95 of the same last 288 samples: {np.quantile(last_day, 0.95):.6g}")
    print(f"   (daily p95 used by the capacity model, last full day: {daily_percentile(csv.load_series(sid)).iloc[-1]:.6g})")
    if db_path.exists():
        cap = connect_ro(db_path).one("SELECT * FROM capacity_estimates WHERE series_id=?", sid)
        at30 = cap["fitted_level"] + 30 * cap["slope_per_day"]
        print(
            f"   capacity model for comparison (OLS on calendar-day p95, {db_path}): level now {cap['fitted_level']:.6g}, "
            f"slope {cap['slope_per_day']:.4g}/day, level in 30 days {at30:.6g}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom-url", default="http://localhost:9090")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--db", type=Path, default=Path("data/out/results.db"), help="SQLite results to compare the PromQL trend with")
    ap.add_argument("--skip-pipeline", action="store_true")
    args = ap.parse_args()
    csv, prom = CsvSource(args.raw_dir), PromQLSource(args.prom_url)
    ok = check_samples(csv, prom)
    if not args.skip_pipeline:
        ok &= check_pipeline(args.raw_dir, args.prom_url)
    show_queries(csv, prom, args.prom_url.rstrip("/"), args.db)
    print(f"\nRESULT: {'PASS, identical' if ok else 'DIFFERENCES FOUND'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
