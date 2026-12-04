"""Canonical, backend-independent dump of a results database (SQLite file or PostgreSQL DSN).

Prints, for every table, the row count and a SHA-256 over the rows (sorted, floats as repr);
with --full it also prints the small metric tables row by row. Used to prove that two runs
(before/after a refactor, SQLite vs PostgreSQL, CSV vs PromQL source) stored identical results.
`run_info.generated_at` is excluded because it is a wall-clock timestamp.
"""

from __future__ import annotations

import argparse
import hashlib
import sqlite3

TABLES = [
    "series",
    "label_windows",
    "hourly",
    "anomaly_events",
    "anomaly_metrics",
    "anomaly_sweep",
    "forecast_metrics",
    "forecast_points",
    "capacity_estimates",
    "run_info",
]
FULL = ["anomaly_metrics", "anomaly_sweep", "forecast_metrics", "capacity_estimates"]


def _fetch(url: str, table: str) -> tuple[list[str], list[tuple]]:
    sql = f"SELECT * FROM {table}"
    if table == "run_info":
        sql += " WHERE key <> 'generated_at'"
    if url.startswith(("postgres://", "postgresql://")):
        import psycopg

        with psycopg.connect(url) as conn, conn.cursor() as cur:
            cur.execute(sql)
            return [d.name for d in cur.description], cur.fetchall()
    conn = sqlite3.connect(url.removeprefix("sqlite:///"))
    cur = conn.execute(sql)
    cols = [d[0] for d in cur.description]
    rows = cur.fetchall()
    conn.close()
    return cols, rows


def _cell(v) -> str:
    if isinstance(v, bool):
        return str(int(v))
    return "NULL" if v is None else repr(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("url", help="SQLite path / sqlite:///path / postgresql://...")
    ap.add_argument("--full", action="store_true", help="also print the metric tables row by row")
    args = ap.parse_args()
    for t in TABLES:
        cols, rows = _fetch(args.url, t)
        lines = sorted("|".join(_cell(v) for v in r) for r in rows)
        digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
        print(f"{t:20s} rows={len(rows):6d} sha256={digest}")
        if args.full and t in FULL:
            print("  " + "|".join(cols))
            for ln in lines:
                print("  " + ln)


if __name__ == "__main__":
    main()
