"""Record real Prometheus responses for one series, so the PromQL client can be unit-tested offline.

    python scripts/record_promql_fixtures.py --prom-url http://localhost:9090

Writes tests/fixtures/promql/<series>.json: every HTTP request the client made, the response it got, and
the series as read from the csv (the expected answer). tests/test_promql_source.py replays it.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from cta.sources import CsvSource, PromQLSource, http_get_json

SERIES = "iio_us-east-1_i-a2eb1cd9_NetworkIn"  # the shortest NAB series (1243 samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prom-url", default="http://localhost:9090")
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    calls = []

    def recording_fetch(url: str, params: dict) -> dict:
        body = http_get_json(url, params)
        calls.append({"params": params, "response": body})
        return body

    got = PromQLSource(args.prom_url, fetch=recording_fetch).load_series(SERIES)
    want = CsvSource(args.raw_dir).load_series(SERIES)
    assert got.equals(want), "Prometheus result differs from csv, refusing to record"
    out = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "promql" / f"{SERIES}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    expected = {"n": len(want), "first": str(want.index[0]), "last": str(want.index[-1]), "sum": repr(float(want.sum()))}
    out.write_text(json.dumps({"series": SERIES, "base_url": args.prom_url.rstrip("/"), "expected": expected, "calls": calls},
                              separators=(",", ":")), encoding="utf-8")
    print(f"recorded {len(calls)} requests, {out.stat().st_size} bytes -> {out}")


if __name__ == "__main__":
    main()
