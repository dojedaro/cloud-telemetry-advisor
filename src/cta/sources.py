"""Where the raw 5-minute telemetry comes from: NAB csv files or a Prometheus server.

Both sources return the same thing, a float Series on a regular 5-minute grid, produced by the
same :func:`cta.data.regularize`, so detectors, forecasts and capacity estimates cannot tell them
apart. Labeled anomaly windows always come from the NAB label file (Prometheus holds no labels).

PromQL layout (written by ``cta export-openmetrics``, read here)::

    cta_cpu_utilization{series="ec2_cpu_utilization_24ae8d",service="EC2",host="24ae8d"}  12.4  <unix s>

one metric family per kind (``cta_cpu_utilization``, ``cta_network_in``, ...), one sample per
original NAB timestamp.
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd

from .data import SERIES_FILES, STEP_MINUTES, describe_series, load_csv_samples, regularize

STEP_S = STEP_MINUTES * 60
# Evaluate 1 ms before the end of each 5-minute bin. avg_over_time(m[5m]) at T then covers the
# window (T-5m, T] (Prometheus 3) or [T-5m, T] (Prometheus 2), i.e. exactly [bin start, bin start + 5m)
# at millisecond precision, the same bin pandas uses (left-closed, left-labelled).
EVAL_OFFSET_S = STEP_S - 0.001
MAX_POINTS = 10_000  # Prometheus rejects query_range requests with more than 11,000 points
EXTENT_START = "2010-01-01"  # coarse search window used to find where a series has data
EXTENT_END = "2030-01-01"

Fetch = Callable[[str, dict[str, str]], dict]


class SeriesSource(Protocol):
    def load_series(self, series_id: str) -> pd.Series: ...


class CsvSource:
    """NAB csv files in ``raw_dir``."""

    def __init__(self, raw_dir: Path | str) -> None:
        self.raw_dir = Path(raw_dir)

    def load_series(self, series_id: str) -> pd.Series:
        return regularize(load_csv_samples(self.raw_dir / f"{series_id}.csv"), series_id)


def http_get_json(url: str, params: dict[str, str], timeout: float = 60.0) -> dict:
    """GET ``url?params`` and parse the JSON body (the default transport of PromQLSource)."""
    full = f"{url}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(full, timeout=timeout) as r:  # noqa: S310 (operator-supplied Prometheus URL)
        return json.load(r)


def selector(series_id: str) -> str:
    """PromQL selector of one NAB series, e.g. ``cta_cpu_utilization{series="ec2_cpu_utilization_24ae8d"}``."""
    return f'cta_{describe_series(series_id).metric}{{series="{series_id}"}}'


class PromQLSource:
    """Reads series through the Prometheus HTTP API (``/api/v1/query_range``)."""

    def __init__(self, base_url: str, fetch: Fetch = http_get_json) -> None:
        self.base_url = base_url.rstrip("/")
        self._fetch = fetch

    def query_range(self, expr: str, start: float, end: float, step_s: float) -> list[tuple[float, float]]:
        """``(unix seconds, value)`` pairs of a query that returns at most one series."""
        params = {"query": expr, "start": f"{start:.3f}", "end": f"{end:.3f}", "step": f"{step_s:g}"}
        body = self._fetch(f"{self.base_url}/api/v1/query_range", params)
        if body.get("status") != "success":
            raise RuntimeError(f"Prometheus error for {expr!r}: {body.get('error', body)}")
        result = body["data"]["result"]
        if len(result) > 1:
            raise RuntimeError(f"{expr!r} matched {len(result)} series, expected at most one")
        if not result:
            return []
        pairs = [(float(t), float(v)) for t, v in result[0]["values"]]
        return [(t, v) for t, v in pairs if np.isfinite(v)]

    def extent(self, series_id: str) -> tuple[float, float] | None:
        """First and last day with data, found with one coarse (1 day step) query."""
        t0, t1 = (pd.Timestamp(x).timestamp() for x in (EXTENT_START, EXTENT_END))
        hits = self.query_range(f"count_over_time({selector(series_id)}[1d])", t0, t1, 86400)
        if not hits:
            return None
        return hits[0][0] - 86400, hits[-1][0]

    def load_series(self, series_id: str) -> pd.Series:
        span = self.extent(series_id)
        if span is None:
            raise KeyError(f"no samples for {series_id} in Prometheus")
        first = np.floor(span[0] / STEP_S) * STEP_S
        expr = f"avg_over_time({selector(series_id)}[{STEP_MINUTES}m])"
        pairs: list[tuple[float, float]] = []
        chunk = MAX_POINTS * STEP_S
        for lo in np.arange(first, span[1], chunk):
            pairs += self.query_range(expr, lo + EVAL_OFFSET_S, min(lo + chunk - STEP_S, span[1]) + EVAL_OFFSET_S, STEP_S)
        bins = pd.to_datetime(np.round([t - EVAL_OFFSET_S for t, _ in pairs]), unit="s")
        s = pd.Series([v for _, v in pairs], index=bins)
        return regularize(s[~s.index.duplicated()], series_id)


def to_openmetrics(raw_dir: Path | str, series_ids: list[str] | None = None) -> str:
    """OpenMetrics text of the NAB series, for ``promtool tsdb create-blocks-from openmetrics``."""
    families: dict[str, list[str]] = {}
    for sid in series_ids or SERIES_FILES:
        meta = describe_series(sid)
        s = load_csv_samples(Path(raw_dir) / f"{sid}.csv")
        epoch = ((s.index - pd.Timestamp(0)) // pd.Timedelta(seconds=1)).tolist()
        labels = f'{{series="{sid}",service="{meta.service}",host="{meta.host}"}}'
        lines = families.setdefault(f"cta_{meta.metric}", [])
        lines += [f"cta_{meta.metric}{labels} {v!r} {t}" for t, v in zip(epoch, s.tolist(), strict=True)]
    out = []
    for name, lines in families.items():
        out += [f"# TYPE {name} gauge", *lines]
    out.append("# EOF")
    return "\n".join(out) + "\n"
