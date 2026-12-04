"""Loading NAB realAWSCloudwatch series and their labeled anomaly windows."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

NAB_RAW = "https://raw.githubusercontent.com/numenta/NAB/master"
NAB_DIR = "realAWSCloudwatch"
LABEL_FILE = "labels/combined_windows.json"
LABEL_KEY_PREFIX = f"{NAB_DIR}/"

SERIES_FILES = [
    "ec2_cpu_utilization_24ae8d",
    "ec2_cpu_utilization_53ea38",
    "ec2_cpu_utilization_5f5533",
    "ec2_cpu_utilization_77c1ca",
    "ec2_cpu_utilization_825cc2",
    "ec2_cpu_utilization_ac20cd",
    "ec2_cpu_utilization_c6585a",
    "ec2_cpu_utilization_fe7f93",
    "ec2_disk_write_bytes_1ef3de",
    "ec2_disk_write_bytes_c0d644",
    "ec2_network_in_257a54",
    "ec2_network_in_5abac7",
    "elb_request_count_8c0756",
    "grok_asg_anomaly",
    "iio_us-east-1_i-a2eb1cd9_NetworkIn",
    "rds_cpu_utilization_cc0c53",
    "rds_cpu_utilization_e47b3b",
]

STEP_MINUTES = 5
STEPS_PER_DAY = 24 * 60 // STEP_MINUTES


@dataclass(frozen=True)
class SeriesMeta:
    series_id: str
    service: str  # EC2, RDS, ELB, ASG
    metric: str  # cpu_utilization, disk_write_bytes, network_in, request_count, asg_metric
    unit: str
    host: str


def describe_series(series_id: str) -> SeriesMeta:
    """Derive service / metric / host from a NAB file stem (naming convention only)."""
    s = series_id
    host = s.rsplit("_", 1)[-1]
    if s.startswith("ec2_cpu_utilization"):
        return SeriesMeta(s, "EC2", "cpu_utilization", "percent", host)
    if s.startswith("rds_cpu_utilization"):
        return SeriesMeta(s, "RDS", "cpu_utilization", "percent", host)
    if s.startswith("ec2_disk_write_bytes"):
        return SeriesMeta(s, "EC2", "disk_write_bytes", "bytes", host)
    if s.startswith("ec2_network_in"):
        return SeriesMeta(s, "EC2", "network_in", "bytes", host)
    if s.startswith("elb_request_count"):
        return SeriesMeta(s, "ELB", "request_count", "count", host)
    if s.startswith("iio_") and s.endswith("NetworkIn"):
        m = re.search(r"(i-[0-9a-f]+)", s)
        return SeriesMeta(s, "EC2", "network_in", "bytes", m.group(1) if m else s)
    if s.startswith("grok_asg"):
        return SeriesMeta(s, "ASG", "asg_metric", "unknown", "grok_asg")
    return SeriesMeta(s, "UNKNOWN", "metric", "unknown", host)


def download(raw_dir: Path, files: list[str] | None = None, timeout: int = 60) -> list[Path]:
    """Download NAB CSVs and the label file into raw_dir (which is gitignored)."""
    raw_dir = Path(raw_dir)
    (raw_dir / "labels").mkdir(parents=True, exist_ok=True)
    out = []
    targets = [(f"{NAB_RAW}/{LABEL_FILE}", raw_dir / "labels" / "combined_windows.json")]
    for f in files or SERIES_FILES:
        targets.append((f"{NAB_RAW}/data/{NAB_DIR}/{f}.csv", raw_dir / f"{f}.csv"))
    for url, dest in targets:
        if dest.exists() and dest.stat().st_size > 0:
            out.append(dest)
            continue
        with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 (fixed https URLs)
            dest.write_bytes(r.read())
        out.append(dest)
    return out


def regularize(s: pd.Series, name: str) -> pd.Series:
    """Put raw samples on a regular 5-minute grid (bin mean), interpolating short interior gaps.

    Missing steps become NaN and are linearly interpolated (max 12 steps = 1 hour); anything
    else is dropped. Shared by every data source so they cannot diverge after this point.
    """
    s = s.sort_index().resample(f"{STEP_MINUTES}min").mean()
    s = s.interpolate(limit=12, limit_area="inside").dropna()
    s.name = name
    return s.astype(float)


def load_csv_samples(path: Path) -> pd.Series:
    """Raw samples of one NAB csv, one value per timestamp (duplicated timestamps are averaged)."""
    df = pd.read_csv(path, parse_dates=["timestamp"])
    return df.groupby("timestamp")["value"].mean().sort_index()


def load_series(path: Path) -> pd.Series:
    """Load one NAB csv as a float Series on a regular 5-minute DatetimeIndex."""
    return regularize(load_csv_samples(path), Path(path).stem)


def load_windows(label_path: Path, series_id: str) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Labeled anomaly windows for a series, as (start, end) Timestamps."""
    labels = json.loads(Path(label_path).read_text(encoding="utf-8"))
    key = f"{LABEL_KEY_PREFIX}{series_id}.csv"
    wins = labels.get(key, [])
    return [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in wins]


def to_hourly(s: pd.Series) -> pd.Series:
    """Hourly mean, forward/back-filling at most 3 empty hours."""
    h = s.resample("1h").mean()
    return h.interpolate(limit=3, limit_area="inside").dropna()


def daily_percentile(s: pd.Series, q: float = 0.95, min_coverage: float = 0.8) -> pd.Series:
    """Per-calendar-day percentile; days with < min_coverage of expected samples are dropped."""
    g = s.groupby(s.index.floor("D"))
    out = g.quantile(q)
    cnt = g.count()
    keep = cnt >= min_coverage * STEPS_PER_DAY
    out = out[keep]
    out.index.name = "day"
    return out.astype(float)


def safe_float(x) -> float | None:
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None
