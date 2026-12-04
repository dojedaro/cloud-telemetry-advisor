import json

import numpy as np
import pandas as pd
import pytest

SERIES = ["ec2_cpu_utilization_aaaaaa", "ec2_network_in_bbbbbb"]


def make_series(n=288 * 8, seed=0, spike_at=None, spike=40.0, trend=0.0, name="synthetic"):
    """Daily-seasonal 5-minute series with optional spikes and a linear trend per day."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2014-03-01", periods=n, freq="5min")
    t = np.arange(n)
    base = 20 + 8 * np.sin(2 * np.pi * t / 288) + rng.normal(0, 0.5, n) + trend * t / 288
    s = pd.Series(base, index=idx, name=name)
    for p in spike_at or []:
        s.iloc[p : p + 3] += spike
    return s


@pytest.fixture(scope="session")
def raw_dir(tmp_path_factory):
    """Two tiny NAB-format files + labels, so the full pipeline runs offline."""
    tmp_path = tmp_path_factory.mktemp("raw")
    labels = {}
    for name, spikes, trend in (("ec2_cpu_utilization_aaaaaa", [1500], 1.5),
                                ("ec2_network_in_bbbbbb", [], 0.0)):
        s = make_series(spike_at=spikes, trend=trend, name=name, seed=len(name))
        df = pd.DataFrame({"timestamp": s.index.strftime("%Y-%m-%d %H:%M:%S"), "value": s.values})
        df.to_csv(tmp_path / f"{name}.csv", index=False)
        wins = []
        for p in spikes:
            wins.append([str(s.index[p - 100]), str(s.index[p + 100])])
        labels[f"realAWSCloudwatch/{name}.csv"] = wins
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels" / "combined_windows.json").write_text(json.dumps(labels))
    return tmp_path


@pytest.fixture(scope="session")
def results_db(raw_dir, tmp_path_factory):
    from cta import pipeline, sources

    db = tmp_path_factory.mktemp("out") / "results.db"
    pipeline.run(sources.CsvSource(raw_dir), db, raw_dir / "labels" / "combined_windows.json", series_ids=SERIES)
    return db
