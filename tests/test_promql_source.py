"""PromQL source: replayed real Prometheus responses and a small Prometheus simulator. No network."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cta.sources import CsvSource, PromQLSource, selector, to_openmetrics

FIXTURE = Path(__file__).parent / "fixtures" / "promql" / "iio_us-east-1_i-a2eb1cd9_NetworkIn.json"


def replay(calls):
    """A fetch function that answers with the recorded responses, in order, and checks the requests."""
    queue = list(calls)

    def fetch(url, params):
        rec = queue.pop(0)
        assert url.endswith("/api/v1/query_range")
        assert params == rec["params"]
        return rec["response"]

    return fetch, queue


def test_replay_of_real_prometheus_responses_gives_the_expected_series():
    fx = json.loads(FIXTURE.read_text())
    fetch, queue = replay(fx["calls"])
    s = PromQLSource(fx["base_url"], fetch=fetch).load_series(fx["series"])
    exp = fx["expected"]
    assert not queue  # exactly the recorded requests were made
    assert len(s) == exp["n"]
    assert (str(s.index[0]), str(s.index[-1])) == (exp["first"], exp["last"])
    assert repr(float(s.sum())) == exp["sum"]  # bit-identical to the csv-derived series
    assert (s.index.to_series().diff().dropna() == pd.Timedelta("5min")).all()


def test_the_two_recorded_queries_are_the_documented_promql():
    fx = json.loads(FIXTURE.read_text())
    coarse, fine = (c["params"] for c in fx["calls"])
    sel = selector(fx["series"])
    assert coarse["query"] == f"count_over_time({sel}[1d])" and coarse["step"] == "86400"
    assert fine["query"] == f"avg_over_time({sel}[5m])" and fine["step"] == "300"
    assert sel == 'cta_network_in{series="iio_us-east-1_i-a2eb1cd9_NetworkIn"}'


def test_prometheus_error_and_ambiguous_match_are_reported():
    err = PromQLSource("http://x", fetch=lambda u, p: {"status": "error", "error": "boom"})
    with pytest.raises(RuntimeError, match="boom"):
        err.query_range("up", 0, 1, 1)
    two = {"status": "success", "data": {"result": [{"values": []}, {"values": []}]}}
    with pytest.raises(RuntimeError, match="2 series"):
        PromQLSource("http://x", fetch=lambda u, p: two).query_range("up", 0, 1, 1)


def test_unknown_series_raises_key_error():
    empty = {"status": "success", "data": {"result": []}}
    with pytest.raises(KeyError):
        PromQLSource("http://x", fetch=lambda u, p: empty).load_series("ec2_cpu_utilization_000000")


def fake_prometheus(samples: pd.Series):
    """Evaluates count_over_time / avg_over_time like Prometheus (window (T - range, T], ms precision)."""
    ts = ((samples.index - pd.Timestamp(0)) // pd.Timedelta(milliseconds=1)).to_numpy()
    vals = samples.to_numpy()

    def fetch(url, params):
        rng_s = 86400 if params["query"].startswith("count_over_time") else 300
        start, end, step = (float(params[k]) for k in ("start", "end", "step"))
        out = []
        for t in np.arange(round(start * 1000), round(end * 1000) + 1, round(step * 1000)):
            w = vals[(ts > t - rng_s * 1000) & (ts <= t)]
            if len(w):
                out.append([t / 1000, repr(float(len(w) if params["query"].startswith("count") else w.mean()))])
        return {"status": "success", "data": {"result": [{"metric": {}, "values": out}] if out else []}}

    return fetch


def test_off_grid_duplicate_free_samples_with_a_gap_match_the_csv_path(tmp_path):
    rng = np.random.default_rng(3)
    base = pd.date_range("2014-03-01", periods=600, freq="5min")
    jitter = pd.to_timedelta(rng.integers(0, 120, len(base)), unit="s")  # off-grid seconds, like NAB
    idx = (base + jitter).delete(range(200, 215))  # a 75 minute gap (longer than the 1 h interpolation limit)
    values = rng.normal(40, 5, len(idx))
    sid = "ec2_cpu_utilization_aaaaaa"
    pd.DataFrame({"timestamp": idx.strftime("%Y-%m-%d %H:%M:%S"), "value": values}).to_csv(tmp_path / f"{sid}.csv", index=False)
    want = CsvSource(tmp_path).load_series(sid)
    samples = pd.Series(pd.read_csv(tmp_path / f"{sid}.csv")["value"].to_numpy(), index=idx)  # what the csv path parses
    got = PromQLSource("http://x", fetch=fake_prometheus(samples)).load_series(sid)
    assert got.index.astype("datetime64[ns]").equals(want.index.astype("datetime64[ns]"))
    np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())
    assert len(want) < len(pd.date_range(want.index[0], want.index[-1], freq="5min"))  # the long gap was dropped, not filled


def test_openmetrics_export_groups_families_and_ends_with_eof(tmp_path):
    sid = "ec2_cpu_utilization_aaaaaa"
    pd.DataFrame({"timestamp": ["2014-03-01 00:00:07", "2014-03-01 00:00:07", "2014-03-01 00:05:07"], "value": [1.0, 3.0, 0.1]}).to_csv(
        tmp_path / f"{sid}.csv", index=False
    )
    text = to_openmetrics(tmp_path, [sid])
    lines = text.splitlines()
    assert lines[0] == "# TYPE cta_cpu_utilization gauge" and lines[-1] == "# EOF"
    assert lines[1] == 'cta_cpu_utilization{series="ec2_cpu_utilization_aaaaaa",service="EC2",host="aaaaaa"} 2.0 1393632007'  # noqa: E501 (duplicates averaged)
    assert lines[2].endswith(" 0.1 1393632307")
    assert "\r" not in text
