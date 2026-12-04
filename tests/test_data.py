import json

import pandas as pd

from cta import data


def test_describe_series_ec2_cpu():
    m = data.describe_series("ec2_cpu_utilization_24ae8d")
    assert (m.service, m.metric, m.host) == ("EC2", "cpu_utilization", "24ae8d")


def test_describe_series_rds_and_special_names():
    assert data.describe_series("rds_cpu_utilization_cc0c53").service == "RDS"
    assert data.describe_series("elb_request_count_8c0756").metric == "request_count"
    iio = data.describe_series("iio_us-east-1_i-a2eb1cd9_NetworkIn")
    assert iio.host == "i-a2eb1cd9" and iio.metric == "network_in"
    assert data.describe_series("grok_asg_anomaly").service == "ASG"


def test_all_listed_series_are_described():
    for sid in data.SERIES_FILES:
        assert data.describe_series(sid).service != "UNKNOWN"


def test_load_series_regularises_and_interpolates(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("timestamp,value\n2014-01-01 00:00:00,1\n2014-01-01 00:05:00,2\n"
                 "2014-01-01 00:15:00,4\n2014-01-01 00:15:00,6\n")
    s = data.load_series(p)
    assert len(s) == 4
    assert s.index.freq is not None or pd.infer_freq(s.index) == "5min"
    assert s.iloc[2] == 3.5  # interpolated gap
    assert s.iloc[3] == 5.0  # duplicate timestamps averaged


def test_load_windows(tmp_path):
    p = tmp_path / "w.json"
    p.write_text(json.dumps({"realAWSCloudwatch/a.csv": [["2014-01-01 00:00:00.000000", "2014-01-01 01:00:00.000000"]]}))
    w = data.load_windows(p, "a")
    assert w == [(pd.Timestamp("2014-01-01 00:00:00"), pd.Timestamp("2014-01-01 01:00:00"))]
    assert data.load_windows(p, "missing") == []


def test_daily_percentile_drops_partial_days(tmp_path):
    from conftest import make_series

    s = make_series(n=288 * 3 + 50)
    d = data.daily_percentile(s)
    assert len(d) == 3


def test_to_hourly_length():
    from conftest import make_series

    h = data.to_hourly(make_series(n=288 * 2))
    assert len(h) == 48


def test_safe_float():
    assert data.safe_float(float("nan")) is None
    assert data.safe_float("3.5") == 3.5
    assert data.safe_float(None) is None
