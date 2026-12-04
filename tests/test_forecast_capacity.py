import numpy as np
import pandas as pd
import pytest
from conftest import make_series

from cta import capacity as C
from cta import forecast as F
from cta.data import daily_percentile, to_hourly


def test_naive_and_seasonal_naive():
    tr = np.arange(48, dtype=float)
    assert (F.naive(tr, 3) == 47).all()
    sn = F.seasonal_naive(tr, 26)
    assert sn[0] == 24 and sn[24] == 24 and sn[1] == 25


def test_linear_trend_recovers_slope():
    tr = 2 * np.arange(50) + 1.0
    out = F.linear_trend(tr, 3)
    assert np.allclose(out, [101, 103, 105])


def test_ets_beats_naive_on_seasonal_signal():
    h = to_hourly(make_series(n=288 * 10))
    res, _ = F.compare_forecasters(h)
    by = {r.method: r for r in res}
    assert by["ets"].mase < by["naive"].mase
    assert by["seasonal_naive"].mase < 1.5


def test_mase_scale_and_zero_scale_none():
    train = np.tile(np.arange(24, dtype=float), 3)
    assert F.mase(np.ones(5), np.zeros(5), train) is None  # in-sample seasonal error is 0
    train2 = train + np.arange(72) * 0.5
    assert F.mase(np.ones(5), np.zeros(5), train2) > 0


def test_compare_forecasters_all_methods_and_best():
    h = to_hourly(make_series(n=288 * 8))
    res, test = F.compare_forecasters(h)
    assert {r.method for r in res} == set(F.FORECASTERS)
    assert all(len(r.yhat) == len(test) == F.HOLDOUT for r in res)
    best = F.best_method(res)
    assert best.mase == min(r.mase for r in res if r.mase is not None)


def test_compare_forecasters_rejects_short_series():
    with pytest.raises(ValueError):
        F.compare_forecasters(pd.Series(np.arange(30.0), index=pd.date_range("2014-01-01", periods=30, freq="h")))


def test_capacity_detects_growth_and_orders_band():
    s = make_series(n=288 * 12, trend=1.2)
    est = C.estimate_capacity(daily_percentile(s), "cpu_utilization", s)
    assert est.status == "ok"
    assert est.days_to_threshold is not None
    assert est.days_hi <= est.days_to_threshold <= est.days_lo
    assert est.slope_per_day == pytest.approx(1.2, abs=0.4)


def test_capacity_flat_series_has_no_significant_growth():
    s = make_series(n=288 * 12, trend=0.0)
    est = C.estimate_capacity(daily_percentile(s), "cpu_utilization", s)
    assert est.status == "no_significant_growth"
    assert est.days_to_threshold is None


def test_capacity_already_exceeded():
    s = make_series(n=288 * 10) + 70
    est = C.estimate_capacity(daily_percentile(s), "cpu_utilization", s)
    assert est.status == "already_exceeded" and est.days_to_threshold == 0.0


def test_capacity_insufficient_data():
    s = make_series(n=288 * 3)
    est = C.estimate_capacity(daily_percentile(s), "cpu_utilization", s)
    assert est.status == "insufficient_data" and est.sizing_factor_30d is None


def test_capacity_limit_assumption_for_non_cpu():
    s = make_series(n=288 * 8)
    lim, basis = C.capacity_limit("network_in", s)
    assert basis == "assumed_limit_2x_p99" and lim > s.max() * 0.9
    assert C.capacity_limit("cpu_utilization", s) == (100.0, "cpu_percent_limit_100")


def test_sizing_factor_never_negative():
    s = make_series(n=288 * 10, trend=-1.0)
    est = C.estimate_capacity(daily_percentile(s), "cpu_utilization", s)
    assert est.sizing_factor_30d >= 0


def test_capacity_declining_is_labeled_clipped_and_bandless():
    s = make_series(n=288 * 12, trend=-1.5)
    est = C.estimate_capacity(daily_percentile(s), "network_in", s)
    assert est.status == "declining"
    assert est.slope_per_day < 0 and est.slope_p_value < C.SIGNIFICANCE
    assert est.fitted_level >= 0
    assert est.days_to_threshold is None and est.days_lo is None and est.days_hi is None
    assert est.required_capacity_30d == pytest.approx(daily_percentile(s).max() / C.TARGET_UTILISATION)


def test_capacity_non_significant_hides_band_and_uses_observed_p95():
    s = make_series(n=288 * 12, trend=0.0)
    dp = daily_percentile(s)
    est = C.estimate_capacity(dp, "cpu_utilization", s)
    assert est.status == "no_significant_growth"
    assert est.days_lo is None and est.days_hi is None
    assert est.required_capacity_30d == pytest.approx(dp.max() / C.TARGET_UTILISATION)


def test_forecasts_are_clipped_at_zero_for_nonnegative_series():
    s = make_series(n=288 * 8, trend=0.0)
    s = (s - s.min()) * 1.0  # non-negative, sits near zero at the low point
    res, _ = F.compare_forecasters(to_hourly(s))
    assert all((r.yhat >= 0).all() for r in res)
