"""Capacity sizing and time-to-threshold from the trend of daily p95 load.

Model: ordinary least squares on the daily 95th percentile of the metric. We report the
day on which the fitted trend crosses a threshold, with an 80% confidence band on the
*trend line* (not on single days), plus a 30-day sizing estimate.

`already_exceeded` is decided first: the fitted trend level on the last day is at or above the
threshold, whatever the slope's significance (it reports 0 days and trend-path sizing). A level
shift is not a linear trend, so the fitted level can sit far from the last observed p95
(`last_daily_p95` is stored alongside).

Otherwise only a significant POSITIVE slope gets a crossing day, a band and a trend-based sizing
(upper band of the trend 30 days out). A significant negative slope is `declining`; a
slope that cannot be told from flat is `no_significant_growth`. For both, no band is
reported and sizing uses the highest observed daily p95, because extrapolating the
widening interval of a trend we do not believe would only add noise. All metrics here
are non-negative, so fitted levels are clipped at 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

TARGET_UTILISATION = 0.7  # size capacity so the p95 load sits at 70% of the limit
THRESHOLD_FRACTION = 0.8  # alert/threshold at 80% of the capacity limit
HORIZON_DAYS = 365
MIN_DAYS = 7  # need at least a week of daily points to fit a trend
SIZING_HORIZON_DAYS = 30
CI_ALPHA = 0.2  # 80% band
SIGNIFICANCE = 0.1  # slope p-value below which we call growth "significant"


def capacity_limit(metric: str, history: pd.Series) -> tuple[float, str]:
    """Assumed provisioned limit and how it was derived.

    CPU is a percentage of a 100% limit. NAB has no capacity limits for byte/request
    counters, so we assume the resource is provisioned at 2x the observed p99 (an
    illustrative assumption, recorded in the `threshold_basis` column).
    """
    if metric == "cpu_utilization":
        return 100.0, "cpu_percent_limit_100"
    p99 = float(np.quantile(history.to_numpy(dtype=float), 0.99))
    return 2.0 * max(p99, 1e-9), "assumed_limit_2x_p99"


@dataclass
class CapacityEstimate:
    status: str  # ok | already_exceeded | no_significant_growth | declining | beyond_horizon | insufficient_data
    n_days: int
    fitted_level: float | None  # OLS trend level on the last day (not an observed p95)
    last_daily_p95: float | None  # observed p95 of the last day
    slope_per_day: float | None
    slope_p_value: float | None
    capacity_limit: float
    threshold: float
    threshold_basis: str
    days_to_threshold: float | None
    days_lo: float | None  # optimistic bound (later crossing)
    days_hi: float | None  # pessimistic bound (earlier crossing)
    required_capacity_30d: float | None
    sizing_factor_30d: float | None


def _crossing(values: np.ndarray, threshold: float) -> float | None:
    """First future day (1-based from last observation) where values >= threshold."""
    idx = np.flatnonzero(values >= threshold)
    return float(idx[0] + 1) if len(idx) else None


def estimate_capacity(daily_p95: pd.Series, metric: str, history: pd.Series) -> CapacityEstimate:
    limit, basis = capacity_limit(metric, history)
    thr = THRESHOLD_FRACTION * limit
    n = len(daily_p95)
    if n < MIN_DAYS:
        return CapacityEstimate("insufficient_data", n, None, None, None, None, limit, thr, basis,
                                None, None, None, None, None)
    y = daily_p95.to_numpy(dtype=float)
    x = np.arange(n, dtype=float)
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    slope = float(fit.params[1])
    p = float(fit.pvalues[1])
    future = np.arange(n, n + HORIZON_DAYS, dtype=float)
    pred = fit.get_prediction(sm.add_constant(future, has_constant="add")).summary_frame(alpha=CI_ALPHA)
    mean = np.maximum(pred["mean"].to_numpy(), 0.0)  # non-negative metrics: clip fitted levels
    lo = np.maximum(pred["mean_ci_lower"].to_numpy(), 0.0)
    hi = np.maximum(pred["mean_ci_upper"].to_numpy(), 0.0)
    fitted = max(float(fit.params[0] + fit.params[1] * (n - 1)), 0.0)
    h30 = SIZING_HORIZON_DAYS - 1
    significant = p < SIGNIFICANCE
    observed_max = float(np.max(y))

    if fitted >= thr:
        status = "already_exceeded"
        point = d_hi = d_lo = 0.0
    elif significant and slope > 0:
        point = _crossing(mean, thr)
        d_hi = _crossing(hi, thr)  # pessimistic: upper band crosses first
        d_lo = _crossing(lo, thr)  # optimistic: lower band crosses last (or never)
        status = "ok" if point is not None else "beyond_horizon"
    else:
        status = "declining" if significant else "no_significant_growth"
        point = d_hi = d_lo = None  # no crossing estimate and no band for a trend we do not trust
    if status in ("ok", "beyond_horizon", "already_exceeded"):
        required = float(max(hi[h30], fitted, float(y[-1]), 0.0) / TARGET_UTILISATION)
    else:
        required = float(max(observed_max, 0.0) / TARGET_UTILISATION)
    factor = required / limit
    return CapacityEstimate(status, n, fitted, float(y[-1]), slope, p, limit, thr, basis,
                            point, d_lo, d_hi, required, factor)
