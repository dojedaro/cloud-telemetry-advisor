"""Hourly forecasting comparison: naive, seasonal-naive, linear trend, Holt-Winters, GBM lags."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

SEASON = 24  # hourly data, daily seasonality
HOLDOUT = 24  # hold out the last 24 hours of every series
MIN_TRAIN = 2 * SEASON + 12
FORECASTERS = ("naive", "seasonal_naive", "linear", "ets", "gbm")


def naive(train: np.ndarray, h: int) -> np.ndarray:
    return np.repeat(train[-1], h)


def seasonal_naive(train: np.ndarray, h: int, m: int = SEASON) -> np.ndarray:
    last = train[-m:]
    return np.array([last[i % m] for i in range(h)])


def linear_trend(train: np.ndarray, h: int) -> np.ndarray:
    t = np.arange(len(train))
    slope, intercept = np.polyfit(t, train, 1)
    return intercept + slope * np.arange(len(train), len(train) + h)


def holt_winters(train: np.ndarray, h: int, m: int = SEASON) -> np.ndarray:
    """ETS(A,Ad,A): additive damped trend + additive daily seasonality, via statsmodels."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            fit = ExponentialSmoothing(
                train, trend="add", damped_trend=True, seasonal="add", seasonal_periods=m
            ).fit(optimized=True)
            out = np.asarray(fit.forecast(h), dtype=float)
            if np.all(np.isfinite(out)):
                return out
        except Exception:  # noqa: BLE001 - fall back below on any optimiser failure
            pass
    return seasonal_naive(train, h, m)


def _lag_matrix(y: np.ndarray, hours: np.ndarray, lags: int):
    X, t = [], []
    for i in range(lags, len(y)):
        X.append(np.r_[y[i - lags : i], np.sin(2 * np.pi * hours[i] / 24), np.cos(2 * np.pi * hours[i] / 24)])
        t.append(y[i])
    return np.array(X), np.array(t)


def gbm_lags(train: np.ndarray, h: int, start_hour: int = 0, lags: int = SEASON) -> np.ndarray:
    """Gradient boosting on the previous 24 hourly values + hour-of-day, forecast recursively."""
    hours = (start_hour + np.arange(len(train) + h)) % 24
    # work on level-removed values so trees can track drift
    base = float(np.mean(train[-SEASON:]))
    y = train - base
    X, t = _lag_matrix(y, hours[: len(train)], lags)
    if len(X) < 10:
        return seasonal_naive(train, h)
    model = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, random_state=0)
    model.fit(X, t)
    hist = list(y[-lags:])
    out = []
    for k in range(h):
        hr = hours[len(train) + k]
        x = np.r_[hist[-lags:], np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)]
        p = float(model.predict(x.reshape(1, -1))[0])
        out.append(p)
        hist.append(p)
    return np.array(out) + base


def run_forecaster(name: str, train: np.ndarray, h: int, start_hour: int = 0) -> np.ndarray:
    if name == "naive":
        return naive(train, h)
    if name == "seasonal_naive":
        return seasonal_naive(train, h)
    if name == "linear":
        return linear_trend(train, h)
    if name == "ets":
        return holt_winters(train, h)
    if name == "gbm":
        return gbm_lags(train, h, start_hour=start_hour)
    raise ValueError(f"unknown forecaster {name!r}")


def mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def mase(y: np.ndarray, yhat: np.ndarray, train: np.ndarray, m: int = SEASON) -> float | None:
    """MAE scaled by the in-sample seasonal-naive MAE (m=24). <1 beats in-sample seasonal naive."""
    if len(train) <= m:
        return None
    scale = float(np.mean(np.abs(train[m:] - train[:-m])))
    if scale <= 1e-12:
        return None
    return mae(y, yhat) / scale


@dataclass
class ForecastResult:
    method: str
    mae: float
    mase: float | None
    yhat: np.ndarray


def compare_forecasters(hourly: pd.Series, holdout: int = HOLDOUT) -> tuple[list[ForecastResult], pd.Series]:
    """Hold out the last `holdout` hours; fit on the rest; score every forecaster."""
    if len(hourly) < MIN_TRAIN + holdout:
        raise ValueError("series too short for the forecast comparison")
    train = hourly.iloc[:-holdout].to_numpy(dtype=float)
    test = hourly.iloc[-holdout:]
    start_hour = int(hourly.index[0].hour)
    nonneg = bool(train.min() >= 0)  # byte/request/percent counters cannot be negative
    results = []
    for name in FORECASTERS:
        # start_hour is the hour of the first training point; only gbm uses it
        yhat = run_forecaster(name, train, holdout, start_hour=start_hour)
        if nonneg:
            yhat = np.maximum(yhat, 0.0)
        results.append(
            ForecastResult(name, mae(test.to_numpy(), yhat), mase(test.to_numpy(), yhat, train), yhat)
        )
    return results, test


def best_method(results: list[ForecastResult]) -> ForecastResult:
    scored = [r for r in results if r.mase is not None] or results
    return min(scored, key=lambda r: (r.mase if r.mase is not None else r.mae))
