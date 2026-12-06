"""Exponential smoothing (ETS) forecasters. Same contract as baselines: f(history, h) -> np.ndarray(h).

- ses           : level only. A weighted average where recent months count more (weight alpha is fitted).
- holt_damped   : level + trend that flattens out. Safer than a straight-line trend on short series.
- ets_seasonal  : level + 12-month additive seasonality (needs >= 24 months, i.e. two full cycles).
All forecasts are clipped at zero (sales cannot be negative). A failed fit raises ModelFitError so the
caller can fall back to a simpler model instead of crashing.
"""
from __future__ import annotations

import warnings
from functools import wraps

import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.forecasting.baseline import InsufficientHistoryError, _arr

MAX_H = 12
ALPHA_BOUNDS = (0.05, 0.9)  # cap the level weight: alpha = 1 would make SES identical to naive


class ModelFitError(RuntimeError):
    """The model could not be fitted on this history."""


def memo_forecast(fn):
    """Fit once per (history) and reuse for any horizon <= MAX_H. Backtests ask for h=1,2,3 on the same history."""
    cache: dict[bytes, np.ndarray] = {}

    @wraps(fn)
    def wrapper(history, h: int) -> np.ndarray:
        a = _arr(history)
        if h > MAX_H:
            return fn(a, h)
        key = a.tobytes()
        if key not in cache:
            cache[key] = fn(a, MAX_H)
        return cache[key][:h].copy()
    wrapper.cache = cache
    return wrapper


def _fit_predict(a: np.ndarray, h: int, **kw) -> np.ndarray:
    if not np.all(np.isfinite(a)):
        raise ModelFitError("history contains NaN/inf")
    if np.all(a == a[0]):  # constant series (incl. all zeros): nothing to fit
        return np.full(h, max(a[0], 0.0))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(a, initialization_method="estimated", bounds={"smoothing_level": ALPHA_BOUNDS}, **kw).fit()
            f = np.asarray(fit.forecast(h), dtype=float)
    except Exception as exc:
        raise ModelFitError(str(exc)) from exc
    if not np.all(np.isfinite(f)):
        raise ModelFitError("non-finite forecast")
    return np.clip(f, 0.0, None)


@memo_forecast
def ses(history, h: int) -> np.ndarray:
    a = _arr(history)
    if len(a) < 3:
        raise InsufficientHistoryError(f"ses needs >= 3 observations, got {len(a)}")
    return _fit_predict(a, h, trend=None, seasonal=None)


@memo_forecast
def holt_damped(history, h: int) -> np.ndarray:
    a = _arr(history)
    if len(a) < 10:
        raise InsufficientHistoryError(f"holt_damped needs >= 10 observations, got {len(a)}")
    return _fit_predict(a, h, trend="add", damped_trend=True, seasonal=None)


@memo_forecast
def ets_seasonal(history, h: int) -> np.ndarray:
    a = _arr(history)
    if len(a) < 24:
        raise InsufficientHistoryError(f"ets_seasonal needs >= 24 observations (2 seasons), got {len(a)}")
    return _fit_predict(a, h, trend=None, seasonal="add", seasonal_periods=12)
