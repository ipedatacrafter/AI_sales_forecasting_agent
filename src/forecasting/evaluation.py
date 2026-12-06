"""Forecast accuracy metrics (Phase 7 extends this). Sign convention: error = forecast - actual,
so positive bias = OVER-forecast."""
from __future__ import annotations

import numpy as np


def _pair(actual, forecast):
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    if a.shape != f.shape:
        raise ValueError("actual and forecast must have the same shape")
    return a, f


def mae(actual, forecast) -> float:
    a, f = _pair(actual, forecast); return float(np.mean(np.abs(f - a)))


def rmse(actual, forecast) -> float:
    a, f = _pair(actual, forecast); return float(np.sqrt(np.mean((f - a) ** 2)))


def wape(actual, forecast) -> float:
    """sum|error| / sum(actual). Volume-weighted; safe with zeros unless ALL actuals are 0."""
    a, f = _pair(actual, forecast); d = a.sum()
    return float(np.abs(f - a).sum() / d) if d > 0 else float("nan")


def bias(actual, forecast) -> float:
    """sum(error) / sum(actual). +0.25 means 25% over-forecast overall."""
    a, f = _pair(actual, forecast); d = a.sum()
    return float((f - a).sum() / d) if d > 0 else float("nan")
