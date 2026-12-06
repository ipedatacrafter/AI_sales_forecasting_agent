"""Baseline forecasters. Every fancier model must beat these to earn its place.

Contract: f(history: 1-D array of past actuals in time order, h: int) -> np.ndarray of length h.
They only ever see `history`, so they cannot leak future data. Too little history raises
InsufficientHistoryError so the caller can skip that SKU instead of crashing the run.
"""
from __future__ import annotations

from functools import partial
from typing import Callable

import numpy as np


class InsufficientHistoryError(ValueError):
    """Not enough past data for this method."""


def _arr(history) -> np.ndarray:
    a = np.asarray(history, dtype=float)
    if a.ndim != 1:
        raise ValueError("history must be 1-D")
    return a


def naive(history, h: int) -> np.ndarray:
    """Forecast = last actual, repeated."""
    a = _arr(history)
    if len(a) < 1:
        raise InsufficientHistoryError("naive needs >= 1 observation")
    return np.full(h, a[-1])


def moving_average(history, h: int, window: int = 3) -> np.ndarray:
    """Forecast = mean of the last `window` actuals, repeated. Smooths noise, lags real trends."""
    a = _arr(history)
    if len(a) < window:
        raise InsufficientHistoryError(f"moving_average({window}) needs >= {window} observations, got {len(a)}")
    return np.full(h, a[-window:].mean())


def seasonal_naive(history, h: int, season: int = 12) -> np.ndarray:
    """Forecast = the value from the same calendar month one season ago.

    Needs at least one full season. With <12 real months this is NOT usable on real data.
    """
    a = _arr(history)
    if len(a) < season:
        raise InsufficientHistoryError(f"seasonal_naive needs >= {season} observations, got {len(a)}")
    last_cycle = a[-season:]
    return np.array([last_cycle[i % season] for i in range(h)])


BASELINES: dict[str, Callable] = {
    "naive": naive,
    "ma3": partial(moving_average, window=3),
    "ma6": partial(moving_average, window=6),
    "seasonal_naive": seasonal_naive,
}
