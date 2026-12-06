"""Intermittent-demand forecasters (many zero months). f(history, h) -> np.ndarray(h), flat forecasts.

Idea: split the series into (a) the SIZE of a sale when one happens and (b) HOW OFTEN sales happen,
smooth each separately, and forecast size / interval (= average units per month).
- croston : classic; updates only in months with a sale. Known to over-forecast slightly.
- sba     : Croston x (1 - alpha/2), the Syntetos-Boylan bias correction.
- tsb     : smooths the PROBABILITY of a sale every month, so the forecast decays when a SKU stops selling
            (Croston/SBA keep forecasting forever for a dead SKU).
"""
from __future__ import annotations

import numpy as np

from src.forecasting.baseline import InsufficientHistoryError, _arr

ALPHA = 0.1  # standard smoothing weight for intermittent demand; low = stable


def _croston_rate(a: np.ndarray, alpha: float) -> float:
    nz = np.flatnonzero(a > 0)
    if len(nz) == 0:
        return 0.0
    z = a[nz[0]]            # smoothed demand size
    p = float(nz[0] + 1)    # smoothed interval between sales
    q = 1
    for v in a[nz[0] + 1:]:
        if v > 0:
            z += alpha * (v - z); p += alpha * (q - p); q = 1
        else:
            q += 1
    return z / p


def croston(history, h: int, alpha: float = ALPHA) -> np.ndarray:
    a = _arr(history)
    if len(a) < 2:
        raise InsufficientHistoryError("croston needs >= 2 observations")
    return np.full(h, _croston_rate(a, alpha))


def sba(history, h: int, alpha: float = ALPHA) -> np.ndarray:
    return croston(history, h, alpha) * (1 - alpha / 2)


def tsb(history, h: int, alpha: float = ALPHA, beta: float = ALPHA) -> np.ndarray:
    a = _arr(history)
    if len(a) < 2:
        raise InsufficientHistoryError("tsb needs >= 2 observations")
    nz = a[a > 0]
    if len(nz) == 0:
        return np.zeros(h)
    z, prob = nz[0], float((a > 0).mean())   # start: first sale size, overall sale frequency
    for v in a:
        if v > 0:
            z += alpha * (v - z); prob += beta * (1 - prob)
        else:
            prob += beta * (0 - prob)
    return np.full(h, z * prob)
