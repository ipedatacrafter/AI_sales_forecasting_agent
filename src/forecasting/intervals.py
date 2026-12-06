"""Prediction intervals from the model's own backtest errors (empirical, distribution-free).

For each model and horizon we collect ratio = actual / forecast over the backtest and take its 10th and 90th
percentiles. Interval = forecast x [q10, q90] -> an ~80% range IF the future behaves like the backtest period.
It is a statement about past error, not a guarantee.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LO, HI = 0.10, 0.90
MIN_POINTS = 30
DEFAULT = (0.6, 1.5)


def _q(g) -> tuple[float, float]:
    return min(float(g.r.quantile(LO)), 1.0), max(float(g.r.quantile(HI)), 1.0)


def interval_quantiles(long: pd.DataFrame, exclude_months: tuple[str, ...] = (), sku_class: dict | None = None) -> dict:
    """Keys: (method, h, class) when sku_class (e.g. ABC volume class) is given and there are enough points,
    then (method, h), then ("_default", h). Big steady SKUs get narrower ranges than small erratic ones."""
    x = long[(long.forecast > 0) & (long.actual >= 0)]
    x = x[~x.target.dt.strftime("%Y-%m").isin(exclude_months)]
    x = x.assign(r=(x.actual / x.forecast).clip(upper=10))
    out = {}
    if sku_class:
        x = x.assign(cls=x.Code.map(sku_class))
        for (m, h, c), g in x.dropna(subset=["cls"]).groupby(["method", "h", "cls"]):
            if len(g) >= MIN_POINTS:
                out[(m, int(h), c)] = _q(g)
    for (m, h), g in x.groupby(["method", "h"]):
        if len(g) >= MIN_POINTS:
            out[(m, int(h))] = _q(g)
    for h, g in x[x.method == "naive"].groupby("h"):
        out[("_default", int(h))] = _q(g)
    return out


def total_range(f: pd.Series, lo: pd.Series, hi: pd.Series) -> tuple[float, float]:
    """Approximate range for a SUM of SKU forecasts, assuming SKU errors are independent (adding SKU bounds would
    overstate it because errors partly cancel)."""
    tot = float(f.sum())
    return max(0.0, tot - float(np.sqrt(((f - lo) ** 2).sum()))), tot + float(np.sqrt(((hi - f) ** 2).sum()))


def bounds(q: dict, method: str, h_sel: int, h: int, value: float, cls: str | None = None) -> tuple[float, float]:
    lo, hi = (q.get((method, h_sel, cls)) if cls else None) or q.get((method, h_sel)) or q.get(("_default", h_sel)) or DEFAULT
    if h > h_sel:                                        # beyond the tested horizon: widen
        k = float(np.sqrt(h / h_sel)); lo, hi = max(0.0, 1 - (1 - lo) * k), 1 + (hi - 1) * k
    return max(0.0, value * lo), max(0.0, value * hi)
