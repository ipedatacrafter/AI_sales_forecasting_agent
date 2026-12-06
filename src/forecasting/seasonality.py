"""Seasonal index from SEGMENT totals (pooled, so it is stable) using only data up to the forecast origin.

Why segment level: one SKU with 24 months cannot support 12 seasonal parameters; a segment has far less noise.
Method: classical decomposition. ratio = month / centred 12-month moving average, averaged per calendar month,
normalised to mean 1, then SHRUNK toward 1 (we only have ~2 cycles, so we trust it only partially).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig

SEAS_SHRINK = 0.5
MIN_MONTHS = 24  # two full cycles


def classical_month_index(s: pd.Series, shrink: float = SEAS_SHRINK) -> np.ndarray | None:
    """Array of 12 multipliers (Jan..Dec), or None if < 24 months / a calendar month has no ratio."""
    if len(s) < MIN_MONTHS:
        return None
    m = s.rolling(12).mean()
    cma = (m.shift(-6) + m.shift(-5)) / 2            # 2x12 centred moving average
    ratio = (s / cma.replace(0, np.nan)).dropna()
    by_month = ratio.groupby(ratio.index.month).mean()
    if len(by_month) < 12:
        return None
    idx = by_month.reindex(range(1, 13)).to_numpy()
    idx = idx / idx.mean()
    idx = 1 + shrink * (idx - 1)
    return np.clip(idx, 0.2, None)


class SegmentSeasonality:
    """Caches the index per (segment, last month of history). Uses ONLY months <= last_month (no leakage)."""

    def __init__(self, real: pd.DataFrame, cfg: DataConfig, shrink: float = SEAS_SHRINK):
        self.shrink = shrink
        self.totals = real.pivot_table(index=cfg.date_col, columns=cfg.segment_col, values=cfg.target_col, aggfunc="sum").fillna(0)
        self._cache: dict = {}

    def index_at(self, segment: str, last_month: pd.Timestamp) -> np.ndarray | None:
        key = (segment, pd.Timestamp(last_month))
        if key not in self._cache:
            s = self.totals[segment].loc[:last_month] if segment in self.totals else pd.Series(dtype=float)
            self._cache[key] = classical_month_index(s, self.shrink)
        return self._cache[key]
