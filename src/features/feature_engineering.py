"""Turn the monthly panel into a supervised-learning table for ML forecasting.

One row = one SKU at one ORIGIN month (the last month the model is allowed to see) for a horizon h.
Target = sales h months after the origin. Every feature uses data at or before the origin only.

Scaling: SKUs differ ~100x in volume and tree models cannot extrapolate, so the target and all lag/rolling
features are divided by the SKU's recent average (`scale`). The model learns "next month vs my recent normal";
predictions are multiplied back by `scale`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig

LAGS = (1, 2, 3, 6, 12)
ROLL_MEAN = (3, 6, 12)
ROLL_STD = (3, 6)
SCALE_WINDOW, SCALE_MIN = 6, 3
MIN_HISTORY = 3
Y_CLIP = 5.0  # scaled target capped at 5x recent normal when TRAINING (robustness to one-off spikes)

NUMERIC = ([f"lag_{k}" for k in LAGS] + [f"roll_mean_{w}" for w in ROLL_MEAN] + [f"roll_std_{w}" for w in ROLL_STD]
           + ["same_month_last_year", "zero_share_6", "age_months", "log_scale", "month_sin", "month_cos", "quarter"])


def feature_columns(df: pd.DataFrame) -> list[str]:
    return NUMERIC + sorted(c for c in df.columns if c.startswith("seg_"))


def build_supervised(real: pd.DataFrame, cfg: DataConfig, h: int) -> pd.DataFrame:
    """`real` = contiguous monthly panel (one row per SKU-month). Returns rows for every usable origin,
    including the latest origins whose target is still unknown (y = NaN) - those are the rows we forecast."""
    t, dt, sk = cfg.target_col, cfg.date_col, cfg.sku_col
    rows = []
    for code, g in real.sort_values(dt).groupby(sk):
        y = g[t].to_numpy(dtype=float); months = pd.DatetimeIndex(g[dt]); n = len(y)
        seg = g[cfg.segment_col].iloc[-1] if cfg.segment_col in g.columns else "all"
        for i in range(MIN_HISTORY - 1, n):                      # i = position of the origin month
            past = y[: i + 1]                                    # everything the model may see
            recent = past[-SCALE_WINDOW:]
            scale = recent.mean() if len(recent) >= SCALE_MIN else np.nan
            if not np.isfinite(scale) or scale <= 0:
                continue                                         # no recent sales: nothing to scale by
            r = {sk: code, "origin": months[i], "target_month": months[i] + pd.DateOffset(months=h), "h": h, "scale": scale,
                 "segment": seg}
            for k in LAGS:
                r[f"lag_{k}"] = past[-k] / scale if len(past) >= k else np.nan
            for w in ROLL_MEAN:
                r[f"roll_mean_{w}"] = past[-w:].mean() / scale if len(past) >= w else np.nan
            for w in ROLL_STD:
                r[f"roll_std_{w}"] = past[-w:].std(ddof=0) / scale if len(past) >= w else np.nan
            j = i + h - 12                                       # same calendar month as the target, one year earlier
            r["same_month_last_year"] = past[j] / scale if 0 <= j <= i else np.nan
            r["zero_share_6"] = float((recent == 0).mean())
            r["age_months"] = i + 1
            r["log_scale"] = np.log1p(scale)
            m = r["target_month"].month
            r["month_sin"], r["month_cos"], r["quarter"] = np.sin(2 * np.pi * m / 12), np.cos(2 * np.pi * m / 12), (m - 1) // 3 + 1
            r["y"] = y[i + h] if i + h < n else np.nan
            rows.append(r)
    df = pd.DataFrame(rows)
    df["y_scaled"] = (df["y"] / df["scale"]).clip(upper=Y_CLIP)
    return pd.concat([df, pd.get_dummies(df["segment"], prefix="seg", dtype=float)], axis=1)
