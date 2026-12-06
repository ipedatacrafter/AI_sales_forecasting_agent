"""Phase 2: exploratory demand analysis. Pure functions (DataFrame in -> DataFrame out) so they are testable.

All analysis uses REAL data only: Data_Source == 'Actual' and not provisional. The synthetic 2025 months
are excluded on purpose - any growth or seasonality 'found' there would just be my generating assumptions.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig


def real_view(panel: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    m = ~panel["is_provisional"]
    if cfg.source_col and cfg.source_col in panel.columns:
        m &= panel[cfg.source_col] == "Actual"
    return panel[m].copy()


def monthly_by_segment(real: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    return real.pivot_table(index=cfg.date_col, columns=cfg.segment_col, values=cfg.target_col, aggfunc="sum").fillna(0)


def segment_index(monthly_seg: pd.DataFrame) -> pd.DataFrame:
    """Each month / that segment's average month. 1.0 = typical. NOT proof of seasonality with <24 months."""
    return monthly_seg / monthly_seg.mean()


def abc_class(share_cum: float, a: float = 0.80, b: float = 0.95) -> str:
    return "A" if share_cum <= a else ("B" if share_cum <= b else "C")


def xyz_class(cv: float, x: float = 0.5, y: float = 1.0) -> str:
    if pd.isna(cv):
        return "n/a"
    return "X" if cv < x else ("Y" if cv < y else "Z")


def _growth(s: pd.Series, window: int = 3, min_months: int = 6, yoy_lag: int = 12, allow_fallback: bool = True) -> dict:
    """Change in monthly sales. With >= window+12 months: last `window` months vs the SAME months a year
    earlier (removes seasonality). Otherwise: last `window` vs first `window` months."""
    s = s.reset_index(drop=True)
    too_short_for_yoy = len(s) < window + yoy_lag
    if len(s) < min_months or (too_short_for_yoy and not allow_fallback):
        return {"first_mean": np.nan, "last_mean": np.nan, "change_units": np.nan, "change_pct": np.nan, "slope_pct_per_month": np.nan}
    last = s.iloc[-window:].mean()
    first = s.iloc[-window - yoy_lag:-yoy_lag].mean() if len(s) >= window + yoy_lag else s.iloc[:window].mean()
    mean = s.mean()
    slope = np.polyfit(np.arange(len(s)), s.values, 1)[0] if mean > 0 else np.nan
    return {"first_mean": first, "last_mean": last, "change_units": last - first,
            "change_pct": (last - first) / first if first > 0 else np.nan,
            "slope_pct_per_month": slope / mean if mean > 0 else np.nan}


def sku_summary(real: pd.DataFrame, cfg: DataConfig, last_months: int | None = None) -> pd.DataFrame:
    """Per-SKU stats. `last_months` restricts volume/variability stats to the trailing window (growth always
    uses the full series so year-over-year comparison is possible)."""
    t, sk, dt = cfg.target_col, cfg.sku_col, cfg.date_col
    n_months = real[dt].nunique()
    cutoff = real[dt].max() - pd.DateOffset(months=last_months - 1) if last_months else None
    rows = []
    for code, g_full in real.sort_values(dt).groupby(sk):
        growth = _growth(g_full[t], allow_fallback=n_months < 15)
        g = g_full if cutoff is None else g_full[g_full[dt] >= cutoff]
        if g.empty:
            continue
        s = g[t]
        nz = s[s > 0]
        mean = s.mean()
        cv = s.std(ddof=0) / mean if mean > 0 else np.nan
        adi = len(s) / len(nz) if len(nz) else np.inf
        cv2 = (nz.std(ddof=0) / nz.mean()) ** 2 if len(nz) > 1 else np.nan
        rows.append({sk: code, cfg.name_col: g[cfg.name_col].iloc[-1], cfg.segment_col: g[cfg.segment_col].iloc[-1],
                     "months": len(s), "total": s.sum(), "mean_monthly": mean, "cv": cv,
                     "zero_months": int((s == 0).sum()), "zero_share": float((s == 0).mean()),
                     "adi": adi, "cv2_nonzero": cv2, **growth})
    out = pd.DataFrame(rows).sort_values("total", ascending=False).reset_index(drop=True)
    tot = out["total"].sum()
    out["share"] = out["total"] / tot
    out["cum_share"] = out["share"].cumsum()
    # classify by the share *before* adding this SKU so the SKU that crosses 80% is still 'A'
    out["abc"] = (out["cum_share"] - out["share"]).map(abc_class)
    out["xyz"] = out["cv"].map(xyz_class)
    return out


def growth_leaders(summary: pd.DataFrame, n: int = 8, min_mean: float = 30.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Largest absolute change in units/month (last 3 vs first 3 months), among SKUs big enough to matter."""
    s = summary[(summary["mean_monthly"] >= min_mean) & summary["change_units"].notna()]
    up = s[s["change_units"] > 0].sort_values("change_units", ascending=False).head(n)
    down = s[s["change_units"] < 0].sort_values("change_units").head(n)
    return up, down


def sales_matrix(real: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    return real.pivot_table(index=cfg.sku_col, columns=cfg.date_col, values=cfg.target_col, aggfunc="sum")


def plan_vs_actual_monthly(real: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    cols = [cfg.target_col, *[c for c in cfg.plan_cols if c in real.columns]]
    return real.groupby(cfg.date_col)[cols].sum(min_count=1)


def calendar_index(monthly: pd.Series) -> pd.DataFrame:
    """Rows = calendar month 1-12, columns = year. Value = that month / that year's average month (1.0 = typical).
    Years with < 12 months are marked by the caller as partial; their average only covers months present."""
    d = monthly.to_frame("v"); d["year"] = d.index.year; d["m"] = d.index.month
    d["idx"] = d["v"] / d.groupby("year")["v"].transform("mean")
    return d.pivot(index="m", columns="year", values="idx")


def seasonal_repeatability(idx: pd.DataFrame, years: tuple[int, int]) -> float:
    """Correlation of the monthly shape between two years. High = the same months are strong/weak each year."""
    a, b = idx[years[0]], idx[years[1]]
    return float(a.corr(b))
