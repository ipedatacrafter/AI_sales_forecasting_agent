"""Next-month ROFO1 review: each SKU's ROFO1 against (a) the current sales trend and (b) the system forecast, separately.

Definitions
  trend level   = average actual of the last N closed months (N = 2 or 3; default 3)
  trend change  = average of the last N months vs the N months before them (direction of sales)
  dev vs trend  = (ROFO1 - trend level) / trend level
  dev vs fcst   = (ROFO1 - forecast) / forecast
  A SKU is HIGHLY DEVIATED on a basis when its absolute deviation is above THRESHOLD.
Placeholder months (exclude_months) are never used as actuals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD = 0.20


def _clean_actuals(actuals: pd.DataFrame, exclude_months=()) -> pd.DataFrame:
    a = actuals[["sku", "month", "sales"]].copy()
    a["month"] = pd.to_datetime(a["month"]).dt.to_period("M").dt.to_timestamp()
    a = a[a["sales"].notna() & ~a["month"].dt.strftime("%Y-%m").isin(list(exclude_months))]
    return a


def sku_review(actuals: pd.DataFrame, rofo1: pd.DataFrame, forecast: pd.DataFrame, target: str, n: int = 3,
               threshold: float = THRESHOLD, exclude_months=(), segments: pd.Series | None = None) -> pd.DataFrame:
    """actuals: sku, month, sales.  rofo1: sku, month, value.  forecast: sku, target_period, forecast_value.
    target: 'YYYY-MM' (the month being reviewed).  Only SKUs with ROFO1 AND a forecast for the target are compared."""
    if n not in (2, 3):
        raise ValueError("n must be 2 or 3 months")
    t = pd.Timestamp(target + "-01")
    a = _clean_actuals(actuals, exclude_months)
    a = a[a["month"] < t]
    rows = []
    r1 = rofo1[pd.to_datetime(rofo1["month"]).dt.to_period("M").dt.to_timestamp() == t][["sku", "value"]].rename(columns={"value": "rofo1"})
    fc = forecast[pd.to_datetime(forecast["target_period"]).dt.to_period("M").dt.to_timestamp() == t][["sku", "forecast_value"]].rename(columns={"forecast_value": "forecast"})
    for sku, g in a.groupby("sku"):
        months = sorted(g["month"].unique())
        if len(months) < 2 * n:
            continue
        s = g.set_index("month")["sales"]
        last = s.loc[months[-n:]]; prev = s.loc[months[-2 * n:-n]]
        rows.append({"sku": sku, "trend_level": last.mean(), "trend_change": last.mean() / prev.mean() - 1 if prev.mean() > 0 else np.nan,
                     "last_month_sales": s.loc[months[-1]], "last_closed": months[-1].strftime("%Y-%m")})
    tr = pd.DataFrame(rows)
    if tr.empty:
        return tr
    df = tr.merge(r1, on="sku", how="inner").merge(fc, on="sku", how="inner")
    df["dev_vs_trend"] = np.where(df.trend_level > 0, (df.rofo1 - df.trend_level) / df.trend_level, np.nan)
    df["dev_vs_forecast"] = np.where(df.forecast > 0, (df.rofo1 - df.forecast) / df.forecast, np.nan)
    df["flag_trend"] = np.where(df.dev_vs_trend.abs() > threshold, "HIGH", "ok")
    df["flag_forecast"] = np.where(df.dev_vs_forecast.abs() > threshold, "HIGH", "ok")
    df["gap_units_vs_trend"] = df.rofo1 - df.trend_level
    df["gap_units_vs_forecast"] = df.rofo1 - df.forecast
    df["trend_direction"] = np.where(df.trend_change > threshold, "RISING", np.where(df.trend_change < -threshold, "FALLING", "FLAT"))
    if segments is not None:
        df["segment"] = df["sku"].map(segments)
    return df.sort_values("dev_vs_trend", key=lambda x: x.abs(), ascending=False).reset_index(drop=True)


def flagged(df: pd.DataFrame, basis: str) -> pd.DataFrame:
    """SKUs highly deviated on one basis only: basis = 'trend' or 'forecast'. Sorted by unit gap so big SKUs come first."""
    col_flag = f"flag_{basis}"; col_gap = f"gap_units_vs_{basis}"
    x = df[df[col_flag] == "HIGH"].copy()
    return x.reindex(x[col_gap].abs().sort_values(ascending=False).index)


def summary(df: pd.DataFrame, rofo1_total: float | None = None, forecast_total: float | None = None) -> list[str]:
    if df.empty:
        return ["No SKU has ROFO1 and a forecast for this month together with enough actuals to compare."]
    out = [f"{len(df)} SKU(s) compared (ROFO1 and forecast both present)."]
    out.append(f"Against the current trend: {int((df.flag_trend == 'HIGH').sum())} SKU(s) deviate more than {THRESHOLD:.0%}; "
               f"{int(((df.flag_trend == 'HIGH') & (df.dev_vs_trend > 0)).sum())} above trend, "
               f"{int(((df.flag_trend == 'HIGH') & (df.dev_vs_trend < 0)).sum())} below.")
    out.append(f"Against the system forecast: {int((df.flag_forecast == 'HIGH').sum())} SKU(s) deviate more than {THRESHOLD:.0%}; "
               f"{int(((df.flag_forecast == 'HIGH') & (df.dev_vs_forecast > 0)).sum())} above forecast, "
               f"{int(((df.flag_forecast == 'HIGH') & (df.dev_vs_forecast < 0)).sum())} below.")
    if rofo1_total is not None and forecast_total is not None and forecast_total > 0:
        out.append(f"In total, ROFO1 is {(rofo1_total - forecast_total) / forecast_total:+.1%} against the forecast on these SKUs.")
    big = df.reindex(df.gap_units_vs_trend.abs().sort_values(ascending=False).index).head(3)
    out.append("Largest unit gaps against trend: " + "; ".join(f"SKU {r.sku} {r.gap_units_vs_trend:+,.0f} units" for r in big.itertuples()) + ".")
    both = df[(df.flag_trend == 'HIGH') & (df.flag_forecast == 'HIGH')]
    out.append(f"Highly deviated on both bases: {len(both)} SKU(s). These need the planner's explanation first.")
    falling = df[(df.trend_direction == 'FALLING') & (df.dev_vs_trend > THRESHOLD)]
    if not falling.empty:
        out.append(f"{len(falling)} SKU(s) have falling sales but a ROFO1 above trend: the plan assumes a recovery the sales do not show.")
    return out
