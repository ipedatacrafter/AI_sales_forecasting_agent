"""December ROFO1 review: trend (Sep, Oct actual + Nov forecast), forecast, year-on-year and month-on-month, alerts.

Definitions (per SKU)
  trend level      = average of the trend months: actual where the month is closed, forecast where it is not
                     (default: Sep 2026 actual, Oct 2026 actual, Nov 2026 forecast).
  trend last year  = average of the same three calendar months one year earlier (actuals only).
  YoY trend        = trend level / trend last year - 1.
  YoY ROFO1        = ROFO1 for the target month / same month last year actual - 1.
  MoM ROFO1        = ROFO1 for the target month / forecast for the month before it - 1.
  MoM forecast     = forecast for the target month / forecast for the month before it - 1.
  dev vs trend     = (ROFO1 - trend level) / trend level.
  dev vs forecast  = (ROFO1 - forecast for target) / forecast for target.
Alerts
  HIGH    : ROFO1 deviates more than THRESHOLD from BOTH the trend and the forecast.
  MEDIUM  : deviates on one basis only, or the trend is falling more than THRESHOLD year on year while ROFO1 is above trend.
  LOW     : small volume (ROFO1 below SMALL_UNITS): percentages are unreliable, read the units.
Oct 2026 is used as an actual when listed in trend_actual. The caller decides this; the module does not hide it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

THRESHOLD = 0.20
SMALL_UNITS = 20


def _key(x) -> pd.Series:
    return pd.to_datetime(x).dt.to_period("M").dt.to_timestamp()


def _actual_lookup(actuals: pd.DataFrame, exclude=()) -> pd.Series:
    a = actuals[["sku", "month", "sales"]].copy()
    a["month"] = _key(a["month"]); a["sku"] = a["sku"].astype(str)
    a = a[a["sales"].notna() & ~a["month"].dt.strftime("%Y-%m").isin(list(exclude))]
    return a.set_index(["sku", "month"])["sales"]


def _fc_lookup(forecast: pd.DataFrame) -> pd.Series:
    f = forecast[["sku", "target_period", "forecast_value"]].copy()
    f["target_period"] = _key(f["target_period"]); f["sku"] = f["sku"].astype(str)
    return f.groupby(["sku", "target_period"])["forecast_value"].sum()


def review(actuals: pd.DataFrame, rofo1: pd.DataFrame, forecast: pd.DataFrame, target: str,
           trend_actual=("2026-09", "2026-10"), trend_forecast=("2026-11",), exclude_months=(),
           segments: pd.Series | None = None, threshold: float = THRESHOLD) -> pd.DataFrame:
    t = pd.Timestamp(target + "-01")
    trend_months = [pd.Timestamp(m + "-01") for m in trend_actual] + [pd.Timestamp(m + "-01") for m in trend_forecast]
    trend_months = sorted(trend_months)
    prev = t - pd.DateOffset(months=1)
    act = _actual_lookup(actuals, exclude_months); fc = _fc_lookup(forecast)
    r1 = rofo1.copy(); r1["sku"] = r1["sku"].astype(str); r1["month"] = _key(r1["month"])
    r1 = r1[r1["month"] == t].dropna(subset=["value"]).set_index("sku")["value"]

    tr_act = set(pd.Timestamp(m + "-01") for m in trend_actual)
    rows = []
    for sku in r1.index:
        vals = {}
        ok = True
        for m in trend_months:
            if m in tr_act:
                v = act.get((sku, m), np.nan)
            else:
                v = fc.get((sku, m), np.nan)
            if pd.isna(v):
                ok = False
            vals[m] = v
        if not ok:
            continue
        trend = float(np.mean(list(vals.values())))
        ly_vals = [act.get((sku, m - pd.DateOffset(years=1)), np.nan) for m in trend_months]
        trend_ly = float(np.mean(ly_vals)) if not any(pd.isna(ly_vals)) else np.nan
        rofo_ly = act.get((sku, t - pd.DateOffset(years=1)), np.nan)
        f_t = fc.get((sku, t), np.nan)
        f_prev = fc.get((sku, prev), np.nan)
        if pd.isna(f_prev) or f_prev <= 0:              # no forecast for last month: use its actual if closed
            f_prev = act.get((sku, prev), np.nan)
        rf = float(r1[sku])
        row = {"sku": sku}
        for m in trend_months:
            row[m.strftime("%b %Y") + (" (A)" if m in tr_act else " (F)")] = vals[m]
        row.update({"trend_level": trend, "trend_last_year": trend_ly,
                    "yoy_trend": trend / trend_ly - 1 if trend_ly and trend_ly > 0 else np.nan,
                    "rofo1": rf, "rofo1_last_year": rofo_ly,
                    "yoy_rofo1": rf / rofo_ly - 1 if rofo_ly and rofo_ly > 0 else np.nan,
                    "prev_month_forecast": f_prev, "mom_rofo1": rf / f_prev - 1 if not pd.isna(f_prev) and f_prev > 0 else np.nan,
                    "forecast": f_t, "mom_forecast": f_t / f_prev - 1 if not pd.isna(f_prev) and f_prev > 0 else np.nan,
                    "dev_vs_trend": (rf - trend) / trend if trend > 0 else np.nan,
                    "dev_vs_forecast": (rf - f_t) / f_t if f_t and f_t > 0 else np.nan,
                    "gap_units_vs_trend": rf - trend, "gap_units_vs_forecast": rf - f_t if not pd.isna(f_t) else np.nan})
        rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["flag_trend"] = np.where(df.dev_vs_trend.abs() > threshold, "HIGH", "ok")
    df["flag_forecast"] = np.where(df.dev_vs_forecast.abs() > threshold, "HIGH", "ok")
    df["trend_direction"] = np.where(df.yoy_trend > threshold, "RISING", np.where(df.yoy_trend < -threshold, "FALLING", "FLAT"))
    if segments is not None:
        df.insert(1, "segment", df["sku"].map(segments))
    return df.sort_values("gap_units_vs_trend", key=lambda x: x.abs(), ascending=False).reset_index(drop=True)


def alerts(df: pd.DataFrame, threshold: float = THRESHOLD) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        reasons = []
        t_flag = abs(r.dev_vs_trend) > threshold if not pd.isna(r.dev_vs_trend) else False
        f_flag = abs(r.dev_vs_forecast) > threshold if not pd.isna(r.dev_vs_forecast) else False
        falling_above = (not pd.isna(r.yoy_trend)) and r.yoy_trend < -threshold and r.rofo1 > r.trend_level
        if t_flag:
            reasons.append(f"ROFO1 {r.dev_vs_trend:+.0%} vs trend")
        if f_flag:
            reasons.append(f"ROFO1 {r.dev_vs_forecast:+.0%} vs forecast")
        if falling_above:
            reasons.append(f"trend {r.yoy_trend:+.0%} YoY but ROFO1 above trend")
        if not reasons:
            continue
        sev = "HIGH" if ((t_flag and f_flag) or falling_above) else "MEDIUM"
        if r.rofo1 < SMALL_UNITS:          # small volume: percentages are unreliable, read the units
            sev = "LOW"
        rows.append({"severity": sev, "sku": r.sku, "segment": getattr(r, "segment", ""), "rofo1": r.rofo1,
                     "trend_level": round(r.trend_level, 1), "forecast": round(r.forecast, 1) if not pd.isna(r.forecast) else np.nan,
                     "gap_units_vs_trend": round(r.gap_units_vs_trend, 1), "reasons": "; ".join(reasons)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return out.assign(_o=out.severity.map(order)).sort_values(["_o", "gap_units_vs_trend"], key=lambda s: s.abs() if s.name == "gap_units_vs_trend" else s).drop(columns="_o").reset_index(drop=True)


def segment_totals(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("segment")[["trend_level", "rofo1", "forecast", "rofo1_last_year", "prev_month_forecast"]].sum(min_count=1)
    g["ROFO1 vs trend"] = g.rofo1 / g.trend_level - 1
    g["ROFO1 vs forecast"] = g.rofo1 / g.forecast - 1
    g["ROFO1 YoY"] = g.rofo1 / g.rofo1_last_year - 1
    g["ROFO1 MoM (vs last month forecast)"] = g.rofo1 / g.prev_month_forecast - 1
    return g.reset_index()


def summary(df: pd.DataFrame, al: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["No SKU has a complete trend, ROFO1 and forecast to compare."]
    tot = df[["trend_level", "rofo1", "forecast", "rofo1_last_year", "prev_month_forecast"]].sum()
    out = [f"{len(df)} SKUs compared. Total ROFO1 {tot.rofo1:,.0f} against trend {tot.trend_level:,.0f} "
           f"({tot.rofo1 / tot.trend_level - 1:+.1%}), forecast {tot.forecast:,.0f} ({tot.rofo1 / tot.forecast - 1:+.1%}), "
           f"last year {tot.rofo1_last_year:,.0f} ({tot.rofo1 / tot.rofo1_last_year - 1:+.1%} YoY), "
           f"last month's forecast {tot.prev_month_forecast:,.0f} ({tot.rofo1 / tot.prev_month_forecast - 1:+.1%} MoM)."]
    counts = al.severity.value_counts() if not al.empty else pd.Series(dtype=int)
    out.append(f"Alerts: {int(counts.get('HIGH', 0))} HIGH, {int(counts.get('MEDIUM', 0))} MEDIUM, {int(counts.get('LOW', 0))} LOW.")
    return out


def review_month(actuals: pd.DataFrame, plans: pd.DataFrame, forecast: pd.DataFrame, target: str, last_actual: str,
                 segments: pd.Series | None = None, exclude_months=(), threshold: float = THRESHOLD) -> pd.DataFrame:
    """Any month, chosen in the dashboard filter. Trend = the 3 months before the target: actual where the month is closed
    (<= last_actual), forecast where it is not. Compares the target's ROFO1 with the trend, the forecast, last year and the
    previous month's forecast. S&OP, ROFO2 and ROFO3 for the target are added for reference when they exist."""
    t = pd.Timestamp(target + "-01"); last = pd.Timestamp(last_actual + "-01")
    back = [t - pd.DateOffset(months=k) for k in (3, 2, 1)]
    trend_actual = [m.strftime("%Y-%m") for m in back if m <= last]
    trend_forecast = [m.strftime("%Y-%m") for m in back if m > last]
    p = plans.copy(); p["month"] = _key(p["month"]); p["sku"] = p["sku"].astype(str)
    r1 = p[(p.plan_type == "ROFO1") & (p.month == t)][["sku", "month", "value"]]
    df = review(actuals, r1, forecast, target, trend_actual=trend_actual, trend_forecast=trend_forecast,
                exclude_months=exclude_months, segments=segments, threshold=threshold)
    if df.empty:
        return df
    for pt in ("S&OP", "ROFO2", "ROFO3"):
        col = p[(p.plan_type == pt) & (p.month == t)].groupby("sku")["value"].sum()
        df[pt] = df["sku"].map(col)
    df["status"] = np.where(df.dev_vs_forecast > threshold, "OVER-FORECAST (plan above forecast)",
                   np.where(df.dev_vs_forecast < -threshold, "UNDER-FORECAST (plan below forecast)", "within ±{:.0%}".format(threshold)))
    return df
