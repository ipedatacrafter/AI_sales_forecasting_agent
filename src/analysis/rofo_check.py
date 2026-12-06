"""Justify a month's ROFO1 (1-month-ahead plan) against actual sales history and trend.

Evidence used, all on actuals only (plans never count as history):
  1. Run-rate        : average actual of the last 3 closed months.
  2. Longer run-rate : average actual of the last 6 closed months.
  3. Seasonal        : same month last year, scaled by the recent year-on-year level (last 3 months vs same months last year).
  4. Trend           : last 3 months vs the 3 before (direction and size).
Benchmark = the average of run-rate-3 and seasonal (both are simple and stable with short history).
Verdict: ROFO1 within +/-TOL of the benchmark is SUPPORTED; above is HIGHER THAN TREND; below is LOWER THAN TREND.
A verdict is an input to the S&OP discussion, not a forecast: it says what the planner must be able to explain.

Conventions: deviation % = (ROFO1 - benchmark) / benchmark. Months in exclude_months are not used as actuals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TOL = 0.05


def monthly_actuals(actuals: pd.DataFrame, exclude_months=()) -> pd.Series:
    """actuals: month, sales (sku optional). Returns total sales per month, excluding placeholder months."""
    a = actuals.assign(month=pd.to_datetime(actuals["month"]).dt.to_period("M").dt.to_timestamp())
    a = a[a["sales"].notna()]
    a = a[~a["month"].dt.strftime("%Y-%m").isin(list(exclude_months))]
    return a.groupby("month")["sales"].sum().sort_index()


def justify(actuals: pd.DataFrame, rofo1_total: float, target: str, exclude_months=(), tol: float = TOL) -> dict:
    """actuals: month, sales. rofo1_total: ROFO1 for the target month. target: 'YYYY-MM'."""
    s = monthly_actuals(actuals, exclude_months)
    t = pd.Timestamp(target + "-01")
    hist = s[s.index < t]
    if len(hist) < 7:
        raise ValueError(f"Need at least 7 closed months of actuals before {target}; found {len(hist)}.")
    last3, prev3, last6 = hist.iloc[-3:], hist.iloc[-6:-3], hist.iloc[-6:]
    run3 = float(last3.mean()); run6 = float(last6.mean())
    ly = {}
    for m in last3.index:
        prev = m - pd.DateOffset(years=1)
        if prev in s.index:
            ly[m.strftime("%Y-%m")] = float(s[prev])
    seasonal_base = float(s.get(t - pd.DateOffset(years=1), np.nan))
    yoy_ratio = (float(last3.sum()) / sum(ly[k] for k in ly)) if len(ly) == len(last3) else np.nan
    seasonal = seasonal_base * yoy_ratio if not np.isnan(yoy_ratio) else np.nan
    benchmark = np.nanmean([run3, seasonal]) if not np.isnan(seasonal) else run3
    dev = (rofo1_total - benchmark) / benchmark
    trend = (float(last3.mean()) / float(prev3.mean()) - 1) if len(prev3) == 3 else np.nan
    verdict = "SUPPORTED BY TREND" if abs(dev) <= tol else ("HIGHER THAN TREND" if dev > tol else "LOWER THAN TREND")
    return {"target": target, "rofo1": rofo1_total, "run_rate_3m": run3, "run_rate_6m": run6,
            "same_month_last_year": seasonal_base, "yoy_ratio_last3m": yoy_ratio, "seasonal_estimate": seasonal,
            "benchmark": float(benchmark), "deviation_pct": float(dev), "trend_3m_vs_prev3m": trend,
            "last_closed_month": hist.index[-1].strftime("%Y-%m"), "verdict": verdict}


def text(r: dict) -> list[str]:
    out = [f"ROFO1 for {r['target']} is {r['rofo1']:,.0f}. Benchmark from history is {r['benchmark']:,.0f} "
           f"(last closed month {r['last_closed_month']}). ROFO1 is {r['deviation_pct']:+.1%} against it: {r['verdict']}."]
    out.append(f"Run-rate: last 3 months average {r['run_rate_3m']:,.0f}; last 6 months average {r['run_rate_6m']:,.0f}.")
    if not np.isnan(r["seasonal_estimate"]):
        out.append(f"Seasonal: {r['target']} last year was {r['same_month_last_year']:,.0f}; the last 3 months run "
                   f"{r['yoy_ratio_last3m']:.2f}x last year, so the seasonal estimate is {r['seasonal_estimate']:,.0f}.")
    if not np.isnan(r["trend_3m_vs_prev3m"]):
        out.append(f"Trend: the last 3 months are {r['trend_3m_vs_prev3m']:+.1%} against the 3 months before.")
    return out
