"""Plan vs sales analysis: S&OP, ROFO1, ROFO2 and ROFO3 against actual sales.

Conventions (used everywhere in this module):
  deviation     = plan - actual          (positive = plan was above sales = OVER-FORECAST)
  deviation %   = deviation / actual
  WAPE          = sum |plan - actual| / sum actual   (lower is better)
  bias          = sum (plan - actual) / sum actual   (positive = over-forecasting)

Fair comparison: a plan is only compared with sales for the same SKU and month, and only where both exist.
Plans for months with no actuals yet (for example November 2026 while October is the last actual) are reported as
"next month" checks, never as accuracy.

Horizons (confirmed for this company): S&OP 1 month ahead, ROFO1 1 month, ROFO2 2 months, ROFO3 3 months before the month.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PLANS = ["S&OP", "ROFO1", "ROFO2", "ROFO3"]
HORIZON = {"S&OP": 1, "ROFO1": 1, "ROFO2": 2, "ROFO3": 3, "Production": 0}
TOLERANCE = 0.05   # within +/-5% counts as on target


def plan_grid(actuals: pd.DataFrame, plans: pd.DataFrame, skus=None, start=None, end=None) -> pd.DataFrame:
    """One row per SKU-month with sales and each plan column (NaN where missing).

    actuals: sku, month, sales_quantity.   plans: sku, month, plan_type, value.
    """
    a = actuals[["sku", "month", "sales_quantity"]].copy()
    a["month"] = pd.to_datetime(a["month"]).dt.to_period("M").dt.to_timestamp()
    a = a.rename(columns={"sales_quantity": "sales"})
    p = plans.copy()
    p["month"] = pd.to_datetime(p["month"]).dt.to_period("M").dt.to_timestamp()
    p = p.pivot_table(index=["sku", "month"], columns="plan_type", values="value", aggfunc="last").reset_index()
    g = a.merge(p, on=["sku", "month"], how="outer")
    for col in ["sales", *PLANS, "Production"]:
        if col not in g.columns:
            g[col] = np.nan
    if skus is not None:
        g = g[g["sku"].isin(list(skus))]
    if start is not None:
        g = g[g["month"] >= pd.Timestamp(start)]
    if end is not None:
        g = g[g["month"] <= pd.Timestamp(end)]
    return g.sort_values(["month", "sku"]).reset_index(drop=True)


def _label(dev_pct: float, tol: float = TOLERANCE) -> str:
    if pd.isna(dev_pct):
        return "n/a"
    if dev_pct > tol:
        return "OVER-FORECAST"
    if dev_pct < -tol:
        return "UNDER-FORECAST"
    return "ON TARGET"


def monthly_vs_plan(grid: pd.DataFrame, plan: str, tol: float = TOLERANCE) -> pd.DataFrame:
    """Month by month: sales vs one plan, using only SKU-months where both exist."""
    g = grid.dropna(subset=["sales", plan])
    m = g.groupby("month").agg(sales=("sales", "sum"), plan=(plan, "sum"), skus=("sku", "nunique")).reset_index()
    m["deviation"] = m["plan"] - m["sales"]
    m["deviation_pct"] = np.where(m["sales"] > 0, m["deviation"] / m["sales"], np.nan)
    m["abs_error_pct"] = np.where(m["sales"] > 0, m["deviation"].abs() / m["sales"], np.nan)
    m["direction"] = m["deviation_pct"].map(lambda x: _label(x, tol))
    m.insert(1, "plan_type", plan)
    return m


def next_month_vs_current(grid: pd.DataFrame, plan: str = "S&OP", tol: float = TOLERANCE) -> pd.DataFrame:
    """For each month with sales: the plan made for the NEXT month compared with this month's sales.

    Answers: 'the plan for next month is X% above or below where we are now'. Uses SKUs where both values exist.
    """
    g = grid[["sku", "month", "sales", plan]].copy()
    nxt = g.dropna(subset=[plan]).assign(month=lambda d: d["month"] - pd.offsets.MonthBegin(1))
    cur = g.dropna(subset=["sales"])
    j = cur.merge(nxt[["sku", "month", plan]].rename(columns={plan: "plan_next"}), on=["sku", "month"], how="inner")
    if j.empty:
        return pd.DataFrame(columns=["month", "next_month", "sales_now", "plan_next", "change_pct", "direction", "plan_type", "skus"])
    m = j.groupby("month").agg(sales_now=("sales", "sum"), plan_next=("plan_next", "sum"), skus=("sku", "nunique")).reset_index()
    m["next_month"] = m["month"] + pd.offsets.MonthBegin(1)
    m["change_pct"] = np.where(m["sales_now"] > 0, (m["plan_next"] - m["sales_now"]) / m["sales_now"], np.nan)
    m["direction"] = m["change_pct"].map(
        lambda x: "n/a" if pd.isna(x) else "PLAN ABOVE CURRENT" if x > tol else "PLAN BELOW CURRENT" if x < -tol else "IN LINE WITH CURRENT")
    m["plan_type"] = plan
    return m[["month", "next_month", "sales_now", "plan_next", "change_pct", "direction", "plan_type", "skus"]]


def plan_scorecard(grid: pd.DataFrame, plans=PLANS) -> pd.DataFrame:
    """Accuracy of each plan on the SAME rows (SKU-months where every plan and sales exist), so they compare fairly."""
    common = grid.dropna(subset=["sales", *plans])
    rows = []
    for p in plans:
        if common.empty:
            rows.append({"plan_type": p, "rows": 0, "WAPE": np.nan, "bias": np.nan, "horizon_months": HORIZON[p]})
            continue
        err = common[p] - common["sales"]
        rows.append({"plan_type": p, "rows": len(common), "WAPE": err.abs().sum() / common["sales"].sum(),
                     "bias": err.sum() / common["sales"].sum(), "horizon_months": HORIZON[p]})
    return pd.DataFrame(rows)


def rofo_revisions(grid: pd.DataFrame, tol: float = TOLERANCE) -> pd.DataFrame:
    """How the plan for one month changed as it got closer: ROFO3 (3 months ahead) -> ROFO2 -> ROFO1 -> actual."""
    g = grid.dropna(subset=["sales", "ROFO1", "ROFO2", "ROFO3"])
    m = g.groupby("month").agg(sales=("sales", "sum"), ROFO3=("ROFO3", "sum"), ROFO2=("ROFO2", "sum"), ROFO1=("ROFO1", "sum"),
                               skus=("sku", "nunique")).reset_index()
    m["rev_3_to_2"] = m["ROFO2"] - m["ROFO3"]
    m["rev_2_to_1"] = m["ROFO1"] - m["ROFO2"]
    m["rev_3_to_1"] = m["ROFO1"] - m["ROFO3"]
    m["dev_ROFO3_pct"] = (m["ROFO3"] - m["sales"]) / m["sales"]
    m["dev_ROFO2_pct"] = (m["ROFO2"] - m["sales"]) / m["sales"]
    m["dev_ROFO1_pct"] = (m["ROFO1"] - m["sales"]) / m["sales"]
    errs = pd.DataFrame({"ROFO1": (m["ROFO1"] - m["sales"]).abs(), "ROFO2": (m["ROFO2"] - m["sales"]).abs(),
                         "ROFO3": (m["ROFO3"] - m["sales"]).abs()})
    m["closest"] = errs.idxmin(axis=1)
    m["latest_plan_direction"] = m["dev_ROFO1_pct"].map(lambda x: _label(x, tol))
    return m


def revision_summary(rev: pd.DataFrame) -> dict:
    """Plain-language analysis of the ROFO revisions across the selected months."""
    if rev.empty:
        return {"text": "No months have ROFO1, ROFO2 and ROFO3 together with sales, so the revision analysis cannot run."}
    total = rev["sales"].sum()
    r32 = rev["rev_3_to_2"].sum() / total
    r21 = rev["rev_2_to_1"].sum() / total
    counts = rev["closest"].value_counts().to_dict()
    best = max(counts, key=counts.get)
    parts = [
        f"Across {len(rev)} month(s), ROFO2 was {'raised' if r32 > 0 else 'lowered'} by {abs(r32):.1%} of sales compared with ROFO3.",
        f"ROFO1 was {'raised' if r21 > 0 else 'lowered'} by {abs(r21):.1%} of sales compared with ROFO2.",
        f"The plan closest to actual was {best} in {counts[best]} of {len(rev)} month(s).",
    ]
    if r21 > 0 and r32 > 0:
        parts.append("Planners kept raising the number as the month approached, which points to upward optimism in the plans.")
    elif r21 < 0 and r32 < 0:
        parts.append("Planners kept lowering the number as the month approached, which points to conservative plans.")
    return {"text": " ".join(parts), "rev_3_to_2_pct": r32, "rev_2_to_1_pct": r21, "closest_counts": counts}


def scorecard_text(score: pd.DataFrame) -> list[str]:
    """One sentence per plan: its error and whether it over- or under-forecasts."""
    out = []
    for _, r in score.iterrows():
        if pd.isna(r["WAPE"]):
            out.append(f"{r['plan_type']}: no common rows to score.")
            continue
        direction = "over-forecasts" if r["bias"] > TOLERANCE else "under-forecasts" if r["bias"] < -TOLERANCE else "is close to unbiased"
        out.append(f"{r['plan_type']} ({int(r['horizon_months'])} month(s) ahead) {direction}: "
                   f"bias {r['bias']:+.1%}, WAPE {r['WAPE']:.1%} on {int(r['rows'])} SKU-months.")
    return out


def monthly_text(m: pd.DataFrame, plan: str) -> str:
    if m.empty:
        return f"No months with both sales and {plan} yet."
    over = int((m["direction"] == "OVER-FORECAST").sum())
    under = int((m["direction"] == "UNDER-FORECAST").sum())
    on = int((m["direction"] == "ON TARGET").sum())
    return (f"{plan}: {over} month(s) over-forecast, {under} under-forecast, {on} on target (within ±{TOLERANCE:.0%}) "
            f"out of {len(m)} months with sales.")
