"""Plan vs sales analysis tests. Expected values are worked out by hand in the comments."""
import numpy as np
import pandas as pd
import pytest

from src.analysis.plan_analysis import (monthly_vs_plan, next_month_vs_current, plan_grid, plan_scorecard,
                                        revision_summary, rofo_revisions)


@pytest.fixture
def data():
    # One SKU, Jan-Mar 2026 actuals: 100, 200, 300. Plans for Jan-Apr.
    actuals = pd.DataFrame({"sku": ["A"] * 3, "month": pd.to_datetime(["2026-01-01", "2026-02-01", "2026-03-01"]),
                            "sales_quantity": [100.0, 200.0, 300.0]})
    rows = []
    plan_values = {  # plan: {month: value}
        "S&OP": {"2026-01-01": 110, "2026-02-01": 150, "2026-03-01": 300, "2026-04-01": 400},
        "ROFO1": {"2026-01-01": 120, "2026-02-01": 210, "2026-03-01": 330},
        "ROFO2": {"2026-01-01": 100, "2026-02-01": 230, "2026-03-01": 310},
        "ROFO3": {"2026-01-01": 90, "2026-02-01": 250, "2026-03-01": 290},
    }
    for plan, months in plan_values.items():
        for m, v in months.items():
            rows.append({"sku": "A", "month": pd.Timestamp(m), "plan_type": plan, "value": float(v)})
    return actuals, pd.DataFrame(rows)


def test_grid_puts_plans_next_to_sales(data):
    g = plan_grid(*data)
    jan = g[g.month == "2026-01-01"].iloc[0]
    assert (jan.sales, jan["S&OP"], jan["ROFO1"], jan["ROFO2"], jan["ROFO3"]) == (100, 110, 120, 100, 90)
    apr = g[g.month == "2026-04-01"].iloc[0]
    assert np.isnan(apr.sales)                      # plan-only month: no sales yet


def test_monthly_sales_vs_sop_deviation_and_direction(data):
    m = monthly_vs_plan(plan_grid(*data), "S&OP").set_index("month")
    # Jan: plan 110 vs 100 -> +10 = +10% -> OVER-FORECAST
    assert m.loc["2026-01-01", "deviation"] == 10
    assert m.loc["2026-01-01", "deviation_pct"] == pytest.approx(0.10)
    assert m.loc["2026-01-01", "direction"] == "OVER-FORECAST"
    # Feb: plan 150 vs 200 -> -50 = -25% -> UNDER-FORECAST
    assert m.loc["2026-02-01", "direction"] == "UNDER-FORECAST"
    # Mar: plan 300 vs 300 -> ON TARGET
    assert m.loc["2026-03-01", "direction"] == "ON TARGET"
    assert "2026-04-01" not in m.index              # no sales yet, not counted


def test_next_month_plan_compared_with_current_sales(data):
    n = next_month_vs_current(plan_grid(*data), "S&OP").set_index("month")
    # Current Jan sales 100; next month (Feb) S&OP 150 -> +50%: PLAN ABOVE CURRENT
    assert n.loc["2026-01-01", "plan_next"] == 150
    assert n.loc["2026-01-01", "change_pct"] == pytest.approx(0.5)
    assert n.loc["2026-01-01", "direction"] == "PLAN ABOVE CURRENT"
    # Current Mar sales 300; next month Apr S&OP 400 -> +33%
    assert n.loc["2026-03-01", "next_month"] == pd.Timestamp("2026-04-01")
    assert n.loc["2026-03-01", "change_pct"] == pytest.approx(1 / 3)
    # Current Feb 200; next month Mar S&OP 300 -> +50%
    assert n.loc["2026-02-01", "direction"] == "PLAN ABOVE CURRENT"


def test_scorecard_uses_only_rows_where_every_plan_exists(data):
    s = plan_scorecard(plan_grid(*data)).set_index("plan_type")
    # Common rows: Jan, Feb, Mar (April has no sales). Sales total = 600.
    assert s.loc["S&OP", "rows"] == 3
    # S&OP plans sum to 110 + 150 + 300 = 560 against sales 600, so bias = (560 - 600) / 600
    assert s.loc["S&OP", "bias"] == pytest.approx((110 + 150 + 300 - 600) / 600)
    assert s.loc["S&OP", "WAPE"] == pytest.approx((10 + 50 + 0) / 600)
    assert s.loc["ROFO3", "horizon_months"] == 3


def test_rofo_revisions_show_direction_of_changes(data):
    rev = rofo_revisions(plan_grid(*data)).set_index("month")
    jan = rev.loc["2026-01-01"]
    assert jan.rev_3_to_2 == 10         # ROFO3 90 -> ROFO2 100
    assert jan.rev_2_to_1 == 20         # ROFO2 100 -> ROFO1 120
    assert jan.closest == "ROFO2"       # |100-100| = 0 is the closest
    feb = rev.loc["2026-02-01"]
    assert feb.closest == "ROFO1"       # |210-200| = 10 is closest to 200


def test_revision_summary_describes_upward_drift(data):
    s = revision_summary(rofo_revisions(plan_grid(*data)))
    assert s["rev_2_to_1_pct"] > 0      # planners raised the number as the month came closer
    assert "raised" in s["text"]


def test_filters_by_sku_and_month(data):
    actuals, plans = data
    g = plan_grid(actuals, plans, skus=["Z"])          # unknown SKU: nothing
    assert g.empty
    g = plan_grid(actuals, plans, start="2026-02-01", end="2026-02-28")
    assert list(g.month.dt.strftime("%Y-%m")) == ["2026-02"]


def test_plans_for_missing_sku_are_ignored_not_zeroed(data):
    actuals, plans = data
    extra = pd.DataFrame([{"sku": "B", "month": pd.Timestamp("2026-01-01"), "plan_type": "S&OP", "value": 50.0}])
    g = plan_grid(actuals, pd.concat([plans, extra]))
    b = g[g.sku == "B"]
    assert b.sales.isna().all()                         # no sales for B: not counted as zero sales
    m = monthly_vs_plan(g, "S&OP")
    assert m.loc[m.month == "2026-01-01", "skus"].iloc[0] == 1   # only SKU A is compared
