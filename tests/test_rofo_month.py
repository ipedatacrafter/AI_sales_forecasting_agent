"""Month filter: trend months switch between actual and forecast depending on the last closed month."""
import pandas as pd
import pytest

from src.analysis.rofo_review import review_month


@pytest.fixture
def data():
    months = pd.date_range("2025-06-01", "2026-10-01", freq="MS")
    act = pd.DataFrame({"sku": ["A"] * len(months), "month": months, "sales": [100.0] * len(months)})
    plans = pd.DataFrame([{"sku": "A", "month": pd.Timestamp("2026-12-01"), "plan_type": "ROFO1", "value": 120.0},
                          {"sku": "A", "month": pd.Timestamp("2026-12-01"), "plan_type": "S&OP", "value": 110.0}])
    fc = pd.DataFrame({"sku": ["A"] * 4, "target_period": pd.to_datetime(["2026-11-01", "2026-12-01", "2027-01-01", "2026-10-01"]),
                       "forecast_value": [100.0, 100.0, 100.0, 100.0]})
    return act, plans, fc


def test_trend_uses_actuals_for_closed_months_and_forecast_for_open(data):
    act, plans, fc = data
    df = review_month(act, plans, fc, "2026-12", last_actual="2026-10")
    assert "Nov 2026 (F)" in df.columns and "Oct 2026 (A)" in df.columns
    assert df.loc[0, "trend_level"] == pytest.approx(100)          # Sep, Oct actual 100; Nov forecast 100
    assert df.loc[0, "dev_vs_forecast"] == pytest.approx(0.20)     # 120 vs 100


def test_month_filter_moves_the_window(data):
    act, plans, fc = data
    p2 = pd.concat([plans, pd.DataFrame([{"sku": "A", "month": pd.Timestamp("2026-11-01"), "plan_type": "ROFO1", "value": 90.0}])])
    df = review_month(act, p2, fc, "2026-11", last_actual="2026-09")
    assert "Oct 2026 (F)" in df.columns                             # Oct is not closed, so it is a forecast here
    assert df.loc[0, "rofo1"] == 90


def test_status_labels_and_reference_plans(data):
    act, plans, fc = data
    plans = plans.assign(value=lambda d: d.value.where(d.plan_type != "ROFO1", 130.0))   # +30% vs forecast 100
    df = review_month(act, plans, fc, "2026-12", last_actual="2026-10")
    assert df.loc[0, "status"].startswith("OVER-FORECAST")
    assert review_month(act, data[1], fc, "2026-12", last_actual="2026-10").loc[0, "status"].startswith("within")
    assert df.loc[0, "S&OP"] == 110
