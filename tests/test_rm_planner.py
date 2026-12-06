"""Order planner. Values worked by hand in the comments. As-of date 5 Dec 2026."""
import pandas as pd
import pytest

from src.materials.planner import plan_orders

AS_OF = "2026-12-05"


def req(rm="A", per_month=100.0, months=("2026-12-01", "2027-01-01", "2027-02-01")):
    return pd.DataFrame({"target_period": pd.to_datetime(list(months)), "rm_code": [rm] * len(months), "rm_type": "PP",
                         "unit": "kg", "rm_qty": [per_month] * len(months), "description": "test"})


def supply(stock=None, po=None, lead=None):
    return {"Stock": pd.DataFrame({"rm_code": ["A"], "on_hand_qty": [stock]}) if stock is not None else pd.DataFrame(columns=["rm_code", "on_hand_qty"]),
            "Open_PO": pd.DataFrame(po or [], columns=["rm_code", "po_number", "qty", "receipt_date"]).astype({"receipt_date": "datetime64[ns]"}),
            "Lead_Time": pd.DataFrame(lead or [], columns=["rm_code", "lead_time_days", "moq"])}


def test_shortage_and_overdue_release():
    # 150 on hand: Dec 150-100=50, Jan 50-100=-50, Feb -50-100=-150 -> need by 1 Jan 2027; lead 30 days -> release 2 Dec 2026 (passed)
    plan, _ = plan_orders(req(), supply(stock=150.0, lead=[("A", 30, 0)]), AS_OF)
    r = plan.iloc[0]
    assert r.first_shortage_month == pd.Timestamp("2027-01-01")
    assert r.release_by == pd.Timestamp("2026-12-02")
    assert r.order_qty == pytest.approx(150)                     # largest shortfall over the horizon is 150 (Feb)
    assert r.status.startswith("OVERDUE")


def test_order_by_date_when_release_is_in_future():
    # 150 on hand + 0 PO, lead 60 days -> release 2 Nov is past; use lead 10 days -> release 22 Dec 2026
    plan, _ = plan_orders(req(), supply(stock=150.0, lead=[("A", 10, 0)]), AS_OF)
    assert plan.iloc[0].release_by == pd.Timestamp("2026-12-22")
    assert plan.iloc[0].status == "ORDER by 22 Dec 2026"


def test_incoming_po_covers_the_gap():
    # PO 100 arrives 10 Jan 2027: Dec 50, Jan 50+100-100=50, Feb 50-100=-50 -> shortage in Feb only, order 50
    po = [("A", "PO1", 100.0, "2027-01-10")]
    plan, bal = plan_orders(req(), supply(stock=150.0, po=po, lead=[("A", 30, 0)]), AS_OF)
    assert plan.iloc[0].first_shortage_month == pd.Timestamp("2027-02-01")
    assert plan.iloc[0].order_qty == pytest.approx(50)
    assert list(bal.sort_values("month").projected_balance) == pytest.approx([50, 50, -50])


def test_moq_raises_the_order_and_missing_lead_time_uses_default():
    plan, _ = plan_orders(req(), supply(stock=150.0, lead=[("A", None, 500)]), AS_OF)
    r = plan.iloc[0]
    assert r.order_qty == 500                                    # shortfall 50, MOQ 500
    assert r.lead_time_source == "default" and r.lead_time_days == 30


def test_no_stock_file_marks_everything_as_to_buy():
    plan, _ = plan_orders(req(), None, AS_OF)
    assert not plan.iloc[0].stock_data
    assert plan.iloc[0].order_qty > 0
