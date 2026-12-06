"""Next-month ROFO1 review. Values worked by hand in the comments."""
import pandas as pd
import pytest

from src.analysis.rofo_next import flagged, sku_review


@pytest.fixture
def data():
    # SKU A: Jul-Sep 100 each (trend 100, prior 100). SKU B: Jul-Sep 200, prior 100 (trend 200, rising 100%).
    months = ["2026-07-01", "2026-08-01", "2026-09-01"]
    act = pd.DataFrame({"sku": ["A"] * 3 + ["B"] * 3, "month": pd.to_datetime(months * 2),
                        "sales": [100.0] * 3 + [200.0] * 3})
    act = pd.concat([act, pd.DataFrame({"sku": ["A", "A", "A", "B", "B", "B"],
                                        "month": pd.to_datetime(["2026-04-01", "2026-05-01", "2026-06-01"] * 2),
                                        "sales": [100.0] * 3 + [100.0] * 3})])
    r1 = pd.DataFrame({"sku": ["A", "B"], "month": pd.to_datetime(["2026-12-01"] * 2), "value": [150.0, 120.0]})
    fc = pd.DataFrame({"sku": ["A", "B"], "target_period": pd.to_datetime(["2026-12-01"] * 2), "forecast_value": [100.0, 200.0]})
    return act, r1, fc


def test_dev_vs_trend_and_forecast_are_separate(data):
    df = sku_review(*data, "2026-12", n=3).set_index("sku")
    assert df.loc["A", "dev_vs_trend"] == pytest.approx(0.50)      # 150 vs trend 100
    assert df.loc["A", "dev_vs_forecast"] == pytest.approx(0.50)   # 150 vs forecast 100
    assert df.loc["B", "dev_vs_trend"] == pytest.approx(-0.40)     # 120 vs trend 200
    assert df.loc["B", "dev_vs_forecast"] == pytest.approx(-0.40)  # 120 vs forecast 200


def test_trend_change_flags_rising_and_falling(data):
    df = sku_review(*data, "2026-12", n=3).set_index("sku")
    assert df.loc["B", "trend_change"] == pytest.approx(1.0)       # 200 vs 100 before
    assert df.loc["B", "trend_direction"] == "RISING"


def test_flagged_lists_each_basis_on_its_own(data):
    act, r1, fc = data
    fc2 = fc.copy(); fc2.loc[fc2.sku == "A", "forecast_value"] = 145.0   # A now close to its forecast
    df = sku_review(act, r1, fc2, "2026-12", n=3)
    assert set(flagged(df, "trend").sku) == {"A", "B"}
    assert set(flagged(df, "forecast").sku) == {"B"}                    # A is within 20% of forecast


def test_placeholder_months_excluded_from_trend(data):
    act, r1, fc = data
    oct_row = pd.DataFrame({"sku": ["A"], "month": pd.to_datetime(["2026-10-01"]), "sales": [9999.0]})
    df = sku_review(pd.concat([act, oct_row]), r1, fc, "2026-12", n=3, exclude_months=("2026-10",))
    assert df.set_index("sku").loc["A", "trend_level"] == pytest.approx(100)


def test_n_must_be_2_or_3(data):
    with pytest.raises(ValueError):
        sku_review(*data, "2026-12", n=4)
