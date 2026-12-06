"""ROFO1 justification: expected values worked by hand in the comments."""
import pandas as pd
import pytest

from src.analysis.rofo_check import justify


@pytest.fixture
def hist():
    # Jan 2025 - Sep 2026: flat 100 every month in 2025 and 2026 => seasonal and run-rate both 100 (YoY ratio 1.0)
    months = pd.date_range("2025-01-01", "2026-09-01", freq="MS")
    return pd.DataFrame({"month": months, "sales": [100.0] * len(months)})


def test_flat_history_supports_a_flat_rofo1(hist):
    r = justify(hist, 100, "2026-11")
    assert r["benchmark"] == pytest.approx(100)
    assert r["verdict"] == "SUPPORTED BY TREND"


def test_rofo1_far_above_trend_is_flagged(hist):
    r = justify(hist, 130, "2026-11")   # 130 vs 100 benchmark = +30%
    assert r["deviation_pct"] == pytest.approx(0.30)
    assert r["verdict"] == "HIGHER THAN TREND"


def test_placeholder_months_are_excluded(hist):
    h = pd.concat([hist, pd.DataFrame({"month": [pd.Timestamp("2026-10-01")], "sales": [999.0]})])
    r = justify(h, 100, "2026-11", exclude_months=("2026-10",))   # Oct 999 would otherwise distort the run-rate
    assert r["last_closed_month"] == "2026-09"
    assert r["run_rate_3m"] == pytest.approx(100)


def test_short_history_is_refused(hist):
    with pytest.raises(ValueError):
        justify(hist.head(5), 100, "2026-11")
