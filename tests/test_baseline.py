import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig
from src.forecasting import evaluation as ev
from src.forecasting.baseline import (BASELINES, InsufficientHistoryError, moving_average, naive, seasonal_naive)
from src.forecasting.baseline_eval import common_sample, rolling_one_step, score

CFG = DataConfig(target_col="SALES", source_col="Data_Source", extra_cols=())


# ---------- forecasters ----------
def test_naive_repeats_last_value():
    assert naive([1, 2, 7], 3).tolist() == [7, 7, 7]


def test_moving_average_uses_only_last_window():
    assert moving_average([100, 2, 4, 6], 2, window=3).tolist() == [4, 4]


def test_seasonal_naive_repeats_cycle():
    hist = list(range(1, 13))                                   # one full year 1..12
    assert seasonal_naive(hist, 14).tolist() == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2]


@pytest.mark.parametrize("fn,hist", [(naive, []), (moving_average, [1, 2]), (seasonal_naive, list(range(11)))])
def test_insufficient_history_raises(fn, hist):
    with pytest.raises(InsufficientHistoryError):
        fn(hist, 1)


def test_all_baselines_return_requested_horizon():
    hist = list(range(1, 25))
    for name, fn in BASELINES.items():
        assert len(fn(hist, 6)) == 6, name


# ---------- metrics ----------
def test_metrics_known_values_and_sign():
    a, f = [10, 20], [15, 15]
    assert ev.mae(a, f) == 5 and ev.rmse(a, f) == 5
    assert ev.wape(a, f) == pytest.approx(10 / 30)
    assert ev.bias(a, f) == 0                                    # +5 and -5 cancel
    assert ev.bias([10], [13]) == pytest.approx(0.3)             # positive = over-forecast


def test_wape_handles_zero_actuals():
    assert np.isnan(ev.wape([0, 0], [1, 1]))
    assert ev.wape([0, 10], [5, 10]) == pytest.approx(0.5)       # zero actual row doesn't crash or blow up


def test_metric_shape_mismatch():
    with pytest.raises(ValueError):
        ev.mae([1, 2], [1])


# ---------- rolling evaluation ----------
def panel(values, code="a", start="2026-01-01"):
    months = pd.date_range(start, periods=len(values), freq="MS")
    df = pd.DataFrame({"Month": months, "Code": code, "SALES": values, "S&OP": 10.0, "ROFO1": 20.0,
                       "Data_Source": "Actual", "is_provisional": False})
    df["SKU"], df["SEGMENT"] = "n", "EV"
    return df


def test_rolling_uses_only_past_and_no_leakage():
    base = panel([10, 20, 30, 40, 50, 60])
    t = [pd.Timestamp("2026-05-01")]
    r1 = rolling_one_step(base, CFG, t)
    altered = base.copy(); altered.loc[altered.Month >= "2026-05-01", "SALES"] = 9999   # change target & future
    r2 = rolling_one_step(altered, CFG, t)
    f1 = r1.set_index("method").forecast; f2 = r2.set_index("method").forecast
    for m in ("naive", "ma3"):
        assert f1[m] == f2[m]                                    # forecast unaffected by target/future values
    assert r1.set_index("method").loc["naive", "forecast"] == 40
    assert r1.set_index("method").loc["ma3", "forecast"] == 30   # mean(20,30,40)
    assert r1.set_index("method").loc["naive", "actual"] == 50


def test_rolling_skips_methods_without_enough_history_and_unlaunched_skus():
    r = rolling_one_step(panel([10, 20, 30]), CFG, [pd.Timestamp("2026-03-01"), pd.Timestamp("2026-09-01")])
    assert set(r.method) == {"naive", "S&OP", "ROFO1"}           # ma3/ma6/seasonal need more history
    assert (r.target == "2026-03-01").all()                      # Sep 2026 not in SKU's series -> skipped


def test_seasonal_naive_never_scored_on_short_real_history():
    r = rolling_one_step(panel(list(range(1, 11))), CFG, list(pd.date_range("2026-04-01", "2026-10-01", freq="MS")))
    assert "seasonal_naive" not in set(r.method)


def test_plan_blank_counts_as_zero_only_when_the_month_has_plans():
    a = panel([10, 20, 30], code="a"); a["S&OP"] = np.nan          # blank for this SKU
    b = panel([10, 20, 30], code="b")                              # other SKU has a plan that month
    r = rolling_one_step(pd.concat([a, b]), CFG, [pd.Timestamp("2026-03-01")])
    assert r[(r.method == "S&OP") & (r.Code == "a")].forecast.iloc[0] == 0   # blank among plans = planned nothing
    b["S&OP"] = np.nan                                             # now NO SKU has a plan: plans not available
    r2 = rolling_one_step(pd.concat([a, b]), CFG, [pd.Timestamp("2026-03-01")])
    assert "S&OP" not in set(r2.method) and "ROFO1" in set(r2.method)


def test_common_sample_is_like_for_like():
    r = pd.DataFrame({"Code": ["a", "a", "b"], "target": pd.Timestamp("2026-01-01"),
                      "method": ["x", "y", "x"], "forecast": 1.0, "actual": 1.0})
    assert set(common_sample(r).Code) == {"a"}                   # SKU b lacks method y


def test_score_groups():
    r = pd.DataFrame({"Code": "a", "target": 0, "method": ["x", "x", "y"], "forecast": [12, 8, 10], "actual": [10, 10, 10]})
    s = score(r).set_index("method")
    assert s.loc["x", "WAPE"] == pytest.approx(0.2) and s.loc["y", "WAPE"] == 0


# ---------- multi-horizon ----------
def test_horizon_history_stops_h_months_before_target_and_no_leakage():
    from src.forecasting.baseline_eval import rolling_horizon
    base = panel([10, 20, 30, 40, 50, 60])
    t = [pd.Timestamp("2026-06-01")]
    r1 = rolling_horizon(base, CFG, t, h=3, plan_cols={})
    # target Jun, h=3 -> history is Jan..Mar only -> naive forecast = Mar value = 30
    assert r1.set_index("method").loc["naive", "forecast"] == 30
    altered = base.copy(); altered.loc[altered.Month >= "2026-04-01", "SALES"] = 9999   # change months after the origin
    r2 = rolling_horizon(altered, CFG, t, h=3, plan_cols={})
    assert r2.set_index("method").loc["naive", "forecast"] == 30


def test_seasonal_naive_horizon_picks_same_month_last_year():
    from src.forecasting.baseline_eval import rolling_horizon
    p = panel(list(range(1, 25)), start="2024-01-01")        # 24 months, value = month index
    t = [pd.Timestamp("2025-12-01")]                          # target = month 24
    r = rolling_horizon(p, CFG, t, h=2, plan_cols={}).set_index("method")
    assert r.loc["seasonal_naive", "forecast"] == 12          # same month one year earlier (Dec 2024 = 12)
    assert r.loc["naive", "forecast"] == 22                   # last value before the 2-month gap (Oct 2025 = 22)


def test_plan_columns_scored_at_requested_horizon_only():
    from src.forecasting.baseline_eval import rolling_horizon
    r = rolling_horizon(panel([10, 20, 30, 40]), CFG, [pd.Timestamp("2026-04-01")], h=2, methods={}, plan_cols={"ROFO1": "ROFO1"})
    assert set(r.method) == {"ROFO1"}
