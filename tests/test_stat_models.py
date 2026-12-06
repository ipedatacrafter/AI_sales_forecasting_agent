import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig
from src.forecasting.baseline import InsufficientHistoryError
from src.forecasting.baseline_eval import rolling_horizon
from src.forecasting.ets import ModelFitError, holt_damped, ses
from src.forecasting.intermittent import croston, sba, tsb
from src.forecasting.seasonality import SegmentSeasonality, classical_month_index
from src.forecasting.significance import combine, paired_wape_diff
from src.forecasting.stat_models import STAT_MODELS, seasonal


# ---------- ETS ----------
def test_ses_constant_and_zero_series():
    assert np.allclose(ses([7] * 10, 3), 7)
    assert np.allclose(ses([0] * 10, 2), 0)


def test_ses_follows_level_shift_but_not_instantly():
    f = ses([10] * 10 + [20] * 5, 1)[0]
    assert 15 < f < 20


def test_ses_never_negative_and_needs_history():
    assert (ses([5, 0, 0, 1, 0, 3, 0, 0], 3) >= 0).all()
    with pytest.raises(InsufficientHistoryError):
        ses([1, 2], 1)


def test_holt_damped_trend_up_nonnegative_and_min_history():
    y = np.arange(10, 40, 2.0)
    f = holt_damped(y, 3)
    assert f[0] > y[:5].mean() and (f >= 0).all()
    with pytest.raises(InsufficientHistoryError):
        holt_damped([1, 2, 3], 1)


def test_nan_history_is_a_fit_error_not_a_crash():
    with pytest.raises(ModelFitError):
        ses([1, 2, np.nan, 4], 1)


# ---------- intermittent ----------
def test_croston_hand_calculation():
    # y=[0,5,0,0,5,0]: z=5, p goes 2 -> 2.1 at the second demand => forecast 5/2.1
    assert croston([0, 5, 0, 0, 5, 0], 1)[0] == pytest.approx(5 / 2.1)


def test_sba_is_croston_times_bias_factor():
    y = [0, 5, 0, 0, 5, 0]
    assert sba(y, 1, alpha=0.1)[0] == pytest.approx(croston(y, 1, alpha=0.1)[0] * 0.95)


def test_tsb_hand_calculation():
    assert tsb([0, 5, 0, 0, 5, 0], 1)[0] == pytest.approx(1.663785, abs=1e-4)


def test_tsb_decays_when_demand_stops_but_croston_does_not():
    live, dead = [5] * 6, [5] * 6 + [0] * 12
    assert tsb(dead, 1)[0] < tsb(live, 1)[0] * 0.6
    assert croston(dead, 1)[0] == pytest.approx(croston(live, 1)[0], rel=0.2)   # Croston barely reacts


def test_intermittent_all_zero_and_empty():
    assert (croston([0, 0, 0], 2) == 0).all() and (tsb([0, 0], 1) == 0).all()
    with pytest.raises(InsufficientHistoryError):
        croston([], 1)


# ---------- seasonality ----------
PATTERN = np.array([1.3, 1.4, 1.1, 1.0, 1.0, 0.9, 0.9, 0.8, 1.0, 0.9, 0.8, 0.9])
PATTERN = PATTERN / PATTERN.mean()


def _series(n, trend=0.0):
    idx = pd.date_range("2024-01-01", periods=n, freq="MS")
    return pd.Series([(100 + trend * i) * PATTERN[d.month - 1] for i, d in enumerate(idx)], index=idx)


def test_index_recovers_known_pattern_even_with_trend():
    for trend in (0.0, 2.0):
        est = classical_month_index(_series(36, trend), shrink=1.0)
        assert np.allclose(est, PATTERN, atol=0.03)


def test_index_shrinks_toward_one_and_needs_24_months():
    full = classical_month_index(_series(36), shrink=1.0)
    half = classical_month_index(_series(36), shrink=0.5)
    assert np.allclose(half - 1, (full - 1) / 2, atol=1e-6)
    assert classical_month_index(_series(23)) is None


def test_segment_seasonality_uses_only_past_months():
    s = _series(36)
    real = pd.DataFrame({"Month": s.index, "SEGMENT": "X", "sales": s.values})
    cutoff = pd.Timestamp("2025-12-01")
    a = SegmentSeasonality(real, DataConfig()).index_at("X", cutoff)
    altered = real.copy(); altered.loc[altered.Month > cutoff, "sales"] = 99999     # wreck the future
    b = SegmentSeasonality(altered, DataConfig()).index_at("X", cutoff)
    assert np.array_equal(a, b)


def test_seasonal_wrapper_reseasonalises_target_months():
    idx = PATTERN.copy()
    hist_months = np.arange(1, 13)
    ctx = {"seasonal_index": idx, "hist_months": hist_months, "last_hist_month": pd.Timestamp("2025-12-01")}
    f = seasonal(lambda y, h: np.full(h, y.mean()))(100 * idx[hist_months - 1], 2, ctx)
    assert np.allclose(f, [100 * idx[0], 100 * idx[1]])                  # next months are Jan, Feb
    with pytest.raises(InsufficientHistoryError):
        seasonal(lambda y, h: y)(np.ones(5), 1, {"seasonal_index": None})


def test_rolling_skips_seasonal_models_without_index():
    p = pd.DataFrame({"Month": pd.date_range("2026-01-01", periods=8, freq="MS"), "Code": "a", "sales": range(1, 9),
                      "SKU": "n", "SEGMENT": "EV", "is_provisional": False})
    r = rolling_horizon(p, DataConfig(), [pd.Timestamp("2026-08-01")], h=1, methods={"ses_seas": STAT_MODELS["ses_seas"], "ses": ses}, plan_cols={})
    assert set(r.method) == {"ses"}


# ---------- significance ----------
def _long(n_sku=20, better_noise=0.1):
    rng = np.random.default_rng(1); rows = []
    for k in range(n_sku):
        for t in range(6):
            a = 100 + 10 * rng.normal()
            rows += [(f"s{k}", t, "good", a * (1 + better_noise * rng.normal()), a), (f"s{k}", t, "bad", a * (1 + 0.5 * rng.normal()), a)]
    return pd.DataFrame(rows, columns=["Code", "target", "method", "forecast", "actual"])


def test_bootstrap_detects_real_difference_and_zero_difference():
    L = _long()
    r = paired_wape_diff(L, "good", "bad")
    assert r["diff"] < 0 and r["hi"] < 0                                 # good is reliably better
    same = paired_wape_diff(L, "good", "good")
    assert same["diff"] == 0 and same["lo"] == 0 == same["hi"]


def test_combine_is_equal_weight_average():
    L = pd.DataFrame({"Code": ["a", "a"], "target": [1, 1], "method": ["x", "y"], "forecast": [10.0, 20.0], "actual": [12.0, 12.0]})
    c = combine(L, "x", "y", "avg")
    assert c.forecast.iloc[0] == 15 and c.method.iloc[0] == "avg" and c.actual.iloc[0] == 12


# ---------- Holt-Winters (SKU-level seasonality) ----------
def test_holt_winters_learns_a_clean_seasonal_pattern_and_needs_two_seasons():
    from src.forecasting.ets import ets_seasonal
    s = _series(36)                                            # 3 clean years of PATTERN at level 100
    f = ets_seasonal(s.values, 12)
    assert np.allclose(f, 100 * PATTERN, rtol=0.08) and (f >= 0).all()
    with pytest.raises(InsufficientHistoryError):
        ets_seasonal(s.values[:23], 1)


def test_fitted_models_are_cached_per_history_and_horizon_consistent():
    y = np.array([10, 12, 9, 14, 11, 13, 12, 15, 11, 14, 13, 16.0])
    assert ses(y, 3)[0] == ses(y, 1)[0]                        # same fit reused for any horizon
    assert len(ses(y, 6)) == 6
