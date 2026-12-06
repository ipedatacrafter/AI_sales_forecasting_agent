import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.config import DataConfig
from src.features.feature_engineering import build_supervised, feature_columns
from src.forecasting.ml_eval import split_at, walk_forward_ml

CFG = DataConfig()


def real(values, code="a", start="2024-01-01", seg="EV"):
    m = pd.date_range(start, periods=len(values), freq="MS")
    return pd.DataFrame({"Month": m, "Code": code, "sales": np.asarray(values, float), "SEGMENT": seg, "SKU": "n"})


def row(sup, origin):
    return sup[sup.origin == pd.Timestamp(origin)].iloc[0]


def test_lags_rolling_and_target_are_relative_to_the_origin():
    y = list(range(10, 34))                                    # 24 months: 10..33
    sup = build_supervised(real(y), CFG, h=2)
    r = row(sup, "2025-06-01")                                 # origin = month index 17, value 27
    s = r.scale
    assert s == pytest.approx(np.mean([22, 23, 24, 25, 26, 27]))
    assert r.lag_1 * s == pytest.approx(27) and r.lag_3 * s == pytest.approx(25) and r.lag_12 * s == pytest.approx(16)
    assert r.roll_mean_3 * s == pytest.approx(26)
    assert r.y == 29 and r.target_month == pd.Timestamp("2025-08-01")           # origin + 2 months
    assert r.same_month_last_year * s == pytest.approx(17)                      # Aug 2024 = index 7


def test_features_never_use_data_after_the_origin():
    y = list(np.random.default_rng(0).integers(20, 60, 30))
    a = build_supervised(real(y), CFG, h=1)
    y2 = y.copy(); y2[20:] = [9999] * 10                         # wreck everything after month index 19
    b = build_supervised(real(y2), CFG, h=1)
    cols = feature_columns(a)
    ra, rb = row(a, "2025-08-01"), row(b, "2025-08-01")         # origin = index 19
    assert np.allclose(ra[cols].astype(float), rb[cols].astype(float), equal_nan=True) and ra.scale == rb.scale


def test_short_history_gives_nan_lags_not_wrong_values_and_latest_origin_has_no_target():
    sup = build_supervised(real([5, 6, 7, 8]), CFG, h=1)
    assert np.isnan(row(sup, "2024-03-01").lag_6) and np.isnan(row(sup, "2024-03-01").roll_mean_12)
    assert np.isnan(row(sup, "2024-04-01").y)                    # last month: target is in the future
    assert sup.origin.min() == pd.Timestamp("2024-03-01")        # needs 3 months of history


def test_rows_with_no_recent_sales_are_skipped_and_spikes_are_clipped_for_training():
    sup = build_supervised(real([5, 0, 0, 0, 0, 0, 0, 0, 0, 50]), CFG, h=1)
    assert pd.Timestamp("2024-09-01") not in set(sup.origin)     # last 6 months all zero -> no scale
    sup2 = build_supervised(real([1, 1, 1, 100, 1]), CFG, h=1)
    assert row(sup2, "2024-03-01").y == 100 and row(sup2, "2024-03-01").y_scaled == 5.0


def test_split_trains_only_on_targets_already_known_at_the_origin():
    sup = pd.concat([build_supervised(real(range(10, 40), code=c), CFG, h=3) for c in "ab"])
    t = pd.Timestamp("2026-01-01"); train, test = split_at(sup, t, 3)
    origin = pd.Timestamp("2025-10-01")
    assert (train.target_month <= origin).all() and train.y.notna().all()
    assert (test.origin == origin).all() and (test.target_month == t).all()
    assert train.origin.max() == pd.Timestamp("2025-07-01")      # 3-month gap between last train origin and test origin


def test_walk_forward_ml_returns_unscaled_nonnegative_forecasts_and_skips_thin_folds():
    sup = pd.concat([build_supervised(real(np.full(30, 100.0 * (k + 1)), code=f"s{k}"), CFG, h=1) for k in range(12)])
    r = walk_forward_ml(sup, [pd.Timestamp("2026-03-01"), pd.Timestamp("2024-05-01")], 1, {"dummy": lambda: DummyRegressor()})
    assert set(r.target) == {pd.Timestamp("2026-03-01")}         # the early fold has too few training rows
    assert len(r) == 12 and (r.forecast >= 0).all()
    assert np.allclose(r.forecast, r.actual)                     # flat series: scaled mean 1 x scale = the level
