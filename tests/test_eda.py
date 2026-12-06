import numpy as np
import pandas as pd
import pytest

from src.analysis import eda
from src.config import DataConfig

CFG = DataConfig(target_col="SALES", source_col="Data_Source", extra_cols=())


def panel(rows):
    df = pd.DataFrame(rows, columns=["Month", "Code", "SALES", "Data_Source", "is_provisional"])
    df["Month"] = pd.to_datetime(df["Month"]); df["SKU"] = "n" + df["Code"]; df["SEGMENT"] = "EV"
    return df


def test_real_view_excludes_synthetic_and_provisional():
    p = panel([("2025-01-01", "a", 5, "Synthetic", False), ("2026-01-01", "a", 5, "Actual", False), ("2026-11-01", "a", 5, "Actual", True)])
    assert len(eda.real_view(p, CFG)) == 1


def test_abc_and_xyz_boundaries():
    assert [eda.abc_class(x) for x in (0.5, 0.8, 0.9, 0.96)] == ["A", "A", "B", "C"]
    assert [eda.xyz_class(x) for x in (0.1, 0.5, 0.9, 1.0, 3)] == ["X", "Y", "Y", "Z", "Z"]
    assert eda.xyz_class(np.nan) == "n/a"


def _real(series_by_sku):
    rows = []
    for code, vals in series_by_sku.items():
        for i, v in enumerate(vals):
            rows.append((f"2026-{i+1:02d}-01", code, v, "Actual", False))
    return eda.real_view(panel(rows), CFG)


def test_summary_shares_sum_to_one_and_largest_crosses_into_A():
    s = eda.sku_summary(_real({"big": [90] * 6, "mid": [8] * 6, "small": [2] * 6}), CFG)
    assert s["share"].sum() == pytest.approx(1)
    assert s.loc[0, "abc"] == "A"           # a SKU that alone is >80% must still be class A
    assert s["abc"].tolist() == ["A", "B", "C"]


def test_growth_detects_up_and_down_and_needs_history():
    s = eda.sku_summary(_real({"up": [10, 10, 10, 20, 20, 20], "down": [20, 20, 20, 10, 10, 10], "short": [1, 2, 3]}), CFG).set_index("Code")
    assert s.loc["up", "change_units"] == 10 and s.loc["up", "change_pct"] == 1.0
    assert s.loc["down", "change_units"] == -10
    assert np.isnan(s.loc["short", "change_units"])          # < 6 months => no growth claim
    up, down = eda.growth_leaders(s.reset_index(), n=1, min_mean=1)
    assert up.iloc[0]["Code"] == "up" and down.iloc[0]["Code"] == "down"


def test_growth_leaders_ignore_tiny_skus():
    s = eda.sku_summary(_real({"tiny": [0, 0, 1, 1, 5, 5], "ok": [100] * 6}), CFG)
    up, _ = eda.growth_leaders(s, min_mean=30)
    assert "tiny" not in set(up["Code"])


def test_zero_months_and_cv():
    s = eda.sku_summary(_real({"x": [10, 0, 10, 0, 10, 0]}), CFG).iloc[0]
    assert s["zero_months"] == 3 and s["zero_share"] == 0.5 and s["cv"] == pytest.approx(1.0)


def test_segment_index_averages_to_one():
    m = pd.DataFrame({"EV": [5, 10, 15]}, index=pd.date_range("2026-01-01", periods=3, freq="MS"))
    assert eda.segment_index(m)["EV"].mean() == pytest.approx(1.0)
