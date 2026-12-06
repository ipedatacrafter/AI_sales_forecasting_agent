import json

import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig
from src.forecasting import registry
from src.forecasting.backtesting import (COLUMNS, BacktestConfig, coverage, load_backtest, run_backtest, save_backtest, skill_vs)

CFG = DataConfig()


def panel(n=30, skus=("a", "b", "c"), plans_from="2026-01-01"):
    rows = []
    for k, code in enumerate(skus):
        for i, m in enumerate(pd.date_range("2024-01-01", periods=n, freq="MS")):
            has_plan = m >= pd.Timestamp(plans_from)
            rows.append({"Month": m, "Code": code, "SKU": code, "SEGMENT": "EV", "sales": float(100 * (k + 1) + i),
                         "S&OP": 500.0 if has_plan else np.nan, "ROFO1": 400.0 if has_plan else np.nan,
                         "ROFO2": 300.0 if has_plan else np.nan, "ROFO3": np.nan, "is_provisional": False})
    return pd.DataFrame(rows)


BT = BacktestConfig(targets_start="2025-11-01", targets_end="2026-03-01", horizons=(1, 2), local_models=("naive", "ma3"),
                    global_models=(), blends=(("naive", "plan"),))


def test_schema_origin_and_values():
    res = run_backtest(panel(), CFG, BT, run_id="t1")
    L = res.long
    assert list(L.columns) == COLUMNS and (L.run_id == "t1").all() and res.failures.empty
    assert ((L.target.dt.year - L.origin.dt.year) * 12 + L.target.dt.month - L.origin.dt.month == L.h).all()
    r = L[(L.Code == "a") & (L.target == "2026-03-01") & (L.method == "naive")].set_index("h")
    # SKU a: sales = 100 + month index; Mar 2026 is index 26 -> actual 126; naive h=1 uses Feb (125), h=2 uses Jan (124)
    assert r.loc[1, "actual"] == 126 and r.loc[1, "forecast"] == 125 and r.loc[2, "forecast"] == 124


def test_engine_has_no_leakage():
    p = panel(); a = run_backtest(p, CFG, BT, run_id="x").long
    p2 = p.copy(); p2.loc[p2.Month >= "2026-03-01", "sales"] = 9999          # change the last target month itself
    b = run_backtest(p2, CFG, BT, run_id="x").long
    key = ["Code", "target", "h", "method"]
    m = a[a.kind == "local"].merge(b, on=key, suffixes=("_a", "_b"))
    m = m[m.target <= "2026-03-01"]
    assert np.allclose(m.forecast_a, m.forecast_b)                           # no forecast changed, only actuals did


def test_plans_scored_only_at_their_horizon_and_only_when_available():
    L = run_backtest(panel(), CFG, BT, run_id="x").long
    assert set(L[L.method == "S&OP"].h) == {1} and set(L[L.method == "ROFO2"].h) == {2}
    assert L[L.kind == "plan"].target.min() == pd.Timestamp("2026-01-01")     # no plan rows for 2025 months
    assert "ROFO3" not in set(L.method)                                       # never available


def test_blend_is_average_of_naive_and_the_plan_for_that_horizon():
    L = run_backtest(panel(), CFG, BT, run_id="x").long
    w = L[(L.Code == "a") & (L.target == "2026-02-01") & (L.h == 2)].set_index("method").forecast
    assert w["avg(naive,plan)"] == pytest.approx((w["naive"] + w["ROFO2"]) / 2)
    assert (L[L.method == "avg(naive,plan)"].kind == "blend").all()


def test_one_broken_model_or_sku_does_not_stop_the_run(monkeypatch):
    def boom(history, h):
        if history[-1] >= 200 and history[-1] < 300:                         # blows up only for SKU b
            raise RuntimeError("simulated crash")
        return np.full(h, history[-1])
    monkeypatch.setitem(registry.LOCAL_MODELS, "boom", boom)
    res = run_backtest(panel(), CFG, BacktestConfig(targets_start="2026-01-01", targets_end="2026-02-01", horizons=(1,),
                                                    local_models=("naive", "boom"), global_models=(), include_plans=False, blends=()), run_id="x")
    L = res.long
    assert set(L[L.method == "boom"].Code) == {"a", "c"}                      # other SKUs still forecast
    assert set(res.failures.Code) == {"b"} and res.failures.error.str.contains("simulated crash").all()
    assert L[L.method == "naive"].Code.nunique() == 3 and res.meta["n_failures"] == len(res.failures) > 0


def test_sliding_window_limits_history():
    exp = run_backtest(panel(), CFG, BT, run_id="x").long
    sld = run_backtest(panel(), CFG, BacktestConfig(**{**BT.__dict__, "window": 2}), run_id="x").long
    assert "ma3" in set(exp.method) and "ma3" not in set(sld.method)          # 2 months of history < 3 needed
    n1, n2 = exp[exp.method == "naive"], sld[sld.method == "naive"]
    assert np.allclose(n1.forecast.values, n2.forecast.values)                # naive only needs the last month


def test_save_never_overwrites_and_load_returns_latest(tmp_path):
    r1 = run_backtest(panel(), CFG, BT, run_id="run_a"); save_backtest(r1, tmp_path)
    with pytest.raises(FileExistsError):
        save_backtest(r1, tmp_path)
    r2 = run_backtest(panel(), CFG, BT, run_id="run_b"); save_backtest(r2, tmp_path)
    lines = (tmp_path / "runs.jsonl").read_text().strip().splitlines()
    assert [json.loads(x)["run_id"] for x in lines] == ["run_a", "run_b"]
    assert (tmp_path / "run_a" / "results.csv").exists() and (tmp_path / "run_a" / "meta.json").exists()
    back = load_backtest(tmp_path)
    assert (back.run_id == "run_b").all() and len(back) == len(r2.long)
    assert len(load_backtest(tmp_path, "run_a")) == len(r1.long)


def test_skill_and_coverage():
    L = pd.DataFrame({"Code": ["a", "a", "a", "b", "b"], "target": 1, "h": 1,
                      "method": ["naive", "perfect", "bad", "naive", "perfect"],
                      "forecast": [8.0, 10.0, 14.0, 10.0, 10.0], "actual": [10.0, 10.0, 10.0, 10.0, 10.0]})
    s = skill_vs(L).set_index("method")
    assert s.loc["naive", "skill"] == 0 and s.loc["perfect", "skill"] == 1
    assert s.loc["bad", "skill"] == pytest.approx(-1.0) and s.loc["bad", "n"] == 1     # compared on SKU a only: 4 vs 2
    c = coverage(L)
    assert c.loc["bad", 1] == 0.5 and c.loc["perfect", 1] == 1.0
