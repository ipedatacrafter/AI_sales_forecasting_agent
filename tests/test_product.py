"""Product-level tests: database, tenant isolation, build, monthly update, selection, forecasting, monitoring, tools, agent, API."""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agent.analyst import AnalystAgent
from src.agent.llm import LLMError, LLMResponse, ScriptedProvider, ToolCall
from src.agent.tools import AnalystTools
from src.analysis.insights import Insights
from src.config import Settings
from src.database.repository import Repository, create_schema, create_tenant, make_engine, tenant_from_api_key
from src.forecasting.forecaster import nearest_horizon
from src.forecasting.intervals import bounds, total_range
from src.forecasting.model_selector import SelectionConfig, score_table, select_champions
from src.pipeline.service import ForecastService, UploadError
from tests.product_fixtures import FAST_BT, company_frames, write_company


@pytest.fixture
def env(tmp_path):
    st = Settings(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", store_dir=tmp_path / "store", forecast_horizon=4, scoring_exclude_months=())
    eng = make_engine(st.database_url); create_schema(eng)
    keys = {t: create_tenant(eng, t, t.title()) for t in ("acme", "other")}
    return st, eng, keys, tmp_path


@pytest.fixture
def built(env):
    st, eng, keys, tmp = env
    sales, keep = company_frames(30)                       # Jan 2024 .. Jun 2026
    hist = write_company(tmp / "hist.xlsx", sales[sales.Month < "2026-06-01"], keep)
    svc = ForecastService(Repository(eng, "acme"), st, backtest=FAST_BT)
    out = svc.build(hist)
    return {"st": st, "eng": eng, "keys": keys, "tmp": tmp, "svc": svc, "sales": sales, "keep": keep, "out": out}


# ---------------------------------------------------------------- tenants & security
def test_tenant_keys_are_hashed_and_isolated(env):
    st, eng, keys, _ = env
    assert tenant_from_api_key(eng, keys["acme"]) == "acme" and tenant_from_api_key(eng, "wrong") is None and tenant_from_api_key(eng, None) is None
    with pytest.raises(PermissionError):
        Repository(eng, "nobody")
    with pytest.raises(ValueError):
        create_tenant(eng, "bad name; drop table", "x")


def test_build_end_to_end(built):
    out, r = built["out"], built["svc"].repo
    assert out["run"]["data_last_month"] == "2026-05-01" and out["run"]["skus"] == 7   # 6 selling SKUs + 1 new from Keep
    fc = r.forecasts()
    assert len(fc) == 7 * 4 and (fc.forecast_value >= 0).all()
    assert (fc.lower_bound <= fc.forecast_value + 1e-9).all() and (fc.upper_bound >= fc.forecast_value - 1e-9).all()
    assert pd.to_datetime(fc.target_period).min() == pd.Timestamp("2026-06-01")
    assert set(r.model_runs(status="champion").horizon) == {1, 2, 3}
    s = r.model_scores(); assert {"mae", "rmse", "wape", "bias", "rank"} <= set(s.columns) and s["rank"].min() == 1


def test_new_and_discontinued_sku_rules(built):
    fc = built["svc"].repo.forecasts().set_index(["sku", "horizon"])
    new = fc.loc[("999", 1)]
    assert new.sku_status == "NEW" and new.model == "new_sku_analog" and new.forecast_value > 0 and "Planner input" in new.note
    dead = fc.loc[("301", 1)]
    assert dead.sku_status == "DISCONTINUED" and dead.forecast_value == 0


def test_cross_tenant_data_is_invisible(built):
    other = Repository(built["eng"], "other")
    assert other.forecasts().empty and other.products().empty and other.actuals().empty and other.latest_run_id() is None


# ---------------------------------------------------------------- monthly update
def test_monthly_update_evaluates_reforecasts_and_versions(built):
    sales, tmp, svc = built["sales"], built["tmp"], built["svc"]
    first_run = svc.repo.latest_run_id()
    june = write_company(tmp / "june.xlsx", sales[sales.Month == "2026-06-01"])
    out = svc.monthly_update(june)
    assert out["ingest"]["new_months"] == ["2026-06"] and out["evaluated_forecasts"] == 7
    ev = svc.repo.evaluations()
    jun = sales[sales.Month == "2026-06-01"]; act = jun.set_index(jun.Code.astype(str))["sales"]
    r = ev[ev.sku == "100"].iloc[0]
    assert r.actual_value == act["100"] and r.error == pytest.approx(r.forecast_value - r.actual_value)
    runs = svc.repo.forecast_runs()
    assert len(runs) == 2 and runs.iloc[0].run_id == first_run                      # old version kept
    assert len(svc.repo.forecasts(first_run)) == 28                                 # never overwritten
    assert pd.to_datetime(svc.repo.forecasts().target_period).min() == pd.Timestamp("2026-07-01")
    hist = svc.repo.forecast_history("100", pd.Timestamp("2026-07-01"))
    assert len(hist) == 2 and list(hist.horizon) == [2, 1]                        # same target, two versions


def test_monthly_update_rejects_duplicates_gaps_and_bad_files(built):
    sales, tmp, svc = built["sales"], built["tmp"], built["svc"]
    may = write_company(tmp / "may.xlsx", sales[sales.Month == "2026-05-01"])
    with pytest.raises(UploadError, match="already loaded"):
        svc.ingest_monthly(may)
    gap = sales[sales.Month == "2026-06-01"].assign(Month=pd.Timestamp("2026-08-01"))
    with pytest.raises(UploadError, match="Expected the next month 2026-06"):
        svc.ingest_monthly(write_company(tmp / "gap.xlsx", gap))
    bad = tmp / "bad.txt"; bad.write_text("x")
    with pytest.raises(UploadError, match="Unsupported"):
        svc.ingest_monthly(bad)
    nocol = write_company(tmp / "nocol.xlsx", sales[sales.Month == "2026-06-01"].drop(columns=["sales"]))
    with pytest.raises(UploadError, match="Missing required column"):
        svc.ingest_monthly(nocol)


def test_revision_with_replace_keeps_old_value(built):
    sales, tmp, svc = built["sales"], built["tmp"], built["svc"]
    may = sales[sales.Month == "2026-05-01"].copy(); may.loc[may.Code == 100, "sales"] = 12345
    out = svc.ingest_monthly(write_company(tmp / "may2.xlsx", may), replace_existing=True)
    assert out["revised_months"] == ["2026-05"]
    rv = svc.repo.revisions(); assert len(rv) == 1 and rv.iloc[0].new_quantity == 12345


def test_new_sku_in_monthly_file_is_added_and_missing_active_sku_recorded_as_zero(built):
    sales, tmp, svc = built["sales"], built["tmp"], built["svc"]
    june = sales[(sales.Month == "2026-06-01") & (sales.Code != 200)].copy()
    june = pd.concat([june, june.iloc[[0]].assign(Code=555, SKU="Launch X", sales=25)])
    out = svc.ingest_monthly(write_company(tmp / "june2.xlsx", june))
    assert "555" in set(svc.repo.products().sku) and any("New SKU" in w for w in out["warnings"])
    a = svc.repo.actuals("200"); assert a[pd.to_datetime(a.month) == "2026-06-01"].sales_quantity.iloc[0] == 0


# ---------------------------------------------------------------- overrides
def test_planner_override_applies_and_is_validated(built):
    r = built["svc"].repo
    r.add_override("100", pd.Timestamp("2026-06-01"), 999, "confirmed order", "ana")
    f = r.forecasts(sku="100").set_index("horizon")
    assert f.loc[1, "final_forecast"] == 999 and f.loc[1, "planner_override"] == 999 and f.loc[2, "final_forecast"] == f.loc[2, "forecast_value"]
    with pytest.raises(ValueError):
        r.add_override("100", pd.Timestamp("2026-06-01"), -5, "x", "ana")
    with pytest.raises(ValueError):
        r.add_override("100", pd.Timestamp("2026-06-01"), 5, "  ", "ana")
    assert r.remove_override("100", pd.Timestamp("2026-06-01")) == 1 and r.forecasts(sku="100").planner_override.isna().all()


# ---------------------------------------------------------------- selection, intervals
def _long(rows):
    return pd.DataFrame(rows, columns=["Code", "target", "h", "method", "kind", "forecast", "actual"]).assign(target=lambda d: pd.to_datetime(d.target))


def test_score_table_and_champion_rules():
    rows = []
    for i, m in enumerate(pd.date_range("2025-01-01", periods=12, freq="MS")):
        for sku in ("a", "b", "c"):
            act = 100.0
            rows += [(sku, m, 1, "naive", "local", act + (20 if i % 2 else -20), act), (sku, m, 1, "ses", "local", act + 5, act),
                     (sku, m, 1, "S&OP", "plan", act + 1, act)]
    L = _long(rows)
    sc = score_table(L)
    assert set(sc.columns) >= {"sku", "h", "method", "n", "MAE", "RMSE", "WAPE", "Bias", "rank"}
    _, runs = select_champions(L, {"a": "EV", "b": "EV", "c": "EV"}, "2025-12-01", "2025.12.1", SelectionConfig(group_min_rows=10))
    ch = runs[runs.status == "champion"]
    assert set(ch.model) == {"ses"}                          # beats naive; plans never become champions
    assert "S&OP" not in set(runs.model)


def test_champion_falls_back_to_naive_without_history():
    L = _long([("a", "2025-01-01", 1, "naive", "local", 10, 10)])
    _, runs = select_champions(L, {"a": "EV"}, "2025-01-01", "v")
    assert runs.iloc[0].model == "naive" and "insufficient" in runs.iloc[0].reason


def test_interval_helpers():
    q = {("naive", 1): (0.8, 1.3), ("naive", 1, "A"): (0.9, 1.1)}
    assert bounds(q, "naive", 1, 1, 100) == pytest.approx((80, 130))
    assert bounds(q, "naive", 1, 1, 100, "A") == pytest.approx((90, 110))
    lo, hi = bounds(q, "naive", 1, 4, 100); assert lo < 80 and hi > 130          # widened beyond tested horizon
    tl, th = total_range(pd.Series([100.0, 100.0]), pd.Series([80.0, 80.0]), pd.Series([120.0, 120.0]))
    assert 160 < tl < 200 and 200 < th < 240                                       # narrower than summing bounds
    assert nearest_horizon(4, [1, 2, 3, 6]) == 3 and nearest_horizon(5, [1, 2, 3, 6]) == 6


# ---------------------------------------------------------------- insights, tools, agent
def test_tools_return_database_numbers_and_handle_errors(built):
    r = built["svc"].repo; t = AnalystTools(Insights(r, built["st"]))
    f = t.call("get_latest_forecast", {"sku": "Alpha Big"})
    db = r.forecasts(sku="100").sort_values("horizon").forecast_value.tolist()
    assert [m["forecast_value"] for m in f["months"]] == pytest.approx(db)
    assert "error" in t.call("get_latest_forecast", {"sku": "nope"}) and "error" in t.call("not_a_tool", {})
    assert "error" in t.call("run_forecast", {})                                   # disabled by default
    for name in ("get_dashboard_summary", "get_model_performance", "get_alerts", "get_forecast_bias", "get_top_growing_skus", "get_accuracy_ranking"):
        json.dumps(t.call(name, {}))                                               # JSON-safe
    assert len(t.schemas()) == len(t.specs) and all(s["parameters"]["type"] == "object" for s in t.schemas())


def test_agent_answers_from_tool_results(built):
    r = built["svc"].repo; t = AnalystTools(Insights(r, built["st"]))
    def script(msgs):
        if msgs[-1]["role"] == "user":
            return LLMResponse("", [ToolCall("c1", "get_latest_forecast", {"sku": "100"})])
        data = json.loads(msgs[-1]["content"])
        return LLMResponse(f"Next month forecast for {data['product_name']}: {data['months'][0]['forecast_value']:,.0f} units.")
    ans = AnalystAgent(t, ScriptedProvider(script), {"tenant": "acme", "last_month": "2026-05", "version": "v", "excluded": "none"}).ask("forecast for 100?")
    v = r.forecasts(sku="100").sort_values("horizon").forecast_value.iloc[0]
    assert f"{v:,.0f}" in ans.answer and ans.tool_calls[0]["tool"] == "get_latest_forecast" and ans.error is None


def test_agent_degrades_gracefully():
    class Boom:
        def chat(self, *a):
            raise LLMError("down")
    tools = AnalystTools.__new__(AnalystTools); tools.specs = []
    ctx = {"tenant": "x", "last_month": "-", "version": "-", "excluded": "-"}
    assert AnalystAgent(tools, None, ctx).ask("hi").error == "no_provider"
    assert AnalystAgent(tools, Boom(), ctx).ask("hi").error == "down"
    loop = ScriptedProvider(lambda m: LLMResponse("", [ToolCall("x", "search_sku", {"query": "a"})]))
    t2 = AnalystTools.__new__(AnalystTools); t2.specs = [("search_sku", "", {}, [])]; t2.call = lambda n, a: {"matches": []}; t2.schemas = lambda: []
    assert AnalystAgent(t2, loop, ctx, max_steps=3).ask("hi").error == "max_steps"


# ---------------------------------------------------------------- API
def test_api_auth_and_endpoints(built, monkeypatch):
    import src.api.main as api
    monkeypatch.setattr(api, "settings", lambda: built["st"]); api.engine.cache_clear()
    monkeypatch.setattr(api, "engine", lambda: built["eng"])
    c = TestClient(api.app); H = {"X-API-Key": built["keys"]["acme"]}
    assert c.get("/forecast/100").status_code == 401
    assert c.get("/forecast/100", headers={"X-API-Key": built["keys"]["other"]}).status_code == 404   # other tenant can't see acme's SKU
    assert c.get("/forecast/100", headers=H).status_code == 200
    for p in ("/dashboard-summary", "/model-performance", "/alerts", "/runs", "/forecast", "/forecast-history/100", "/forecast-accuracy/100", "/actual-vs-forecast/100"):
        assert c.get(p, headers=H).status_code == 200, p
    r = c.post("/overrides", headers=H, json={"sku": "100", "target_month": "2026-06", "value": 10, "reason": "test reason", "user": "u"})
    assert r.status_code == 200 and c.post("/overrides", headers=H, json={"sku": "100", "target_month": "bad", "value": 1, "reason": "abc", "user": "u"}).status_code == 422
    assert c.post("/monthly-update", headers=H, files={"file": ("x.exe", b"MZ")}).status_code == 400
    assert c.post("/agent/chat", headers=H, json={"question": "hello"}).json()["error"] in ("no_provider", None)
