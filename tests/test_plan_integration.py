"""Plan vs Sales integrated into the product: shared Insights, API endpoint, analyst tool, tenant isolation."""
from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agent.tools import AnalystTools
from src.analysis.insights import Insights
from src.config import Settings
from src.database.repository import Repository, create_schema, create_tenant, make_engine
from src.pipeline.service import ForecastService
from tests.product_fixtures import FAST_BT, company_frames, write_company


@pytest.fixture
def built(tmp_path):
    st = Settings(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", store_dir=tmp_path / "store", forecast_horizon=3, scoring_exclude_months=())
    eng = make_engine(st.database_url); create_schema(eng)
    keys = {t: create_tenant(eng, t, t.title()) for t in ("acme", "other")}
    sales, keep = company_frames(30)
    svc = ForecastService(Repository(eng, "acme"), st, backtest=FAST_BT)
    svc.build(write_company(tmp_path / "hist.xlsx", sales[sales.Month < "2026-06-01"], keep))
    return {"st": st, "eng": eng, "keys": keys}


def test_insights_plan_analysis_is_consistent_with_its_parts(built):
    i = Insights(Repository(built["eng"], "acme"), built["st"])
    a = i.plan_analysis()
    assert not a["grid"].empty
    sop = a["monthly"]["S&OP"]
    # Total deviation equals total plan minus total sales on the rows where both exist.
    both = a["grid"].dropna(subset=["sales", "S&OP"])
    assert sop.deviation.sum() == pytest.approx((both["S&OP"] - both["sales"]).sum())
    assert set(a["texts"]) >= {"S&OP", "ROFO3", "scorecard", "revisions"}


def test_api_plan_analysis_requires_key_and_is_tenant_isolated(built, monkeypatch):
    import src.api.main as api
    monkeypatch.setattr(api, "settings", lambda: built["st"]); api.engine.cache_clear()
    monkeypatch.setattr(api, "engine", lambda: built["eng"])
    c = TestClient(api.app)
    assert c.get("/plan-analysis").status_code == 401
    ok = c.get("/plan-analysis", headers={"X-API-Key": built["keys"]["acme"]})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert "scorecard" in body and "next_month_check" in body and "rofo_revisions_last_12" in body
    assert body["texts"]["S&OP"].startswith("S&OP:")
    other = c.get("/plan-analysis", headers={"X-API-Key": built["keys"]["other"]})
    assert other.status_code == 400 and "no plan or sales" in other.json()["detail"]


def test_api_segment_filter_limits_the_skus(built, monkeypatch):
    import src.api.main as api
    monkeypatch.setattr(api, "settings", lambda: built["st"]); api.engine.cache_clear()
    monkeypatch.setattr(api, "engine", lambda: built["eng"])
    c = TestClient(api.app); h = {"X-API-Key": built["keys"]["acme"]}
    seg = c.get("/plan-analysis", headers=h, params={"segment": "EV"}).json()
    all_ = c.get("/plan-analysis", headers=h).json()
    assert seg["scope"]["segment"] == "EV"
    assert 0 < seg["scope"]["skus_in_scope"] < all_["scope"]["skus_in_scope"]
    assert c.get("/plan-analysis", headers=h, params={"segment": "NOPE"}).status_code == 400
    assert c.get("/plan-analysis", headers=h, params={"sku": "NOT-A-SKU"}).status_code == 404


def test_analyst_tool_returns_the_same_numbers_as_the_dashboard(built):
    i = Insights(Repository(built["eng"], "acme"), built["st"])
    tool = AnalystTools(i).call("get_plan_analysis", {"start": "2026-01", "end": "2026-10"})
    assert "error" not in tool
    direct = i.plan_analysis(None, pd.Timestamp("2026-01-01"), pd.Timestamp("2026-10-01"))
    assert tool["scorecard"][0]["bias"] == pytest.approx(direct["scorecard"].iloc[0]["bias"], abs=1e-4)
    assert tool["texts"]["S&OP"] == direct["texts"]["S&OP"]
