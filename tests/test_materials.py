"""Raw materials: BOM loading/validation, explosion arithmetic, versioning, pipeline integration, API, tools, tenant isolation."""
from __future__ import annotations

import openpyxl
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agent.tools import AnalystTools
from src.analysis.insights import Insights
from src.config import MaterialsConfig, Settings
from src.database.repository import Repository, create_schema, create_tenant, make_engine
from src.materials.explosion import explode, summarise
from src.materials.insights import MaterialsInsights
from src.materials.service import FINAL, MaterialsService, parse_bom_files
from src.pipeline.service import ForecastService, UploadError
from tests.product_fixtures import FAST_BT, company_frames, write_company

MCFG = MaterialsConfig()


# ---------------------------------------------------------------- helpers
def xlsx(path, sheets: dict[str, list[list]]):
    wb = openpyxl.Workbook(); wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    wb.save(path)
    return path


def map_rows(fgs=("100", "101", "200", "300")):
    """No header row, like the factory file: SFG, description, FG."""
    return [[5000 + i, f"SFG {fg} (Wet Chrgd)", int(fg)] for i, fg in enumerate(fgs)]


def bom_sheets(sfgs=(5000, 5001, 5002, 5003), drop_separator_for=None):
    pp = [["PP CODE", "BATTERY CODE", "QUANTITY"]] + [[201169, s, 1.5] for s in sfgs]
    ga = [["G CODE", "BATTERY CODE", "QTY", None, None, None, None, "sfg", "desc"]] + \
         [[201820 if s % 2 == 0 else 201861, s, 6, None, None, None, None, None, "Gauntlet L105" if s % 2 == 0 else "Gauntlet L176"] for s in sfgs]
    se = [["S CODE", "BATTERY CODE", "QTY", "sfg", "desc"]] + [[201821, s, 12, None, "Separator L144"] for s in sfgs if s != drop_separator_for]
    return {"POLYPROPYLENE": pp, "GAUNLET": ga, "SEPERATOR": se}


@pytest.fixture
def bom_files(tmp_path):
    return xlsx(tmp_path / "map.xlsx", {"battery": map_rows()}), xlsx(tmp_path / "bom.xlsx", bom_sheets(drop_separator_for=5003))


@pytest.fixture
def env(tmp_path):
    st = Settings(database_url=f"sqlite:///{tmp_path / 'db.sqlite'}", store_dir=tmp_path / "store", forecast_horizon=3, scoring_exclude_months=())
    eng = make_engine(st.database_url); create_schema(eng)
    keys = {t: create_tenant(eng, t, t.title()) for t in ("acme", "other")}
    return st, eng, keys, tmp_path


@pytest.fixture
def built(env):
    st, eng, keys, tmp = env
    sales, keep = company_frames(30)
    svc = ForecastService(Repository(eng, "acme"), st, backtest=FAST_BT)
    svc.build(write_company(tmp / "hist.xlsx", sales[sales.Month < "2026-06-01"], keep))
    return {"st": st, "eng": eng, "keys": keys, "tmp": tmp, "svc": svc, "sales": sales}


# ---------------------------------------------------------------- explosion (pure arithmetic)
def _ref():
    fg_map = pd.DataFrame({"fg_sku": ["A", "B", "C"], "sfg_code": ["S1", "S2", "S3"]})
    bom = pd.DataFrame({"sfg_code": ["S1", "S1", "S2", "S3"], "component_code": ["PP", "G1", "G1", "PP"],
                        "component_type": ["PP", "GAUNTLET", "GAUNTLET", "PP"], "qty_per": [1.128, 6, 12, 2.0], "unit": ["kg", "pcs", "pcs", "kg"]})
    status = pd.DataFrame({"sfg_code": ["S1", "S2", "S3"], "bom_complete": [True, True, False], "missing_types": ["", "", "GAUNTLET"]})
    return fg_map, bom, status


def test_explosion_arithmetic_by_hand():
    fg_map, bom, status = _ref()
    demand = pd.DataFrame({"fg_sku": ["A", "B"], "target_period": [pd.Timestamp("2026-11-01")] * 2, "fg_qty": [1000.0, 10.0]})
    lines, cov = explode(demand, fg_map, bom, status)
    s = summarise(lines).set_index("rm_code")
    assert s.loc["PP", "rm_qty"] == pytest.approx(1128.0)              # 1000 x 1.128 kg
    assert s.loc["G1", "rm_qty"] == pytest.approx(1000 * 6 + 10 * 12)   # two batteries share one gauntlet code
    assert s.loc["G1", "fg_skus"] == 2
    assert cov.empty


def test_explosion_reports_unmapped_and_incomplete_but_never_hides_them():
    fg_map, bom, status = _ref()
    demand = pd.DataFrame({"fg_sku": ["C", "Z", "A"], "target_period": [pd.Timestamp("2026-11-01")] * 3, "fg_qty": [50.0, 70.0, 0.0]})
    lines, cov = explode(demand, fg_map, bom, status)
    issues = dict(zip(cov.fg_sku, cov.issue))
    assert issues == {"C": "incomplete_bom", "Z": "no_bom_mapping"}     # A has zero demand: nothing to flag
    assert lines[lines.fg_sku == "C"].rm_qty.sum() == pytest.approx(100.0)   # existing PP line still counted


def test_explosion_ignores_missing_plan_values_and_rejects_negative_demand():
    fg_map, bom, status = _ref()
    nan_demand = pd.DataFrame({"fg_sku": ["A"], "target_period": [pd.Timestamp("2026-11-01")], "fg_qty": [float("nan")]})
    assert explode(nan_demand, fg_map, bom, status)[0].empty
    with pytest.raises(ValueError, match="negative"):
        explode(nan_demand.assign(fg_qty=-1.0), fg_map, bom, status)


# ---------------------------------------------------------------- parsing & validation
def test_parse_detects_incomplete_bom_and_keeps_first_row(bom_files):
    p = parse_bom_files(*bom_files, MCFG)
    assert len(p.sfg_map) == 4 and 5000 in set(p.sfg_map.sfg_code)        # no header: first row is data
    st = p.sfg_status.set_index("sfg_code")
    assert not st.loc[5003, "bom_complete"] and st.loc[5003, "missing_types"] == "SEPARATOR"
    assert any(i.check == "missing_component_type" and i.sfg_code == 5003 for i in p.issues.errors)


def test_zero_quantity_and_missing_code_are_errors(tmp_path):
    sheets = bom_sheets(); sheets["POLYPROPYLENE"][1] = [None, 5000, 0]
    p = parse_bom_files(xlsx(tmp_path / "m.xlsx", {"battery": map_rows()}), xlsx(tmp_path / "b.xlsx", sheets), MCFG)
    checks = {i.check for i in p.issues.errors}
    assert {"missing_component_code", "non_positive_quantity"} <= checks


def test_missing_sheet_is_a_clear_upload_error(env, tmp_path):
    st, eng, _, _ = env
    sheets = bom_sheets(); del sheets["SEPERATOR"]
    with pytest.raises(UploadError, match="SEPERATOR"):
        MaterialsService(Repository(eng, "acme"), st).upload_bom(xlsx(tmp_path / "m.xlsx", {"battery": map_rows()}), xlsx(tmp_path / "b.xlsx", sheets))


def test_non_excel_file_is_rejected(env, tmp_path, bom_files):
    st, eng, _, _ = env
    bad = tmp_path / "bom.csv"; bad.write_text("a,b\n1,2\n")
    with pytest.raises(UploadError, match="Excel"):
        MaterialsService(Repository(eng, "acme"), st).upload_bom(bom_files[0], bad)


# ---------------------------------------------------------------- service + pipeline integration
def test_no_bom_means_requirements_are_skipped_not_faked(built):
    out = MaterialsService(built["svc"].repo, built["st"]).compute_requirements()
    assert out["status"] == "skipped" and "no BOM" in out["reason"]


def test_upload_and_requirements_match_forecast_times_bom(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st)
    up = ms.upload_bom(*bom_files)
    assert up["bom_lines"] == 11 and up["incomplete_sfg"] == ["5003"]
    assert set(up["forecast_skus_without_bom"]) == {"201", "301", "999"}
    res = ms.compute_requirements()
    assert res["status"] == "completed"

    fc = repo.forecasts()
    sku100 = fc[fc.sku == "100"].set_index(pd.to_datetime(fc[fc.sku == "100"].target_period))["final_forecast"]
    req = repo.rm_requirements(source=FINAL, rm_code="201169")
    got = req[req.fg_sku == "100"].assign(t=lambda d: pd.to_datetime(d.target_period)).set_index("t")["rm_qty"]
    pd.testing.assert_series_equal(got.sort_index(), (sku100 * 1.5).sort_index(), check_names=False)

    issues = {c["fg_sku"]: c["issue"] for c in res["coverage_issues"]}
    assert issues.get("201") == "no_bom_mapping" and issues.get("300") == "incomplete_bom"
    assert "301" not in issues                                     # discontinued, forecast 0: no RM needed


def test_monthly_update_recalculates_rm_and_raises_coverage_alerts(built, bom_files):
    repo, st, svc, sales, tmp = built["svc"].repo, built["st"], built["svc"], built["sales"], built["tmp"]
    MaterialsService(repo, st).upload_bom(*bom_files)
    out = svc.monthly_update(write_company(tmp / "june.xlsx", sales[sales.Month == "2026-06-01"]))
    rm = out["run"]["rm_requirements"]
    assert rm["status"] == "completed" and rm["run_id"] == out["run"]["run_id"]
    al = repo.alerts()
    assert {"rm_no_bom_mapping", "rm_incomplete_bom"} <= set(al.alert_type)
    assert (al[al.alert_type.str.startswith("rm_")].severity == "high").all()


def test_override_changes_rm_after_recalculation_and_old_calc_is_kept(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st); ms.upload_bom(*bom_files)
    first = ms.compute_requirements()["calc_id"]
    month = pd.to_datetime(repo.forecasts().target_period).min()
    repo.add_override("100", month, 1000, "confirmed order", "planner")
    second = ms.compute_requirements()["calc_id"]
    assert first != second
    new = repo.rm_requirements(second, FINAL, "201169")
    row = new[(new.fg_sku == "100") & (pd.to_datetime(new.target_period) == month)]
    assert row.rm_qty.iloc[0] == pytest.approx(1500.0)            # 1000 units x 1.5 kg
    assert not repo.rm_requirements(first).empty                    # history kept


def test_wide_table_keeps_materials_without_description(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st); ms.upload_bom(*bom_files); ms.compute_requirements()
    mi = MaterialsInsights(repo)
    long_codes = set(mi.requirements().rm_code)
    assert set(mi.requirements_wide().rm_code) == long_codes and "201169" in long_codes   # PP has no description


def test_new_bom_version_keeps_old_one(built, bom_files, tmp_path):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st); v1 = ms.upload_bom(*bom_files)["version_id"]
    sheets = bom_sheets(); sheets["POLYPROPYLENE"][1][2] = 2.0
    v2 = ms.upload_bom(bom_files[0], xlsx(tmp_path / "bom2.xlsx", sheets))["version_id"]
    assert repo.latest_bom_version_id() == v2 and len(repo.bom_versions()) == 2
    old = repo.bom_lines(v1); new = repo.bom_lines(v2)
    q = lambda d: d[(d.sfg_code == "5000") & (d.component_type == "PP")].qty_per.iloc[0]
    assert (q(old), q(new)) == (1.5, 2.0)


def test_plan_vs_forecast_compares_same_sku_months(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    month = pd.to_datetime(repo.forecasts().target_period).min()
    repo.upsert_plans(pd.DataFrame({"sku": ["100"], "month": [month], "plan_type": ["ROFO1"], "value": [800.0]}))
    ms = MaterialsService(repo, st); ms.upload_bom(*bom_files); ms.compute_requirements()
    pv = MaterialsInsights(repo).plan_vs_forecast().set_index("rm_code")
    fc100 = repo.forecasts().pipe(lambda d: d[(d.sku == "100") & (pd.to_datetime(d.target_period) == month)]).final_forecast.iloc[0]
    assert pv.loc["201169", "plan_rm_qty"] == pytest.approx(800 * 1.5)
    assert pv.loc["201169", "forecast_rm_qty"] == pytest.approx(fc100 * 1.5)   # only SKU 100, not all SKUs


def test_bom_is_tenant_isolated(built, bom_files):
    MaterialsService(built["svc"].repo, built["st"]).upload_bom(*bom_files)
    other = Repository(built["eng"], "other")
    assert other.latest_bom_version_id() is None and other.bom_lines().empty and other.rm_requirements().empty


# ---------------------------------------------------------------- tools & API
def test_analyst_tools_return_rm_data(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st); ms.upload_bom(*bom_files); ms.compute_requirements()
    t = AnalystTools(Insights(repo, st))
    r = t.call("get_rm_requirements", {"rm_type": "PP"})
    assert r["requirements"] and all(x["rm_type"] == "PP" for x in r["requirements"])
    assert any(x["sku"] == "201" for x in r["skus_with_bom_problems"])
    assert t.call("get_bom", {"sku": "100"})["sfg_code"] == "5000"
    assert t.call("get_rm_drivers", {"rm_code": "201820"})["drivers"]
    assert "error" in t.call("get_rm_drivers", {"rm_code": "999999"})


def test_api_upload_bom_and_read_requirements(built, bom_files, monkeypatch):
    import src.api.main as api
    monkeypatch.setattr(api, "settings", lambda: built["st"]); api.engine.cache_clear()
    monkeypatch.setattr(api, "engine", lambda: built["eng"])
    c = TestClient(api.app); h = {"X-API-Key": built["keys"]["acme"]}
    with open(bom_files[0], "rb") as m, open(bom_files[1], "rb") as b:
        r = c.post("/upload-bom", headers=h, files={"map_file": ("map.xlsx", m), "bom_file": ("bom.xlsx", b)})
    assert r.status_code == 200, r.text
    assert r.json()["rm_requirements"]["status"] == "completed"
    req = c.get("/rm-requirements", headers=h, params={"rm_type": "SEPARATOR"}).json()["requirements"]
    assert req and {x["rm_code"] for x in req} == {"201821"}
    assert c.get("/bom/100", headers=h).json()["bom_complete"] is True
    assert c.get("/rm-requirements", headers={"X-API-Key": built["keys"]["other"]}).json()["requirements"] == []
    assert c.get("/bom", headers={"X-API-Key": "wrong"}).status_code == 401


# ---------------------------------------------------------------- duplicate material codes (aliases)
def _setup_rm(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    ms = MaterialsService(repo, st); ms.upload_bom(*bom_files); ms.compute_requirements()
    return repo, ms


def test_alias_merges_duplicate_code_and_keeps_totals(built, bom_files):
    repo, ms = _setup_rm(built, bom_files)
    before = MaterialsInsights(repo).requirements(rm_type="GAUNTLET")
    total_before = before.groupby("target_period").rm_qty.sum()
    out = ms.add_alias("201861", "201820", "same gauntlet", "planner")
    assert out["rm_requirements"]["aliases_applied"] == {"201861": "201820"}
    after = MaterialsInsights(repo).requirements(rm_type="GAUNTLET")
    assert set(after.rm_code) == {"201820"}                                   # old code no longer planned
    pd.testing.assert_series_equal(after.groupby("target_period").rm_qty.sum(), total_before)   # nothing lost or doubled
    assert MaterialsInsights(repo).bom_for_sku("101")["lines"].set_index("rm_code").loc["201861", "planned_as"] == "201820"
    assert (repo.bom_lines().component_code == "201861").any()               # BOM stored exactly as uploaded


def test_alias_validation(built, bom_files):
    repo, ms = _setup_rm(built, bom_files)
    with pytest.raises(UploadError, match="cannot be the same material"):
        ms.add_alias("201861", "201821", "typo", "planner")                  # gauntlet -> separator
    with pytest.raises(UploadError, match="not found"):
        ms.add_alias("999999", "201820", "x", "planner")
    with pytest.raises(UploadError, match="different"):
        ms.add_alias("201820", "201820", "x", "planner")
    ms.add_alias("201861", "201820", "same gauntlet", "planner")
    with pytest.raises(UploadError, match="loop"):
        ms.add_alias("201820", "201861", "x", "planner")                     # reverse of an existing alias
    with pytest.raises(ValueError, match="chain"):
        repo.add_rm_alias("201820", "777", "x", "planner")                   # 201861 -> 201820 -> 777 would chain
    with pytest.raises(ValueError, match="directly"):
        repo.add_rm_alias("555", "201861", "x", "planner")                   # 555 -> 201861 -> 201820: map to 201820
    with pytest.raises(UploadError, match="No active alias"):
        ms.remove_alias("123")


def test_alias_needs_bom_and_removal_restores(built, bom_files):
    repo, st = built["svc"].repo, built["st"]
    with pytest.raises(UploadError, match="Upload the BOM first"):
        MaterialsService(repo, st).add_alias("1", "2", "x", "p")
    repo, ms = _setup_rm(built, bom_files)
    ms.add_alias("201861", "201820", "same gauntlet", "planner")
    ms.remove_alias("201861")
    assert {"201820", "201861"} <= set(MaterialsInsights(repo).requirements(rm_type="GAUNTLET").rm_code)
    assert repo.alias_map() == {} and len(repo.rm_aliases(active_only=False)) == 1   # history kept


def test_aliases_are_tenant_isolated(built, bom_files):
    _, ms = _setup_rm(built, bom_files)
    ms.add_alias("201861", "201820", "same gauntlet", "planner")
    assert Repository(built["eng"], "other").alias_map() == {}
