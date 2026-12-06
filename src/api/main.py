"""FastAPI backend. Authentication: X-API-Key header -> tenant. Every request only ever sees its own tenant's data.

Run:  uvicorn src.api.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from src.agent.analyst import AnalystAgent
from src.agent.llm import LLMError, make_provider
from src.agent.tools import AnalystTools, _clean
from src.analysis.insights import Insights
from src.config import Settings, setup_logging
from src.database.repository import Repository, create_schema, make_engine, tenant_from_api_key
from src.materials.insights import MaterialsInsights
from src.materials.service import MaterialsService
from src.pipeline.service import ForecastService, UploadError

setup_logging()
log = logging.getLogger("api")
app = FastAPI(title="Sales Forecasting Agent API", version="1.0.0",
              description="SKU-level forecasting, monthly updates, accuracy monitoring and an AI analyst. Authenticate with the X-API-Key header.")


@lru_cache
def settings() -> Settings:
    return Settings()


@lru_cache
def engine():
    e = make_engine(settings().database_url); create_schema(e)
    return e


def repo(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> Repository:
    tenant = tenant_from_api_key(engine(), x_api_key)
    if not tenant:
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key")
    return Repository(engine(), tenant)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.time(); resp = await call_next(request)
    log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, resp.status_code, (time.time() - t0) * 1000)
    return resp


@app.exception_handler(UploadError)
async def upload_error(_, exc: UploadError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(KeyError)
async def key_error(_, exc: KeyError):
    return JSONResponse(status_code=404, content={"detail": str(exc).strip("'\"")})


def _save_upload(f: UploadFile, limit_mb: int) -> Path:
    suffix = Path(f.filename or "upload").suffix.lower()
    if suffix not in {".xlsx", ".xls", ".csv"}:
        raise UploadError("Unsupported file type. Allowed: .csv, .xls, .xlsx")
    tmp = Path(tempfile.mkdtemp()) / f"upload{suffix}"
    with tmp.open("wb") as out:
        shutil.copyfileobj(f.file, out, length=1024 * 1024)
    if tmp.stat().st_size > limit_mb * 1e6:
        raise UploadError(f"File exceeds {limit_mb} MB")
    return tmp


def _service(r: Repository) -> ForecastService:
    return ForecastService(r, settings())


def _tool(r: Repository, name: str, args: dict):
    out = AnalystTools(Insights(r, settings())).call(name, args)
    if isinstance(out, dict) and "error" in out:
        raise HTTPException(status_code=404 if "not found" in out["error"] else 400, detail=out["error"])
    return out


# ---------------------------------------------------------------------------- health
@app.get("/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------- data & runs
@app.post("/run-validation", summary="Validate a sales file without storing it")
def run_validation(file: UploadFile = File(...), r: Repository = Depends(repo)):
    svc = _service(r); p = _save_upload(file, settings().max_upload_mb)
    df, rep, _ = svc._parse(p)
    return _clean({"rows_valid": len(df), "months": sorted({m.strftime("%Y-%m") for m in df[svc.cfg.data.date_col]}),
                   "skus": int(df[svc.cfg.data.sku_col].nunique()), **rep})


@app.post("/upload-sales", summary="Upload historical sales (stores data, does not forecast)")
def upload_sales(file: UploadFile = File(...), r: Repository = Depends(repo)):
    return _clean(_service(r).ingest_history(_save_upload(file, settings().max_upload_mb), file.filename))


@app.post("/build", summary="Upload historical sales and build the first forecast")
def build(file: UploadFile = File(...), r: Repository = Depends(repo)):
    return _clean(_service(r).build(_save_upload(file, settings().max_upload_mb), file.filename))


@app.post("/monthly-update", summary="Upload the newly completed month: evaluate, retrain, reselect, re-forecast")
def monthly_update(file: UploadFile = File(...), replace: bool = Form(False), r: Repository = Depends(repo)):
    return _clean(_service(r).monthly_update(_save_upload(file, settings().max_upload_mb), file.filename, replace_existing=replace))


@app.post("/forecast", summary="Re-run backtest, champion selection and forecasting on the current data")
def run_forecast(r: Repository = Depends(repo)):
    return _clean(_service(r).run_cycle("manual"))


@app.get("/runs", summary="Forecast run history (versions)")
def runs(r: Repository = Depends(repo)):
    return _clean(r.forecast_runs())


@app.get("/uploads")
def uploads(r: Repository = Depends(repo)):
    return _clean(r.uploads())


# ---------------------------------------------------------------------------- reads
@app.get("/skus")
def skus(r: Repository = Depends(repo)):
    return _clean(r.products())


@app.get("/forecast", summary="Latest forecast for all SKUs")
def forecast_all(run_id: str | None = None, r: Repository = Depends(repo)):
    return _clean(r.forecasts(run_id))


@app.get("/forecast/{sku}")
def forecast_sku(sku: str, r: Repository = Depends(repo)):
    return _tool(r, "get_latest_forecast", {"sku": sku})


@app.get("/forecast-history/{sku}")
def forecast_history(sku: str, target_month: str | None = None, r: Repository = Depends(repo)):
    return _tool(r, "get_forecast_history", {"sku": sku, "target_month": target_month})


@app.get("/forecast-accuracy/{sku}")
def forecast_accuracy(sku: str, horizon: int = 1, r: Repository = Depends(repo)):
    return _tool(r, "get_forecast_accuracy", {"sku": sku, "horizon": horizon})


@app.get("/actual-vs-forecast/{sku}")
def actual_vs_forecast(sku: str, months: int = Query(12, ge=1, le=60), r: Repository = Depends(repo)):
    return _tool(r, "compare_forecast_actual", {"sku": sku, "months": months})


@app.get("/model-performance")
def model_performance(horizon: int = 1, r: Repository = Depends(repo)):
    i = Insights(r, settings())
    return _clean({"horizon": horizon, "models": i.model_performance(horizon), "champions": i.champions[["sku", "product_name", "horizon", "model", "reason"]] if not i.champions.empty else []})


@app.get("/dashboard-summary")
def dashboard_summary(r: Repository = Depends(repo)):
    return _clean(Insights(r, settings()).summary())


@app.get("/plan-analysis", summary="S&OP and ROFO plans against sales: monthly over/under-forecast, next-month check, ROFO1-3 comparison")
def plan_analysis(segment: str | None = None, sku: str | None = None, start: str | None = None, end: str | None = None,
                  r: Repository = Depends(repo)):
    return _tool(r, "get_plan_analysis", {"segment": segment, "sku": sku, "start": start, "end": end})


@app.get("/alerts")
def alerts(severity: str | None = None, r: Repository = Depends(repo)):
    return _tool(r, "get_alerts", {"severity": severity})


@app.get("/evaluations")
def evaluations(sku: str | None = None, r: Repository = Depends(repo)):
    return _clean(r.evaluations(sku))


# ---------------------------------------------------------------------------- planner overrides
class OverrideIn(BaseModel):
    sku: str
    target_month: str = Field(..., pattern=r"^\d{4}-\d{2}$")
    value: float = Field(..., ge=0)
    reason: str = Field(..., min_length=3, max_length=2000)
    user: str = Field(..., min_length=1, max_length=120)


@app.post("/overrides")
def add_override(o: OverrideIn, r: Repository = Depends(repo)):
    try:
        return r.add_override(o.sku, pd.Timestamp(o.target_month + "-01"), o.value, o.reason, o.user)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.delete("/overrides/{sku}/{target_month}")
def remove_override(sku: str, target_month: str, r: Repository = Depends(repo)):
    return {"removed": r.remove_override(sku, pd.Timestamp(target_month + "-01"))}


@app.get("/overrides")
def list_overrides(r: Repository = Depends(repo)):
    return _clean(r.overrides())


# ---------------------------------------------------------------------------- raw materials (BOM)
@app.post("/upload-bom", summary="Upload the SFG->FG map and the BOM workbook: validate, store a new BOM version, recalculate RM needs")
def upload_bom(map_file: UploadFile = File(...), bom_file: UploadFile = File(...), r: Repository = Depends(repo)):
    m = MaterialsService(r, settings())
    out = m.upload_bom(_save_upload(map_file, settings().max_upload_mb), _save_upload(bom_file, settings().max_upload_mb),
                       map_file.filename, bom_file.filename)
    out["rm_requirements"] = m.compute_requirements()
    return _clean(out)


@app.post("/validate-bom", summary="Validate BOM files without storing them")
def validate_bom(map_file: UploadFile = File(...), bom_file: UploadFile = File(...), r: Repository = Depends(repo)):
    p = MaterialsService(r, settings()).validate_bom(_save_upload(map_file, settings().max_upload_mb), _save_upload(bom_file, settings().max_upload_mb))
    return _clean({"fg_sfg_pairs": len(p.sfg_map), "bom_lines": len(p.bom), "errors": len(p.issues.errors), "warnings": len(p.issues.warnings),
                   "incomplete_sfg": p.sfg_status[~p.sfg_status.bom_complete].sfg_code.astype(str).tolist(), "report": p.issues.to_frame()})


@app.post("/rm-requirements/recalculate", summary="Recalculate RM needs for the latest forecast (e.g. after planner overrides)")
def rm_recalculate(r: Repository = Depends(repo)):
    return _clean(MaterialsService(r, settings()).compute_requirements())


@app.get("/bom", summary="BOM version, validation summary and per-SKU BOM coverage")
def bom_status(r: Repository = Depends(repo)):
    mi = MaterialsInsights(r)
    return _clean({**mi.status(), "coverage": mi.coverage(), "report": r.bom_report()})


@app.get("/bom/{sku}", summary="Raw materials per unit of one SKU")
def bom_sku(sku: str, r: Repository = Depends(repo)):
    return _tool(r, "get_bom", {"sku": sku})


@app.get("/rm-requirements", summary="Raw-material requirements per code and month (source=final_forecast or ROFO1)")
def rm_requirements(source: str = "final_forecast", rm_type: str | None = None, r: Repository = Depends(repo)):
    mi = MaterialsInsights(r)
    return _clean({"status": mi.status(), "requirements": mi.requirements(source, rm_type)})


@app.get("/rm-requirements/{rm_code}", summary="Which SKUs drive one raw material")
def rm_drivers(rm_code: str, month: str | None = None, r: Repository = Depends(repo)):
    return _tool(r, "get_rm_drivers", {"rm_code": rm_code, "month": month})


@app.get("/rm-plan-vs-forecast", summary="RM needed by the system forecast vs by ROFO1, on the same SKU-months")
def rm_plan_vs_forecast(r: Repository = Depends(repo)):
    return _clean(MaterialsInsights(r).plan_vs_forecast())


class AliasIn(BaseModel):
    old_code: str = Field(..., min_length=1, max_length=64)
    new_code: str = Field(..., min_length=1, max_length=64)
    reason: str = Field(..., min_length=3, max_length=2000)
    user: str = Field(..., min_length=1, max_length=120)


@app.get("/rm-aliases", summary="Duplicate material codes: old code -> code it is planned as")
def list_aliases(r: Repository = Depends(repo)):
    return _clean(r.rm_aliases())


@app.post("/rm-aliases", summary="Plan an old material code as another code (same material); recalculates RM needs")
def add_alias(a: AliasIn, r: Repository = Depends(repo)):
    return _clean(MaterialsService(r, settings()).add_alias(a.old_code, a.new_code, a.reason, a.user))


@app.delete("/rm-aliases/{old_code}", summary="Remove an alias; recalculates RM needs")
def remove_alias(old_code: str, r: Repository = Depends(repo)):
    return _clean(MaterialsService(r, settings()).remove_alias(old_code))


# ---------------------------------------------------------------------------- AI analyst
class ChatIn(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    history: list[dict] = Field(default_factory=list)


def build_agent(r: Repository, st: Settings) -> AnalystAgent:
    i = Insights(r, st)
    try:
        provider = make_provider(st.llm_provider, st.llm_model)
    except LLMError as exc:
        log.warning("AI analyst unavailable: %s", exc); provider = None
    runs_df = r.forecast_runs()
    ctx = {"tenant": r.t, "last_month": str(i.last_month.date())[:7] if i.last_month is not None else "n/a",
           "version": runs_df.iloc[-1].model_version if not runs_df.empty else "n/a", "excluded": ", ".join(st.scoring_exclude_months) or "none"}
    return AnalystAgent(AnalystTools(i), provider, ctx,
                        on_tool=lambda n, a, o: r.audit("agent_tool_call", {"tool": n, "input": a, "ok": "error" not in o}))


@app.post("/agent/chat")
def agent_chat(body: ChatIn, r: Repository = Depends(repo)):
    ans = build_agent(r, settings()).ask(body.question, body.history)
    r.audit("agent_question", {"question": body.question[:500], "tools": [t["tool"] for t in ans.tool_calls], "error": ans.error})
    return {"answer": ans.answer, "tool_calls": ans.tool_calls, "steps": ans.steps, "error": ans.error}
