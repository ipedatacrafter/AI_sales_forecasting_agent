# Architecture

```
            Excel/CSV upload (dashboard, API or CLI)
                              |
                    ForecastService (src/pipeline/service.py)
   validate -> clean -> store actuals/plans -> evaluate past forecasts -> panel -> backtest -> select -> forecast -> alerts
        |                          |                                                   |
   src/data/*              src/database/repository.py  <---- SQLite / PostgreSQL ----> data/store/<tenant>/backtests/<run_id>/
                                   |
                        src/analysis/insights.py (all business queries)
                 /                 |                     \
     FastAPI (src/api)   Streamlit (app/dashboard.py)   AI analyst (src/agent): LLM <-> tools -> insights
```

## Forecasting core

1. **Panel**: one row per SKU-month from the SKU's first real sale to the last month; gaps = zero sales (flagged).
2. **Lifecycle**: ACTIVE, INTERMITTENT, NEW (< 3 months), DISCONTINUED (no sales in the last 3 months), plus demand pattern (smooth/erratic/intermittent/lumpy).
3. **Walk-forward backtest** (`backtesting.py`): for every target month in the last ~21 months and horizons 1, 2, 3, 6, each model sees only data up to the origin. Candidates: naive, 3-month average, seasonal naive, SES, segment-seasonal SES, Holt-Winters, TSB, Ridge, XGBoost, model blends; company plans and plan blends are scored for reference. One broken SKU/model is logged, not fatal. Every run is stored and never overwritten.
4. **Champion selection** (`model_selector.py`): last 12 scorable months. Per segment and horizon, models are ranked by skill vs naive on shared SKU-months; a model must beat naive to be a default. Each SKU gets the best segment model it can use; its own best model replaces that only if it is at least 10% better on the SKU's own months. Plans never become champions (they do not exist for future months), but plan blends are shown next to the forecast.
5. **Forecasts** (`forecaster.py`): champion of the nearest tested horizon for each month ahead (1-6, configurable). New SKUs: average of available months, or the segment launch average if none. Discontinued: 0 with a confirmation note. A failing champion falls back to naive for that SKU only.
6. **Intervals** (`intervals.py`): 10th-90th percentile of actual/forecast ratios from the backtest, by model, horizon and ABC volume class; widened beyond the tested horizon. Totals use a root-sum-of-squares approximation.
7. **Monitoring** (`monitoring.py`): accuracy deterioration (worse than before and worse than naive), persistent positive/negative bias (live forecasts when available, else backtest), demand step-ups/drops, became intermittent, insufficient history, new/discontinued SKUs, large forecast revisions, plan-vs-model gaps.

## Monthly update engine

Validate schema -> reject duplicate months (unless `replace`, which logs revisions) -> reject gaps -> add unknown SKUs -> store actuals and plans
-> record absent active SKUs as zero -> evaluate every stored forecast that targeted the new month (`forecast_evaluations`, incl. planner overrides)
-> new backtest -> new champion selection (new model version `YYYY.MM.n`) -> new forecast run -> alerts. Nothing is retrained by hand.

## Versioning

`forecast_runs` + `forecasts` are append-only: the same target month keeps one row per run, so you can see how a month's forecast moved
(e.g. made in Sep for Nov at horizon 2, then in Oct at horizon 1) and compare with the actual. `model_runs` stores champions/challengers
per selection with metrics; `model_scores` stores the full SKU x model x horizon comparison table; backtest result files are kept per run.

## AI analyst

The LLM receives tool schemas only. It must call tools (`get_latest_forecast`, `get_forecast_history`, `compare_forecast_actual`,
`get_forecast_accuracy`, `get_model_performance`, `get_sales_trend`, `get_top_growing_skus`, `get_top_declining_skus`, `get_forecast_bias`,
`get_alerts`, `explain_forecast_change`, `get_planner_overrides`, ...) that return computed data, then explain it. The system prompt forbids
numbers that are not in tool results and requires separating observed facts from likely explanations. Providers: Anthropic (default),
OpenAI-compatible, or scripted (tests). Without a key the rest of the product works and the chat says it is not configured.
RAG is not used: numbers come from the database; documents (SOPs, policies) could be added later as a retrieval tool.

## Raw materials (BOM)

```
FG (forecast SKU) --1:1--> SFG --BOM qty_per--> PP (kg) / Gauntlet (pcs) / Separator (pcs)
```

- `src/materials/loaders.py` + `validation.py`: read the SFG->FG map (no header row, columns A-C) and the BOM workbook
  (one sheet per RM type, columns A-C only; layouts in `config.MaterialsConfig`). Every problem becomes an ERROR (row excluded)
  or WARNING (row kept) with its Excel row; nothing is fixed or dropped silently. Per SFG, `bom_complete` says whether every RM type exists.
- A BOM upload is a new **version** (`bom_versions` + `fg_sfg_map`, `bom_lines`, `bom_sfg_status`, `raw_materials`); old versions are kept.
- `src/materials/explosion.py` (pure): demand x qty_per. Forecast SKUs with demand but no / incomplete BOM are returned as coverage
  issues; existing lines of an incomplete BOM are still exploded and the missing types reported.
- `MaterialsService.compute_requirements` explodes the run's **final forecast** (planner override, else model) and plan types in
  `MaterialsConfig.plan_sources` (ROFO1) into `rm_requirements` (append-only, one `calc_id` per calculation, tied to `run_id` and
  `bom_version_id`). It runs automatically at the end of every forecast cycle when a BOM exists; coverage issues become high alerts
  (`rm_no_bom_mapping`, `rm_no_bom_lines`, `rm_incomplete_bom`). A failure there is logged and audited but does not undo the forecast.
- `src/materials/insights.py`: shared queries for the API, the dashboard (Raw Materials page) and the analyst tools
  (`get_rm_requirements`, `get_rm_drivers`, `get_rm_plan_vs_forecast`, `get_bom`).
- Duplicate material codes (`rm_code_aliases`, per tenant): an old code is planned as its replacement when requirements are
  calculated. The BOM is stored exactly as uploaded. Both codes must exist in the current BOM with the same type and unit; loops
  and chains (A->B->C) are rejected so the mapping is always one step. Removing an alias keeps its history.
- Not yet: RM stock and open purchase orders (net requirement, shortages by lead time).

## Multi-tenancy and security

- Every table carries `tenant_id`; the repository is constructed for one tenant and filters every query by it.
- API keys are random 32-byte tokens; only SHA-256 hashes are stored. `X-API-Key` -> tenant on every request.
- SQLAlchemy bound parameters only (no SQL string building). Pydantic validation on API inputs.
- Uploads: extension whitelist, size limit, sanitised names, copies kept per tenant.
- Secrets from environment variables (`.env`, never committed). Docker image runs as a non-root user.
- Audit log: uploads, evaluations, forecast runs, overrides, agent questions and tool calls.
