# Sales Forecasting Agent

SKU-level monthly sales forecasting that keeps learning. Upload sales history once; every month upload the newly
completed month. The system validates it, scores last month's forecasts, re-runs a walk-forward backtest of every
model, picks the best model per SKU and horizon, issues a new versioned 6-month forecast with uncertainty ranges,
raises alerts, and lets planners override forecasts and ask an AI analyst questions. Forecast numbers always come
from statistical/ML models; the AI only explains results it retrieves through tools.

## Quick start (local, no Docker)

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # optional: add ANTHROPIC_API_KEY for the AI analyst
```

The included database (`data/app.db`) is already built from `data/raw/sales_data_main.xlsx` (Jan 2024 - Oct 2026).
Your API key is in `data/tenant_key.txt`.

```bash
streamlit run app/dashboard.py                           # dashboard  -> http://localhost:8501 (paste the API key)
uvicorn src.api.main:app --port 8000                     # REST API   -> http://localhost:8000/docs
```

Tip: put the key in `.env` as `DASHBOARD_API_KEY=...` to skip the sign-in screen (single-company installs).

## Every month

Upload the newly completed month (same columns as the Sales sheet; template in `templates/monthly_upload_template.xlsx`):

- Dashboard: **Data & Updates** -> upload -> **Update forecast**, or
- CLI: `python -m src.cli update --tenant company --file november_2026.xlsx`, or
- API: `POST /monthly-update` (multipart `file`).

Months must arrive in order with no gaps. Re-uploading a loaded month is refused unless you tick "revises month(s)"
(`--replace`); the old values are kept in the revision log. Active SKUs missing from the file are recorded as zero sales;
new SKU codes are added to the product list automatically (forecast with the new-product fallback until they have history).

## Raw materials (BOM)

Upload the SFG->FG map and the BOM workbook once (and again whenever the BOM changes: each upload is a new version):

- Dashboard: **Raw Materials** -> upload both files, or
- CLI: `python -m src.cli upload-bom --tenant company --map data/reference/sfg_fg_map.xlsx --bom data/reference/bom_rm.xlsx`, or
- API: `POST /upload-bom` (multipart `map_file`, `bom_file`).

From then on every forecast run also calculates raw-material needs (PP kg, gauntlets, separators) per month, plus the same
for ROFO1 so you can compare. `python -m src.cli rm-plan --tenant company` prints the table; `--recalculate` after planner overrides.
Forecast SKUs without a complete BOM raise high alerts (their materials would otherwise be understated).

Two codes for the same material: `python -m src.cli rm-alias --tenant company --old 201889 --new 201820 --reason "same gauntlet" --user <name>`
(or the Raw Materials page). The old code's demand is planned under the new one; `--remove 201889` undoes it.

## Starting from scratch / another company

```bash
python -m src.cli init-db
python -m src.cli create-tenant --tenant acme --name "Acme Ltd"     # prints the API key once
python -m src.cli build --tenant acme --file acme_history.xlsx
```

## Docker (PostgreSQL + API + dashboard)

```bash
cp .env.example .env        # set POSTGRES_PASSWORD (and ANTHROPIC_API_KEY if wanted)
docker compose up -d --build
docker compose exec api python -m src.cli create-tenant --tenant company --name "My Company"
docker compose exec api python -m src.cli build --tenant company --file data/raw/sales_data_main.xlsx
```

Dashboard on :8501, API on :8000. See DEPLOYMENT.md.

## What is inside

| Area | Where |
|---|---|
| Data validation, cleaning, monthly panel, SKU lifecycle | `src/data/` |
| Baselines, ETS/Holt-Winters, intermittent, XGBoost/Ridge, walk-forward backtesting | `src/forecasting/` |
| Champion selection, prediction intervals, forecast generation, monitoring | `src/forecasting/model_selector.py`, `intervals.py`, `forecaster.py`, `monitoring.py` |
| Build + monthly update engine | `src/pipeline/service.py` |
| Database (SQLite / PostgreSQL), tenant isolation | `src/database/` |
| Shared business queries | `src/analysis/insights.py` |
| AI analyst (tools, agent loop, swappable LLM provider) | `src/agent/` |
| REST API | `src/api/main.py` |
| Dashboard | `app/dashboard.py` |
| CLI | `src/cli.py` |
| Research runners from the build phases (EDA, baselines, model studies) | `src/pipeline/*_run.py` |
| Raw materials: BOM validation, versioning, explosion, RM requirements | `src/materials/` |
| Tests (141) | `tests/` -> `pytest -q` |

Docs: ARCHITECTURE.md, API.md, DATA_DICTIONARY.md, MODEL_CARD.md, DEPLOYMENT.md.

## Data notes for this company

- Sep 2026 actuals were corrected from the earlier file (plan values had been entered as actuals).
- Oct 2026 actuals equal ROFO1 on every SKU; they are used as history but excluded from accuracy scoring
  (`SCORING_EXCLUDE_MONTHS=2026-10`). Remove the month from that setting once it is confirmed.
- Plans (S&OP, ROFO1-3, Production) exist from Jan 2026. ROFOk is made k months before its target month.
- BOM (Nov 2026 files): 82 FG/SFG pairs, 244 BOM lines, 24 raw materials. SFG 403203 (6EV225) has no PP and no separator line.
  Forecast SKU 714702 (6BC150, discontinued) is not in the SFG->FG map.
- Duplicate material codes (confirmed by the planner, Nov 2026; differing descriptions in source files are data-entry mistakes):
  gauntlet 201889 is planned as **201820**, separator 202229 as **202072**.
  Set once per database with `python -m src.cli rm-alias ...` (see "Raw materials" above) or on the Raw Materials page.
