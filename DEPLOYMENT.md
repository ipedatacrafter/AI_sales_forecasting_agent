# Deployment

## Local (one company)

`pip install -r requirements.txt`, then `streamlit run app/dashboard.py` and optionally `uvicorn src.api.main:app`.
SQLite file `data/app.db` and backtest files in `data/store/`. Back up both folders.

## Docker Compose (PostgreSQL)

1. `cp .env.example .env`, set `POSTGRES_PASSWORD` (and `ANTHROPIC_API_KEY` for the analyst).
2. `docker compose up -d --build` -> db, api (:8000), dashboard (:8501).
3. `docker compose exec api python -m src.cli create-tenant --tenant <id> --name "<name>"` (keep the key).
4. `docker compose exec api python -m src.cli build --tenant <id> --file data/raw/<file>.xlsx` or upload in the dashboard.

Volumes: `pgdata` (database) and `store` (backtest results, upload copies). Back up both.

## Cloud

Any container host works (AWS ECS/Fargate, Azure Container Apps, Google Cloud Run + Cloud SQL, a single VM with Docker):
- managed PostgreSQL; set `DATABASE_URL=postgresql+psycopg2://user:pass@host:5432/db`
- persistent volume or object storage mounted at `STORE_DIR`
- secrets (`DATABASE_URL`, `ANTHROPIC_API_KEY`) in the platform's secret manager, not in the image
- HTTPS termination in front of both services (load balancer / reverse proxy)
- run the monthly update from the dashboard, or schedule `python -m src.cli update ...` if files arrive automatically

Kubernetes is not needed at this scale. For hundreds of tenants or thousands of SKUs, move the forecast cycle to a background worker
(e.g. a queue) so uploads return immediately.

## Operations

- `pytest -q` before deploying a change (141 tests).
- Rotate a tenant key: `python -m src.cli rotate-key --tenant <id>`.
- Logs go to stdout; business events are in the `audit_log` table.
- Changing `SCORING_EXCLUDE_MONTHS` takes effect on the next forecast run.
