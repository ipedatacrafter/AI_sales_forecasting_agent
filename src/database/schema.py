"""Database schema (SQLAlchemy Core). Works on SQLite (local) and PostgreSQL (production).

Every business table carries tenant_id: one customer's rows are never visible to another (row-level isolation,
enforced in the repository layer). Forecast history is append-only: each run gets a new forecast_run_id.
"""
from __future__ import annotations

from sqlalchemy import (JSON, Boolean, Column, Date, DateTime, Float, ForeignKey, Index, Integer, MetaData, String, Table, Text,
                        UniqueConstraint, func)

metadata = MetaData()

tenants = Table(
    "tenants", metadata,
    Column("tenant_id", String(64), primary_key=True),
    Column("name", String(200), nullable=False),
    Column("api_key_hash", String(64), nullable=False, unique=True),
    Column("created_at", DateTime, server_default=func.now()),
)

products = Table(
    "products", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), ForeignKey("tenants.tenant_id"), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("product_name", String(300)),
    Column("category", String(100)),          # segment
    Column("ah", Float),
    Column("status", String(40), default="ACTIVE"),
    Column("demand_pattern", String(40)),
    Column("updated_at", DateTime, server_default=func.now(), onupdate=func.now()),
    UniqueConstraint("tenant_id", "sku", name="uq_product"),
)

sales_actuals = Table(
    "sales_actuals", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), ForeignKey("tenants.tenant_id"), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("month", Date, nullable=False),
    Column("sales_quantity", Float),           # NULL = blank in source (treated as zero sales)
    Column("sales_value", Float),              # optional (e.g. MAh)
    Column("upload_id", Integer),
    Column("created_at", DateTime, server_default=func.now()),
    UniqueConstraint("tenant_id", "sku", "month", name="uq_actual"),
)

sales_revisions = Table(                       # old values kept when a month is re-uploaded with replace=True
    "sales_revisions", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("month", Date, nullable=False),
    Column("old_quantity", Float), Column("new_quantity", Float),
    Column("upload_id", Integer),
    Column("revised_at", DateTime, server_default=func.now()),
)

plans = Table(
    "plans", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("month", Date, nullable=False),
    Column("plan_type", String(20), nullable=False),     # S&OP, ROFO1, ROFO2, ROFO3, Production
    Column("value", Float),
    Column("created_at", DateTime, server_default=func.now()),
    UniqueConstraint("tenant_id", "sku", "month", "plan_type", name="uq_plan"),
)

uploads = Table(
    "uploads", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("filename", String(300)),
    Column("kind", String(20)),               # history | monthly
    Column("rows", Integer), Column("rows_rejected", Integer),
    Column("months", String(200)),
    Column("report", JSON),
    Column("created_at", DateTime, server_default=func.now()),
)

backtest_runs = Table(
    "backtest_runs", metadata,
    Column("run_id", String(80), primary_key=True),
    Column("tenant_id", String(64), nullable=False),
    Column("data_last_month", Date),
    Column("config", JSON), Column("meta", JSON),
    Column("results_path", String(500)),
    Column("created_at", DateTime, server_default=func.now()),
)

model_scores = Table(                          # Phase 7 comparison table: one row per SKU x method x horizon
    "model_scores", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("selection_id", String(80), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("horizon", Integer, nullable=False),
    Column("model", String(60), nullable=False),
    Column("n", Integer), Column("mae", Float), Column("rmse", Float), Column("wape", Float), Column("bias", Float),
    Column("rank", Integer),
    Index("ix_scores_sel_sku", "tenant_id", "selection_id", "sku"),
)

model_runs = Table(                            # champion / challenger per SKU x horizon for each selection
    "model_runs", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("selection_id", String(80), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("horizon", Integer, nullable=False),
    Column("model", String(60), nullable=False),
    Column("model_version", String(40), nullable=False),
    Column("training_date", Date),
    Column("status", String(20), nullable=False),        # champion | challenger
    Column("reason", String(300)),
    Column("metrics", JSON),
    Column("created_at", DateTime, server_default=func.now()),
    Index("ix_model_runs_sel", "tenant_id", "selection_id"),
)

forecast_runs = Table(
    "forecast_runs", metadata,
    Column("run_id", String(80), primary_key=True),
    Column("tenant_id", String(64), nullable=False),
    Column("created_at", DateTime, server_default=func.now()),
    Column("data_last_month", Date),
    Column("selection_id", String(80)),
    Column("backtest_run_id", String(80)),
    Column("model_version", String(40)),
    Column("horizon_max", Integer),
    Column("trigger", String(20)),             # build | monthly_update | manual
    Column("status", String(20), default="completed"),
    Column("summary", JSON),
)

forecasts = Table(
    "forecasts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("run_id", String(80), ForeignKey("forecast_runs.run_id"), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("forecast_created_at", Date, nullable=False),   # = origin (last month of data used)
    Column("target_period", Date, nullable=False),
    Column("horizon", Integer, nullable=False),
    Column("forecast_value", Float, nullable=False),
    Column("lower_bound", Float), Column("upper_bound", Float),
    Column("model", String(60), nullable=False),
    Column("model_version", String(40)),
    Column("plan_value", Float),               # company plan for that month/horizon, if available
    Column("blended_value", Float),            # 50/50 of model and plan (best in backtests when plans exist)
    Column("sku_status", String(40)),
    Column("note", String(300)),
    Index("ix_fc_lookup", "tenant_id", "sku", "target_period"),
    Index("ix_fc_run", "tenant_id", "run_id"),
)

planner_overrides = Table(
    "planner_overrides", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("target_period", Date, nullable=False),
    Column("forecast_id", Integer),            # the system forecast row it overrides
    Column("system_forecast", Float),
    Column("planner_override", Float, nullable=False),
    Column("override_reason", Text, nullable=False),
    Column("user", String(120), nullable=False),
    Column("active", Boolean, default=True),
    Column("created_at", DateTime, server_default=func.now()),
)

forecast_evaluations = Table(
    "forecast_evaluations", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("sku", String(64), nullable=False),
    Column("target_period", Date, nullable=False),
    Column("forecast_id", Integer, nullable=False),
    Column("run_id", String(80)),
    Column("horizon", Integer),
    Column("model", String(60)),
    Column("forecast_value", Float), Column("final_value", Float),
    Column("actual_value", Float),
    Column("error", Float), Column("absolute_error", Float), Column("percentage_error", Float),
    Column("bias", Float), Column("wape", Float),
    Column("final_error", Float),
    Column("excluded_from_scoring", Boolean, default=False),
    Column("evaluated_at", DateTime, server_default=func.now()),
    UniqueConstraint("tenant_id", "forecast_id", name="uq_eval_forecast"),
)

alerts = Table(
    "alerts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("run_id", String(80)),
    Column("sku", String(64)),
    Column("alert_type", String(60), nullable=False),
    Column("severity", String(10), nullable=False),      # high | medium | low
    Column("message", Text, nullable=False),
    Column("metric_value", Float),
    Column("created_at", DateTime, server_default=func.now()),
    Index("ix_alerts_run", "tenant_id", "run_id"),
)

# ---------------------------------------------------------------------------- raw materials (BOM)
# A BOM upload creates a new version; older versions are kept so past RM plans stay reproducible.
bom_versions = Table(
    "bom_versions", metadata,
    Column("version_id", String(80), primary_key=True),
    Column("tenant_id", String(64), nullable=False),
    Column("map_file", String(300)), Column("bom_file", String(300)),
    Column("n_errors", Integer), Column("n_warnings", Integer),
    Column("summary", JSON),
    Column("report", JSON),                    # every ERROR / WARNING with Excel row numbers
    Column("created_at", DateTime, server_default=func.now()),
)

fg_sfg_map = Table(
    "fg_sfg_map", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("version_id", String(80), ForeignKey("bom_versions.version_id"), nullable=False),
    Column("fg_sku", String(64), nullable=False),          # = products.sku
    Column("sfg_code", String(64), nullable=False),
    Column("sfg_description", String(300)),
    UniqueConstraint("tenant_id", "version_id", "fg_sku", name="uq_fg_map"),
)

bom_lines = Table(
    "bom_lines", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("version_id", String(80), ForeignKey("bom_versions.version_id"), nullable=False),
    Column("sfg_code", String(64), nullable=False),
    Column("component_code", String(64), nullable=False),
    Column("component_type", String(40), nullable=False),  # PP | GAUNTLET | SEPARATOR | ...
    Column("qty_per", Float, nullable=False),
    Column("unit", String(20), nullable=False),
    Column("source_sheet", String(60)), Column("excel_row", Integer),
    UniqueConstraint("tenant_id", "version_id", "sfg_code", "component_code", name="uq_bom_line"),
)

bom_sfg_status = Table(
    "bom_sfg_status", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("version_id", String(80), ForeignKey("bom_versions.version_id"), nullable=False),
    Column("sfg_code", String(64), nullable=False),
    Column("fg_sku", String(64)),
    Column("bom_complete", Boolean, nullable=False),
    Column("missing_types", String(200)),
)

raw_materials = Table(
    "raw_materials", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("version_id", String(80), ForeignKey("bom_versions.version_id"), nullable=False),
    Column("rm_code", String(64), nullable=False),
    Column("rm_type", String(40), nullable=False),
    Column("unit", String(20), nullable=False),
    Column("description", String(300)),
    Column("used_in_sfg_count", Integer),
    UniqueConstraint("tenant_id", "version_id", "rm_code", name="uq_rm"),
)

# Duplicate material codes: an old code is planned as its replacement (e.g. two codes for the same gauntlet).
# Applied when RM requirements are calculated; the BOM itself is stored exactly as uploaded.
rm_code_aliases = Table(
    "rm_code_aliases", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("old_code", String(64), nullable=False),
    Column("new_code", String(64), nullable=False),
    Column("reason", Text, nullable=False),
    Column("user", String(120), nullable=False),
    Column("active", Boolean, default=True),
    Column("created_at", DateTime, server_default=func.now()),
)

# Append-only. Each calculation (calc_id) explodes one forecast run with one BOM version, for every source:
# "final_forecast" (planner override if any, else model forecast) and plan types such as "ROFO1".
# Recalculating (e.g. after a planner override or a new BOM) adds a new calc_id; old ones are kept.
rm_requirements = Table(
    "rm_requirements", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64), nullable=False),
    Column("calc_id", String(80), nullable=False),
    Column("run_id", String(80), nullable=False),
    Column("bom_version_id", String(80), nullable=False),
    Column("source", String(30), nullable=False),
    Column("target_period", Date, nullable=False),
    Column("fg_sku", String(64), nullable=False),
    Column("sfg_code", String(64), nullable=False),
    Column("rm_code", String(64), nullable=False),
    Column("rm_type", String(40), nullable=False),
    Column("unit", String(20), nullable=False),
    Column("fg_qty", Float, nullable=False),
    Column("qty_per", Float, nullable=False),
    Column("rm_qty", Float, nullable=False),
    Column("created_at", DateTime, server_default=func.now()),
    Index("ix_rmreq_calc", "tenant_id", "calc_id"),
    Index("ix_rmreq_run", "tenant_id", "run_id"),
)

audit_log = Table(
    "audit_log", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("tenant_id", String(64)),
    Column("event", String(60), nullable=False),
    Column("details", JSON),
    Column("created_at", DateTime, server_default=func.now()),
)
