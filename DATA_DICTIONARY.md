# Data dictionary

## Upload file (sheet `Sales`, or a CSV)

| Column | Required | Meaning |
|---|---|---|
| Month | yes | Month (any date in the month; stored as the 1st) |
| Code | yes | SKU code |
| SKU | recommended | Product name |
| AH | optional | Ampere-hour rating |
| SEGMENT | recommended | EV / IPS / Solar (used for segment-level model selection and seasonality) |
| sales | yes | Actual units sold. Blank = 0. Negative or text values are rejected (row quarantined) |
| SALES_MAH | optional | MAh = units x AH / 1,000,000 |
| S&OP, ROFO1, ROFO2, ROFO3, Production | optional | Plans for that month. ROFOk = rolling forecast made k months before the month. Blank = not available |

Optional sheets in the history file: `Keep` (master SKU list: Code, SKU, AH, SEGMENT) and `Plans_Pending` (plans for months without actuals yet).

## Database tables (all carry `tenant_id`)

| Table | Content |
|---|---|
| tenants | tenant_id, name, api_key_hash |
| products | sku, product_name, category (segment), ah, status (ACTIVE/INTERMITTENT/NEW/DISCONTINUED), demand_pattern |
| sales_actuals | sku, month, sales_quantity, sales_value, upload_id (unique per sku+month) |
| sales_revisions | old and new value whenever a loaded month is revised |
| plans | sku, month, plan_type (S&OP/ROFO1/ROFO2/ROFO3/Production), value |
| uploads | file name, kind (history/monthly), rows, rejected rows, months, validation report |
| backtest_runs | run id, data last month, config, metadata, path of the stored results |
| model_scores | selection id, sku, horizon, model, n, MAE, RMSE, WAPE, Bias, rank |
| model_runs | selection id, sku, horizon, model, model_version, training_date, status (champion/challenger), reason, metrics |
| forecast_runs | run id, created_at, data_last_month, selection, backtest, model_version, horizon, trigger, summary |
| forecasts | run id, sku, forecast_created_at (origin month), target_period, horizon, forecast_value, lower_bound, upper_bound, model, model_version, plan_value, blended_value, sku_status, note |
| planner_overrides | sku, target_period, forecast_id, system_forecast, planner_override, override_reason, user, active, created_at |
| forecast_evaluations | forecast_id, sku, target_period, horizon, model, forecast_value, final_value, actual_value, error, absolute_error, percentage_error, bias, wape, final_error, excluded_from_scoring |
| alerts | run id, sku, alert_type, severity, message, metric_value |
| audit_log | event, details, timestamp |

## Raw-material reference files

| File | Layout |
|---|---|
| SFG->FG map (sheet `battery`) | **No header row.** A = SFG code, B = SFG description, C = FG code (= sales `Code`). Columns D+ ignored. 1 FG = 1 SFG. |
| BOM workbook | Sheets `POLYPROPYLENE` (kg), `GAUNLET` (pcs), `SEPERATOR` (pcs), spelled as in the factory file. Header row. A = RM code, B = SFG code, C = quantity per SFG. Other columns are descriptions / scratch and never used as BOM data. |

| Table | Content |
|---|---|
| bom_versions | version_id, files, error/warning counts, summary, full validation report |
| fg_sfg_map | version_id, fg_sku, sfg_code, sfg_description |
| bom_lines | version_id, sfg_code, component_code, component_type (PP/GAUNTLET/SEPARATOR), qty_per, unit, source sheet + Excel row |
| bom_sfg_status | version_id, sfg_code, fg_sku, bom_complete, missing_types |
| raw_materials | version_id, rm_code, rm_type, unit, description, used_in_sfg_count |
| rm_code_aliases | old_code, new_code (the code it is planned as), reason, user, active |
| rm_requirements | calc_id, run_id, bom_version_id, source (final_forecast / ROFO1), target_period, fg_sku, sfg_code, rm_code, rm_type, unit, fg_qty, qty_per, rm_qty |

## Metrics

error = forecast - actual (positive = over-forecast). WAPE = sum|error| / sum(actual). Bias = sum(error) / sum(actual).
Accuracy = 1 - WAPE. MAPE is not used (undefined or explosive when actuals are zero or small).
Skill vs naive = 1 - WAPE(model) / WAPE(naive) on the same SKU-months.
