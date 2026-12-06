# API

Base URL `http://localhost:8000`, interactive docs at `/docs`. Every endpoint except `/health` needs the header `X-API-Key: <tenant key>`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/run-validation` | Validate a sales file (multipart `file`) without storing it: rows, months, SKUs, rejects |
| POST | `/upload-sales` | Store historical sales (no forecasting) |
| POST | `/build` | Store history and run the first full forecast cycle |
| POST | `/monthly-update` | Upload the newly completed month(s): validate, evaluate previous forecasts, backtest, reselect, re-forecast. Form field `replace=true` to revise loaded months |
| POST | `/forecast` | Re-run backtest + selection + forecast on current data |
| GET | `/runs` | Forecast versions |
| GET | `/uploads` | Upload history |
| GET | `/skus` | Product list with lifecycle status and demand pattern |
| GET | `/forecast` | Latest forecast, all SKUs (`?run_id=` for an older version) |
| GET | `/forecast/{sku}` | Latest forecast for one SKU: value, 80% range, model, plan, blend, planner override, final |
| GET | `/forecast-history/{sku}` | Every version of a SKU's forecast (`?target_month=YYYY-MM`) with actuals |
| GET | `/forecast-accuracy/{sku}` | Live and backtest WAPE / bias (`?horizon=1`) |
| GET | `/actual-vs-forecast/{sku}` | Actuals, champion 1-month backtest, issued forecasts, future forecast (`?months=12`) |
| GET | `/model-performance` | Model comparison (skill vs naive, WAPE, bias, champion counts) and champions (`?horizon=1`) |
| GET | `/dashboard-summary` | Executive KPIs |
| GET | `/plan-analysis` | S&OP and ROFO plans against sales: monthly over/under-forecast, next-month S&OP check, ROFO1-3 comparison (`?segment=EV&sku=&start=YYYY-MM&end=YYYY-MM`) |
| GET | `/alerts` | Current alerts (`?severity=high`) |
| GET | `/evaluations` | Evaluated forecasts (`?sku=`) |
| GET/POST | `/overrides` | List / add planner overrides (`{"sku","target_month","value","reason","user"}`) |
| DELETE | `/overrides/{sku}/{target_month}` | Remove an override |
| POST | `/upload-bom` | Upload `map_file` (SFG->FG map) + `bom_file` (BOM workbook): validate, store a new BOM version, recalculate RM needs |
| POST | `/validate-bom` | Same validation without storing |
| POST | `/rm-requirements/recalculate` | Recalculate RM needs for the latest forecast (e.g. after planner overrides) |
| GET | `/bom` | Current BOM version, validation report, BOM coverage of every forecast SKU |
| GET | `/bom/{sku}` | Raw materials per unit of one SKU |
| GET | `/rm-requirements` | RM need per code and month (`?source=final_forecast\|ROFO1&rm_type=PP\|GAUNTLET\|SEPARATOR`) |
| GET | `/rm-requirements/{rm_code}` | Which SKUs drive one raw material (`?month=YYYY-MM`) |
| GET | `/rm-plan-vs-forecast` | RM by system forecast vs by ROFO1 on the same SKU-months |
| GET / POST | `/rm-aliases` | List / add duplicate material codes (`{"old_code","new_code","reason","user"}`); recalculates RM needs |
| DELETE | `/rm-aliases/{old_code}` | Remove an alias; recalculates RM needs |
| POST | `/agent/chat` | Ask the AI analyst (`{"question": "...", "history": []}`); returns answer and tools used |

Errors: 400 invalid file/data (message is safe to show), 401 bad key, 404 unknown SKU, 422 invalid input.
The full cycle runs synchronously (about 30-60 s for ~50 SKUs); put a job queue in front for large catalogues.
