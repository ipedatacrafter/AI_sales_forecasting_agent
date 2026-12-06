## 2026-11-25 — Plan vs Sales

**New**
- Dashboard page *Plan vs Sales* with sidebar filters (segment, SKU, month range):
  - Month by month: sales vs S&OP and sales vs ROFO3 — deviation (plan − sales), deviation %, verdict OVER-FORECAST / UNDER-FORECAST / ON TARGET (±5%).
  - Next month's S&OP against the current situation: the S&OP for the following month compared with this month's sales, with over/under-forecast risk.
  - ROFO1, ROFO2 and ROFO3: bias and error on the same SKU-months, and how each plan changed as the month got closer (ROFO3→ROFO2→ROFO1), with a plain-language summary.
- `GET /plan-analysis` (`segment`, `sku`, `start`, `end`) and analyst tool `get_plan_analysis`, both reading the same shared calculation as the dashboard.
- Analysis module `src/analysis/plan_analysis.py`; shared entry point `Insights.plan_analysis`.
- Tests: 129 -> 141.

**Known**
- Filters apply to the Plan vs Sales page. Other pages keep their own pickers.

# Changelog

## 2026-11-21 — Raw materials (BOM) module

**New**
- BOM upload (`POST /upload-bom`, `python -m src.cli upload-bom`, dashboard *Raw Materials*): reads the SFG->FG map and the BOM
  workbook (PP kg, gauntlet pcs, separator pcs), validates every row (Excel row numbers in the report), stores a new BOM version.
- Raw-material requirements: every forecast run is exploded FG -> SFG -> RM (final forecast incl. planner overrides, and ROFO1 for
  comparison). Stored per run, append-only; recalculate any time (`POST /rm-requirements/recalculate`, `rm-plan --recalculate`).
- Coverage alerts: forecast SKUs with demand but no / incomplete BOM raise high alerts instead of silently understating materials.
- Duplicate material codes (`rm-alias`, `/rm-aliases`, dashboard): an old code is planned as the code you keep. Same type and unit
  required; loops and chains rejected; history kept.
- Dashboard page *Raw Materials*: requirement chart and planner table per material, drivers of one material, RM by forecast vs ROFO1,
  BOM of one battery, duplicate codes, BOM upload and validation report.
- AI analyst tools: `get_rm_requirements`, `get_rm_drivers`, `get_rm_plan_vs_forecast`, `get_bom`.
- New tables: `bom_versions`, `fg_sfg_map`, `bom_lines`, `bom_sfg_status`, `raw_materials`, `rm_code_aliases`, `rm_requirements`
  (created automatically on start; existing tables unchanged).
- Tests: 102 -> 129 (unit, integration, API, tenant isolation, real-data contract tests).

**Company data loaded in the included database**
- BOM version from the Nov 2026 files: 82 FG/SFG pairs, 244 BOM lines, 24 raw materials.
- Duplicate codes: 201889 -> 201820 (gauntlet), 202229 -> 202072 (separator).

**Known data issues (from validation)**
- SFG 403203 (6EV225): no PP and no separator line. Forecast SKU 714702 (6BC150, discontinued): not in the SFG->FG map.
- Material descriptions in the BOM file's side columns disagree with the consumption plan (e.g. 201919 L128 vs L95); treat them as
  unreliable until descriptions come from the ERP material master.

**Next**
- RM stock and open purchase orders from ERP exports -> projected stock, shortage month, months of cover; lead time / MOQ -> order dates.
