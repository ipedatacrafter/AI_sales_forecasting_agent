"""MaterialsService: BOM upload (validated, versioned) and raw-material requirements from forecasts and plans.

upload_bom(map_file, bom_file) : parse + validate both Excel files -> store a new BOM version (old versions kept)
compute_requirements(run_id)   : explode the run's final forecast (and plan types such as ROFO1) into RM quantities
                                 -> rm_requirements (append-only, new calc_id each time) + coverage alerts

Called automatically at the end of every forecast cycle when a BOM exists (see ForecastService.run_cycle).
"""
from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.config import Config, MaterialsConfig, Settings
from src.database.repository import Repository
from src.materials.explosion import explode, summarise
from src.materials.issues import Issue, IssueLog, Severity
from src.materials.loaders import load_bom, load_sfg_fg_map
from src.materials.validation import (build_rm_master, build_sfg_bom_status, check_bom_parents_mapped, check_component_consistency,
                                      check_component_coverage, check_sfg_descriptions)
from src.pipeline.service import UploadError

log = logging.getLogger(__name__)
FINAL = "final_forecast"


@dataclass
class ParsedBom:
    sfg_map: pd.DataFrame
    bom: pd.DataFrame
    rm_master: pd.DataFrame
    sfg_status: pd.DataFrame
    issues: IssueLog


def parse_bom_files(map_file: Path, bom_file: Path, mcfg: MaterialsConfig) -> ParsedBom:
    """Load and cross-validate the SFG->FG map and the BOM workbook. No database access."""
    issues = IssueLog()
    sfg_map, map_issues = load_sfg_fg_map(Path(map_file), mcfg.map_sheet)
    issues.extend(map_issues)
    res = load_bom(Path(bom_file), mcfg.bom_sheets)
    issues.extend(res.issues)
    issues.extend(check_bom_parents_mapped(res.bom, sfg_map))
    issues.extend(check_component_coverage(res.bom, sfg_map, mcfg.required_types))
    issues.extend(check_component_consistency(res.bom, res.component_descriptions))
    issues.extend(check_sfg_descriptions(res.sfg_descriptions, sfg_map))
    return ParsedBom(sfg_map, res.bom, build_rm_master(res.bom, res.component_descriptions),
                     build_sfg_bom_status(res.bom, sfg_map, mcfg.required_types), issues)


def scope_to_company(parsed: ParsedBom, active_fg: set[str]) -> ParsedBom:
    """Link the BOM to this company's sales data. An SFG whose finished product has no sales for this company is not
    needed for its plan, so its problems are warnings (the line is skipped), not blocking errors. Everything else is unchanged."""
    fg_of = dict(zip(parsed.sfg_map.sfg_code.astype(str), parsed.sfg_map.fg_code.astype(str)))
    out = IssueLog()
    for i in parsed.issues.issues:
        sfg = str(i.sfg_code) if i.sfg_code is not None else None
        if sfg is None:
            m = re.search(r"SFG (\d+)", i.message)
            sfg = m.group(1) if m else None
        if i.severity is Severity.ERROR and sfg in fg_of and fg_of[sfg] not in active_fg:
            i = Issue(Severity.WARNING, i.source, i.check,
                      f"{i.message} (finished product {fg_of[sfg]} has no sales in this company's data: skipped)",
                      i.excel_row, i.sfg_code, i.component_code)
        out.add(i)
    return ParsedBom(parsed.sfg_map, parsed.bom, parsed.rm_master, parsed.sfg_status, out)


def _stamp(prefix: str) -> str:
    return datetime.now(timezone.utc).strftime(f"{prefix}_%Y%m%dT%H%M%S%fZ")


class MaterialsService:
    def __init__(self, repo: Repository, settings: Settings | None = None, cfg: Config | None = None):
        self.repo, self.settings, self.cfg = repo, settings or Settings(), cfg or Config()
        self.mcfg = self.cfg.materials
        self.store = Path(self.settings.store_dir) / repo.t / "bom_uploads"

    # ------------------------------------------------------------------ upload
    def _safe_copy(self, path: Path, filename: str | None) -> Path:
        p = Path(path); name = filename or p.name
        if Path(name).suffix.lower() not in {".xlsx", ".xlsm"} and p.suffix.lower() not in {".xlsx", ".xlsm"}:
            raise UploadError(f"BOM files must be Excel (.xlsx): got {name}")
        size_mb = p.stat().st_size / 1e6
        if size_mb > self.settings.max_upload_mb:
            raise UploadError(f"File is {size_mb:.1f} MB; limit is {self.settings.max_upload_mb} MB")
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)[-120:]
        dest = self.store / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}_{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
        return dest

    def validate_bom(self, map_file, bom_file, active_fg: set[str] | None = None) -> ParsedBom:
        try:
            parsed = parse_bom_files(Path(map_file), Path(bom_file), self.mcfg)
            return scope_to_company(parsed, active_fg) if active_fg is not None else parsed
        except (FileNotFoundError, ValueError) as exc:     # missing sheet / too few columns: message is safe to show
            raise UploadError(str(exc)) from exc

    def upload_bom(self, map_file, bom_file, map_filename: str | None = None, bom_filename: str | None = None) -> dict:
        m = self._safe_copy(map_file, map_filename); b = self._safe_copy(bom_file, bom_filename)
        products = set(self.repo.products().sku.astype(str))           # this company's sold products link the BOM
        parsed = self.validate_bom(m, b, active_fg=products)
        if parsed.sfg_map.empty or parsed.bom.empty:
            raise UploadError("No usable rows: the SFG->FG map or the BOM is empty after validation. See the report: "
                              + "; ".join(i.message for i in parsed.issues.errors[:5]))
        mapped_fg = set(parsed.sfg_map.fg_code.astype(str))
        incomplete = parsed.sfg_status[~parsed.sfg_status.bom_complete]
        summary = {"fg_sfg_pairs": len(parsed.sfg_map), "bom_lines": len(parsed.bom),
                   "bom_lines_by_type": parsed.bom.groupby("component_type").size().to_dict(),
                   "raw_materials": len(parsed.rm_master), "incomplete_sfg": incomplete.sfg_code.astype(str).tolist(),
                   "forecast_skus_without_bom": sorted(products - mapped_fg),
                   "fg_not_sold_here_skipped": sorted(mapped_fg - products),
                   "errors": len(parsed.issues.errors), "warnings": len(parsed.issues.warnings)}
        report = parsed.issues.to_frame().astype(object).where(lambda d: d.notna(), None).to_dict("records")
        version_id = _stamp("bom")
        self.repo.save_bom_version(version_id, m.name, b.name, summary, report, parsed.sfg_map, parsed.bom, parsed.sfg_status, parsed.rm_master)
        self.repo.audit("bom_upload", {"version_id": version_id, **summary})
        log.info("BOM version %s stored: %s", version_id, summary)
        return {"version_id": version_id, **summary, "report": report}

    # ------------------------------------------------------------------ duplicate material codes
    def add_alias(self, old_code: str, new_code: str, reason: str, user: str, recalculate: bool = True) -> dict:
        """Plan old_code as new_code (same material under two codes). Both codes must be in the current BOM with the
        same type and unit, so a gauntlet can never be merged into a separator by a typo."""
        version = self.repo.latest_bom_version_id()
        if version is None:
            raise UploadError("Upload the BOM first: aliases are checked against its raw materials")
        rm = self.repo.raw_materials(version).set_index("rm_code")
        old_code, new_code = str(old_code).strip(), str(new_code).strip()
        missing = [c for c in (old_code, new_code) if c not in rm.index]
        if missing:
            raise UploadError(f"Code(s) {', '.join(missing)} not found in the current BOM")
        a, b = rm.loc[old_code], rm.loc[new_code]
        if (a.rm_type, a.unit) != (b.rm_type, b.unit):
            raise UploadError(f"{old_code} is {a.rm_type} ({a.unit}) but {new_code} is {b.rm_type} ({b.unit}): they cannot be the same material")
        try:
            out = self.repo.add_rm_alias(old_code, new_code, reason, user)
        except ValueError as exc:
            raise UploadError(str(exc)) from exc
        out["rm_requirements"] = self.compute_requirements() if recalculate else None
        return out

    def remove_alias(self, old_code: str, recalculate: bool = True) -> dict:
        n = self.repo.remove_rm_alias(old_code)
        if not n:
            raise UploadError(f"No active alias for {old_code}")
        return {"removed": old_code, "rm_requirements": self.compute_requirements() if recalculate else None}

    # ------------------------------------------------------------------ requirements
    def _demand(self, run_id: str) -> pd.DataFrame:
        """Long demand table: source, fg_sku, target_period, fg_qty for the run's final forecast and plan types."""
        fc = self.repo.forecasts(run_id)               # includes planner overrides -> final_forecast
        if fc.empty:
            raise ValueError(f"forecast run {run_id} has no forecasts")
        parts = [pd.DataFrame({"source": FINAL, "fg_sku": fc.sku.astype(str), "target_period": pd.to_datetime(fc.target_period),
                               "fg_qty": fc.final_forecast.astype(float)})]
        months = sorted({pd.Timestamp(t).date() for t in fc.target_period})
        pl = self.repo.plans(months=months)
        if not pl.empty:
            pl = pl[pl.plan_type.isin(self.mcfg.plan_sources)]
            parts.append(pd.DataFrame({"source": pl.plan_type, "fg_sku": pl.sku.astype(str), "target_period": pd.to_datetime(pl.month),
                                       "fg_qty": pl.value.astype(float)}))
        return pd.concat(parts, ignore_index=True)

    def compute_requirements(self, run_id: str | None = None, save_alerts: bool = False) -> dict:
        run_id = run_id or self.repo.latest_run_id()
        version = self.repo.latest_bom_version_id()
        if run_id is None:
            return {"status": "skipped", "reason": "no forecast run yet"}
        if version is None:
            return {"status": "skipped", "reason": "no BOM uploaded yet (upload the SFG->FG map and BOM files)"}
        fg_map, bom, status = self.repo.fg_sfg_map(version), self.repo.bom_lines(version), self.repo.bom_sfg_status(version)
        demand = self._demand(run_id)
        aliases = self.repo.alias_map()

        all_lines, coverage = [], None
        for source, d in demand.groupby("source"):
            lines, cov = explode(d, fg_map, bom, status, aliases)
            all_lines.append(lines.assign(source=source))
            if source == FINAL:
                coverage = cov
        lines = pd.concat(all_lines, ignore_index=True)
        calc_id = _stamp("rm")
        n = self.repo.save_rm_requirements(calc_id, run_id, version, lines)

        if save_alerts and coverage is not None and not coverage.empty:
            self.repo.save_alerts(run_id, pd.DataFrame({
                "sku": coverage.fg_sku, "alert_type": "rm_" + coverage.issue, "severity": "high",
                "message": coverage.detail + " (" + coverage.fg_qty_total.round(0).astype(int).astype(str) + " units forecast over "
                           + coverage.months.astype(str) + " months)",
                "metric_value": coverage.fg_qty_total}))

        final = summarise(lines[lines.source == FINAL])
        out = {"status": "completed", "calc_id": calc_id, "run_id": run_id, "bom_version_id": version, "lines": n,
               "sources": sorted(lines.source.unique().tolist()) if n else [],
               "rm_codes": int(final.rm_code.nunique()) if not final.empty else 0, "aliases_applied": aliases,
               "coverage_issues": [] if coverage is None else coverage.to_dict("records")}
        self.repo.audit("rm_requirements", {k: v for k, v in out.items() if k != "coverage_issues"} | {"coverage_issues": len(out["coverage_issues"])})
        return out
