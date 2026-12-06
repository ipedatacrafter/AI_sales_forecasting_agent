"""ForecastService: the product's engine room. Used by the CLI, the API and the dashboard.

build(file)          : first upload of history -> validate -> store -> backtest -> select champions -> forecast -> alerts
monthly_update(file) : validate new month(s) -> reject duplicates/gaps -> store -> evaluate the forecasts made for those
                       months -> re-run backtest -> reselect champions -> new forecast version -> alerts
Nothing is overwritten: actual revisions go to sales_revisions, every forecast run is a new version.
"""
from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis import eda
from src.config import Config, Settings
from src.data.loader import DataLoadError, load_sales
from src.data.processor import build_panel, clean, tag_lifecycle
from src.data.validator import validate_schema
from src.database.repository import PLAN_TYPES, Repository
from src.forecasting.backtesting import BacktestConfig, run_backtest, save_backtest
from src.forecasting.forecaster import generate_forecasts
from src.forecasting.intervals import interval_quantiles
from src.forecasting.model_selector import SelectionConfig, select_champions
from src.forecasting.monitoring import build_alerts
from src.forecasting.seasonality import SegmentSeasonality

log = logging.getLogger(__name__)
ALLOWED_EXT = {".xlsx", ".xls", ".csv"}
MIN_HISTORY_MONTHS = 13   # backtest tests from first month + 12; fewer months leaves nothing to test


class UploadError(ValueError):
    """Problem with an uploaded file; message is safe to show to the user."""


def _months(series) -> list[str]:
    return sorted({pd.Timestamp(x).strftime("%Y-%m") for x in series})


class ForecastService:
    def __init__(self, repo: Repository, settings: Settings | None = None, cfg: Config | None = None,
                 backtest: BacktestConfig | None = None, selection: SelectionConfig | None = None):
        self.repo, self.settings, self.cfg = repo, settings or Settings(), cfg or Config()
        self.bt_cfg, self.sel_cfg = backtest, selection or SelectionConfig()
        self.store = Path(self.settings.store_dir) / repo.t
        self.store.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ file handling
    def _safe_copy(self, path: str | Path, filename: str | None) -> Path:
        p = Path(path); name = filename or p.name
        if p.suffix.lower() not in ALLOWED_EXT and Path(name).suffix.lower() not in ALLOWED_EXT:
            raise UploadError(f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXT))}")
        size_mb = p.stat().st_size / 1e6
        if size_mb > self.settings.max_upload_mb:
            raise UploadError(f"File is {size_mb:.1f} MB; limit is {self.settings.max_upload_mb} MB")
        safe = re.sub(r"[^A-Za-z0-9._-]", "_", Path(name).name)[-120:]
        dest = self.store / "uploads" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}_{safe}"
        dest.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, dest)
        return dest

    def _read(self, path: Path) -> dict[str, pd.DataFrame]:
        d = self.cfg.data; out = {}
        try:
            if path.suffix.lower() == ".csv":
                out["sales"] = load_sales(path)
            else:
                sheets = pd.ExcelFile(path).sheet_names
                out["sales"] = load_sales(path, sheet=d.sheet if d.sheet in sheets else 0)
                if "Keep" in sheets:
                    out["keep"] = load_sales(path, sheet="Keep")
                if "Plans_Pending" in sheets:
                    out["plans_pending"] = load_sales(path, sheet="Plans_Pending")
        except DataLoadError as exc:
            raise UploadError(str(exc)) from exc
        return out

    def _parse(self, path: Path) -> tuple[pd.DataFrame, dict, dict[str, pd.DataFrame]]:
        d = self.cfg.data; sheets = self._read(path)
        rep = validate_schema(sheets["sales"], d)
        if not rep.ok:
            raise UploadError("; ".join(rep.errors))
        cres = clean(sheets["sales"], d)
        if cres.clean.empty:
            raise UploadError("No valid rows after cleaning: " + json.dumps(cres.summary.get("reject_reasons", {})))
        return cres.clean, {"validation": rep.to_dict(), "cleaning": cres.summary}, sheets

    def _products_from(self, clean_df: pd.DataFrame, keep: pd.DataFrame | None) -> pd.DataFrame:
        d = self.cfg.data
        src = clean_df.sort_values(d.date_col).groupby(d.sku_col).last().reset_index()
        prod = pd.DataFrame({"sku": src[d.sku_col].astype(str), "product_name": src.get(d.name_col), "category": src.get(d.segment_col),
                             "ah": src.get("AH")})
        if keep is not None and d.sku_col in keep.columns:
            k = keep.copy(); k["sku"] = k[d.sku_col].astype(str).str.replace(r"\.0$", "", regex=True)
            k = pd.DataFrame({"sku": k["sku"], "product_name": k.get(d.name_col).astype(str).str.strip() if d.name_col in k else None,
                              "category": k.get(d.segment_col), "ah": k.get("AH")})
            prod = pd.concat([k, prod[~prod.sku.isin(k.sku)]], ignore_index=True)   # Keep sheet is the master list
        return prod

    def _store_rows(self, clean_df: pd.DataFrame, upload_id: int, replace_existing: bool, plans_pending: pd.DataFrame | None) -> dict:
        d = self.cfg.data
        act = pd.DataFrame({"sku": clean_df[d.sku_col].astype(str), "month": clean_df[d.date_col], "sales_quantity": clean_df[d.target_col],
                            "sales_value": clean_df["SALES_MAH"] if "SALES_MAH" in clean_df else np.nan})
        act = act[act["sales_quantity"].notna()]   # plan-only months (blank sales) are not actuals
        res = self.repo.load_actuals(act, upload_id, replace=replace_existing)
        long = [pd.DataFrame({"sku": clean_df[d.sku_col].astype(str), "month": clean_df[d.date_col], "plan_type": c, "value": clean_df[c]})
                for c in PLAN_TYPES if c in clean_df.columns]
        if plans_pending is not None and not plans_pending.empty:
            pp = plans_pending.copy(); pp[d.date_col] = pd.to_datetime(pp[d.date_col]).dt.to_period("M").dt.to_timestamp()
            pp[d.sku_col] = pp[d.sku_col].astype(str).str.replace(r"\.0$", "", regex=True)
            long += [pd.DataFrame({"sku": pp[d.sku_col], "month": pp[d.date_col], "plan_type": c, "value": pd.to_numeric(pp[c], errors="coerce")})
                     for c in PLAN_TYPES if c in pp.columns]
        res["plan_values"] = self.repo.upsert_plans(pd.concat(long)) if long else 0
        return res

    # ------------------------------------------------------------------ ingestion
    def _check_history(self, df: pd.DataFrame) -> None:
        """Refuse a history file that cannot be backtested, before anything is stored."""
        d = self.cfg.data
        with_sales = df[df[d.target_col].notna()]
        months = _months(with_sales[d.date_col]) if not with_sales.empty else []
        if len(months) < MIN_HISTORY_MONTHS:
            found = ", ".join(months) if months else "none"
            raise UploadError(
                f"Only {len(months)} month(s) with actual sales found ({found}). The models need at least {MIN_HISTORY_MONTHS} "
                "months of actuals to be tested. Upload the full history (for example from January 2025) with the sales column "
                "filled in for every month that has actual sales. Months with only plans (S&OP, ROFO) and no sales are not counted.")

    def ingest_history(self, path, filename: str | None = None) -> dict:
        p = self._safe_copy(path, filename); df, rep, sheets = self._parse(p)
        self._check_history(df)
        prod = self.repo.upsert_products(self._products_from(df, sheets.get("keep")))
        uid = self.repo.record_upload(p.name, "history", len(df), rep["cleaning"]["rows_rejected"], _months(df[self.cfg.data.date_col]), rep)
        stored = self._store_rows(df, uid, replace_existing=False, plans_pending=sheets.get("plans_pending"))
        out = {"upload_id": uid, "rows": len(df), "months": f"{_months(df[self.cfg.data.date_col])[0]} to {_months(df[self.cfg.data.date_col])[-1]}",
               "products": prod, "stored": stored, **rep}
        self.repo.audit("history_upload", {"file": p.name, "rows": len(df), "stored": stored})
        return out

    def ingest_monthly(self, path, filename: str | None = None, replace_existing: bool = False) -> dict:
        d = self.cfg.data
        p = self._safe_copy(path, filename); df, rep, sheets = self._parse(p)
        loaded = {m.strftime("%Y-%m") for m in map(pd.Timestamp, self.repo.months_loaded())}
        if not loaded:
            raise UploadError("No history loaded yet: upload the historical sales file first")
        months = _months(df[d.date_col]); last = max(loaded)
        dup = [m for m in months if m in loaded]
        if dup and not replace_existing:
            raise UploadError(f"Month(s) {', '.join(dup)} already loaded. Re-upload with replace=True to revise them (old values are kept as revisions)")
        new = [m for m in months if m not in loaded]
        if new:
            expected = (pd.Timestamp(last + "-01") + pd.DateOffset(months=1)).strftime("%Y-%m")
            if new[0] != expected:
                raise UploadError(f"Expected the next month {expected}, got {new[0]}: months must be uploaded in order without gaps")
            chain = pd.date_range(expected + "-01", periods=len(new), freq="MS").strftime("%Y-%m").tolist()
            if new != chain:
                raise UploadError(f"New months must be consecutive; got {', '.join(new)}")
        known = set(self.repo.products().sku)
        unknown = sorted(set(df[d.sku_col].astype(str)) - known)
        warnings = [f"New SKU(s) added to the product list: {', '.join(unknown)}"] if unknown else []
        prod = self.repo.upsert_products(self._products_from(df, sheets.get("keep"))) if unknown or sheets.get("keep") is not None else {"new": 0}
        uid = self.repo.record_upload(p.name, "monthly", len(df), rep["cleaning"]["rows_rejected"], months, rep)
        stored = self._store_rows(df, uid, replace_existing, sheets.get("plans_pending"))
        # SKUs in the product list but absent from the new month = zero sales that month (only for new months)
        missing = []
        for m in new:
            have = set(df.loc[df[d.date_col].dt.strftime("%Y-%m") == m, d.sku_col].astype(str))
            missing += [{"sku": s, "month": pd.Timestamp(m + "-01"), "sales_quantity": 0.0, "sales_value": 0.0} for s in known - have
                        if s in self._active_skus()]
        if missing:
            self.repo.load_actuals(pd.DataFrame(missing), uid)
            warnings.append(f"{len(missing)} active SKU-month(s) missing from the file were recorded as zero sales")
        self.repo.audit("monthly_upload", {"file": p.name, "months": months, "stored": stored, "warnings": warnings})
        return {"upload_id": uid, "months": months, "new_months": new, "revised_months": dup, "rows": len(df), "stored": stored,
                "products": prod, "warnings": warnings, **rep}

    def _active_skus(self) -> set:
        a = self.repo.actuals()
        if a.empty:
            return set()
        last = pd.to_datetime(a.month).max()
        recent = a[pd.to_datetime(a.month) > last - pd.DateOffset(months=12)]
        return set(recent.loc[recent.sales_quantity > 0, "sku"])

    # ------------------------------------------------------------------ evaluation of past forecasts
    def evaluate_months(self, months: list[str]) -> int:
        n = 0; ov = self.repo.overrides(active_only=False)
        act = self.repo.actuals(); act["m"] = pd.to_datetime(act.month).dt.strftime("%Y-%m")
        for m in months:
            fc = self.repo.forecasts_for_target(pd.Timestamp(m + "-01"))
            if fc.empty:
                continue
            a = act[act.m == m].set_index("sku")["sales_quantity"]
            rows = []
            for r in fc.itertuples():
                actual = float(a.get(r.sku, 0.0)); e = r.forecast_value - actual
                o = ov[(ov.forecast_id == r.id)] if not ov.empty else ov
                final = float(o.iloc[-1].planner_override) if len(o) else r.forecast_value
                rows.append({"sku": r.sku, "target_period": r.target_period, "forecast_id": r.id, "run_id": r.run_id, "horizon": r.horizon, "model": r.model,
                             "forecast_value": r.forecast_value, "final_value": final, "actual_value": actual, "error": e, "absolute_error": abs(e),
                             "percentage_error": e / actual if actual > 0 else np.nan, "bias": e / actual if actual > 0 else np.nan,
                             "wape": abs(e) / actual if actual > 0 else np.nan, "final_error": final - actual,
                             "excluded_from_scoring": m in self.settings.scoring_exclude_months})
            n += self.repo.save_evaluations(pd.DataFrame(rows))
        if n:
            self.repo.audit("forecast_evaluation", {"months": months, "evaluated": n})
        return n

    # ------------------------------------------------------------------ the forecasting cycle
    def _panel(self):
        d = self.cfg.data
        raw = self.repo.sales_frame(d)
        if raw.empty:
            raise UploadError("No sales data loaded")
        cres = clean(raw, d); panel = build_panel(cres.clean, d)
        return panel, tag_lifecycle(panel, d)

    def run_cycle(self, trigger: str = "manual") -> dict:
        d = self.cfg.data; t0 = datetime.now(timezone.utc)
        run_id = t0.strftime("fc_%Y%m%dT%H%M%S%fZ")
        panel, life = self._panel(); real = eda.real_view(panel, d)
        last = real[d.date_col].max(); first = real[d.date_col].min()
        self.repo.set_product_status({r[d.sku_col]: (r["status"], r["demand_pattern"]) for _, r in life.iterrows()})

        bt = self.bt_cfg or BacktestConfig(targets_start=str(max(first + pd.DateOffset(months=12), last - pd.DateOffset(months=20)).date()),
                                           targets_end=str(last.date()))
        bt_id = run_id.replace("fc_", "bt_")
        res = run_backtest(panel, d, bt, run_id=bt_id)
        if res.long.empty:
            raise UploadError(f"The backtest produced no results for actuals {first.date()} to {last.date()}. "
                              f"Check that the history covers at least {MIN_HISTORY_MONTHS} months with sales filled in.")
        path = save_backtest(res, self.store / "backtests")
        self.repo.save_backtest_run(bt_id, last, asdict(bt), res.meta, str(Path(path).relative_to(Path(self.settings.store_dir))))  # relative: portable

        version = self.repo.next_model_version(last); sel_id = run_id.replace("fc_", "sel_")
        segments = dict(zip(life[d.sku_col], life[d.segment_col]))
        scores, runs = select_champions(res.long, segments, last, version, self.sel_cfg, self.settings.scoring_exclude_months)
        self.repo.save_selection(sel_id, scores, runs)

        abc = eda.sku_summary(real, d, last_months=12).set_index(d.sku_col)["abc"].to_dict()
        q = interval_quantiles(res.long, self.settings.scoring_exclude_months, sku_class=abc)
        H = self.settings.forecast_horizon
        targets = [(last + pd.DateOffset(months=h)).date() for h in range(1, H + 1)]
        plans = self.repo.plans(months=targets)
        products = self.repo.products()
        champs = runs[runs.status == "champion"][["sku", "h", "model"]] if not runs.empty else pd.DataFrame(columns=["sku", "h", "model"])
        fc = generate_forecasts(real, d, products, life, champs, H, q, plans, SegmentSeasonality(real, d), sku_class=abc)

        prev_id = self.repo.latest_run_id()
        previous = self.repo.forecasts(prev_id, with_overrides=False) if prev_id else None
        names = dict(zip(products.sku, products.product_name))
        al = build_alerts(real, d, life, res.long, runs, self.repo.evaluations(), fc, previous, names, self.settings.scoring_exclude_months)

        next_m = fc[fc.horizon == 1]
        summary = {"skus": int(fc.sku.nunique()), "forecast_rows": len(fc), "next_month": str(targets[0]), "next_month_total": round(float(next_m.forecast_value.sum()), 1),
                   "champions_h1": runs[(runs.status == "champion") & (runs.h == 1)].model.value_counts().to_dict() if not runs.empty else {},
                   "statuses": life.status.value_counts().to_dict(), "alerts": al.severity.value_counts().to_dict(),
                   "backtest_forecasts": res.meta["n_forecasts"], "backtest_failures": res.meta["n_failures"],
                   "seconds": round((datetime.now(timezone.utc) - t0).total_seconds(), 1)}
        self.repo.save_forecast_run({"run_id": run_id, "data_last_month": last, "selection_id": sel_id, "backtest_run_id": bt_id,
                                     "model_version": version, "horizon_max": H, "trigger": trigger, "summary": summary}, fc)
        self.repo.save_alerts(run_id, al)
        self.repo.audit("forecast_run", {"run_id": run_id, "trigger": trigger, **summary})
        log.info("forecast run %s done: %s", run_id, summary)
        rm = self._raw_material_requirements(run_id)
        return {"run_id": run_id, "model_version": version, "data_last_month": str(last.date()), **summary, "rm_requirements": rm}

    def _raw_material_requirements(self, run_id: str) -> dict:
        """Explode the new forecast into raw materials if a BOM is loaded. The forecast is already saved: a failure
        here is logged, audited and returned to the caller, but does not undo the forecast run."""
        from src.materials.service import MaterialsService   # local import: materials depends on this module
        try:
            return MaterialsService(self.repo, self.settings, self.cfg).compute_requirements(run_id, save_alerts=True)
        except Exception as exc:  # noqa: BLE001 - reported loudly below, never swallowed
            log.exception("raw-material requirements failed for run %s", run_id)
            self.repo.audit("rm_requirements_failed", {"run_id": run_id, "error": str(exc)})
            return {"status": "failed", "error": str(exc)}

    # ------------------------------------------------------------------ public workflows
    def build(self, path, filename: str | None = None) -> dict:
        ing = self.ingest_history(path, filename)
        return {"ingest": ing, "run": self.run_cycle("build")}

    def monthly_update(self, path, filename: str | None = None, replace_existing: bool = False) -> dict:
        ing = self.ingest_monthly(path, filename, replace_existing)
        evaluated = self.evaluate_months(ing["new_months"] + ing["revised_months"])
        run = self.run_cycle("monthly_update")
        return {"ingest": ing, "evaluated_forecasts": evaluated, "run": run}
