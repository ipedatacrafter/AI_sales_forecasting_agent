"""Tools the AI analyst can call. Each returns JSON-safe data computed from the database / stored backtests.
The LLM only sees what these return, so it cannot invent forecast numbers."""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.analysis.insights import Insights
from src.materials.insights import MaterialsInsights

log = logging.getLogger(__name__)
MAX_ROWS = 40


def _clean(x: Any):
    if isinstance(x, pd.DataFrame):
        return [_clean(r) for r in x.head(MAX_ROWS).to_dict("records")]
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (pd.Timestamp,)):
        return str(x.date())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not np.isfinite(x) else round(float(x), 4)
    if isinstance(x, np.bool_):
        return bool(x)
    if hasattr(x, "isoformat"):
        return x.isoformat()
    return x


SKU = {"type": "string", "description": "SKU code (e.g. '715650') or part of the product name"}


class AnalystTools:
    def __init__(self, insights: Insights, allow_run_forecast: bool = False, run_forecast: Callable[[], dict] | None = None):
        self.i, self.allow_run, self._run = insights, allow_run_forecast, run_forecast
        self.specs = [
            ("search_sku", "Find SKUs by code, product name or segment (EV, IPS, Solar).", {"query": {"type": "string"}}, ["query"]),
            ("get_dashboard_summary", "Headline numbers: last month sales, YTD vs last year, next month and next 3 months forecast, accuracy, alerts, top growing/declining.", {}, []),
            ("get_latest_forecast", "Latest forecast. With sku: monthly forecast, 80% range, model, plan, planner override. Without sku: totals per month (and per segment).",
             {"sku": SKU}, []),
            ("get_forecast_history", "All forecast versions ever made for a SKU (optionally one target month, YYYY-MM): how the forecast evolved.",
             {"sku": SKU, "target_month": {"type": "string", "description": "YYYY-MM"}}, ["sku"]),
            ("get_actual_sales", "Monthly actual sales. With sku: that SKU. Without: totals by segment.", {"sku": SKU, "months": {"type": "integer", "default": 12}}, []),
            ("compare_forecast_actual", "Actual vs forecast for a SKU: 1-month-ahead backtest of its champion model, live system forecasts once evaluated, and the future forecast.",
             {"sku": SKU, "months": {"type": "integer", "default": 6}}, ["sku"]),
            ("get_forecast_accuracy", "Accuracy (WAPE, bias) overall or for one SKU: live forecasts once actuals arrived, and champion backtest over the last 6 months.",
             {"sku": SKU, "horizon": {"type": "integer", "default": 1}}, []),
            ("get_accuracy_ranking", "SKUs ranked by forecast error (champion backtest, last 6 months): worst first.", {"n": {"type": "integer", "default": 10}}, []),
            ("get_model_performance", "Model comparison over the last 12 months of backtest: WAPE, skill vs naive, bias, how many SKUs each model is champion for. Optionally one SKU.",
             {"horizon": {"type": "integer", "default": 1}, "sku": SKU}, []),
            ("get_sales_trend", "Trend for a SKU or the total: last month, last 3 vs previous 3 months, vs same months last year, 12-month slope.", {"sku": SKU}, []),
            ("get_top_growing_skus", "SKUs expected to grow most: next-3-month forecast vs last 3 months actual (SKUs selling 30+/month).", {"n": {"type": "integer", "default": 10}}, []),
            ("get_top_declining_skus", "SKUs expected to decline most: next-3-month forecast vs last 3 months actual (SKUs selling 30+/month).", {"n": {"type": "integer", "default": 10}}, []),
            ("get_forecast_bias", "Forecast bias by SKU (+ = over-forecast); flags persistent bias. Optionally one SKU.", {"sku": SKU}, []),
            ("get_alerts", "Current monitoring alerts (accuracy deterioration, persistent bias, demand change, new/discontinued SKU, revisions, plan gaps).",
             {"severity": {"type": "string", "enum": ["high", "medium", "low"]}, "sku": SKU}, []),
            ("explain_forecast_change", "Evidence for why a SKU's forecast changed vs the previous run: old/new values, models, latest actual, recent trend.",
             {"sku": SKU}, ["sku"]),
            ("get_planner_overrides", "Active planner overrides: system forecast vs planner value, reason, user.", {"sku": SKU}, []),
            ("run_forecast", "Re-run the forecasting cycle on the current data (only if enabled by the administrator).", {}, []),
            ("get_rm_requirements", "Raw-material requirements (PP kg, gauntlet pcs, separator pcs) from the latest forecast, exploded through the BOM. "
             "Totals per raw-material code and month. Optionally one type and/or one month. Also says which forecast SKUs have no or an incomplete BOM.",
             {"rm_type": {"type": "string", "enum": ["PP", "GAUNTLET", "SEPARATOR"]}, "month": {"type": "string", "description": "YYYY-MM"}}, []),
            ("get_rm_drivers", "Which finished-goods SKUs create the demand for one raw-material code, with quantities and share.",
             {"rm_code": {"type": "string"}, "month": {"type": "string", "description": "YYYY-MM"}}, ["rm_code"]),
            ("get_rm_plan_vs_forecast", "Raw materials needed by the system forecast vs by the company plan (ROFO1), on the same SKU-months.", {}, []),
            ("get_bom", "Bill of materials of one SKU: its SFG code and the raw materials per battery.", {"sku": SKU}, ["sku"]),
            ("get_plan_analysis", "Company plans against actual sales (S&OP, ROFO1, ROFO2, ROFO3): monthly over/under-forecast by plan, whether next month's S&OP "
             "is above or below current sales, accuracy and bias of each plan on the same SKU-months, and how ROFO1-3 changed as the month approached. "
             "Optional segment (EV, IPS, Solar), one sku, and a start/end month (YYYY-MM).",
             {"segment": {"type": "string", "enum": ["EV", "IPS", "Solar"]}, "sku": SKU,
              "start": {"type": "string", "description": "YYYY-MM"}, "end": {"type": "string", "description": "YYYY-MM"}}, []),
        ]
        self.m = MaterialsInsights(insights.repo)

    # ------------------------------------------------------------------ schema for the LLM
    def schemas(self) -> list[dict]:
        return [{"name": n, "description": d, "parameters": {"type": "object", "properties": p, "required": r}} for n, d, p, r in self.specs]

    def call(self, name: str, args: dict) -> dict:
        fn = getattr(self, name, None)
        if fn is None or name.startswith("_") or name not in {s[0] for s in self.specs}:
            return {"error": f"unknown tool '{name}'"}
        try:
            return _clean(fn(**(args or {})))
        except KeyError as exc:
            return {"error": str(exc).strip("'\"")}
        except Exception as exc:  # a tool failure must not crash the conversation
            log.exception("tool %s failed", name)
            return {"error": f"{type(exc).__name__}: {exc}"}

    # ------------------------------------------------------------------ tools
    def search_sku(self, query: str):
        return {"matches": self.i.resolve_sku(query)}

    def get_dashboard_summary(self):
        return self.i.summary()

    def get_latest_forecast(self, sku: str | None = None):
        if sku:
            sku = self.i.require_sku(sku)
        f = self.i.forecast
        if f.empty:
            return {"error": "no forecast has been generated yet"}
        if sku:
            x = f[f.sku == sku]
            return {"sku": sku, "product_name": self.i.name(sku), "forecast_created_from_data_through": str(x.forecast_created_at.iloc[0])[:7],
                    "model_version": x.model_version.iloc[0], "status": x.sku_status.iloc[0],
                    "months": x[["target_period", "horizon", "forecast_value", "lower_bound", "upper_bound", "model", "plan_value", "blended_value",
                                 "planner_override", "final_forecast", "override_reason", "note"]].assign(target_period=lambda d: d.target_period.dt.strftime("%Y-%m"))}
        t = self.i.forecast_totals().assign(target_period=lambda d: d.target_period.dt.strftime("%Y-%m"))
        return {"note": "totals of final forecasts (planner overrides applied); lower/upper is an approximate 80% range for the total", "months": t}

    def get_forecast_history(self, sku: str, target_month: str | None = None):
        sku = self.i.require_sku(sku)
        h = self.i.repo.forecast_history(sku, pd.Timestamp(target_month + "-01") if target_month else None)
        if h.empty:
            return {"sku": sku, "history": []}
        h["target_period"] = pd.to_datetime(h.target_period).dt.strftime("%Y-%m"); h["forecast_created_at"] = pd.to_datetime(h.forecast_created_at).dt.strftime("%Y-%m")
        act = self.i.actual_monthly(sku).assign(m=lambda d: d.month.dt.strftime("%Y-%m")).set_index("m")["sales"]
        h["actual"] = h.target_period.map(act)
        return {"sku": sku, "product_name": self.i.name(sku), "history": h[["target_period", "forecast_created_at", "horizon", "forecast_value", "model", "model_version", "actual"]]}

    def get_actual_sales(self, sku: str | None = None, months: int = 12):
        if sku:
            sku = self.i.require_sku(sku); a = self.i.actual_monthly(sku).tail(months)
            return {"sku": sku, "product_name": self.i.name(sku), "monthly": a.assign(month=a.month.dt.strftime("%Y-%m"))}
        a = self.i.actual_monthly().tail(months)
        return {"monthly_by_segment": a.assign(month=a.month.dt.strftime("%Y-%m"))}

    def compare_forecast_actual(self, sku: str, months: int = 6):
        sku = self.i.require_sku(sku); x = self.i.actual_vs_forecast(sku, months)
        x["month"] = x.month.dt.strftime("%Y-%m")
        return {"sku": sku, "product_name": self.i.name(sku), "rows": x,
                "excluded_from_scoring": list(self.i.settings.scoring_exclude_months),
                "note": "backtest_forecast_1m = what the current champion model would have forecast 1 month ahead; live_* = forecasts the system actually issued"}

    def get_forecast_accuracy(self, sku: str | None = None, horizon: int = 1):
        if sku:
            sku = self.i.require_sku(sku)
        return {"sku": sku, "horizon": horizon, **self.i.accuracy(sku, horizon),
                "definitions": "WAPE = total absolute error / total actual (lower is better); Bias = total error / total actual (+ = over-forecast); accuracy = 1 - WAPE"}

    def get_accuracy_ranking(self, n: int = 10):
        cb = self.i._scored(self.i.champion_backtest(1))
        if cb.empty:
            return {"error": "no backtest available"}
        cb = cb[cb.target > cb.target.max() - pd.DateOffset(months=6)]
        g = cb.groupby("Code").apply(lambda x: pd.Series({"model": x.method.iloc[0], "actual_total": x.actual.sum(),
                                                          "WAPE": (x.forecast - x.actual).abs().sum() / x.actual.sum() if x.actual.sum() > 0 else np.nan,
                                                          "abs_error_units": (x.forecast - x.actual).abs().sum()}), include_groups=False).reset_index()
        g["product_name"] = g.Code.map(self.i.names)
        return {"window": f"{cb.target.min():%Y-%m} to {cb.target.max():%Y-%m}", "worst_by_WAPE": g.dropna().nlargest(n, "WAPE"),
                "largest_error_in_units": g.nlargest(n, "abs_error_units")}

    def get_model_performance(self, horizon: int = 1, sku: str | None = None):
        if sku:
            sku = self.i.require_sku(sku)
            s = self.i.repo.model_scores(sku=sku); s = s[s.horizon == horizon]
            c = self.i.champions[(self.i.champions.sku == sku) & (self.i.champions.horizon == horizon)]
            return {"sku": sku, "product_name": self.i.name(sku), "horizon": horizon, "champion": c[["model", "model_version", "reason", "metrics"]],
                    "all_models_last12m": s}
        return {"horizon": horizon, "models": self.i.model_performance(horizon),
                "note": "plans and plan blends are shown for reference; champions are chosen among model-only methods"}

    def get_sales_trend(self, sku: str | None = None):
        if sku:
            sku = self.i.require_sku(sku)
        return {"sku": sku, "product_name": self.i.name(sku) if sku else "all SKUs", **self.i.trend(sku)}

    def _growth(self, n, ascending):
        g = self.i.growth()
        if g.empty:
            return {"error": "no forecast yet"}
        g = g[g.last3_avg >= 30].sort_values("expected_change_units", ascending=ascending).head(n)
        return {"basis": "next 3 months forecast (avg/month) vs last 3 months actual (avg/month)", "skus": g}

    def get_top_growing_skus(self, n: int = 10):
        return self._growth(n, False)

    def get_top_declining_skus(self, n: int = 10):
        return self._growth(n, True)

    def get_forecast_bias(self, sku: str | None = None):
        b = self.i.bias_by_sku()
        if sku:
            sku = self.i.require_sku(sku); b = b[b.sku == sku]
        return {"bias": b, "note": "+ = over-forecast; source=live uses issued forecasts, backtest uses the champion's backtest (last 6 months)"}

    def get_alerts(self, severity: str | None = None, sku: str | None = None):
        a = self.i.repo.alerts()
        if severity:
            a = a[a.severity == severity]
        if sku:
            sku = self.i.require_sku(sku); a = a[a.sku == sku]
        return {"count": len(a), "by_type": a.alert_type.value_counts().to_dict(), "alerts": a[["sku", "alert_type", "severity", "message"]]}

    def explain_forecast_change(self, sku: str):
        sku = self.i.require_sku(sku); ch = self.i.forecast_change(sku)
        champ = self.i.champions[self.i.champions.sku == sku][["horizon", "model", "reason", "metrics"]]
        out = {"sku": sku, "product_name": self.i.name(sku), "trend": self.i.trend(sku), "champions": champ,
               "accuracy": self.i.accuracy(sku), "alerts": self.i.repo.alerts().query("sku == @sku")[["alert_type", "message"]]}
        if ch.empty:
            out["change"] = "only one forecast run exists, nothing to compare"
        else:
            ch["target_period"] = pd.to_datetime(ch.target_period).dt.strftime("%Y-%m"); out["change_vs_previous_run"] = ch
            ev = self.i.repo.evaluations(sku)
            if not ev.empty:
                e = ev.sort_values("target_period").iloc[-1]
                out["latest_actual_vs_previous_forecast"] = {"month": str(e.target_period)[:7], "actual": e.actual_value, "previous_forecast": e.forecast_value,
                                                             "error": e.error, "excluded_from_scoring": bool(e.excluded_from_scoring)}
        return out

    def get_planner_overrides(self, sku: str | None = None):
        o = self.i.repo.overrides()
        if sku:
            sku = self.i.require_sku(sku); o = o[o.sku == sku]
        o = o.assign(difference=o.planner_override - o.system_forecast) if not o.empty else o
        return {"overrides": o}

    # ------------------------------------------------------------------ raw materials
    def get_rm_requirements(self, rm_type: str | None = None, month: str | None = None):
        r = self.m.requirements(rm_type=rm_type)
        if r.empty:
            return {"status": self.m.status(), "requirements": []}
        if month:
            r = r[r.target_period.dt.strftime("%Y-%m") == month]
        cov = self.m.coverage()
        return {"bom_version": self.m.version_id, "requirements": r.round({"rm_qty": 1}),
                "duplicate_codes_merged": self.i.repo.alias_map(),
                "skus_with_bom_problems": cov[cov.bom_status != "complete"][["sku", "product_name", "status", "bom_status", "missing_types"]],
                "note": "pcs quantities are exact explosions of fractional forecasts; round up when ordering."}

    def get_rm_drivers(self, rm_code: str, month: str | None = None):
        return {"rm_code": rm_code, "month": month or "all forecast months", "drivers": self.m.drivers(rm_code, month=month).round(3)}

    def get_rm_plan_vs_forecast(self):
        d = self.m.plan_vs_forecast()
        return {"comparison": d.round(3)} if not d.empty else {"comparison": [], "note": "no ROFO1 plan exists for the forecast months"}

    def get_bom(self, sku: str):
        return self.m.bom_for_sku(self.i.require_sku(sku))

    def get_plan_analysis(self, segment: str | None = None, sku: str | None = None, start: str | None = None, end: str | None = None):
        skus = None
        if sku:
            skus = [self.i.require_sku(sku)]
        elif segment:
            cat = self.i.products.category.fillna("").str.upper()
            skus = self.i.products[cat == segment.upper()].sku.tolist()
            if not skus:
                return {"error": f"no SKUs in segment '{segment}'"}
        first = pd.Timestamp(start + "-01") if start else None
        last = pd.Timestamp(end + "-01") if end else None
        a = self.i.plan_analysis(skus, first, last)
        if a["grid"].empty:
            return {"error": "no plan or sales data for these filters"}
        mon = {p: a["monthly"][p].tail(12)[["month", "sales", "plan", "deviation", "deviation_pct", "direction"]] for p in ("S&OP", "ROFO3")}
        return {
            "scope": {"segment": segment, "sku": sku, "start": start, "end": end, "skus_in_scope": len(skus) if skus else len(self.i.products)},
            "texts": a["texts"],
            "scorecard": a["scorecard"].round(4),
            "sop_monthly_last_12": mon["S&OP"],
            "rofo3_monthly_last_12": mon["ROFO3"],
            "next_month_check": a["next_month"].tail(6),
            "rofo_revisions_last_12": a["revisions"].tail(12)[["month", "sales", "ROFO3", "ROFO2", "ROFO1", "rev_3_to_2", "rev_2_to_1", "closest"]],
        }

    def run_forecast(self):
        if not self.allow_run or self._run is None:
            return {"error": "running forecasts from the chat is disabled; use the Update/Build actions"}
        return self._run()
