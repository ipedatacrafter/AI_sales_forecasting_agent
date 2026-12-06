"""Business questions answered from stored data. Shared by the API, the dashboard and the AI analyst's tools,
so every surface shows the same numbers. All numbers come from the database / stored backtests - never invented."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config, Settings
from src.database.repository import Repository
from src.forecasting.backtesting import skill_vs
from src.forecasting.intervals import total_range
from src.analysis.plan_analysis import (monthly_text, monthly_vs_plan, next_month_vs_current, plan_grid, plan_scorecard,
                                        revision_summary, rofo_revisions, scorecard_text, PLANS, TOLERANCE)


class Insights:
    def __init__(self, repo: Repository, settings: Settings | None = None, cfg: Config | None = None):
        self.repo, self.settings, self.cfg = repo, settings or Settings(), cfg or Config()

    # ------------------------------------------------------------------ basics
    @cached_property
    def products(self) -> pd.DataFrame:
        return self.repo.products()

    @cached_property
    def names(self) -> dict:
        return dict(zip(self.products.sku, self.products.product_name))

    def name(self, sku: str) -> str:
        return self.names.get(sku, sku)

    def resolve_sku(self, query: str) -> list[dict]:
        q = str(query).strip().lower(); p = self.products
        hit = p[(p.sku.str.lower() == q) | p.product_name.fillna("").str.lower().str.contains(q, regex=False) | (p.category.fillna("").str.lower() == q)]
        return hit[["sku", "product_name", "category", "status"]].head(20).to_dict("records")

    def require_sku(self, sku: str) -> str:
        if sku in self.names:
            return sku
        m = self.resolve_sku(sku)
        if len(m) == 1:
            return m[0]["sku"]
        raise KeyError(f"SKU '{sku}' not found" + (f"; did you mean: {', '.join(x['sku'] + ' ' + str(x['product_name']) for x in m[:5])}" if m else ""))

    @cached_property
    def actuals(self) -> pd.DataFrame:
        a = self.repo.actuals(); a["month"] = pd.to_datetime(a.month)
        return a.merge(self.products[["sku", "category"]], on="sku", how="left")

    @cached_property
    def last_month(self) -> pd.Timestamp | None:
        return None if self.actuals.empty else self.actuals.month.max()

    def actual_monthly(self, sku: str | None = None) -> pd.DataFrame:
        a = self.actuals
        if sku:
            return a[a.sku == sku][["month", "sales_quantity"]].rename(columns={"sales_quantity": "sales"}).reset_index(drop=True)
        return a.pivot_table(index="month", columns="category", values="sales_quantity", aggfunc="sum").fillna(0).assign(total=lambda d: d.sum(axis=1)).reset_index()

    # ------------------------------------------------------------------ forecasts
    @cached_property
    def forecast(self) -> pd.DataFrame:
        f = self.repo.forecasts()
        if f.empty:
            return f
        f["target_period"] = pd.to_datetime(f.target_period)
        return f.merge(self.products[["sku", "product_name", "category"]], on="sku", how="left")

    def forecast_totals(self) -> pd.DataFrame:
        f = self.forecast
        if f.empty:
            return f
        g = f.groupby("target_period").agg(forecast=("forecast_value", "sum"), final=("final_forecast", "sum"),
                                           plan=("plan_value", lambda s: s.sum(min_count=1)))
        rng = {t: total_range(x.final_forecast, x.lower_bound.fillna(x.final_forecast), x.upper_bound.fillna(x.final_forecast)) for t, x in f.groupby("target_period")}
        g["lower"] = [rng[t][0] for t in g.index]; g["upper"] = [rng[t][1] for t in g.index]
        seg = f.pivot_table(index="target_period", columns="category", values="final_forecast", aggfunc="sum")
        return g.join(seg).reset_index()

    def forecast_change(self, sku: str) -> pd.DataFrame:
        """Latest vs previous forecast run for the same target months."""
        runs = self.repo.forecast_runs()
        if len(runs) < 2:
            return pd.DataFrame()
        new = self.repo.forecasts(runs.iloc[-1].run_id, sku=sku, with_overrides=False)
        old = self.repo.forecasts(runs.iloc[-2].run_id, sku=sku, with_overrides=False)
        m = new.merge(old, on="target_period", how="left", suffixes=("", "_prev"))
        m["change_pct"] = m.forecast_value / m.forecast_value_prev.where(m.forecast_value_prev > 0) - 1
        return m[["target_period", "horizon", "forecast_value", "model", "forecast_value_prev", "model_prev", "horizon_prev", "change_pct"]]

    # ------------------------------------------------------------------ backtest-based evidence
    @cached_property
    def backtest(self) -> pd.DataFrame:
        b = self.repo.latest_backtest()
        if not b:
            return pd.DataFrame()
        p = Path(b["results_path"])
        p = p if p.is_absolute() else Path(self.settings.store_dir) / p
        return pd.read_csv(p / "results.csv", parse_dates=["origin", "target"], dtype={"Code": str})

    def _scored(self, df: pd.DataFrame, col: str = "target") -> pd.DataFrame:
        return df[~pd.to_datetime(df[col]).dt.strftime("%Y-%m").isin(self.settings.scoring_exclude_months)]

    @cached_property
    def champions(self) -> pd.DataFrame:
        c = self.repo.model_runs(status="champion")
        return c.merge(self.products[["sku", "product_name", "category"]], on="sku", how="left") if not c.empty else c

    def champion_backtest(self, h: int = 1, sku: str | None = None) -> pd.DataFrame:
        """Backtest rows of each SKU's current champion (what the chosen model would have forecast historically)."""
        b, c = self.backtest, self.champions
        if b.empty or c.empty:
            return pd.DataFrame()
        ch = c[c.horizon == h][["sku", "model"]].rename(columns={"sku": "Code", "model": "method"})
        x = b[b.h == h].merge(ch, on=["Code", "method"])
        return x[x.Code == sku] if sku else x

    def model_performance(self, h: int = 1, months: int = 12) -> pd.DataFrame:
        b = self._scored(self.backtest)
        if b.empty:
            return b
        b = b[b.target > b.target.max() - pd.DateOffset(months=months)]
        s = skill_vs(b[b.h == h]).rename(columns={"skill": "skill_vs_naive"})
        cnt = self.champions[self.champions.horizon == h].model.value_counts() if not self.champions.empty else pd.Series(dtype=int)
        s["champion_for_skus"] = s.method.map(cnt).fillna(0).astype(int)
        return s.sort_values("WAPE").reset_index(drop=True)

    # ------------------------------------------------------------------ accuracy
    def accuracy(self, sku: str | None = None, h: int = 1) -> dict:
        """Live accuracy (forecasts made by the system, later compared with actuals) when available, plus the backtest
        accuracy of the current champions over the last 6 scorable months as a reference."""
        ev = self.repo.evaluations(sku)
        out = {"live": None, "backtest_last6": None}
        if not ev.empty:
            e = ev[(ev.horizon == h) & ~ev.excluded_from_scoring.astype(bool)]
            if not e.empty and e.actual_value.sum() > 0:
                out["live"] = {"months": sorted({str(pd.Timestamp(x).date())[:7] for x in e.target_period}), "n": len(e),
                               "WAPE": float(e.absolute_error.sum() / e.actual_value.sum()), "Bias": float(e.error.sum() / e.actual_value.sum()),
                               "accuracy": float(1 - e.absolute_error.sum() / e.actual_value.sum())}
            out["live_excluded_months"] = sorted({str(pd.Timestamp(x).date())[:7] for x in ev[ev.excluded_from_scoring.astype(bool)].target_period})
        cb = self._scored(self.champion_backtest(h, sku))
        if not cb.empty:
            cb = cb[cb.target > cb.target.max() - pd.DateOffset(months=6)]
            if cb.actual.sum() > 0:
                out["backtest_last6"] = {"months": f"{cb.target.min():%Y-%m} to {cb.target.max():%Y-%m}", "n": len(cb),
                                         "WAPE": float((cb.forecast - cb.actual).abs().sum() / cb.actual.sum()),
                                         "Bias": float((cb.forecast - cb.actual).sum() / cb.actual.sum())}
        return out

    def accuracy_trend(self, h: int = 1) -> pd.DataFrame:
        """WAPE and bias per target month: champion backtest (history) and live evaluations (after go-live)."""
        rows = []
        cb = self.champion_backtest(h)
        if not cb.empty:
            for t, g in cb.groupby("target"):
                if g.actual.sum() > 0:
                    rows.append({"month": t, "source": "backtest", "WAPE": (g.forecast - g.actual).abs().sum() / g.actual.sum(),
                                 "Bias": (g.forecast - g.actual).sum() / g.actual.sum()})
        ev = self.repo.evaluations()
        if not ev.empty:
            ev = ev[ev.horizon == h]
            for t, g in ev.groupby("target_period"):
                if g.actual_value.sum() > 0:
                    rows.append({"month": pd.Timestamp(t), "source": "live", "WAPE": g.absolute_error.sum() / g.actual_value.sum(),
                                 "Bias": g.error.sum() / g.actual_value.sum()})
        df = pd.DataFrame(rows)
        if not df.empty:
            df["excluded"] = df.month.dt.strftime("%Y-%m").isin(self.settings.scoring_exclude_months)
        return df

    def actual_vs_forecast(self, sku: str, months: int = 12) -> pd.DataFrame:
        a = self.actual_monthly(sku); a = a[a.month > a.month.max() - pd.DateOffset(months=months)]
        cb = self.champion_backtest(1, sku)[["target", "forecast", "method"]].rename(columns={"target": "month", "forecast": "backtest_forecast_1m", "method": "backtest_model"})
        ev = self.repo.evaluations(sku)
        if not ev.empty:
            ev = ev[ev.horizon == 1][["target_period", "forecast_value", "final_value"]].rename(columns={"target_period": "month", "forecast_value": "live_forecast_1m", "final_value": "live_final_1m"})
            ev["month"] = pd.to_datetime(ev.month)
        out = a.merge(cb, on="month", how="left")
        if not ev.empty:
            out = out.merge(ev, on="month", how="left")
        f = self.forecast[self.forecast.sku == sku][["target_period", "forecast_value", "lower_bound", "upper_bound", "final_forecast", "plan_value", "model"]]
        f = f.rename(columns={"target_period": "month", "forecast_value": "future_forecast", "model": "future_model"})
        return pd.concat([out, f], ignore_index=True).sort_values("month").reset_index(drop=True)

    def bias_by_sku(self, months: int = 6) -> pd.DataFrame:
        rows = []
        ev = self.repo.evaluations()
        ev = ev[(ev.horizon == 1) & ~ev.excluded_from_scoring.astype(bool)] if not ev.empty else ev
        cb = self._scored(self.champion_backtest(1))
        for sku in self.products.sku:
            e = ev[ev.sku == sku] if not ev.empty else ev
            if len(e) >= 3:
                e = e.sort_values("target_period").iloc[-months:]
                src, err, act = "live", e.error, e.actual_value
            else:
                g = cb[cb.Code == sku].sort_values("target").iloc[-months:] if not cb.empty else cb
                if len(g) < 3:
                    continue
                src, err, act = "backtest", g.forecast - g.actual, g.actual
            if act.sum() <= 0:
                continue
            rows.append({"sku": sku, "product_name": self.name(sku), "source": src, "months": len(err), "bias": float(err.sum() / act.sum()),
                         "months_over": int((err > 0).sum()), "months_under": int((err < 0).sum()),
                         "persistent": bool((err.iloc[-3:] > 0).all() or (err.iloc[-3:] < 0).all())})
        return pd.DataFrame(rows).sort_values("bias", key=abs, ascending=False).reset_index(drop=True) if rows else pd.DataFrame()

    # ------------------------------------------------------------------ growth & trend
    def growth(self) -> pd.DataFrame:
        a, f = self.actuals, self.forecast
        if a.empty or f.empty:
            return pd.DataFrame()
        last = self.last_month; rows = []
        for sku, g in a.groupby("sku"):
            s = g.set_index("month").sales_quantity.sort_index()
            l3 = s[s.index > last - pd.DateOffset(months=3)].mean()
            ly = s[(s.index > last - pd.DateOffset(months=15)) & (s.index <= last - pd.DateOffset(months=12))]
            n3 = f[(f.sku == sku) & (f.horizon <= 3)].final_forecast.mean()
            rows.append({"sku": sku, "product_name": self.name(sku), "category": g.category.iloc[0], "last3_avg": l3,
                         "same3_last_year_avg": ly.mean() if len(ly) == 3 else np.nan, "next3_forecast_avg": n3,
                         "expected_change_units": n3 - l3, "expected_change_pct": n3 / l3 - 1 if l3 > 0 else np.nan,
                         "yoy_change_pct": l3 / ly.mean() - 1 if len(ly) == 3 and ly.mean() > 0 else np.nan})
        return pd.DataFrame(rows)

    def trend(self, sku: str | None = None) -> dict:
        s = (self.actual_monthly(sku).set_index("month")["sales"] if sku else self.actual_monthly().set_index("month")["total"]).sort_index()
        if s.empty:
            return {}
        last = s.index.max(); l3 = s.iloc[-3:].mean(); p3 = s.iloc[-6:-3].mean() if len(s) >= 6 else np.nan
        ly = s[(s.index > last - pd.DateOffset(months=15)) & (s.index <= last - pd.DateOffset(months=12))]
        slope = np.polyfit(np.arange(min(12, len(s))), s.iloc[-12:].values, 1)[0] if len(s) >= 6 else np.nan
        return {"last_month": str(last.date())[:7], "last_month_sales": float(s.iloc[-1]), "last3_avg": float(l3),
                "previous3_avg": None if np.isnan(p3) else float(p3), "change_vs_previous3_pct": None if not p3 or np.isnan(p3) else float(l3 / p3 - 1),
                "same3_last_year_avg": float(ly.mean()) if len(ly) == 3 else None,
                "yoy_change_pct": float(l3 / ly.mean() - 1) if len(ly) == 3 and ly.mean() > 0 else None,
                "trend_12m_units_per_month": None if np.isnan(slope) else float(slope),
                "last_12_months": {str(k.date())[:7]: float(v) for k, v in s.iloc[-12:].items()}}

    # ------------------------------------------------------------------ overview
    # ------------------------------------------------------------------ plan vs sales (S&OP, ROFO1-3)
    def plan_analysis(self, skus: list[str] | None = None, start=None, end=None, tol: float = TOLERANCE) -> dict:
        """S&OP and ROFO plans against actual sales for the selected SKUs and months. Shared by the dashboard, API and analyst."""
        g = plan_grid(self.actuals[["sku", "month", "sales_quantity"]], self.repo.plans(), skus=skus, start=start, end=end)
        monthly = {p: monthly_vs_plan(g, p, tol) for p in PLANS}
        nxt = next_month_vs_current(g, "S&OP", tol)
        score = plan_scorecard(g)
        rev = rofo_revisions(g, tol)
        return {
            "grid": g, "monthly": monthly, "next_month": nxt, "scorecard": score, "revisions": rev,
            "texts": {**{p: monthly_text(monthly[p], p) for p in PLANS}, "scorecard": scorecard_text(score),
                      "revisions": revision_summary(rev)["text"]},
        }

    def summary(self) -> dict:
        if self.last_month is None:
            return {"status": "no data"}
        tot = self.actual_monthly().set_index("month")["total"]; last = self.last_month
        ft = self.forecast_totals(); acc = self.accuracy(); al = self.repo.alerts()
        gr = self.growth()
        ly = tot.get(last - pd.DateOffset(months=12))
        out = {"data_last_month": str(last.date())[:7], "last_month_sales": float(tot.iloc[-1]),
               "last_month_vs_last_year_pct": float(tot.iloc[-1] / ly - 1) if ly else None,
               "ytd_sales": float(tot[tot.index.year == last.year].sum()),
               "ytd_vs_last_year_pct": float(tot[tot.index.year == last.year].sum() / tot[(tot.index.year == last.year - 1) & (tot.index.month <= last.month)].sum() - 1)
               if tot[(tot.index.year == last.year - 1)].sum() > 0 else None,
               "accuracy": acc, "alerts": al.severity.value_counts().to_dict() if not al.empty else {}, "n_skus": int(len(self.products))}
        if not ft.empty:
            nm = ft.iloc[0]
            out.update({"next_month": str(nm.target_period.date())[:7], "next_month_forecast": float(nm.final),
                        "next_month_range": [float(nm.lower), float(nm.upper)], "next_month_vs_last_month_pct": float(nm.final / tot.iloc[-1] - 1),
                        "next3_forecast": float(ft.head(3).final.sum()), "next3_vs_last3_pct": float(ft.head(3).final.sum() / tot.iloc[-3:].sum() - 1)})
        if not gr.empty:
            big = gr[gr.last3_avg >= 30]
            out["top_growing"] = big.nlargest(5, "expected_change_units")[["sku", "product_name", "expected_change_units", "expected_change_pct"]].round(3).to_dict("records")
            out["top_declining"] = big.nsmallest(5, "expected_change_units")[["sku", "product_name", "expected_change_units", "expected_change_pct"]].round(3).to_dict("records")
        runs = self.repo.forecast_runs()
        if not runs.empty:
            r = runs.iloc[-1]; out["forecast_run"] = {"run_id": r.run_id, "model_version": r.model_version, "created_at": str(r.created_at)}
        return out
