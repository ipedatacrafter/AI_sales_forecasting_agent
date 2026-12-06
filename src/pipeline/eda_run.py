"""Run Phase 2 analysis on the main sales file: writes tables + charts to data/processed/eda/."""
from __future__ import annotations

import json

import pandas as pd

from src.analysis import eda, plots
from src.config import Config, setup_logging

TRAIL = 12  # months used for volume / ABC / variability statistics


def run_eda(cfg: Config | None = None) -> dict:
    cfg = cfg or Config(); d = cfg.data
    out = cfg.paths.processed / "eda"; out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(cfg.paths.processed / "sales_panel.csv", parse_dates=[d.date_col], dtype={d.sku_col: str})
    real = eda.real_view(panel, d)
    mseg = eda.monthly_by_segment(real, d)
    last = real[d.date_col].max(); first_trail = last - pd.DateOffset(months=TRAIL - 1)
    period = f"{first_trail:%b %Y} - {last:%b %Y}"
    trail = real[real[d.date_col] >= first_trail]

    summ = eda.sku_summary(real, d, last_months=TRAIL)
    up, down = eda.growth_leaders(summ)
    names = dict(zip(summ[d.sku_col], summ[d.name_col]))

    plots.plot_trend(mseg, out / "1_monthly_trend.png")
    plots.plot_pareto(summ, d.name_col, out / "2_sku_contribution.png", period=period)
    plots.plot_growth(up, down, d.name_col, out / "3_growth_decline.png")
    plots.plot_volatility(summ, out / "4_variability.png")
    plots.plot_zero_heatmap(eda.sales_matrix(trail, d), names, out / "5_zero_sales.png", period=period)
    pva = eda.plan_vs_actual_monthly(real[(real[d.date_col] >= "2026-01-01") & (real[d.date_col] <= "2026-09-01")], d)
    plots.plot_plan_vs_actual(pva, out / "6_plan_vs_actual.png")

    # seasonality: index by calendar month per year (total + segments)
    total = mseg.sum(axis=1)
    idx = {"All segments": eda.calendar_index(total), **{s: eda.calendar_index(mseg[s]) for s in ["EV", "IPS", "Solar"]}}
    plots.plot_seasonality(idx, partial_year=last.year, path=out / "7_seasonality.png")
    rep = {k: round(eda.seasonal_repeatability(v, (2024, 2025)), 2) for k, v in idx.items()}
    summ.to_csv(out / "sku_summary.csv", index=False)

    yearly = total.groupby(total.index.year).sum()
    facts = {
        "months": f"{mseg.index.min():%Y-%m} to {last:%Y-%m}", "trailing_period": period,
        "yearly_units": yearly.astype(int).to_dict(),
        "yoy_same_10_months": round(float(total[total.index.year == 2026].sum() / total[(total.index.year == 2025) & (total.index.month <= last.month)].sum() - 1), 3),
        "segment_share_trailing": (trail.groupby(d.segment_col)[d.target_col].sum() / trail[d.target_col].sum()).round(3).to_dict(),
        "abc_counts": summ["abc"].value_counts().to_dict(), "abc_share": summ.groupby("abc")["share"].sum().round(3).to_dict(),
        "xyz_counts": summ["xyz"].value_counts().to_dict(), "xyz_share": summ.groupby("xyz")["share"].sum().round(3).to_dict(),
        "skus_with_zero_months_trailing": int((summ["zero_months"] > 0).sum()),
        "seasonal_repeatability_2024_vs_2025": rep,
        "peak_month_by_year": {int(y): int(total[total.index.year == y].idxmax().month) for y in [2024, 2025, 2026]},
        "top_growing": up[[d.name_col, "change_units", "change_pct"]].round(2).to_dict("records"),
        "top_declining": down[[d.name_col, "change_units", "change_pct"]].round(2).to_dict("records"),
    }
    (out / "eda_facts.json").write_text(json.dumps(facts, indent=2, default=str))
    return facts


if __name__ == "__main__":
    setup_logging(); print(json.dumps(run_eda(), indent=2, default=str))
