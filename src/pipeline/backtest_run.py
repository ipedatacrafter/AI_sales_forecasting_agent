"""Phase 6 runner: full walk-forward backtest (expanding window) + a sliding-window run for comparison.
Every run is stored under data/processed/backtests/<run_id>/ and listed in runs.jsonl."""
from __future__ import annotations

import json
from dataclasses import replace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.analysis.plots import INK, INK2, SURFACE, _style
from src.config import Config, setup_logging
from src.forecasting.backtesting import BacktestConfig, coverage, run_backtest, save_backtest, skill_vs

SLIDING = 24
ORDER = ["naive", "ma3", "seasonal_naive", "ses", "tsb", "ses_seas", "holt_winters", "ridge", "xgboost", "S&OP", "ROFO1", "ROFO2", "ROFO3",
         "avg(naive,plan)", "avg(ridge,plan)", "avg(holt_winters,plan)", "avg(naive,holt_winters)"]


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config(); d = cfg.data
    store = cfg.paths.processed / "backtests"; store.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(cfg.paths.processed / "sales_panel.csv", parse_dates=[d.date_col], dtype={d.sku_col: str})

    exp = run_backtest(panel, d, BacktestConfig()); save_backtest(exp, store)
    sld = run_backtest(panel, d, replace(BacktestConfig(), window=SLIDING), run_id=exp.run_id + f"_sliding{SLIDING}"); save_backtest(sld, store)

    cov = coverage(exp.long); sk = skill_vs(exp.long)
    cov.to_csv(store / "latest_coverage.csv"); sk.round(4).to_csv(store / "latest_skill_vs_naive.csv", index=False)

    # chart 1: skill vs naive (colour) and coverage (text), method x horizon
    hs = sorted(exp.long.h.unique()); rows = [m for m in ORDER if m in set(sk.method)]
    S = sk.pivot(index="method", columns="h", values="skill").reindex(rows)[hs]; W = sk.pivot(index="method", columns="h", values="WAPE").reindex(rows)[hs]
    cmap = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"]); cmap.set_bad("#fcfcfb")
    fig, ax = plt.subplots(figsize=(9.5, 0.42 * len(rows) + 1.6))
    ax.imshow(np.ma.masked_invalid(S.values), cmap=cmap, vmin=-0.4, vmax=0.4, aspect="auto")
    for i, m in enumerate(rows):
        for j, h in enumerate(hs):
            if pd.notna(S.loc[m, h]):
                c = cov.loc[m, h] if m in cov.index else np.nan
                ax.text(j, i, f"{S.loc[m, h]:+.0%}  (WAPE {W.loc[m, h]:.2f}, cover {c:.0%})", ha="center", va="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(len(hs)), [f"{h} month{'s' if h > 1 else ''} ahead" for h in hs]); ax.set_yticks(range(len(rows)), rows, fontsize=8.5)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title("Skill vs naive (blue = better than naive, orange = worse), Jan 2025 - Sep 2026\ncover = share of SKU-months the method could forecast",
                 loc="left", color=INK, fontsize=11, fontweight="bold")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(store / "latest_skill_heatmap.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # chart 2: stability over time (h=1), pooled WAPE per target month
    h1 = exp.long[exp.long.h == 1]; h1 = h1.assign(ae=(h1.forecast - h1.actual).abs())
    mw = h1.groupby(["method", "target"]).agg(ae=("ae", "sum"), a=("actual", "sum")); mw["WAPE"] = mw.ae / mw.a
    mw = mw["WAPE"].unstack(0); mw.round(4).to_csv(store / "latest_monthly_wape_h1.csv")
    fig, ax = plt.subplots(figsize=(11, 4.4))
    for m, c, lw in (("naive", "#2a78d6", 2.4), ("ses", "#1baf7a", 1.8), ("xgboost", "#e87ba4", 1.8), ("S&OP", "#eb6834", 1.8)):
        s = mw[m].dropna(); ax.plot(s.index, s.values, color=c, lw=lw, marker="o", ms=3.5, label=m)
    ax.set_title("Does accuracy hold up month after month? WAPE by target month, 1 month ahead", loc="left", color=INK, fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, ncol=4, fontsize=9, labelcolor=INK2, loc="upper left"); ax.set_ylim(0, None); _style(ax)
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(store / "latest_stability_h1.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # expanding vs sliding: same rows in both runs
    k = ["Code", "target", "h", "method"]
    j = exp.long.merge(sld.long[k + ["forecast"]], on=k, suffixes=("_exp", "_sld"))
    j = j[j.method.isin(["ma3", "ses", "ses_seas", "holt_winters", "ridge", "xgboost"])]
    g = j.groupby(["method", "h"]).apply(lambda x: pd.Series({
        "n": len(x), "WAPE_expanding": (x.forecast_exp - x.actual).abs().sum() / x.actual.sum(),
        f"WAPE_sliding{SLIDING}": (x.forecast_sld - x.actual).abs().sum() / x.actual.sum()}), include_groups=False).reset_index()
    g.round(4).to_csv(store / "latest_expanding_vs_sliding.csv", index=False)

    summary = {"run_id": exp.run_id, "sliding_run_id": sld.run_id, "n_forecasts": exp.meta["n_forecasts"], "n_failures": exp.meta["n_failures"],
               "methods": exp.meta["methods"], "targets": f"{BacktestConfig().targets_start} to {BacktestConfig().targets_end}",
               "skill_vs_naive": sk.round(3).to_dict("records"), "coverage": cov.reset_index().to_dict("records"),
               "expanding_vs_sliding": g.round(3).to_dict("records"),
               "worst_and_best_month_h1": {m: {"best": round(float(mw[m].min()), 3), "worst": round(float(mw[m].max()), 3)} for m in ("naive", "ses", "xgboost", "S&OP")}}
    (store / "latest_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    setup_logging(); s = run(); print(json.dumps({k: s[k] for k in ("run_id", "sliding_run_id", "n_forecasts", "n_failures", "worst_and_best_month_h1")}, indent=2))
