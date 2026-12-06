"""Phase 4 runner: statistical + intermittent models vs baselines vs company plans, Jan-Sep 2026.

Seasonal models need >= 24 months of history, so Jan 2026 is the first scoreable month. All methods are scored on the
SAME SKU-months (common sample). Oct 2026 is excluded (its sales equal ROFO1 exactly).
Grouping by demand pattern uses the full-history lifecycle table (a mild look-ahead, used only to group results).
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import eda
from src.analysis.plots import GRID, INK, INK2, SURFACE, _style
from src.config import Config, setup_logging
from src.forecasting.baseline import BASELINES
from src.forecasting.baseline_eval import common_sample, rolling_horizon, score
from src.forecasting.seasonality import SegmentSeasonality
from src.forecasting.significance import combine, paired_wape_diff
from src.forecasting.stat_models import FAMILY, STAT_MODELS

FAM_COL = {"baseline": "#2a78d6", "ETS": "#1baf7a", "ETS + seasonal": "#6250d6", "intermittent": "#eda100", "company plan": "#eb6834"}
PLAN_AT = ((1, ["S&OP", "ROFO1"]), (2, ["ROFO2"]), (3, ["ROFO3"]))
TARGETS = list(pd.date_range("2026-01-01", "2026-09-01", freq="MS"))


def _bars(ax, scores: pd.DataFrame, metric: str):
    t = scores.set_index("method")[metric]
    order = t.sort_values().index if metric == "WAPE" else t.index
    cols = [FAM_COL[FAMILY[m]] for m in order]
    x = np.arange(len(order)); ax.bar(x, t[order], color=cols, width=0.7)
    for xi, v in zip(x, t[order]):
        ax.text(xi, v + (0.008 if v >= 0 else -0.03), f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x, list(order), fontsize=8, rotation=35, ha="right"); ax.axhline(0, color=INK2, lw=0.8); _style(ax)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.05, hi)


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config(); d = cfg.data
    out = cfg.paths.processed / "stat_models"; out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(cfg.paths.processed / "sales_panel.csv", parse_dates=[d.date_col], dtype={d.sku_col: str})
    life = pd.read_csv(cfg.paths.processed / "sku_lifecycle.csv", dtype={d.sku_col: str}).set_index(d.sku_col)
    real = eda.real_view(panel, d)
    seas = SegmentSeasonality(real, d)
    abc = eda.sku_summary(real, d, last_months=12).set_index(d.sku_col)["abc"]
    methods = {k: BASELINES[k] for k in ("naive", "ma3", "seasonal_naive")} | STAT_MODELS
    group = lambda p: "intermittent/lumpy" if p in ("intermittent", "lumpy") else ("smooth" if p == "smooth" else "erratic")

    longs, by_h = [], {}
    for h, plans in PLAN_AT:
        r = rolling_horizon(panel, d, TARGETS, h=h, methods=methods, plan_cols={p: p for p in plans}, seasonality=seas)
        n_before = r.groupby("method").size().to_dict()
        r = common_sample(r); r["h"] = h
        r["abc"] = r.Code.map(abc); r["pattern"] = r.Code.map(life["demand_pattern"]).map(group)
        longs.append(r); by_h[h] = {"scores": score(r), "n_before_common": n_before, "n_common": int(r.groupby("method").size().iloc[0])}
    long = pd.concat(longs); long.to_csv(out / "stat_models_long.csv", index=False)
    h1 = long[long.h == 1]
    sc_pattern = score(h1, ["pattern", "method"]); sc_abc = score(h1, ["abc", "method"])
    for h, v in by_h.items():
        v["scores"].round(3).to_csv(out / f"scores_h{h}.csv", index=False)
    sc_pattern.round(3).to_csv(out / "scores_h1_by_pattern.csv", index=False); sc_abc.round(3).to_csv(out / "scores_h1_by_abc.csv", index=False)

    # chart 1: overall, h=1 and h=3
    fig, axes = plt.subplots(2, 2, figsize=(14, 8.5))
    for k, h in enumerate((1, 3)):
        _bars(axes[0, k], by_h[h]["scores"], "WAPE"); _bars(axes[1, k], by_h[h]["scores"], "Bias")
        axes[0, k].set_title(f"{h} month{'s' if h > 1 else ''} ahead: WAPE (lower is better)", loc="left", color=INK, fontsize=11, fontweight="bold")
        axes[1, k].set_title("Bias (+ = over-forecast)", loc="left", color=INK, fontsize=10, fontweight="bold")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAM_COL.values()]
    axes[0, 0].legend(handles, FAM_COL, frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left", ncol=2)
    fig.suptitle("All models vs company plans, Jan - Sep 2026, same SKU-months", x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "models_overall.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # chart 2: by demand pattern (h=1), selected models
    sel = ["naive", "ses", "holt_winters", "ses_seas", "sba", "tsb", "S&OP"]
    pats = ["smooth", "erratic", "intermittent/lumpy"]
    fig, ax = plt.subplots(figsize=(11, 4.6)); w = 0.11; tab = sc_pattern.set_index(["pattern", "method"])
    for i, m in enumerate(sel):
        vals = [tab.loc[(p, m), "WAPE"] if (p, m) in tab.index else np.nan for p in pats]
        xs = np.arange(len(pats)) + (i - (len(sel) - 1) / 2) * w
        ax.bar(xs, vals, width=w - 0.015, color=FAM_COL[FAMILY[m]], alpha=1.0 if m != "ses_seas" else 0.7)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.015, m.replace("_", "\n") if False else f"{v:.2f}", ha="center", fontsize=6.5, color=INK2, rotation=90)
    ax.set_xticks(np.arange(len(pats)), [f"{p}\n({int((h1.pattern == p).sum() / h1.method.nunique())} SKU-months)" for p in pats])
    ax.set_title("WAPE by demand pattern, 1 month ahead. Bars left to right: " + ", ".join(sel), loc="left", color=INK, fontsize=10.5, fontweight="bold")
    _style(ax); fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "models_by_pattern.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # chart 3: one example SKU
    top = real.groupby(d.sku_col)[d.target_col].sum().idxmax(); nm = real[real[d.sku_col] == top][d.name_col].iloc[-1]
    s1 = by_h[1]["scores"].set_index("method")["WAPE"]; best = s1.drop([m for m in s1.index if FAMILY[m] == "company plan"]).idxmin()
    ex = h1[h1.Code == top].pivot(index="target", columns="method", values="forecast"); act = h1[h1.Code == top].drop_duplicates("target").set_index("target")["actual"]
    hist = real[real[d.sku_col] == top].set_index(d.date_col)[d.target_col]
    fig, ax = plt.subplots(figsize=(11, 4.4)); ax.plot(hist.index, hist, color=INK, lw=2.6, label="actual")
    for m, c in (("naive", "#2a78d6"), ("holt_winters", "#6250d6"), ("S&OP", "#eb6834")):
        ax.plot(ex.index, ex[m], color=c, lw=1.8, marker="o", ms=4, label=f"{m} (1 month ahead)")
    ax.set_title(f"{nm}: actual vs one-month-ahead forecasts (lowest overall error at 1 month: {best})", loc="left", color=INK, fontsize=11.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2, loc="upper left"); _style(ax); fig.patch.set_facecolor(SURFACE)
    fig.tight_layout(); fig.savefig(out / "example_sku.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # significance of key gaps + a simple combination test (equal-weight average of naive and the plan for that horizon)
    plan_of = {1: "S&OP", 2: "ROFO2", 3: "ROFO3"}; sig, combo = {}, {}
    for h in (1, 2, 3):
        lh = long[long.h == h]
        lh = pd.concat([lh, combine(lh, "naive", plan_of[h], "avg(naive,plan)"), combine(lh, "ses_seas", plan_of[h], "avg(ses_seas,plan)"),
                        combine(lh, "holt_winters", plan_of[h], "avg(holt_winters,plan)")])
        sig[f"h{h}"] = {f"{a} - {b}": paired_wape_diff(lh, a, b) for a, b in
                        (("ses", "naive"), ("ses_seas", "naive"), ("holt_winters", "naive"), ("holt_winters", plan_of[h]), (plan_of[h], "naive"),
                         ("avg(naive,plan)", "naive"), ("avg(naive,plan)", plan_of[h]), ("avg(holt_winters,plan)", "naive"))}
        combo[f"h{h}"] = score(lh[lh.method.isin(["naive", "holt_winters", plan_of[h], "avg(naive,plan)", "avg(ses_seas,plan)", "avg(holt_winters,plan)"])]).round(3).to_dict("records")
    (out / "significance.json").write_text(json.dumps({"wape_diff_90pct_interval": sig, "combination": combo}, indent=2, default=str))

    summary = {f"h{h}": {"n_sku_months_common": v["n_common"], "n_before_common": v["n_before_common"], "scores": v["scores"].round(3).to_dict("records")} for h, v in by_h.items()}
    summary["significance"] = sig; summary["combination"] = combo
    summary["by_pattern_h1"] = sc_pattern.round(3).to_dict("records"); summary["by_abc_h1"] = sc_abc.round(3).to_dict("records")
    (out / "stat_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    setup_logging(); run(); print("done")
