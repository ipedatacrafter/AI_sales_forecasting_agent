"""Phase 3 runner on the real 34-month history.

Window 1: statistical baselines, one-step-ahead, Jan 2025 - Sep 2026 (seasonal naive needs 12 months of history).
Window 2: baselines vs company plans, Jan - Sep 2026, each plan scored against baselines at ITS OWN horizon
          (S&OP/ROFO1 = 1 month ahead, ROFO2 = 2, ROFO3 = 3; assumption, to be confirmed).
Oct 2026 is excluded everywhere: its sales equal ROFO1/Production exactly, so it can't be used to judge accuracy.
"""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.analysis import eda
from src.analysis.plots import INK, INK2, SURFACE, _style
from src.config import Config, setup_logging
from src.forecasting.baseline_eval import PLAN_HORIZON, common_sample, rolling_horizon, score

STAT_COL = {"naive": "#2a78d6", "ma3": "#eb6834", "ma6": "#1baf7a", "seasonal_naive": "#eda100"}
LAST_SCORED = "2026-09-01"


def _bars(ax, labels, vals, colors, fmt="{:.2f}"):
    x = np.arange(len(vals)); ax.bar(x, vals, color=colors, width=0.7)
    for xi, v in zip(x, vals):
        ax.text(xi, v + (0.012 if v >= 0 else -0.04), fmt.format(v), ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, labels, fontsize=8, rotation=20); ax.axhline(0, color=INK2, lw=0.8); _style(ax)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - (hi - lo) * 0.06, hi)
    ax.tick_params(axis="x", pad=10)


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config(); d = cfg.data
    out = cfg.paths.processed / "baselines"; out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(cfg.paths.processed / "sales_panel.csv", parse_dates=[d.date_col], dtype={d.sku_col: str})
    real = eda.real_view(panel, d)
    abc = eda.sku_summary(real, d, last_months=12).set_index(d.sku_col)["abc"]

    # ---- window 1: statistical baselines ----
    t1 = list(pd.date_range("2025-01-01", LAST_SCORED, freq="MS"))
    r1 = rolling_horizon(panel, d, t1, h=1, plan_cols={})
    r1 = common_sample(r1); r1["abc"] = r1["Code"].map(abc); r1["year"] = r1["target"].dt.year
    r1.to_csv(out / "stat_baselines_long.csv", index=False)
    s1 = score(r1); s1_abc = score(r1, ["abc", "method"]); s1_year = score(r1, ["year", "method"])

    # ---- window 2: plans vs baselines at matching horizons ----
    t2 = list(pd.date_range("2026-01-01", LAST_SCORED, freq="MS"))
    s2, longs = {}, []
    for h, plans in ((1, ["S&OP", "ROFO1"]), (2, ["ROFO2"]), (3, ["ROFO3"])):
        r = rolling_horizon(panel, d, t2, h=h, plan_cols={p: p for p in plans})
        r = common_sample(r); r["h"] = h; longs.append(r)
        s2[h] = score(r)
    pd.concat(longs).to_csv(out / "plans_vs_baselines_long.csv", index=False)

    # per-SKU win rate at h=1: baseline beats S&OP on absolute error
    r_h1 = longs[0]
    e = r_h1.assign(err=(r_h1.forecast - r_h1.actual).abs()).groupby(["Code", "method"]).err.sum().unstack()
    win = {m: round(float((e[m] < e["S&OP"]).mean()), 3) for m in ["naive", "ma3", "ma6", "seasonal_naive"]}

    for name, t in (("stat_overall", s1), ("stat_by_abc", s1_abc), ("stat_by_year", s1_year)):
        t.round(3).to_csv(out / f"scores_{name}.csv", index=False)
    for h, t in s2.items():
        t.round(3).to_csv(out / f"scores_plans_h{h}.csv", index=False)

    # ---- chart 1: stat baselines by ABC class ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6)); classes = ["A", "B", "C"]; meths = list(STAT_COL); w = 0.2
    sc = s1_abc.set_index(["abc", "method"])
    for ax, metric, title in ((axes[0], "WAPE", "Error (WAPE): lower is better"), (axes[1], "Bias", "Bias: + = over-forecast")):
        for i, m in enumerate(meths):
            vals = [sc.loc[(c, m), metric] for c in classes]; xs = np.arange(3) + (i - 1.5) * w
            ax.bar(xs, vals, width=w - 0.03, color=STAT_COL[m], label=m)
            for x, v in zip(xs, vals):
                ax.text(x, v + (0.01 if v >= 0 else -0.03), f"{v:.2f}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(range(3), [f"Class {c}" for c in classes]); ax.axhline(0, color=INK2, lw=0.8)
        ax.set_title(title, loc="left", color=INK, fontsize=11, fontweight="bold"); _style(ax)
    axes[0].legend(frameon=False, ncol=4, fontsize=8.5, labelcolor=INK2, loc="upper left")
    fig.suptitle("Statistical baselines, one-step-ahead, Jan 2025 - Sep 2026 (real data)", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "baselines_by_class.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # ---- chart 2: plans vs baselines by horizon ----
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for k, h in enumerate((1, 2, 3)):
        t = s2[h].set_index("method"); order = [m for m in ["naive", "ma3", "ma6", "seasonal_naive"] if m in t.index] + [m for m in t.index if m in PLAN_HORIZON]
        cols = ["#2a78d6" if m in STAT_COL else "#eb6834" for m in order]
        _bars(axes[0, k], order, [t.loc[m, "WAPE"] for m in order], cols)
        _bars(axes[1, k], order, [t.loc[m, "Bias"] for m in order], cols)
        axes[0, k].set_title(f"{h} month{'s' if h > 1 else ''} ahead: WAPE", loc="left", color=INK, fontsize=11, fontweight="bold")
        axes[1, k].set_title("Bias (+ = over-forecast)", loc="left", color=INK, fontsize=10, fontweight="bold")
    fig.suptitle("Baselines (blue) vs company plans (orange), Jan - Sep 2026, same SKU-months", x=0.01, ha="left", fontsize=12.5, color=INK, fontweight="bold")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "plans_vs_baselines.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    summary = {"stat_overall": s1.round(3).to_dict("records"), "stat_by_year": s1_year.round(3).to_dict("records"),
               "stat_by_abc": s1_abc.round(3).to_dict("records"),
               **{f"plans_h{h}": t.round(3).to_dict("records") for h, t in s2.items()},
               "baseline_beats_sop_share_of_skus_h1": win}
    (out / "baseline_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    setup_logging(); print(json.dumps(run(), indent=2, default=str))
