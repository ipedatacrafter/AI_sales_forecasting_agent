"""Charts for Phase 2. Style: thin marks, recessive grid, direct labels, validated categorical slots 1-3."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
SEG = {"EV": "#2a78d6", "IPS": "#eb6834", "Solar": "#1baf7a"}  # categorical slots 1-3 (validated all-pairs)
PLAN = {"SALES": INK, "S&OP": "#2a78d6", "ROFO1": "#eb6834", "Production": "#1baf7a"}


def short(name: str) -> str:
    """'Booster 225 (Dry Chrgd) ' -> 'Booster 225 [Dry]' (keeps Wet/Dry variants distinct)."""
    return (name.replace("(Wet Chrgd)", "[Wet]").replace("(Dry Chrgd)", "[Dry]").replace("  ", " ").strip())


def _style(ax, grid="y"):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK2, length=0, labelsize=9)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.8); ax.set_axisbelow(True)


def _save(fig, path: Path):
    fig.patch.set_facecolor(SURFACE)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)


def _mlabels(idx):
    """Short labels; with many months show month+year only for Jan/Apr/Jul/Oct to avoid crowding."""
    if len(idx) <= 14:
        return [d.strftime("%b") for d in idx]
    return [d.strftime("%b\n%Y") if d.month in (1, 7) else "" for d in idx]


def plot_trend(monthly_seg: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(12 if len(monthly_seg) > 14 else 9, 4.6))
    x = np.arange(len(monthly_seg)); bottom = np.zeros(len(x))
    for seg in ["EV", "IPS", "Solar"]:
        if seg in monthly_seg:
            ax.bar(x, monthly_seg[seg], bottom=bottom, width=0.7, color=SEG[seg], edgecolor=SURFACE, linewidth=2, label=seg)
            bottom += monthly_seg[seg].values
    for xi, tot in zip(x, bottom):
        if len(x) <= 14:
            ax.text(xi, tot + 250, f"{tot:,.0f}", ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks(x, _mlabels(monthly_seg.index)); ax.set_ylim(0, bottom.max() * 1.25)
    ax.set_title("Monthly sales by segment (units)", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.0), fontsize=9, labelcolor=INK2)
    _style(ax); _save(fig, path)


def plot_pareto(summary: pd.DataFrame, name_col: str, path: Path, top: int = 15, period: str = "last 12 months"):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"width_ratios": [1.5, 1]})
    t = summary.head(top).iloc[::-1]
    a1.barh(t[name_col].map(short), t["share"] * 100, color="#2a78d6", height=0.65)
    for y, (sh, c) in enumerate(zip(t["share"], t["cum_share"])):
        a1.text(sh * 100 + 0.3, y, f"{sh:.1%}  (cum {c:.0%})", va="center", fontsize=8, color=INK2)
    a1.set_xlim(0, t["share"].max() * 100 * 1.45); a1.set_title(f"Top {top} SKUs: share of sales volume ({period})", loc="left", color=INK, fontsize=12, fontweight="bold")
    _style(a1, "x"); a1.set_xlabel("% of total units", color=INK2, fontsize=9)
    a2.plot(np.arange(1, len(summary) + 1), summary["cum_share"] * 100, color="#2a78d6", lw=2)
    for lvl, lab in ((80, "A ends (80%)"), (95, "B ends (95%)")):
        a2.axhline(lvl, color=INK2, lw=0.8, ls=":"); a2.text(len(summary), lvl - 4, lab, ha="right", fontsize=8, color=INK2)
    n80 = int((summary["abc"] == "A").sum()); n95 = int((summary["abc"] != "C").sum())
    a2.set_title(f"Cumulative share: {n80} SKUs = 80%, {n95} SKUs = 95%", loc="left", color=INK, fontsize=12, fontweight="bold")
    a2.set_xlabel("SKU rank", color=INK2, fontsize=9); a2.set_ylim(0, 102); _style(a2)
    fig.tight_layout(); _save(fig, path)


def plot_growth(up: pd.DataFrame, down: pd.DataFrame, name_col: str, path: Path):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    d = pd.concat([up.iloc[::-1], down.iloc[::-1]])
    labels = d[name_col].map(short).tolist()
    y = np.arange(len(d)); gap = len(up)
    y = np.where(np.arange(len(d)) < len(up), y, y + 1)
    ax.barh(y, d["change_units"], color=["#2a78d6" if v >= 0 else "#eb6834" for v in d["change_units"]], height=0.65)
    for yi, (v, p) in zip(y, zip(d["change_units"], d["change_pct"])):
        txt = f"{v:+,.0f}/mo" + (f"  ({p:+.0%})" if pd.notna(p) else "")
        ax.text(v + (6 if v >= 0 else -6), yi, txt, va="center", ha="left" if v >= 0 else "right", fontsize=8, color=INK2)
    ax.set_yticks(y, labels); ax.axvline(0, color=INK2, lw=0.8)
    lim = d["change_units"].abs().max() * 1.45; ax.set_xlim(-lim, lim)
    ax.set_title("Change in monthly sales: last 3 months vs the same 3 months a year earlier (SKUs averaging 30+ units/mo)",
                 loc="left", color=INK, fontsize=11, fontweight="bold")
    _style(ax, "x"); _save(fig, path)


def plot_volatility(s: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(9, 5.6))
    d = s[(s["mean_monthly"] > 0) & s["cv"].notna()]
    for seg, c in SEG.items():
        g = d[d["SEGMENT"] == seg]
        ax.scatter(g["mean_monthly"], g["cv"], s=46, color=c, edgecolor=SURFACE, linewidth=1.5, label=seg, zorder=3)
    for yv, lab in ((0.5, "X | Y"), (1.0, "Y | Z")):
        ax.axhline(yv, color=INK2, lw=0.8, ls=":"); ax.text(d["mean_monthly"].max() * 1.1, yv + 0.03, lab, ha="right", fontsize=8, color=INK2)
    ax.set_xscale("log"); ax.set_xlabel("Average monthly units (log scale)", color=INK2, fontsize=9)
    ax.set_ylabel("Coefficient of variation (std / mean)", color=INK2, fontsize=9)
    ax.set_title("Demand variability vs volume: big SKUs are steady, small SKUs are noisy", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK2); _style(ax, "both"); _save(fig, path)


def plot_zero_heatmap(mat: pd.DataFrame, names: dict, path: Path, period: str = "last 12 months"):
    zero_skus = mat.index[(mat == 0).any(axis=1)]   # explicit zeros only; NaN = SKU not launched yet
    m = mat.loc[zero_skus]
    order = (m == 0).sum(axis=1).sort_values(ascending=False).index
    m = m.loc[order]
    fig, ax = plt.subplots(figsize=(9, 0.32 * len(m) + 1.8))
    log = np.log10(m.clip(lower=1))
    zero_mask = (m == 0).values
    img = np.ma.masked_where(zero_mask | m.isna().values, log.values)
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#f3d9cf")
    nolaunch = m.isna().values
    ax.imshow(img, aspect="auto", cmap=cmap, vmin=0, vmax=np.nanmax(log.values), interpolation="nearest")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if nolaunch[i, j]:
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, color="#e6e5e1", zorder=3))
            elif zero_mask[i, j]:
                ax.text(j, i, "0", ha="center", va="center", fontsize=8, color="#b2431c")
    ax.set_xticks(range(m.shape[1]), _mlabels(m.columns)); ax.set_yticks(range(m.shape[0]), [short(names[c])[:38] for c in m.index], fontsize=8)
    ax.tick_params(length=0, colors=INK2)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f"Zero-sales months (orange 0), {period}; gray = not launched yet; blue = sales volume (log)", loc="left", color=INK, fontsize=11, fontweight="bold")
    _save(fig, path)


def plot_plan_vs_actual(m: pd.DataFrame, path: Path):
    m = m.rename(columns={"sales": "SALES"})
    fig, ax = plt.subplots(figsize=(9, 4.8)); x = np.arange(len(m))
    for col in ["SALES", "S&OP", "ROFO1", "Production"]:
        if col in m:
            ax.plot(x, m[col], color=PLAN[col], lw=2.6 if col == "SALES" else 1.8, marker="o", ms=4, label=col)
    ax.set_xticks(x, _mlabels(m.index)); ax.set_xlim(-0.3, len(m) - 0.7); ax.set_ylim(top=float(m.max().max()) * 1.12)
    ax.set_title("Existing plans vs actual sales, total units per month", loc="left", color=INK, fontsize=12, fontweight="bold")
    ax.legend(frameon=False, ncol=4, fontsize=9, labelcolor=INK2, loc="upper left"); _style(ax); _save(fig, path)


def _old_plot_segment_index(idx: pd.DataFrame, path: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, seg in zip(axes, ["EV", "IPS", "Solar"]):
        ax.plot(range(len(idx)), idx[seg], color=SEG[seg], lw=2, marker="o", ms=4)
        ax.axhline(1, color=INK2, lw=0.8, ls=":"); ax.set_xticks(range(len(idx)), _mlabels(idx.index), fontsize=8)
        ax.set_title(seg, loc="left", color=INK, fontsize=11, fontweight="bold"); _style(ax)
    fig.suptitle("Month vs the segment's own average (1.0 = typical month). Only 10 months: a hint, not proof of seasonality.",
                 x=0.01, ha="left", fontsize=11, color=INK, fontweight="bold")
    fig.tight_layout(); _save(fig, path)


def plot_seasonality(idx_by_seg: dict, partial_year: int, path: Path):
    """Calendar-month index by year, one panel per segment. If shapes repeat across years, seasonality is real."""
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=True)
    yc = {2024: "#2a78d6", 2025: "#eb6834", 2026: "#1baf7a"}
    for ax, (name, idx) in zip(axes, idx_by_seg.items()):
        for y in idx.columns:
            ax.plot(idx.index, idx[y], color=yc.get(y, INK2), lw=2, marker="o", ms=3.5, ls="--" if y == partial_year else "-",
                    label=f"{y}" + (" (Jan-Oct)" if y == partial_year else ""))
        ax.axhline(1, color=INK2, lw=0.8, ls=":"); ax.set_xticks(range(1, 13), list("JFMAMJJASOND"), fontsize=8)
        ax.set_title(name, loc="left", color=INK, fontsize=11, fontweight="bold"); _style(ax)
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK2, loc="upper left")
    fig.suptitle("Is demand seasonal? Each line = one year, month vs that year's average (1.0 = typical month)",
                 x=0.01, ha="left", fontsize=11.5, color=INK, fontweight="bold")
    fig.tight_layout(); _save(fig, path)
