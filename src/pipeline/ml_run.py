"""Phase 5 runner: global ML models (XGBoost, Ridge) with lag/rolling features vs the best earlier models and the
company plans, Jan - Sep 2026, walk-forward. Also shows why a random train/test split gives a misleading score."""
from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from src.analysis import eda
from src.analysis.plots import INK, INK2, SURFACE, _style
from src.config import Config, setup_logging
from src.features.feature_engineering import build_supervised, feature_columns
from src.forecasting import evaluation as ev
from src.forecasting.baseline import BASELINES
from src.forecasting.baseline_eval import common_sample, rolling_horizon, score
from src.forecasting.ets import ets_seasonal, ses
from src.forecasting.ml_eval import walk_forward_ml
from src.forecasting.ml_models import ML_MODELS, make_xgb
from src.forecasting.significance import combine, paired_wape_diff

TARGETS = list(pd.date_range("2026-01-01", "2026-09-01", freq="MS"))
PLAN_OF = {1: "S&OP", 2: "ROFO2", 3: "ROFO3"}
COL = {"naive": "#2a78d6", "ses": "#1baf7a", "holt_winters": "#6250d6", "ridge": "#e87ba4", "xgboost": "#e87ba4", "plan": "#eb6834"}


def random_split_demo(sup: pd.DataFrame, wf: pd.DataFrame) -> dict:
    """Score XGBoost on the same 2026 rows two ways: honest walk-forward vs shuffled 5-fold (which trains on the future)."""
    cols = feature_columns(sup); lab = sup[sup["y"].notna()].reset_index(drop=True)
    pred = np.zeros(len(lab))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(lab):
        pred[te] = np.clip(make_xgb().fit(lab.loc[tr, cols], lab.loc[tr, "y_scaled"]).predict(lab.loc[te, cols]), 0, None) * lab.loc[te, "scale"]
    m = lab["target_month"].isin(TARGETS)
    w = wf[wf.method == "xgboost"]
    return {"random_5fold_wape": round(ev.wape(lab.loc[m, "y"], pred[m]), 3), "walk_forward_wape": round(ev.wape(w.actual, w.forecast), 3),
            "rows": int(m.sum())}


def run(cfg: Config | None = None) -> dict:
    cfg = cfg or Config(); d = cfg.data
    out = cfg.paths.processed / "ml_models"; out.mkdir(parents=True, exist_ok=True)
    panel = pd.read_csv(cfg.paths.processed / "sales_panel.csv", parse_dates=[d.date_col], dtype={d.sku_col: str})
    real = eda.real_view(panel, d)
    stat = {"naive": BASELINES["naive"], "ses": ses, "holt_winters": ets_seasonal}

    summary, longs, demo, imp = {}, [], None, {}
    for h in (1, 2, 3):
        sup = build_supervised(real, d, h)
        ml = walk_forward_ml(sup, TARGETS, h, ML_MODELS, d.sku_col)
        st = rolling_horizon(panel, d, TARGETS, h=h, methods=stat, plan_cols={PLAN_OF[h]: PLAN_OF[h]})
        allr = pd.concat([ml, st]); allr["method"] = allr["method"].replace({PLAN_OF[h]: "plan"})
        broad = common_sample(allr[allr.method != "holt_winters"])            # every SKU the ML model can score
        hw = common_sample(allr)                                             # SKUs with >= 24 months (Holt-Winters possible)
        blends = pd.concat([combine(broad, m, "plan", f"avg({m},plan)") for m in ("naive", "ridge", "xgboost")])
        sig = {f"{a} - {b}": paired_wape_diff(broad, a, b) for a, b in (("xgboost", "naive"), ("ridge", "naive"), ("xgboost", "ridge"))}
        sig |= {"xgboost - holt_winters (HW sample)": paired_wape_diff(hw, "xgboost", "holt_winters"),
                "ridge - holt_winters (HW sample)": paired_wape_diff(hw, "ridge", "holt_winters")}
        summary[f"h{h}"] = {"train_rows_last_fold": int(((sup.target_month <= TARGETS[-1] - pd.DateOffset(months=h)) & sup.y.notna()).sum()),
                            "broad_sample": {"n": int(len(broad) / broad.method.nunique()), "scores": score(broad).round(3).to_dict("records")},
                            "hw_sample": {"n": int(len(hw) / hw.method.nunique()), "scores": score(hw).round(3).to_dict("records")},
                            "blends_broad": score(blends).round(3).to_dict("records"), "significance": sig}
        allr["h"] = h; longs.append(allr)
        if h == 1:
            demo = random_split_demo(sup, ml)
        lab = sup[sup.y.notna()]; cols = feature_columns(sup)
        g = make_xgb().fit(lab[cols], lab["y_scaled"]).get_booster().get_score(importance_type="gain")
        tot = sum(g.values()); imp[h] = pd.Series({k: v / tot for k, v in g.items()}).sort_values(ascending=False)
    pd.concat(longs).to_csv(out / "ml_models_long.csv", index=False)
    summary["random_split_demo_h1"] = demo
    summary["feature_importance"] = {f"h{h}": s.head(8).round(3).to_dict() for h, s in imp.items()}

    # chart 1: WAPE by method and horizon on the Holt-Winters sample
    order = ["naive", "ses", "holt_winters", "ridge", "xgboost", "plan"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharey=True)
    for ax, h in zip(axes, (1, 2, 3)):
        t = pd.DataFrame(summary[f"h{h}"]["hw_sample"]["scores"]).set_index("method")["WAPE"]
        x = np.arange(len(order)); ax.bar(x, t[order], color=[COL[m] for m in order], width=0.7)
        for xi, v in zip(x, t[order]):
            ax.text(xi, v + 0.008, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, [m if m != "plan" else PLAN_OF[h] for m in order], fontsize=8.5, rotation=25)
        ax.set_title(f"{h} month{'s' if h > 1 else ''} ahead", loc="left", color=INK, fontsize=11, fontweight="bold"); _style(ax)
    fig.suptitle("WAPE: baselines, statistical, ML (pink) and company plan, Jan - Sep 2026, same SKU-months", x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "ml_vs_others.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    # chart 2: what XGBoost relies on
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, h in zip(axes, (1, 3)):
        s = imp[h].head(8).iloc[::-1]; ax.barh(s.index, s.values, color="#e87ba4", height=0.65)
        for y, v in enumerate(s.values):
            ax.text(v + 0.004, y, f"{v:.0%}", va="center", fontsize=8, color=INK2)
        ax.set_title(f"XGBoost feature importance (gain), {h} month{'s' if h > 1 else ''} ahead", loc="left", color=INK, fontsize=11, fontweight="bold"); _style(ax, "x")
    fig.patch.set_facecolor(SURFACE); fig.tight_layout(); fig.savefig(out / "feature_importance.png", dpi=160, facecolor=SURFACE); plt.close(fig)

    (out / "ml_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary


if __name__ == "__main__":
    setup_logging(); s = run(); print(json.dumps({k: v for k, v in s.items() if not k.startswith("h")}, indent=2))
