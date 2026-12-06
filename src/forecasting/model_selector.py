"""Champion model selection (Phase 7 + 8).

1. Score table: every SKU x horizon x model on the recent backtest window (MAE, RMSE, WAPE, Bias, rank).
2. Segment prior: within each segment and horizon, rank models by skill vs naive on shared SKU-months (pooled,
   so it is stable). A model must beat naive at segment level to be a default.
3. SKU champion = the best segment-ranked model this SKU can use. The SKU's own best model replaces it only if
   it beats that default by a clear margin on the SKU's own months (per-SKU evidence is ~12 points: noisy).
Only model-based methods compete (no company-plan inputs), because the champion must be able to forecast future
months where no plan exists yet. Plan blends are offered alongside the forecast instead.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

SIMPLICITY = ["naive", "ses", "ma3", "seasonal_naive", "ses_seas", "holt_winters", "tsb", "avg(naive,holt_winters)", "ridge", "xgboost"]


@dataclass(frozen=True)
class SelectionConfig:
    window_months: int = 12          # recent target months used for selection
    min_obs: int = 6                 # SKU needs this many backtest points for a model to be eligible
    override_margin: float = 0.10    # SKU-specific choice must beat the segment default by 10% WAPE
    group_min_rows: int = 30         # segment-level evidence needed
    max_abs_bias: float = 0.5        # reject SKU-level winners that are wildly biased


def is_candidate(method: str, kind: str) -> bool:
    return kind in ("local", "global") or (kind == "blend" and "plan" not in method)


def _simple_rank(m: str) -> int:
    return SIMPLICITY.index(m) if m in SIMPLICITY else len(SIMPLICITY)


def window(long: pd.DataFrame, cfg: SelectionConfig, exclude_months: tuple[str, ...] = ()) -> pd.DataFrame:
    if long is None or long.empty or "target" not in long.columns:
        return pd.DataFrame(columns=["Code", "h", "method", "kind", "target", "forecast", "actual"] if long is None else long.columns)
    x = long[[is_candidate(m, k) for m, k in zip(long.method, long.kind)]]
    x = x[~x.target.dt.strftime("%Y-%m").isin(exclude_months)]
    if x.empty:
        return x
    last = x.target.max(); first = last - pd.DateOffset(months=cfg.window_months - 1)
    return x[x.target >= first]


def score_table(w: pd.DataFrame) -> pd.DataFrame:
    """Phase 7 comparison table: SKU, horizon, model, n, MAE, RMSE, WAPE, Bias, rank (1 = lowest WAPE)."""
    if w.empty:
        return pd.DataFrame(columns=["sku", "h", "method", "n", "MAE", "RMSE", "WAPE", "Bias", "rank"])
    e = w.assign(err=w.forecast - w.actual)
    g = e.groupby(["Code", "h", "method"])
    t = pd.DataFrame({"n": g.size(), "MAE": g.err.apply(lambda s: s.abs().mean()), "RMSE": g.err.apply(lambda s: float(np.sqrt((s ** 2).mean()))),
                      "sum_abs": g.err.apply(lambda s: s.abs().sum()), "sum_err": g.err.sum(), "sum_act": g.actual.sum()}).reset_index()
    t["WAPE"] = np.where(t.sum_act > 0, t.sum_abs / t.sum_act.where(t.sum_act > 0), np.nan)
    t["Bias"] = np.where(t.sum_act > 0, t.sum_err / t.sum_act.where(t.sum_act > 0), np.nan)
    t["_s"] = t.method.map(_simple_rank)
    t = t.sort_values(["Code", "h", "WAPE", "MAE", "_s"], na_position="last")
    t["rank"] = t.groupby(["Code", "h"]).cumcount() + 1
    return t.rename(columns={"Code": "sku"})[["sku", "h", "method", "n", "MAE", "RMSE", "WAPE", "Bias", "rank"]].reset_index(drop=True)


def _shared_wape(w: pd.DataFrame, a: str, b: str) -> tuple[float, float, int]:
    x = w[w.method.isin([a, b])].pivot_table(index=["Code", "target"], columns="method", values="forecast")
    if a not in x or b not in x:
        return np.nan, np.nan, 0
    x = x.dropna()
    act = w.drop_duplicates(["Code", "target"]).set_index(["Code", "target"]).actual.reindex(x.index)
    den = act.sum()
    if len(x) == 0 or den <= 0:
        return np.nan, np.nan, len(x)
    return float((x[a] - act).abs().sum() / den), float((x[b] - act).abs().sum() / den), len(x)


def segment_ranking(w: pd.DataFrame, segments: dict, cfg: SelectionConfig) -> dict:
    """{(segment, h): [(method, skill), ...]} sorted best first; only methods beating naive with enough evidence."""
    w = w.assign(segment=w.Code.map(segments)); out = {}
    for (seg, h), g in w.groupby(["segment", "h"]):
        ranks = []
        for m in g.method.unique():
            if m == "naive":
                continue
            wm, wn, n = _shared_wape(g, m, "naive")
            if n >= cfg.group_min_rows and np.isfinite(wm) and np.isfinite(wn) and wn > 0 and wm < wn:
                ranks.append((m, 1 - wm / wn))
        out[(seg, h)] = sorted(ranks, key=lambda x: (-x[1], _simple_rank(x[0]))) + [("naive", 0.0)]
    return out


def select_champions(long: pd.DataFrame, segments: dict, last_month, model_version: str,
                     cfg: SelectionConfig | None = None, exclude_months: tuple[str, ...] = (), n_challengers: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (score_table, model_runs) where model_runs has one champion + up to n challengers per SKU x horizon."""
    cfg = cfg or SelectionConfig()
    w = window(long, cfg, exclude_months)
    scores = score_table(w)
    seg_rank = segment_ranking(w, segments, cfg)
    runs = []
    all_skus = sorted(set(long.Code))
    for h in sorted(long.h.unique()):
        wh = w[w.h == h]
        for sku in all_skus:
            sw = wh[wh.Code == sku]; st = scores[(scores.sku == sku) & (scores.h == h)].set_index("method")
            eligible = [m for m in st.index if st.loc[m, "n"] >= cfg.min_obs]
            seg = segments.get(sku)
            if "naive" not in eligible:
                champ, reason = "naive", "insufficient backtest history: default naive"
            else:
                ranking = seg_rank.get((seg, h), [("naive", 0.0)])
                default = next(m for m, _ in ranking if m in eligible)
                reason = f"best model in segment {seg} that this SKU can use" if default != "naive" else f"no model beats naive in segment {seg}"
                champ = default
                cands = [m for m in eligible if m != default and np.isfinite(st.loc[m, "WAPE"]) and abs(st.loc[m, "Bias"]) <= cfg.max_abs_bias]
                if cands:
                    best = min(cands, key=lambda m: (st.loc[m, "WAPE"], _simple_rank(m)))
                    wb, wd, n = _shared_wape(sw, best, default)
                    if n >= cfg.min_obs and np.isfinite(wb) and np.isfinite(wd) and wb <= (1 - cfg.override_margin) * wd:
                        champ, reason = best, f"SKU's own backtest: {best} beats {default} by {1 - wb / wd:.0%}"
            def metrics(m):
                if m not in st.index:
                    return {}
                r = st.loc[m]
                return {"n": int(r.n), "MAE": _r(r.MAE), "RMSE": _r(r.RMSE), "WAPE": _r(r.WAPE), "Bias": _r(r.Bias), "rank": int(r["rank"])}
            base = {"sku": sku, "h": int(h), "model_version": model_version, "training_date": pd.Timestamp(last_month)}
            runs.append({**base, "model": champ, "status": "champion", "reason": reason,
                         "metrics": {**metrics(champ), "naive_WAPE": metrics("naive").get("WAPE")}})
            others = sorted([m for m in eligible if m != champ], key=lambda m: (st.loc[m, "WAPE"] if np.isfinite(st.loc[m, "WAPE"]) else 9e9, _simple_rank(m)))
            for m in others[:n_challengers]:
                runs.append({**base, "model": m, "status": "challenger", "reason": "challenger", "metrics": metrics(m)})
    return scores, pd.DataFrame(runs)


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 4)
