"""Generate future forecasts (Phase 9) for every SKU with its champion model, plus new / discontinued SKU rules."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import DataConfig
from src.features.feature_engineering import build_supervised, feature_columns
from src.forecasting import registry
from src.forecasting.baseline import InsufficientHistoryError
from src.forecasting.ets import ModelFitError
from src.forecasting.intervals import bounds

log = logging.getLogger(__name__)
PLAN_ORDER = ("S&OP", "ROFO1", "ROFO2", "ROFO3")
MIN_HISTORY = 3


def nearest_horizon(h: int, available: list[int]) -> int:
    return min(available, key=lambda k: (abs(k - h), k))


def launch_analog(real: pd.DataFrame, cfg: DataConfig) -> dict:
    """Median of the first 3 months' average sales of SKUs in each segment = fallback level for a brand-new SKU."""
    out = {}
    for seg, g in real.groupby(cfg.segment_col):
        firsts = [s.sort_values(cfg.date_col)[cfg.target_col].head(3).mean() for _, s in g.groupby(cfg.sku_col) if len(s) >= 3]
        out[seg] = float(np.median(firsts)) if firsts else 0.0
    return out


class _GlobalCache:
    def __init__(self, real, cfg):
        self.real, self.cfg, self.pred = real, cfg, {}

    def predict(self, method: str, sku: str, h: int) -> float:
        key = (method, h)
        if key not in self.pred:
            sup = build_supervised(self.real, self.cfg, h); cols = feature_columns(sup)
            train = sup[sup.y.notna()]
            latest = sup[sup.origin == sup.groupby(self.cfg.sku_col).origin.transform("max")]
            latest = latest[latest.origin == self.real[self.cfg.date_col].max()]
            model = registry.GLOBAL_MODELS[method]().fit(train[cols], train["y_scaled"])
            p = np.clip(model.predict(latest[cols]), 0, None) * latest["scale"].to_numpy()
            self.pred[key] = dict(zip(latest[self.cfg.sku_col], p))
        if sku not in self.pred[key]:
            raise InsufficientHistoryError(f"{method}: no feature row for {sku}")
        return float(self.pred[key][sku])


def _local_path(method: str, series: pd.Series, segment: str, seas, H: int) -> np.ndarray:
    if method.startswith("avg("):
        a, b = method[4:-1].split(",")
        return (_local_path(a, series, segment, seas, H) + _local_path(b, series, segment, seas, H)) / 2
    fn = registry.LOCAL_MODELS[method]
    hist = series.to_numpy(dtype=float)
    if getattr(fn, "needs_context", False):
        last = series.index[-1]
        ctx = {"seasonal_index": seas.index_at(segment, last) if seas is not None else None,
               "hist_months": series.index.month.to_numpy(), "last_hist_month": last}
        return np.asarray(fn(hist, H, ctx), dtype=float)
    return np.asarray(fn(hist, H), dtype=float)


def generate_forecasts(real: pd.DataFrame, cfg: DataConfig, products: pd.DataFrame, lifecycle: pd.DataFrame, champions: pd.DataFrame,
                       horizon: int, quantiles: dict, plans: pd.DataFrame, seas=None, sku_class: dict | None = None) -> pd.DataFrame:
    """real: monthly panel (actuals). products: sku, category (incl. SKUs with no sales yet). champions: sku, h, model.
    plans: sku, month, plan_type, value for future months. Returns one row per SKU x future month."""
    dt, sk, t = cfg.date_col, cfg.sku_col, cfg.target_col
    origin = real[dt].max()
    targets = [origin + pd.DateOffset(months=h) for h in range(1, horizon + 1)]
    sel_h = sorted(champions.h.unique()) if not champions.empty else [1]
    champ = {(r.sku, int(r.h)): r.model for r in champions.itertuples()}
    life = lifecycle.set_index(sk) if not lifecycle.empty else pd.DataFrame()
    analog = launch_analog(real, cfg)
    gcache = _GlobalCache(real, cfg)
    pl = plans.copy()
    if not pl.empty:
        pl["month"] = pd.to_datetime(pl["month"]); pl = pl.set_index(["sku", "month", "plan_type"])["value"]
    series_by_sku = {c: g.set_index(dt)[t].astype(float) for c, g in real.sort_values(dt).groupby(sk)}
    seg_of = dict(zip(products.sku, products.category))
    rows = []
    for sku in sorted(set(products.sku) | set(series_by_sku)):
        s = series_by_sku.get(sku); segment = seg_of.get(sku)
        status = life.loc[sku, "status"] if sku in life.index else "NEW"
        n_hist = 0 if s is None else len(s)

        def plan_for(target, h):
            if pl is None or isinstance(pl, pd.DataFrame) and pl.empty:
                return np.nan
            order = ((registry.PRIMARY_PLAN.get(h),) if registry.PRIMARY_PLAN.get(h) else ()) + PLAN_ORDER
            for p in order:
                if p and (sku, target, p) in pl.index:
                    v = pl.loc[(sku, target, p)]
                    return float(v.iloc[-1] if isinstance(v, pd.Series) else v)
            return np.nan

        if status == "DISCONTINUED" and n_hist > 0:
            vals = [(0.0, 0.0, 0.0, "zero", "DISCONTINUED", "no sales in the last 3 months: forecast 0, confirm the SKU is discontinued")] * horizon
        elif n_hist < MIN_HISTORY:
            if n_hist == 0 or s.sum() == 0:
                lvl = analog.get(segment, 0.0); model = "new_sku_analog"
                note = f"new SKU with no sales history: segment launch average ({lvl:.0f}/month). Planner input recommended"
                lo, hi = 0.3, 2.0
            else:
                lvl = float(s[s > 0].mean()); model = "new_sku_average"
                note = f"new SKU with {n_hist} month(s) of history: average of available months. Planner input recommended"
                lo, hi = 0.5, 1.6
            vals = [(lvl, lvl * lo, lvl * hi, model, "NEW", note)] * horizon
        else:
            vals, paths = [], {}
            for h in range(1, horizon + 1):
                hs = nearest_horizon(h, sel_h); m = champ.get((sku, hs), "naive"); note = None
                try:
                    if m in registry.GLOBAL_MODELS:
                        f = gcache.predict(m, sku, h)
                    else:
                        if m not in paths:
                            paths[m] = _local_path(m, s, segment, seas, horizon)
                        f = float(paths[m][h - 1])
                    if not np.isfinite(f):
                        raise ModelFitError("non-finite")
                except (InsufficientHistoryError, ModelFitError, KeyError, ValueError) as exc:
                    log.warning("champion %s failed for %s h=%d (%s): falling back to naive", m, sku, h, exc)
                    note = f"champion {m} failed ({type(exc).__name__}); naive used"; m = "naive"; f = float(s.iloc[-1])
                f = max(0.0, f); lo, hi = bounds(quantiles, m, hs, h, f, (sku_class or {}).get(sku))
                if h > max(sel_h):
                    note = (note + "; " if note else "") + f"horizon beyond tested range ({max(sel_h)} months): low confidence"
                vals.append((f, lo, hi, m, status, note))
        for h, (target, (f, lo, hi, m, st, note)) in enumerate(zip(targets, vals), start=1):
            p = plan_for(target, h)
            rows.append({"sku": sku, "origin": origin, "target_period": target, "horizon": h, "forecast_value": round(f, 2),
                         "lower_bound": round(lo, 2), "upper_bound": round(hi, 2), "model": m, "plan_value": p,
                         "blended_value": round((f + p) / 2, 2) if np.isfinite(p) else np.nan, "sku_status": st, "note": note})
    return pd.DataFrame(rows)
