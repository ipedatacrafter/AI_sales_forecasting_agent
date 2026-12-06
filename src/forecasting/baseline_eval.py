"""One-step-ahead rolling test of baselines on real data (a small preview of Phase 6 walk-forward).

For each target month t and SKU: history = real actuals strictly BEFORE t -> forecast t -> compare.
Also scores the company's own plans (S&OP, ROFO1) on the same SKU-months.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.analysis import eda
from src.config import DataConfig
from src.forecasting import evaluation as ev
from src.forecasting.baseline import BASELINES, InsufficientHistoryError
from src.forecasting.ets import ModelFitError

log = logging.getLogger(__name__)
PLAN_METHODS = {"S&OP": "S&OP", "ROFO1": "ROFO1"}          # default plans scored at horizon 1
PLAN_HORIZON = {"S&OP": 1, "ROFO1": 1, "ROFO2": 2, "ROFO3": 3}  # ASSUMPTION: ROFOk was frozen k months before its target


def rolling_horizon(panel: pd.DataFrame, cfg: DataConfig, targets: list[pd.Timestamp], h: int = 1,
                    methods: dict | None = None, plan_cols: dict | None = None, seasonality=None,
                    window: int | None = None, failures: list | None = None) -> pd.DataFrame:
    """h-step-ahead rolling test. For target month t, history = actuals up to month t-h only (no leakage);
    the baseline forecasts h steps ahead and we keep step h. Plan columns are scored on the same SKU-months.

    window=None  -> expanding window (all history up to the origin).
    window=N     -> sliding window (only the last N months before the origin).
    failures     -> optional list; unexpected model errors are appended as dicts instead of crashing the run.
    A plan column is scored only in months where at least one SKU has a plan value (blank everywhere = not available)."""
    methods = BASELINES if methods is None else methods
    plan_cols = PLAN_METHODS if plan_cols is None else plan_cols
    real = eda.real_view(panel, cfg)
    plan_months = {c: set(real.loc[real[c].notna(), cfg.date_col]) for c in plan_cols.values() if c in real.columns}
    rows = []
    for code, g in real.sort_values(cfg.date_col).groupby(cfg.sku_col):
        g = g.set_index(cfg.date_col)
        for t in targets:
            if t not in g.index:
                continue  # SKU not launched yet at t
            origin = t - pd.DateOffset(months=h)
            past = g.loc[g.index <= origin]
            if window is not None:
                past = past.iloc[-window:]
            hist = past[cfg.target_col].to_numpy()
            actual = float(g.loc[t, cfg.target_col])
            ctx = {"seasonal_index": seasonality.index_at(g[cfg.segment_col].iloc[-1], origin) if seasonality is not None else None,
                   "hist_months": past.index.month.to_numpy(), "last_hist_month": origin}
            for name, fn in methods.items():
                try:
                    out = fn(hist, h, ctx) if getattr(fn, "needs_context", False) else fn(hist, h)
                    f = float(out[h - 1])
                except (InsufficientHistoryError, ModelFitError):
                    continue          # model not applicable to this SKU at this origin (expected)
                except Exception as exc:  # anything else: record it, keep the run alive
                    if failures is not None:
                        failures.append({"Code": code, "target": t, "h": h, "method": name, "error": f"{type(exc).__name__}: {exc}"})
                    log.warning("model %s failed for SKU %s target %s: %s", name, code, t.date(), exc)
                    continue
                if not np.isfinite(f):
                    continue
                rows.append((code, t, name, f, actual))
            for name, col in plan_cols.items():
                if col in g.columns and t in plan_months.get(col, ()):
                    v = g.loc[t, col]
                    rows.append((code, t, name, 0.0 if pd.isna(v) else float(v), actual))
    return pd.DataFrame(rows, columns=["Code", "target", "method", "forecast", "actual"])


def rolling_one_step(panel: pd.DataFrame, cfg: DataConfig, targets: list[pd.Timestamp],
                     methods: dict | None = None) -> pd.DataFrame:
    return rolling_horizon(panel, cfg, targets, h=1, methods=methods)


def score(results: pd.DataFrame, group_cols: list[str] | None = None) -> pd.DataFrame:
    group_cols = group_cols or ["method"]
    def agg(g):
        return pd.Series({"n": len(g), "MAE": ev.mae(g.actual, g.forecast), "RMSE": ev.rmse(g.actual, g.forecast),
                          "WAPE": ev.wape(g.actual, g.forecast), "Bias": ev.bias(g.actual, g.forecast)})
    return results.groupby(group_cols).apply(agg, include_groups=False).reset_index()


def common_sample(results: pd.DataFrame) -> pd.DataFrame:
    """Keep only (SKU, month) pairs where EVERY method produced a forecast, so methods are compared like-for-like."""
    n_methods = results["method"].nunique()
    k = results.groupby(["Code", "target"])["method"].transform("nunique")
    return results[k == n_methods]
