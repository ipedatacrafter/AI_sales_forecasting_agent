"""Model and demand monitoring: turns data, backtests, live evaluations and forecasts into planner alerts."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig

SEV = {"high": 0, "medium": 1, "low": 2}


def _a(sku, kind, sev, msg, val=None):
    return {"sku": sku, "alert_type": kind, "severity": sev, "message": msg, "metric_value": None if val is None else float(val)}


def build_alerts(real: pd.DataFrame, cfg: DataConfig, lifecycle: pd.DataFrame, backtest: pd.DataFrame, champions: pd.DataFrame,
                 evaluations: pd.DataFrame, forecasts: pd.DataFrame, previous: pd.DataFrame | None, names: dict,
                 exclude_months: tuple[str, ...] = ()) -> pd.DataFrame:
    dt, sk, t = cfg.date_col, cfg.sku_col, cfg.target_col
    out = []
    nm = lambda s: f"{names.get(s, s)} ({s})"
    life = lifecycle.set_index(sk)
    for sku, r in life.iterrows():
        if r.status == "NEW":
            out.append(_a(sku, "new_sku", "medium", f"{nm(sku)} is new ({int(r.months_in_series)} months of sales): forecast uses a fallback; planner input recommended"))
        elif r.status == "DISCONTINUED":
            out.append(_a(sku, "discontinued_sku", "medium", f"{nm(sku)} has had no sales for 3+ months: forecast set to 0; confirm it is discontinued"))
        if r.status not in ("DISCONTINUED", "NEW") and r.nonzero_months < 12:
            out.append(_a(sku, "insufficient_history", "low", f"{nm(sku)} has only {int(r.nonzero_months)} months with sales: seasonal models unavailable, lower confidence", r.nonzero_months))

    for sku, g in real.sort_values(dt).groupby(sk):
        y = g[t].to_numpy(float)
        if len(y) >= 15 and (life.loc[sku, "status"] if sku in life.index else "") != "DISCONTINUED":
            recent, prior = y[-3:].mean(), y[-15:-3].mean()
            if prior >= 5:
                ratio = recent / prior
                if ratio >= 1.6:
                    out.append(_a(sku, "demand_pattern_changed", "medium", f"{nm(sku)}: last 3 months average {recent:,.0f}/month is {ratio:.1f}x the previous 12 months ({prior:,.0f}): demand stepped up", ratio))
                elif ratio <= 0.5:
                    out.append(_a(sku, "demand_pattern_changed", "high", f"{nm(sku)}: last 3 months average {recent:,.0f}/month is {ratio:.0%} of the previous 12 months ({prior:,.0f}): demand dropped", ratio))
        if len(y) >= 18:
            z_recent, z_prior = (y[-6:] == 0).mean(), (y[-18:-6] == 0).mean()
            if z_recent >= 0.5 and z_prior < 0.2:
                out.append(_a(sku, "became_intermittent", "medium", f"{nm(sku)}: {z_recent:.0%} of the last 6 months had zero sales (was {z_prior:.0%}): demand became intermittent", z_recent))

    ch = champions[(champions.status == "champion") & (champions.h == 1)].set_index("sku")["model"] if not champions.empty else pd.Series(dtype=str)
    bt = backtest[(backtest.h == 1) & ~backtest.target.dt.strftime("%Y-%m").isin(exclude_months)]
    for sku, m in ch.items():
        g = bt[(bt.Code == sku) & (bt.method == m)].sort_values("target")
        nv = bt[(bt.Code == sku) & (bt.method == "naive")].set_index("target")
        if len(g) >= 9:
            rec, pri = g.iloc[-3:], g.iloc[-9:-3]
            wr = (rec.forecast - rec.actual).abs().sum() / max(rec.actual.sum(), 1e-9)
            wp = (pri.forecast - pri.actual).abs().sum() / max(pri.actual.sum(), 1e-9)
            nr = nv.reindex(rec.target)
            wn = (nr.forecast - nr.actual).abs().sum() / max(nr.actual.sum(), 1e-9) if nr.forecast.notna().all() else np.inf
            # flag only if the model got clearly worse AND is now losing to naive (a hard month for everyone is not a model problem)
            if rec.actual.sum() > 30 and wr > 1.5 * wp and wr > 0.4 and wr > 1.1 * wn:
                out.append(_a(sku, "accuracy_deteriorating", "high", f"{nm(sku)}: champion {m} error rose to {wr:.0%} WAPE over the last 3 months from {wp:.0%} before, and is now worse than naive ({wn:.0%})", wr))

    ev = evaluations[~evaluations.excluded_from_scoring.astype(bool)] if not evaluations.empty else evaluations
    if not ev.empty:
        src = ev[ev.horizon == 1].assign(target=pd.to_datetime(ev.target_period)).rename(columns={"sku": "Code", "forecast_value": "forecast", "actual_value": "actual"})
        label = "live forecasts"
    else:
        src = pd.concat([bt[(bt.Code == s) & (bt.method == m)] for s, m in ch.items()]) if len(ch) else bt.iloc[:0]
        label = "backtest"
    for sku, g in src.sort_values("target").groupby("Code"):
        g = g.iloc[-3:]
        if len(g) == 3 and g.actual.sum() > 30:
            e = g.forecast - g.actual; b = e.sum() / g.actual.sum()
            if (e > 0).all() and b > 0.2:
                out.append(_a(sku, "persistent_positive_bias", "high", f"{nm(sku)}: over-forecast in each of the last 3 months ({label}), by {b:.0%} overall", b))
            elif (e < 0).all() and b < -0.2:
                out.append(_a(sku, "persistent_negative_bias", "high", f"{nm(sku)}: under-forecast in each of the last 3 months ({label}), by {abs(b):.0%} overall", b))

    if previous is not None and not previous.empty and not forecasts.empty:
        prev = previous.assign(target_period=pd.to_datetime(previous.target_period)).set_index(["sku", "target_period"])["forecast_value"]
        best = {}
        for r in forecasts.itertuples():
            k = (r.sku, pd.Timestamp(r.target_period))
            if k in prev.index and r.horizon <= 2:
                old = float(prev.loc[k]) if not isinstance(prev.loc[k], pd.Series) else float(prev.loc[k].iloc[-1])
                chg = r.forecast_value / max(old, 1.0) - 1
                if abs(r.forecast_value - old) >= 50 and abs(chg) > 0.3 and abs(chg) > abs(best.get(r.sku, (0, 0, 0, 0))[0]):
                    best[r.sku] = (chg, old, r.forecast_value, r.target_period)
        for sku, (chg, old, new, tp) in best.items():           # one alert per SKU: its largest revision
            out.append(_a(sku, "forecast_revised", "medium", f"{nm(sku)}: forecast for {pd.Timestamp(tp):%b %Y} changed from {old:,.0f} to {new:,.0f} ({chg:+.0%}) since the previous run", chg))
    if not forecasts.empty:
        fp = forecasts[forecasts.plan_value.notna() & (forecasts.horizon <= 3)]
        for r in fp.itertuples():
            if max(r.plan_value, r.forecast_value) >= 50 and abs(r.plan_value - r.forecast_value) / max(r.forecast_value, 1) > 0.4:
                out.append(_a(r.sku, "plan_gap", "low", f"{nm(r.sku)}: company plan for {pd.Timestamp(r.target_period):%b %Y} ({r.plan_value:,.0f}) differs from the model ({r.forecast_value:,.0f}) by {r.plan_value / max(r.forecast_value, 1) - 1:+.0%}", r.plan_value / max(r.forecast_value, 1) - 1))
    df = pd.DataFrame(out, columns=["sku", "alert_type", "severity", "message", "metric_value"])
    return df.sort_values(["severity", "alert_type", "sku"], key=lambda c: c.map(SEV) if c.name == "severity" else c).reset_index(drop=True)
