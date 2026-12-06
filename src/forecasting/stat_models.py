"""Registry of Phase-4 statistical models, all callable as f(history, h, ctx=None) -> array(h).

`*_seas` models: divide history by the segment seasonal index, forecast the deseasonalised series, then multiply
the seasonal index of each target month back. They need ctx from the evaluator (see baseline_eval.rolling_horizon).
"""
from __future__ import annotations

import numpy as np

from src.forecasting.baseline import BASELINES, InsufficientHistoryError
from src.forecasting.ets import ets_seasonal, holt_damped, ses
from src.forecasting.intermittent import croston, sba, tsb


def seasonal(base):
    def f(history, h, ctx):
        idx = ctx.get("seasonal_index") if ctx else None
        if idx is None:
            raise InsufficientHistoryError("seasonal model needs a seasonal index (>= 24 months of segment history)")
        y = np.asarray(history, float)
        hist_m = np.asarray(ctx["hist_months"])
        origin = ctx["last_hist_month"]
        fut_m = (origin.month - 1 + np.arange(1, h + 1)) % 12 + 1
        return base(y / idx[hist_m - 1], h) * idx[fut_m - 1]
    f.needs_context = True
    f.__name__ = f"{getattr(base, '__name__', 'base')}_seas"
    return f


STAT_MODELS = {
    "ses": ses, "holt_damped": holt_damped,
    "ses_seas": seasonal(ses), "holt_damped_seas": seasonal(holt_damped),
    "holt_winters": ets_seasonal,   # seasonality learned from the SKU's OWN history (needs 24 months)
    "croston": croston, "sba": sba, "tsb": tsb,
}
FAMILY = {"naive": "baseline", "ma3": "baseline", "ma6": "baseline", "seasonal_naive": "baseline",
          "ses": "ETS", "holt_damped": "ETS", "ses_seas": "ETS + seasonal", "holt_damped_seas": "ETS + seasonal", "holt_winters": "ETS + seasonal",
          "croston": "intermittent", "sba": "intermittent", "tsb": "intermittent",
          "S&OP": "company plan", "ROFO1": "company plan", "ROFO2": "company plan", "ROFO3": "company plan"}
