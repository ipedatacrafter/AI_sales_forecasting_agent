"""Is a WAPE difference real or noise? SKU-level bootstrap.

We resample whole SKUs (with replacement) many times and recompute WAPE(a) - WAPE(b). If the 90% interval
includes 0, the two methods are not reliably different on this data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def combine(long: pd.DataFrame, a: str, b: str, name: str) -> pd.DataFrame:
    """Equal-weight average of two methods' forecasts, as a new method (rows where both exist)."""
    x = long[long.method.isin([a, b])].pivot_table(index=["Code", "target"], columns="method", values="forecast").dropna()
    act = long.drop_duplicates(["Code", "target"]).set_index(["Code", "target"]).actual.reindex(x.index)
    out = pd.DataFrame({"forecast": (x[a] + x[b]) / 2, "actual": act, "method": name}).reset_index()
    return out[["Code", "target", "method", "forecast", "actual"]]


def paired_wape_diff(long: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> dict:
    """WAPE(a) - WAPE(b) with a 90% SKU-bootstrap interval. Negative = a is better."""
    x = long[long.method.isin([a, b])].pivot_table(index=["Code", "target"], columns="method", values="forecast").dropna()
    act = long.drop_duplicates(["Code", "target"]).set_index(["Code", "target"]).actual.reindex(x.index)
    per = pd.DataFrame({"ea": (x[a] - act).abs(), "eb": (x[b] - act).abs(), "act": act}).groupby(level=0).sum()
    if per.act.sum() == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan")}
    rng = np.random.default_rng(seed)
    ea, eb, ac = per.ea.to_numpy(), per.eb.to_numpy(), per.act.to_numpy()
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    diffs = (ea[idx].sum(1) - eb[idx].sum(1)) / ac[idx].sum(1)
    pt = (ea.sum() - eb.sum()) / ac.sum()
    return {"diff": round(float(pt), 4), "lo": round(float(np.percentile(diffs, 5)), 4), "hi": round(float(np.percentile(diffs, 95)), 4)}
