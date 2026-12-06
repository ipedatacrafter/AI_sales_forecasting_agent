"""Small synthetic company used by the product-level tests (fast: a few SKUs, 30 months)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.forecasting.backtesting import BacktestConfig

FAST_BT = BacktestConfig(targets_start="2025-07-01", targets_end="2026-06-01", horizons=(1, 2, 3), local_models=("naive", "ma3", "ses"),
                         global_models=(), blends=(("naive", "plan"),))
SEASON = np.array([1.2, 1.3, 1.1, 1.0, 1.0, 0.9, 0.8, 0.8, 0.9, 1.0, 1.0, 1.0])


def company_frames(months: int = 30, start: str = "2024-01-01", seed: int = 0):
    rng = np.random.default_rng(seed); idx = pd.date_range(start, periods=months, freq="MS")
    skus = [("100", "Alpha Big", "EV", 990, 500), ("101", "Alpha Small", "EV", 930, 40), ("200", "Beta IPS", "IPS", 1200, 300),
            ("201", "Beta Slow", "IPS", 900, 8), ("300", "Gamma Solar", "Solar", 600, 150), ("301", "Gamma Dead", "Solar", 360, 60)]
    rows = []
    for code, name, seg, ah, lvl in skus:
        for i, m in enumerate(idx):
            v = lvl * SEASON[m.month - 1] * (1 + 0.01 * i) * rng.lognormal(0, 0.15)
            if code == "201" and rng.random() < 0.4:
                v = 0
            if code == "301" and i >= months - 4:
                v = 0                                   # stopped selling
            has_plan = m >= pd.Timestamp("2026-01-01")
            rows.append({"Month": m, "Code": int(code), "SKU": name, "AH": ah, "SEGMENT": seg, "sales": round(v),
                         "SALES_MAH": round(v) * ah / 1e6, "S&OP": round(v * 1.2) if has_plan else np.nan, "ROFO1": round(v * 1.1) if has_plan else np.nan,
                         "ROFO2": round(v * 1.15) if has_plan else np.nan, "ROFO3": round(v * 1.2) if has_plan else np.nan, "Production": np.nan})
    sales = pd.DataFrame(rows)
    keep = pd.DataFrame([{"Code": int(c), "SKU": n, "AH": a, "SEGMENT": s} for c, n, s, a, _ in skus] + [{"Code": 999, "SKU": "Brand New", "AH": 990, "SEGMENT": "EV"}])
    return sales, keep


def write_company(path, sales, keep=None):
    with pd.ExcelWriter(path) as w:
        sales.to_excel(w, sheet_name="Sales", index=False)
        if keep is not None:
            keep.to_excel(w, sheet_name="Keep", index=False)
    return path
