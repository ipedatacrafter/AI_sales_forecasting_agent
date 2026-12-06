"""Walk-forward evaluation for GLOBAL ML models (one model trained on all SKUs together).

For target month T at horizon h: origin O = T - h.
  train = rows whose TARGET month is <= O  (their answers were already known at O)
  test  = rows whose origin is O           (we predict T)
Training on anything later would leak the future into the model.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.features.feature_engineering import feature_columns

log = logging.getLogger(__name__)
MIN_TRAIN_ROWS = 150


def split_at(sup: pd.DataFrame, target_month: pd.Timestamp, h: int, window: int | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    origin = target_month - pd.DateOffset(months=h)
    train = sup[(sup["target_month"] <= origin) & sup["y"].notna()]
    if window is not None:  # sliding window: forget training examples older than `window` months
        train = train[train["target_month"] > origin - pd.DateOffset(months=window)]
    test = sup[sup["origin"] == origin]
    return train, test


def walk_forward_ml(sup: pd.DataFrame, targets: list[pd.Timestamp], h: int, factories: dict, sku_col: str = "Code",
                    window: int | None = None, failures: list | None = None) -> pd.DataFrame:
    cols = feature_columns(sup); rows = []
    for t in targets:
        train, test = split_at(sup, t, h, window)
        test = test[test["y"].notna()]
        if len(train) < MIN_TRAIN_ROWS or test.empty:
            log.info("skip %s h=%d: train=%d test=%d", t.date(), h, len(train), len(test)); continue
        for name, make in factories.items():
            try:
                model = make().fit(train[cols], train["y_scaled"])
                pred = np.clip(model.predict(test[cols]), 0, None) * test["scale"].to_numpy()
            except Exception as exc:
                if failures is not None:
                    failures.append({"Code": "*", "target": t, "h": h, "method": name, "error": f"{type(exc).__name__}: {exc}"})
                log.warning("ML model %s failed at %s h=%d: %s", name, t.date(), h, exc); continue
            rows += [(c, t, name, float(p), float(a)) for c, p, a in zip(test[sku_col], pred, test["y"])]
    return pd.DataFrame(rows, columns=["Code", "target", "method", "forecast", "actual"])
