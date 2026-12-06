"""Single place that lists every forecasting candidate. Backtesting, model selection and forecasting all read from here.

LOCAL  : fitted per SKU, f(history, h[, ctx]) -> array(h)
GLOBAL : one ML model trained on all SKUs (factory returning an unfitted regressor)
PLANS  : company numbers already in the data, scored at the horizon they were made for
BLENDS : equal-weight average of two methods
"""
from __future__ import annotations

from src.forecasting.baseline import BASELINES
from src.forecasting.ml_models import ML_MODELS
from src.forecasting.stat_models import STAT_MODELS

LOCAL_MODELS = {
    "naive": BASELINES["naive"], "ma3": BASELINES["ma3"], "seasonal_naive": BASELINES["seasonal_naive"],
    "ses": STAT_MODELS["ses"], "holt_winters": STAT_MODELS["holt_winters"], "ses_seas": STAT_MODELS["ses_seas"],
    "tsb": STAT_MODELS["tsb"],
}
GLOBAL_MODELS = dict(ML_MODELS)                     # ridge, xgboost
PLAN_HORIZON = {"S&OP": 1, "ROFO1": 1, "ROFO2": 2, "ROFO3": 3}   # confirmed by the business: ROFOk is made k months ahead
BLENDS = (("naive", "plan"), ("holt_winters", "plan"), ("ridge", "plan"), ("naive", "holt_winters"))
PRIMARY_PLAN = {1: "S&OP", 2: "ROFO2", 3: "ROFO3"}   # which plan "plan" means at each horizon when blending
