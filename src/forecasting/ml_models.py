"""ML model factories. Each returns a fresh, unfitted scikit-learn style regressor.

No hyperparameter tuning: with ~1,000 training rows any tuning would mostly fit noise, and tuning on the
test months would be leakage. Settings are deliberately conservative (shallow trees, strong regularisation).
"""
from __future__ import annotations

from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor


def make_xgb():
    return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=5, reg_lambda=2.0, objective="reg:squarederror", random_state=0, n_jobs=2)


def make_ridge():
    return make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(), Ridge(alpha=5.0))


ML_MODELS = {"xgboost": make_xgb, "ridge": make_ridge}
