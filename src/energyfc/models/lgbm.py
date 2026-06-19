"""Per-horizon LightGBM — direct multi-horizon forecasting.

Day-ahead horizons (~13..37h) have different dynamics, so the standard, robust
approach is one model per horizon (direct), rather than a single model or
recursive forecasting. ``PerHorizonRegressor`` routes each row to its horizon's
model and falls back to a global model for sparse/unseen horizons.

It exposes the sklearn-style ``fit(X, y)`` / ``predict(X)`` that
``backtest.runner`` already drives — so it drops into the existing walk-forward
harness unchanged. Pass the horizon column inside the feature frame (i.e. add
'horizon' to ``feature_cols`` when calling ``run_backtest``); this class pops it
out and uses the rest as features.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb

DEFAULT_PARAMS = dict(
    objective="regression",
    n_estimators=400,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    n_jobs=-1,
    verbosity=-1,
)


class PerHorizonRegressor:
    """One LightGBM per forecast horizon, with a global fallback."""

    def __init__(
        self,
        horizon_col: str = "horizon",
        params: dict | None = None,
        min_rows: int = 100,
    ):
        self.horizon_col = horizon_col
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.min_rows = min_rows

    def _features(self, X: pd.DataFrame) -> list[str]:
        return [c for c in X.columns if c != self.horizon_col]

    def fit(self, X: pd.DataFrame, y) -> "PerHorizonRegressor":
        X = pd.DataFrame(X)
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.feature_cols_ = self._features(X)

        # global fallback model (all horizons)
        self.global_ = lgb.LGBMRegressor(**self.params)
        self.global_.fit(X[self.feature_cols_], y)

        self.models_: dict = {}
        for h, idx in X.groupby(self.horizon_col).groups.items():
            if len(idx) >= self.min_rows:
                m = lgb.LGBMRegressor(**self.params)
                m.fit(X.loc[idx, self.feature_cols_], y.loc[idx])
                self.models_[h] = m
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = pd.DataFrame(X)
        out = np.asarray(self.global_.predict(X[self.feature_cols_]), dtype=float)
        horizons = X[self.horizon_col].to_numpy()
        for h, m in self.models_.items():
            mask = horizons == h
            if mask.any():
                out[mask] = m.predict(X.loc[mask, self.feature_cols_])
        return out


def make_per_horizon_lgbm(params: dict | None = None, **kwargs) -> PerHorizonRegressor:
    """Convenience constructor."""
    return PerHorizonRegressor(params=params, **kwargs)
