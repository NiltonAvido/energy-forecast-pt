"""Walk-forward backtest runner.

Runs a model across the walk-forward folds and collects out-of-sample
predictions, then reports per-horizon MAE/RMSE and skill versus the seasonal-
naive benchmark. The model can be:

  * a string  -> a "column baseline": predict equals that feature column
                 (e.g. 'lag_same_hour_d7' == seasonal-naive one week back);
  * a callable -> fn(X_test_df) -> array;
  * an object  -> sklearn-style .fit(X, y) then .predict(X).

This is the seam Week 3's LightGBM drops into unchanged.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from energyfc.evaluate.metrics import mae, per_horizon, rmse, skill_score

# the seasonal-naive feature: same hour, one week earlier
SEASONAL_NAIVE_COL = "lag_same_hour_d7"


def _predict(model: Any, X: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
    if isinstance(model, str):
        return X[model].to_numpy()
    if callable(model) and not hasattr(model, "predict"):
        return np.asarray(model(X))
    model.fit  # sklearn-style; fit happens in run_backtest
    return np.asarray(model.predict(X[feature_cols]))


def run_backtest(
    frame: pd.DataFrame,
    splits: list[tuple[np.ndarray, np.ndarray]],
    model: Any = SEASONAL_NAIVE_COL,
    feature_cols: list[str] | None = None,
    target_col: str = "y",
    horizon_col: str = "horizon",
    baseline_col: str = SEASONAL_NAIVE_COL,
) -> dict:
    """Run walk-forward and return predictions + per-horizon metrics."""
    if feature_cols is None:
        feature_cols = [
            c for c in frame.columns if c not in (target_col, "forecast_origin", horizon_col)
        ]

    preds: list[pd.DataFrame] = []
    for train_pos, test_pos in splits:
        train = frame.iloc[train_pos]
        test = frame.iloc[test_pos]

        # fit once per fold for sklearn-style models
        if not isinstance(model, str) and hasattr(model, "fit"):
            model.fit(train[feature_cols], train[target_col])

        y_hat = _predict(model, test, feature_cols)
        preds.append(
            pd.DataFrame(
                {
                    "y_true": test[target_col].to_numpy(),
                    "y_pred": y_hat,
                    "y_baseline": test[baseline_col].to_numpy(),
                    horizon_col: test[horizon_col].to_numpy(),
                },
                index=test.index,
            )
        )

    out = pd.concat(preds).dropna(subset=["y_true", "y_pred", "y_baseline"])

    overall = {
        "mae": mae(out["y_true"], out["y_pred"]),
        "rmse": rmse(out["y_true"], out["y_pred"]),
        "skill_vs_seasonal_naive": skill_score(
            out["y_true"], out["y_pred"], out["y_baseline"], metric=rmse
        ),
        "n": int(len(out)),
    }
    mae_h = per_horizon(out, mae, horizon_col, "y_true", "y_pred")
    rmse_h = per_horizon(out, rmse, horizon_col, "y_true", "y_pred")
    per_h = pd.DataFrame({"mae": mae_h, "rmse": rmse_h})

    return {"predictions": out, "overall": overall, "per_horizon": per_h}
