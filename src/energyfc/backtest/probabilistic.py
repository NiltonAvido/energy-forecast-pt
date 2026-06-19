"""Walk-forward backtest for probabilistic (interval) forecasts.

Runs a model exposing ``fit(X, y)`` and ``predict_quantiles(X) -> DataFrame``
(quantile-level columns) across the same folds as the point runner, then scores
the central [lo, hi] interval with the existing evaluation tools: empirical
coverage, pinball loss at each edge, interval width, and the formal
Kupiec / Christoffersen calibration tests.
"""
from __future__ import annotations

from typing import Any

import pandas as pd

from energyfc.evaluate.interval_tests import backtest_interval
from energyfc.evaluate.metrics import coverage, mae, pinball_loss


def run_quantile_backtest(
    frame: pd.DataFrame,
    splits: list[tuple],
    model: Any,
    lo: float = 0.1,
    hi: float = 0.9,
    feature_cols: list[str] | None = None,
    target_col: str = "y",
    horizon_col: str = "horizon",
) -> dict:
    """Run walk-forward and score the central [lo, hi] prediction interval."""
    if feature_cols is None:
        feature_cols = [
            c for c in frame.columns if c not in (target_col, "forecast_origin", horizon_col)
        ]

    rows: list[pd.DataFrame] = []
    for train_pos, test_pos in splits:
        train = frame.iloc[train_pos]
        test = frame.iloc[test_pos]

        model.fit(train[feature_cols], train[target_col])
        q = model.predict_quantiles(test[feature_cols])

        df = pd.DataFrame(
            {
                "y_true": test[target_col].to_numpy(),
                "lower": q[lo].to_numpy(),
                "upper": q[hi].to_numpy(),
                horizon_col: test[horizon_col].to_numpy(),
            },
            index=test.index,
        )
        if 0.5 in q.columns:
            df["median"] = q[0.5].to_numpy()
        rows.append(df)

    out = pd.concat(rows).dropna(subset=["y_true", "lower", "upper"])
    nominal = hi - lo

    metrics = {
        "nominal_coverage": nominal,
        "empirical_coverage": coverage(out["y_true"], out["lower"], out["upper"]),
        "pinball_lo": pinball_loss(out["y_true"], out["lower"], lo),
        "pinball_hi": pinball_loss(out["y_true"], out["upper"], hi),
        "mean_interval_width": float((out["upper"] - out["lower"]).mean()),
        "n": int(len(out)),
    }
    if "median" in out.columns:
        metrics["median_mae"] = mae(out["y_true"], out["median"])

    tests = backtest_interval(out["y_true"], out["lower"], out["upper"], nominal)
    return {"predictions": out, "metrics": metrics, "interval_tests": tests}
