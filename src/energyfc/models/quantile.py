"""Probabilistic forecasting — quantile LightGBM and conformal calibration.

Two standard, composable pieces:

  * PerHorizonQuantileRegressor — one LightGBM (objective='quantile') per
    (quantile, horizon), reusing the tested per-horizon machinery. Predictions
    are sorted row-wise so quantiles never cross (Chernozhukov rearrangement).

  * ConformalizedQuantileRegressor — split CQR (Romano et al. 2019) around the
    quantile model. It holds out the most recent slice of the training window
    as a calibration set and inflates/shrinks the central interval to hit the
    target coverage with a finite-sample guarantee. This is what turns
    "approximately calibrated" quantile output into intervals that pass the
    Kupiec / Christoffersen tests in evaluate.interval_tests.

Both expose ``predict_quantiles(X) -> DataFrame`` (columns = quantile levels) so
backtest.probabilistic can score either one the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from energyfc.models.lgbm import PerHorizonRegressor


class PerHorizonQuantileRegressor:
    """Per-(quantile, horizon) LightGBM with non-crossing predictions."""

    def __init__(
        self,
        quantiles=(0.1, 0.5, 0.9),
        horizon_col: str = "horizon",
        params: dict | None = None,
        min_rows: int = 100,
    ):
        self.quantiles = sorted(quantiles)
        self.horizon_col = horizon_col
        self.params = params or {}
        self.min_rows = min_rows

    def fit(self, X, y) -> "PerHorizonQuantileRegressor":
        self.models_ = {}
        for q in self.quantiles:
            p = {**self.params, "objective": "quantile", "alpha": q}
            m = PerHorizonRegressor(
                horizon_col=self.horizon_col, params=p, min_rows=self.min_rows
            )
            self.models_[q] = m.fit(X, y)
        return self

    def predict_quantiles(self, X) -> pd.DataFrame:
        X = pd.DataFrame(X)
        cols = {q: self.models_[q].predict(X) for q in self.quantiles}
        out = pd.DataFrame(cols, index=X.index)
        # enforce non-crossing: sort values ascending across quantile columns
        out.loc[:, :] = np.sort(out.to_numpy(), axis=1)
        return out


class ConformalizedQuantileRegressor:
    """Split CQR around a per-horizon quantile model, for one central interval."""

    def __init__(
        self,
        lo: float = 0.1,
        hi: float = 0.9,
        horizon_col: str = "horizon",
        params: dict | None = None,
        min_rows: int = 100,
        cal_fraction: float = 0.3,
    ):
        self.lo, self.hi = lo, hi
        self.cal_fraction = cal_fraction
        self.base = PerHorizonQuantileRegressor(
            quantiles=(lo, 0.5, hi),
            horizon_col=horizon_col,
            params=params,
            min_rows=min_rows,
        )

    def fit(self, X, y) -> "ConformalizedQuantileRegressor":
        X = pd.DataFrame(X)
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        # time-ordered split: most recent slice is the calibration set
        k = max(1, int(len(X) * (1 - self.cal_fraction)))
        X_fit, y_fit = X.iloc[:k], y.iloc[:k]
        X_cal, y_cal = X.iloc[k:], y.iloc[k:]

        self.base.fit(X_fit, y_fit)
        pred = self.base.predict_quantiles(X_cal)
        lo_hat = pred[self.lo].to_numpy()
        hi_hat = pred[self.hi].to_numpy()
        yv = y_cal.to_numpy()

        # CQR conformity score: how far outside the band each point falls
        scores = np.maximum(lo_hat - yv, yv - hi_hat)
        nca = scores.size
        if nca == 0:
            self.q_adjust_ = 0.0
        else:
            target = 1.0 - (self.hi - self.lo)         # = alpha
            level = min(1.0, np.ceil((nca + 1) * (1 - target)) / nca)
            self.q_adjust_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_quantiles(self, X) -> pd.DataFrame:
        pred = self.base.predict_quantiles(X)
        out = pd.DataFrame(index=pred.index)
        out[self.lo] = pred[self.lo] - self.q_adjust_
        out[0.5] = pred[0.5]
        out[self.hi] = pred[self.hi] + self.q_adjust_
        return out
