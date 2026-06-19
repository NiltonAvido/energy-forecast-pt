"""Forecast performance measurement — accuracy *and* value.

Provenance: EM12 (Integrated Portfolio Management - Performance Measurement)
and EM16 (Price Risk Management). A forecast desk does not live on RMSE alone;
it cares about skill versus a trivial benchmark, calibration of the
probabilistic forecast, and the *cost* of being wrong. This module provides:

  accuracy      : mae, rmse, mape_safe
  benchmark     : skill_score (vs seasonal-naive — the discipline metric)
  probabilistic : pinball_loss, coverage
  value         : asymmetric_imbalance_cost (deviations settled long/short)
  reporting     : per_horizon (any metric, grouped by forecast horizon)

All functions take aligned, NaN-free arrays/Series of equal length.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series


def _np(x: ArrayLike) -> np.ndarray:
    return np.asarray(x, dtype=float)


# --- accuracy ------------------------------------------------------------
def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.mean(np.abs(_np(y_true) - _np(y_pred))))


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.sqrt(np.mean((_np(y_true) - _np(y_pred)) ** 2)))


def mape_safe(y_true: ArrayLike, y_pred: ArrayLike, eps: float = 1.0) -> float:
    """MAPE with a floor on the denominator. Power prices/loads can be near
    zero or negative, so plain MAPE explodes; ``eps`` guards it. Use with care
    on series that cross zero (e.g. spreads) — prefer MAE there.
    """
    yt = _np(y_true)
    return float(np.mean(np.abs(yt - _np(y_pred)) / np.maximum(np.abs(yt), eps)))


# --- benchmark / skill ---------------------------------------------------
def skill_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    y_baseline: ArrayLike,
    metric: Callable[[ArrayLike, ArrayLike], float] = rmse,
) -> float:
    """Skill = 1 - metric(model) / metric(baseline).

    Positive means you beat the baseline; <= 0 means you don't, and a model
    that can't beat seasonal-naive is worthless. This is the headline number.
    """
    denom = metric(y_true, y_baseline)
    if denom == 0:
        return float("nan")
    return float(1.0 - metric(y_true, y_pred) / denom)


def seasonal_naive(y: pd.Series, season: int = 24 * 7) -> pd.Series:
    """Seasonal-naive forecast: value from ``season`` steps earlier (default
    one week, hourly). The benchmark every model must beat.
    """
    return y.shift(season)


# --- probabilistic -------------------------------------------------------
def pinball_loss(y_true: ArrayLike, q_pred: ArrayLike, tau: float) -> float:
    """Pinball (quantile) loss for quantile level ``tau`` in (0, 1)."""
    yt, qp = _np(y_true), _np(q_pred)
    diff = yt - qp
    return float(np.mean(np.maximum(tau * diff, (tau - 1.0) * diff)))


def coverage(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Empirical coverage: share of observations inside [lower, upper].
    Compare against the nominal level (e.g. 0.80 for a P10-P90 band).
    """
    yt = _np(y_true)
    inside = (yt >= _np(lower)) & (yt <= _np(upper))
    return float(np.mean(inside))


# --- value ---------------------------------------------------------------
def asymmetric_imbalance_cost(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    price_short: ArrayLike | float,
    price_long: ArrayLike | float,
) -> float:
    """Mean settlement cost of forecast deviations [currency/MWh].

    Imbalance is priced asymmetrically: being short (under-forecast, y_pred <
    y_true) and being long (over-forecast) settle at different prices. With
    deviation d = y_pred - y_true:
        d < 0 (short)  -> cost = -d * price_short
        d > 0 (long)   -> cost =  d * price_long
    Pass real imbalance prices for a true cost, or representative constants for
    a value proxy. This is the metric that turns 'lower RMSE' into 'less money
    lost' — the EM12/EM16 view.
    """
    d = _np(y_pred) - _np(y_true)
    ps = _np(price_short) if not np.isscalar(price_short) else float(price_short)
    pl = _np(price_long) if not np.isscalar(price_long) else float(price_long)
    short_cost = np.where(d < 0, -d * ps, 0.0)
    long_cost = np.where(d > 0, d * pl, 0.0)
    return float(np.mean(short_cost + long_cost))


# --- reporting -----------------------------------------------------------
def per_horizon(
    df: pd.DataFrame,
    metric: Callable[..., float],
    horizon_col: str = "horizon",
    *metric_cols: str,
) -> pd.Series:
    """Apply a metric within each forecast horizon.

    ``df`` must hold the horizon plus the columns the metric needs (e.g.
    'y_true', 'y_pred'). Returns a Series indexed by horizon — the standard
    'skill degrades with lead time' view.
    """
    return df.groupby(horizon_col).apply(
        lambda g: metric(*[g[c] for c in metric_cols]), include_groups=False
    )
