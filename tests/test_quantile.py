"""Tests for probabilistic forecasting (no network)."""
import numpy as np
import pandas as pd

from energyfc.backtest.probabilistic import run_quantile_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.features.build import build_design_matrix, feature_columns
from energyfc.models import (
    ConformalizedQuantileRegressor,
    PerHorizonQuantileRegressor,
)

_FAST = dict(n_estimators=60, num_leaves=15, learning_rate=0.1)


def _synthetic(periods_days=120, seed=0, noise=80.0):
    idx = pd.date_range("2024-01-01", periods=24 * periods_days, freq="1h")
    rng = np.random.default_rng(seed)
    temp = 12 + 10 * np.sin(2 * np.pi * idx.dayofyear / 365.25) + rng.normal(0, 3, len(idx))
    shape = 400 * np.sin(2 * np.pi * idx.hour / 24)
    target = pd.Series(
        5000 + shape + 60 * temp + rng.normal(0, noise, len(idx)),
        index=idx, name="load_mw",
    )
    weather = pd.DataFrame({"temperature_2m": temp}, index=idx)
    return build_design_matrix(target, weather)


def _splits(frame):
    return walk_forward_splits(frame.index, initial_train_days=60, test_days=20, gap_days=2)


def test_quantiles_do_not_cross():
    frame = _synthetic(periods_days=40)
    model = PerHorizonQuantileRegressor(
        quantiles=(0.1, 0.5, 0.9), params=_FAST, min_rows=10_000  # global path
    )
    cols = feature_columns(frame) + ["horizon"]
    train = frame.iloc[: len(frame) // 2]
    model.fit(train[cols], train["y"])
    q = model.predict_quantiles(frame.iloc[len(frame) // 2 :][cols])
    assert (q[0.1] <= q[0.5] + 1e-9).all()
    assert (q[0.5] <= q[0.9] + 1e-9).all()


def test_raw_quantile_coverage_approx_nominal():
    frame = _synthetic()
    splits = _splits(frame)
    assert len(splits) >= 1
    model = PerHorizonQuantileRegressor(
        quantiles=(0.1, 0.5, 0.9), params=_FAST, min_rows=10_000
    )
    res = run_quantile_backtest(
        frame, splits, model, lo=0.1, hi=0.9, feature_cols=feature_columns(frame) + ["horizon"]
    )
    cov = res["metrics"]["empirical_coverage"]
    assert 0.6 <= cov <= 0.95           # ~0.80 nominal, tolerant band
    assert res["metrics"]["mean_interval_width"] > 0
    assert not res["interval_tests"].empty


def test_cqr_calibrates_interval():
    frame = _synthetic()
    splits = _splits(frame)
    model = ConformalizedQuantileRegressor(
        lo=0.1, hi=0.9, params=_FAST, min_rows=10_000, cal_fraction=0.3
    )
    res = run_quantile_backtest(
        frame, splits, model, lo=0.1, hi=0.9, feature_cols=feature_columns(frame) + ["horizon"]
    )
    cov = res["metrics"]["empirical_coverage"]
    assert 0.70 <= cov <= 0.95          # CQR targets the 0.80 nominal level
