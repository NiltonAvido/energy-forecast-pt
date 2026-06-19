"""Tests for the per-horizon LightGBM model (no network).

Headline test: with a learnable signal, the model achieves positive skill over
the seasonal-naive benchmark through the same walk-forward runner.
"""
import numpy as np
import pandas as pd

from energyfc.backtest.runner import run_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.features.build import build_design_matrix, feature_columns
from energyfc.models import PerHorizonRegressor

_FAST = dict(n_estimators=80, num_leaves=31, learning_rate=0.08)


def _learnable_load(periods_days=150, seed=0):
    idx = pd.date_range("2024-01-01", periods=24 * periods_days, freq="1h")
    rng = np.random.default_rng(seed)
    # day-to-day varying temperature so last week's value (d7) is stale
    daily_temp = 12 + 10 * np.sin(2 * np.pi * idx.dayofyear / 365.25)
    temp = np.repeat(daily_temp.to_numpy()[:: 24][: periods_days], 24)[: len(idx)]
    temp = temp + rng.normal(0, 3, len(idx))
    shape = 400 * np.sin(2 * np.pi * idx.hour / 24)          # daily shape
    target = pd.Series(
        5000 + shape + 60 * temp + rng.normal(0, 60, len(idx)),
        index=idx, name="load_mw",
    )
    weather = pd.DataFrame({"temperature_2m": temp}, index=idx)
    return target, weather


def test_per_horizon_lgbm_beats_seasonal_naive():
    target, weather = _learnable_load()
    frame = build_design_matrix(target, weather)
    splits = walk_forward_splits(
        frame.index, initial_train_days=60, test_days=20, gap_days=2
    )
    assert len(splits) >= 1

    cols = feature_columns(frame) + ["horizon"]
    model = PerHorizonRegressor(params=_FAST, min_rows=50)
    res = run_backtest(frame, splits, model=model, feature_cols=cols)

    assert res["overall"]["skill_vs_seasonal_naive"] > 0.1
    assert res["overall"]["mae"] > 0.0


def test_residual_load_enters_price_matrix():
    idx = pd.date_range("2024-01-01", periods=24 * 40, freq="1h")
    rng = np.random.default_rng(1)
    price = pd.Series(50 + rng.normal(0, 10, len(idx)), index=idx, name="price_eur_mwh")
    weather = pd.DataFrame({"temperature_2m": np.zeros(len(idx))}, index=idx)
    load = pd.Series(5000.0, index=idx)
    wind = pd.Series(1000.0, index=idx)
    solar = pd.Series(500.0, index=idx)

    frame = build_design_matrix(
        price, weather, is_price=True,
        components={"load": load, "wind": wind, "solar": solar},
    )
    assert "residual_load_mw" in frame.columns
    # 5000 - 1000 - 500 = 3500 everywhere
    assert np.allclose(frame["residual_load_mw"].dropna(), 3500.0)
    assert "neg_price_share_d1" in frame.columns
