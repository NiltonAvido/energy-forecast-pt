"""Tests for walk-forward splits and the backtest runner (no network)."""
import numpy as np
import pandas as pd

from energyfc.backtest.runner import SEASONAL_NAIVE_COL, run_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.features.build import build_design_matrix, feature_columns


def test_walk_forward_ordering_and_embargo():
    idx = pd.date_range("2024-01-01", periods=24 * 200, freq="1h")
    gap = 2
    folds = walk_forward_splits(
        idx, initial_train_days=60, test_days=15, gap_days=gap
    )
    assert len(folds) >= 3
    for train_pos, test_pos in folds:
        tr, te = idx[train_pos], idx[test_pos]
        # train strictly before test, with at least the embargo gap
        assert tr.max() < te.min()
        assert (te.min() - tr.max()) >= pd.Timedelta(days=gap)
        # disjoint
        assert len(set(train_pos) & set(test_pos)) == 0


def _frame():
    idx = pd.date_range("2024-01-01", periods=24 * 120, freq="1h")
    # weekly-seasonal target + noise: d7 is decent but imperfect
    rng = np.random.default_rng(0)
    weekly = 1000 + 300 * np.sin(2 * np.pi * np.arange(len(idx)) / (24 * 7))
    target = pd.Series(weekly + rng.normal(0, 20, len(idx)), index=idx, name="load_mw")
    weather = pd.DataFrame(
        {"temperature_2m": np.cos(np.arange(len(idx)) / 24)}, index=idx
    )
    return build_design_matrix(target, weather)


def test_runner_baseline_and_perfect_model():
    frame = _frame()
    splits = walk_forward_splits(
        frame.index, initial_train_days=40, test_days=10, gap_days=2
    )
    assert len(splits) >= 1
    cols = feature_columns(frame)

    # seasonal-naive baseline == baseline -> zero skill vs itself
    res_base = run_backtest(frame, splits, model=SEASONAL_NAIVE_COL, feature_cols=cols)
    assert np.isclose(res_base["overall"]["skill_vs_seasonal_naive"], 0.0)
    assert not res_base["per_horizon"].empty

    # a perfect (oracle) model -> zero error, skill 1.0
    res_perfect = run_backtest(
        frame, splits, model=lambda X: X["y"].to_numpy(), feature_cols=cols
    )
    assert np.isclose(res_perfect["overall"]["mae"], 0.0)
    assert np.isclose(res_perfect["overall"]["skill_vs_seasonal_naive"], 1.0)
