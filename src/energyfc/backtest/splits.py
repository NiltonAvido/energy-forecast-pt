"""Walk-forward splitting — time-ordered backtest folds.

Expanding (or rolling) train windows, each followed by an embargo gap and then
a test window. The gap must be at least the forecast horizon so a training row
never depends on data that postdates a test row's origin. Returns integer
positions into the frame for sklearn-style use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def walk_forward_splits(
    index: pd.DatetimeIndex,
    initial_train_days: int = 365,
    test_days: int = 30,
    step_days: int | None = None,
    gap_days: int = 2,
    expanding: bool = True,
    rolling_train_days: int | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Yield (train_positions, test_positions) folds.

    Parameters
    ----------
    initial_train_days
        Length of the first training window.
    test_days
        Length of each test window.
    step_days
        Advance between folds (defaults to ``test_days`` -> non-overlapping).
    gap_days
        Embargo between train end and test start (>= max horizon, ~2 days for
        day-ahead).
    expanding
        Expanding train window if True; otherwise rolling of
        ``rolling_train_days`` (defaults to ``initial_train_days``).
    """
    idx = pd.DatetimeIndex(index)
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    order = np.argsort(idx.values)
    idx_sorted = idx[order]

    t0 = idx_sorted.min()
    tmax = idx_sorted.max()
    step = step_days or test_days
    roll = rolling_train_days or initial_train_days

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    test_start = t0 + pd.Timedelta(days=initial_train_days + gap_days)

    while test_start < tmax:
        test_end = test_start + pd.Timedelta(days=test_days)
        train_end = test_start - pd.Timedelta(days=gap_days)
        train_start = t0 if expanding else test_start - pd.Timedelta(
            days=roll + gap_days
        )

        train_mask = (idx_sorted >= train_start) & (idx_sorted < train_end)
        test_mask = (idx_sorted >= test_start) & (idx_sorted < test_end)

        if train_mask.any() and test_mask.any():
            # map back to original (unsorted) positions
            folds.append((order[train_mask], order[test_mask]))

        test_start = test_start + pd.Timedelta(days=step)

    return folds
