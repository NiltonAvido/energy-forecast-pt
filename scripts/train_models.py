"""Train per-horizon LightGBM and report skill vs seasonal-naive.

Loads the design matrices from build_features.py, runs the per-horizon
LightGBM through the same walk-forward runner that produced the baseline, and
prints the skill score (positive = beating seasonal-naive).

Usage:
    python scripts/build_features.py   # writes data/features/*.parquet
    python scripts/train_models.py
"""
from __future__ import annotations

import sys

import pandas as pd

from energyfc.backtest.runner import run_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.config import load_config
from energyfc.features.build import feature_columns
from energyfc.models import PerHorizonRegressor

TARGETS = ["load", "solar", "wind", "price"]


def main() -> int:
    cfg = load_config()
    feat_dir = cfg.data_dir / "features"
    if not feat_dir.exists():
        print("No data/features — run scripts/build_features.py first.")
        return 1

    for name in TARGETS:
        fpath = feat_dir / f"{name}.parquet"
        if not fpath.exists():
            print(f"  [skip] {name}: {fpath} not found")
            continue

        frame = pd.read_parquet(fpath)
        splits = walk_forward_splits(
            frame.index, initial_train_days=180, test_days=30, gap_days=2
        )
        if not splits:
            print(f"  {name}: not enough history for a backtest")
            continue

        # the model sees 'horizon' (to route) plus all features
        cols = feature_columns(frame) + ["horizon"]
        model = PerHorizonRegressor(min_rows=200)
        res = run_backtest(frame, splits, model=model, feature_cols=cols)
        o = res["overall"]
        print(
            f"  {name:6s} folds={len(splits):2d} "
            f"| LGBM MAE={o['mae']:.2f} RMSE={o['rmse']:.2f} "
            f"| skill vs seasonal-naive = {o['skill_vs_seasonal_naive']:+.1%}"
        )

    print("\nPositive skill means LightGBM beats the seasonal-naive benchmark.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
