"""Probabilistic forecasts: raw quantile LightGBM vs conformalized (CQR).

For each target, runs both models through the walk-forward probabilistic
backtest and prints the central 80% interval's empirical coverage and whether
it passes the Kupiec / Christoffersen calibration tests. CQR should pull
coverage toward the 80% nominal and stop the tests rejecting.

Usage:
    python scripts/build_features.py
    python scripts/train_quantiles.py
"""
from __future__ import annotations

import sys

import pandas as pd

from energyfc.backtest.probabilistic import run_quantile_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.config import load_config
from energyfc.features.build import feature_columns
from energyfc.models import ConformalizedQuantileRegressor, PerHorizonQuantileRegressor

TARGETS = ["load", "solar", "wind", "price"]
LO, HI = 0.1, 0.9


def _verdict(tests: pd.DataFrame) -> str:
    cc = tests.loc["christoffersen_cc", "reject_95"]
    return "FAIL (rejected)" if cc else "ok"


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
        splits = walk_forward_splits(frame.index, initial_train_days=180, test_days=30, gap_days=2)
        if not splits:
            print(f"  {name}: not enough history")
            continue
        cols = feature_columns(frame) + ["horizon"]

        raw = run_quantile_backtest(
            frame, splits,
            PerHorizonQuantileRegressor(quantiles=(LO, 0.5, HI), min_rows=200),
            lo=LO, hi=HI, feature_cols=cols,
        )
        cqr = run_quantile_backtest(
            frame, splits,
            ConformalizedQuantileRegressor(lo=LO, hi=HI, min_rows=200),
            lo=LO, hi=HI, feature_cols=cols,
        )
        print(f"  {name}: nominal coverage = {HI - LO:.0%}")
        print(
            f"    raw quantile : coverage={raw['metrics']['empirical_coverage']:.1%} "
            f"width={raw['metrics']['mean_interval_width']:.1f}  calibration: {_verdict(raw['interval_tests'])}"
        )
        print(
            f"    conformalized: coverage={cqr['metrics']['empirical_coverage']:.1%} "
            f"width={cqr['metrics']['mean_interval_width']:.1f}  calibration: {_verdict(cqr['interval_tests'])}"
        )

    print("\nCQR should bring coverage to ~nominal and stop the calibration tests rejecting.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
