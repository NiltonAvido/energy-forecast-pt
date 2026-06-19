"""Run backtests and persist predictions for the dashboard.

For each target: a point backtest (per-horizon LightGBM vs seasonal-naive) and
a probabilistic backtest (conformalized quantiles). Saves the out-of-sample
prediction frames to data/backtests/ so the Streamlit app shows real results.

Usage:
    python scripts/build_features.py
    python scripts/run_backtests.py
    streamlit run src/energyfc/dashboard/app.py
"""
from __future__ import annotations

import sys

import pandas as pd

from energyfc.backtest.probabilistic import run_quantile_backtest
from energyfc.backtest.runner import run_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.config import load_config
from energyfc.features.build import feature_columns
from energyfc.models import ConformalizedQuantileRegressor, PerHorizonRegressor

TARGETS = ["load", "solar", "wind", "price"]
LO, HI = 0.1, 0.9


def main() -> int:
    cfg = load_config()
    feat_dir = cfg.data_dir / "features"
    out_dir = cfg.data_dir / "backtests"
    if not feat_dir.exists():
        print("No data/features — run scripts/build_features.py first.")
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    for name in TARGETS:
        fpath = feat_dir / f"{name}.parquet"
        if not fpath.exists():
            print(f"  [skip] {name}")
            continue
        frame = pd.read_parquet(fpath)
        splits = walk_forward_splits(frame.index, initial_train_days=180, test_days=30, gap_days=2)
        if not splits:
            print(f"  {name}: not enough history")
            continue
        cols = feature_columns(frame) + ["horizon"]

        point = run_backtest(frame, splits, model=PerHorizonRegressor(min_rows=200), feature_cols=cols)
        point["predictions"].to_parquet(out_dir / f"{name}_point.parquet")

        quant = run_quantile_backtest(
            frame, splits, ConformalizedQuantileRegressor(lo=LO, hi=HI, min_rows=200),
            lo=LO, hi=HI, feature_cols=cols,
        )
        quant["predictions"].to_parquet(out_dir / f"{name}_quantile.parquet")

        print(
            f"  {name:6s} skill={point['overall']['skill_vs_seasonal_naive']:+.1%} "
            f"coverage={quant['metrics']['empirical_coverage']:.1%} -> saved"
        )

    print(f"\nSaved to {out_dir}. Launch: streamlit run src/energyfc/dashboard/app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
