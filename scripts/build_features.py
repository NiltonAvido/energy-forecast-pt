"""Build features and run the seasonal-naive walk-forward backtest.

Turns the raw parquet from pull_data.py into model-ready design matrices, runs
the seasonal-naive benchmark across walk-forward folds (so the repo *produces
forecasts and a score*, not just the machinery), and saves the features.

Usage:
    python scripts/pull_data.py        # first, to populate data/raw
    python scripts/build_features.py

Week 3 swaps the seasonal-naive baseline for LightGBM via the same runner.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from energyfc.backtest.runner import run_backtest
from energyfc.backtest.splits import walk_forward_splits
from energyfc.config import load_config
from energyfc.features.build import build_design_matrix, feature_columns
from energyfc.ingest import store

TARGETS = ["load", "solar", "wind", "price"]


def _read_series(path) -> pd.Series:
    df = store.read_frame(path)
    return df.iloc[:, 0]


def main() -> int:
    cfg = load_config()
    raw = cfg.data_dir / "raw"
    feat_dir = cfg.data_dir / "features"

    weather_path = raw / "weather_agg.parquet"
    if not weather_path.exists():
        print("Missing data/raw/weather_agg.parquet — run scripts/pull_data.py first.")
        return 1
    weather = store.read_frame(weather_path)

    # capacity-weighted latitude (mainly for the solar clearness index)
    lat = float(np.average([s.lat for s in cfg.sites], weights=[s.weight for s in cfg.sites]))

    # day-ahead forecasts -> residual-load components for the price model
    components: dict = {}
    for comp, fname in [("load", "forecast_load"), ("wind", "forecast_wind"), ("solar", "forecast_solar")]:
        fpath = raw / f"{fname}.parquet"
        if fpath.exists():
            components[comp] = _read_series(fpath)
    have_fundamentals = {"load", "wind", "solar"} <= set(components)
    if have_fundamentals:
        print("  (price model will use residual-load from day-ahead forecasts)")

    for name in TARGETS:
        tpath = raw / f"target_{name}.parquet"
        if not tpath.exists():
            print(f"  [skip] {name}: {tpath} not found")
            continue

        target = _read_series(tpath)
        frame = build_design_matrix(
            target,
            weather,
            latitude=lat,
            is_price=(name == "price"),
            components=components if (name == "price" and have_fundamentals) else None,
        )
        feat_dir.mkdir(parents=True, exist_ok=True)
        out_path = feat_dir / f"{name}.parquet"
        frame.to_parquet(out_path)

        splits = walk_forward_splits(
            frame.index, initial_train_days=180, test_days=30, gap_days=2
        )
        if not splits:
            print(f"  {name}: not enough history for a backtest ({len(frame)} rows)")
            continue

        res = run_backtest(frame, splits, feature_cols=feature_columns(frame))
        o = res["overall"]
        print(
            f"  {name:6s} rows={len(frame):6d} folds={len(splits):2d} "
            f"| seasonal-naive MAE={o['mae']:.2f} RMSE={o['rmse']:.2f}"
        )

    print("\nFeatures saved to data/features/. Seasonal-naive is the benchmark to beat in Week 3.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
