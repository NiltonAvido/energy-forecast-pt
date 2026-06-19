"""Pull all raw data for the configured window and write it to data/raw.

Usage:
    python scripts/pull_data.py

Requires ENTSOE_API_TOKEN in the environment / .env. Open-Meteo needs no key.
This is the Week-1 deliverable: a clean, reproducible raw dataset.
"""
from __future__ import annotations

import sys

import pandas as pd

from energyfc.config import load_config
from energyfc.ingest import entsoe, store, weather


def main() -> int:
    cfg = load_config()
    data_dir = cfg.data_dir
    print(f"Window: {cfg.start} -> {cfg.end}  zone={cfg.country_code}")

    # --- targets (ENTSO-E) ----------------------------------------------
    print("Fetching ENTSO-E targets ...")
    targets = entsoe.fetch_all_targets(cfg)
    for name, series in targets.items():
        path = data_dir / "raw" / f"target_{name}.parquet"
        store.write_series(series, path)
        print(f"  {name:6s} {len(series):6d} rows  -> {path.relative_to(data_dir.parent)}")

    # --- day-ahead forecasts (leak-free inputs for the price model) -----
    print("Fetching ENTSO-E day-ahead forecasts (load, wind, solar) ...")
    try:
        fc = {"load": entsoe.fetch_load_forecast(cfg)}
        fc.update(entsoe.fetch_wind_solar_forecast(cfg))
        for name, series in fc.items():
            if series is None or series.empty:
                continue
            path = data_dir / "raw" / f"forecast_{name}.parquet"
            store.write_series(series, path)
            print(f"  {name:6s} fc {len(series):6d} rows -> {path.relative_to(data_dir.parent)}")
    except Exception as exc:  # noqa: BLE001 - forecasts optional / zone-dependent
        print(f"  [warn] forecasts unavailable: {exc}")

    # --- features (Open-Meteo, leak-free) -------------------------------
    print("Fetching Open-Meteo weather (previous_day%d, leak-free) ..." % cfg.previous_day)
    per_site = weather.fetch_all_sites(cfg)
    agg = weather.capacity_weighted_mean(per_site, cfg)
    wpath = data_dir / "raw" / "weather_agg.parquet"
    store.write_frame(agg, wpath)
    print(f"  weather {len(agg):6d} rows x {agg.shape[1]} vars -> {wpath.relative_to(data_dir.parent)}")

    # --- quick sanity snapshot ------------------------------------------
    panel = pd.concat([*targets.values(), agg], axis=1)
    print("\nAligned panel head:")
    print(panel.head(3).to_string())
    print(f"\nRows with all targets present: {panel[list(targets)].dropna().shape[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
