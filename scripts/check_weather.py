"""5-second smoke test for the Open-Meteo leak-free weather pull.

Run this FIRST, before pull_data.py. It fetches 2 days for the first configured
site and prints the returned columns. If it errors with something like
"cannot initialize ... _previous_day1", your configured host does not serve the
Previous Runs variables — flip openmeteo.base_url in config/config.yaml to the
alternative host noted there, and re-run this.

    python scripts/check_weather.py
"""
from __future__ import annotations

import copy
import sys

from energyfc.config import load_config
from energyfc.ingest import weather


def main() -> int:
    cfg = load_config()
    cfg = copy.deepcopy(cfg)
    # shrink the window to 2 days for a fast check
    cfg.raw["period"]["start"] = "2024-06-01"
    cfg.raw["period"]["end"] = "2024-06-02"

    site = cfg.sites[0]
    print(f"Host: {cfg.openmeteo_host}")
    print(f"Site: {site.name} ({site.lat}, {site.lon})  previous_day={cfg.previous_day}")
    df = weather.fetch_site(cfg, site)
    print(f"\nOK: {df.shape[0]} hourly rows, {df.shape[1]} variables")
    print("Columns:", list(df.columns))
    print(df.head(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
