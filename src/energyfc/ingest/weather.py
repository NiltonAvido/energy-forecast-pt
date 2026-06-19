"""Open-Meteo ingestion (the exogenous *features*) — leak-free by design.

Why Previous Runs and not reanalysis or the seamless historical-forecast feed:
for a day-ahead model you may only use weather information that existed at the
day-ahead gate closure (~24h before the valid hour). The Previous Runs API
serves exactly that: ``<var>_previous_day1`` is the value that was forecast 24h
before its valid time, so it is leak-free for a ~day-ahead horizon. ERA5
reanalysis and the hour-0 of the seamless historical-forecast feed are near
ground-truth and would leak. See:
  https://open-meteo.com/en/docs/previous-runs-api

Honest nuance to document in the README: ``previous_day1`` stitches the 00/06/12/18
runs so that *every* hour sits at a 24h lead. That is marginally more optimistic
than a single 00Z run issued before gate closure, but it is a clean, standard,
well-understood leak-free approximation for day-ahead skill. (Confirmed by the
Open-Meteo maintainer for exactly this use case.)

No API key is required for non-commercial use. All endpoints are plain GET +
JSON. If the configured host rejects the ``_previous_dayN`` variables, flip
``openmeteo.base_url`` in the config to the alternative host listed there and
re-run ``scripts/check_weather.py`` — a 2-day smoke test that validates the
columns before any bulk pull.
"""
from __future__ import annotations

import time

import pandas as pd
import requests

from energyfc.config import Config, Site

_TIMEOUT = 60
_RETRIES = 4


def _previous_day_names(base_vars: list[str], previous_day: int) -> list[str]:
    return [f"{v}_previous_day{previous_day}" for v in base_vars]


def _get_json(url: str, params: dict) -> dict:
    last_err: Exception | None = None
    for attempt in range(_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=_TIMEOUT)
            if resp.status_code == 200:
                return resp.json()
            # surface Open-Meteo's own error payload for fast debugging
            try:
                msg = resp.json().get("reason", resp.text[:300])
            except Exception:  # noqa: BLE001
                msg = resp.text[:300]
            raise RuntimeError(f"HTTP {resp.status_code}: {msg}")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(2 ** attempt)  # exponential backoff
    raise RuntimeError(f"Open-Meteo request failed after {_RETRIES} tries: {last_err}")


def fetch_site(cfg: Config, site: Site) -> pd.DataFrame:
    """Hourly leak-free weather for one site as a tz-naive-UTC DataFrame.

    Columns are renamed back to their base variable names (the
    ``_previous_day1`` suffix is dropped) so downstream code is agnostic to the
    leak-free mechanism.
    """
    hourly_vars = _previous_day_names(cfg.weather_vars, cfg.previous_day)
    params = {
        "latitude": site.lat,
        "longitude": site.lon,
        "hourly": ",".join(hourly_vars),
        "start_date": cfg.start,
        "end_date": cfg.end,
        "timezone": "UTC",
    }
    payload = _get_json(cfg.openmeteo_host, params)
    hourly = payload["hourly"]

    df = pd.DataFrame(hourly)
    df["time"] = pd.to_datetime(df["time"])  # already UTC
    df = df.set_index("time").sort_index()

    # strip the _previous_dayN suffix
    suffix = f"_previous_day{cfg.previous_day}"
    df.columns = [c.replace(suffix, "") for c in df.columns]
    return df


def fetch_all_sites(cfg: Config) -> dict[str, pd.DataFrame]:
    return {site.name: fetch_site(cfg, site) for site in cfg.sites}


def capacity_weighted_mean(
    per_site: dict[str, pd.DataFrame], cfg: Config
) -> pd.DataFrame:
    """Collapse per-site weather into a single capacity-weighted feature frame.

    A crude but defensible v1 spatial aggregation. Refine the site weights in
    the config as you learn the real capacity distribution; per-site columns can
    also be kept as separate features later if it helps.
    """
    weights = {s.name: s.weight for s in cfg.sites}
    total = sum(weights.values())

    acc: pd.DataFrame | None = None
    for name, df in per_site.items():
        w = weights[name] / total
        contrib = df * w
        acc = contrib if acc is None else acc.add(contrib, fill_value=0.0)
    assert acc is not None
    return acc
