"""Configuration loading.

Everything that might change between runs (date range, sites, variables, the
Open-Meteo host) lives in ``config/config.yaml`` — never hard-coded. Secrets
(the ENTSO-E token) live in the environment / a local ``.env`` file and are
never committed.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

try:  # optional, but convenient for local dev
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


@dataclass
class Site:
    """A weather grid point, weighted by its share of regional capacity."""

    name: str
    lat: float
    lon: float
    weight: float = 1.0


@dataclass
class Config:
    raw: dict[str, Any]

    # --- convenience accessors -------------------------------------------
    @property
    def country_code(self) -> str:
        return self.raw["entsoe"]["country_code"]

    @property
    def tz(self) -> str:
        return self.raw["entsoe"]["timezone"]

    @property
    def start(self) -> str:
        return self.raw["period"]["start"]

    @property
    def end(self) -> str:
        return self.raw["period"]["end"]

    @property
    def sites(self) -> list[Site]:
        return [Site(**s) for s in self.raw["openmeteo"]["sites"]]

    @property
    def weather_vars(self) -> list[str]:
        return list(self.raw["openmeteo"]["variables"])

    @property
    def openmeteo_host(self) -> str:
        return self.raw["openmeteo"]["base_url"]

    @property
    def previous_day(self) -> int:
        return int(self.raw["openmeteo"]["previous_day"])

    @property
    def data_dir(self) -> Path:
        return REPO_ROOT / self.raw["paths"]["data_dir"]

    @property
    def entsoe_token(self) -> str:
        token = os.getenv("ENTSOE_API_TOKEN", "")
        if not token:
            raise RuntimeError(
                "ENTSOE_API_TOKEN is not set. Request a token from "
                "transparency@entsoe.eu (subject: 'RESTful API access'), then "
                "put it in a local .env file as ENTSOE_API_TOKEN=... "
                "(see .env.example)."
            )
        return token


def load_config(path: str | Path = DEFAULT_CONFIG_PATH) -> Config:
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Config(raw=raw)
