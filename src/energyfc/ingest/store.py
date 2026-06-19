"""Tiny parquet storage layer for the raw zone.

Kept deliberately simple for Week 1: one file per series/frame under
``data/raw``. ``data/`` is git-ignored now and will be put under DVC in Week 5,
at which point this is the natural seam to add content hashing.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def _ensure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_series(series: pd.Series, path: Path) -> Path:
    _ensure(path)
    series.to_frame().to_parquet(path)
    return path


def write_frame(df: pd.DataFrame, path: Path) -> Path:
    _ensure(path)
    df.to_parquet(path)
    return path


def read_frame(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path)
