"""Dashboard data layer — load backtest artifacts, or synthesise a demo.

The training scripts (scripts/run_backtests.py) persist per-target backtest
predictions to ``data/backtests/``. The dashboard reads them here. If they are
absent (e.g. before the real ENTSO-E pull), a synthetic demo is generated so the
app still renders end-to-end. Pure functions only — no Streamlit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGETS = ["load", "solar", "wind", "price"]


def load_backtests(data_dir: Path) -> dict[str, dict[str, pd.DataFrame]]:
    """Load {target: {'point': df, 'quantile': df}} from data/backtests."""
    bt = data_dir / "backtests"
    out: dict[str, dict[str, pd.DataFrame]] = {}
    if not bt.exists():
        return out
    for name in TARGETS:
        entry: dict[str, pd.DataFrame] = {}
        for kind in ("point", "quantile"):
            p = bt / f"{name}_{kind}.parquet"
            if p.exists():
                entry[kind] = pd.read_parquet(p)
        if entry:
            out[name] = entry
    return out


def _synth_target(name: str, periods=24 * 60, seed=0) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2025-04-01", periods=periods, freq="1h")
    rng = np.random.default_rng(seed)
    hour = idx.hour.to_numpy()

    if name == "solar":
        level = np.clip(2000 * np.cos((hour - 13) / 12 * np.pi), 0, None)
        scale = 80 + 0.15 * level
    elif name == "wind":
        level = 1500 + 800 * np.sin(np.arange(periods) / 30)
        scale = 200.0
    elif name == "price":
        level = 70 + 30 * np.sin(2 * np.pi * hour / 24) + 10 * np.sin(np.arange(periods) / 50)
        scale = 12.0
    else:  # load
        level = 5000 + 900 * np.sin(2 * np.pi * hour / 24)
        scale = 120.0

    y_true = level + rng.normal(0, scale, periods)
    horizon = 13 + (hour % 24)  # plausible day-ahead horizons
    # a competent point forecast + a weaker seasonal-naive baseline
    y_pred = level + rng.normal(0, scale * 0.6, periods)
    y_base = np.roll(y_true, 24 * 7)
    # an 80% interval, slightly under-covering (pre-conformal look)
    lower = y_pred - 1.05 * scale
    upper = y_pred + 1.05 * scale

    point = pd.DataFrame(
        {"y_true": y_true, "y_pred": y_pred, "y_baseline": y_base, "horizon": horizon},
        index=idx,
    )
    quant = pd.DataFrame(
        {"y_true": y_true, "lower": lower, "median": y_pred, "upper": upper, "horizon": horizon},
        index=idx,
    )
    return {"point": point, "quantile": quant}


def demo_backtests() -> dict[str, dict[str, pd.DataFrame]]:
    return {name: _synth_target(name, seed=i) for i, name in enumerate(TARGETS)}


def get_backtests(data_dir: Path) -> tuple[dict, bool]:
    """Return (artifacts, is_demo)."""
    real = load_backtests(data_dir)
    if real:
        return real, False
    return demo_backtests(), True
