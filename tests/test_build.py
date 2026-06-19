"""Tests for the design-matrix assembler (no network).

The headline test asserts the leak-free invariant at the matrix level: every
target-lag feature derives from a timestamp observable at the forecast origin.
"""
import numpy as np
import pandas as pd

from energyfc.features.build import build_design_matrix, feature_columns


def _synthetic(periods_days=40):
    idx = pd.date_range("2024-03-01", periods=24 * periods_days, freq="1h")
    base = idx[0]
    # target value == hours since base, so each value identifies its timestamp
    target = pd.Series(
        np.arange(len(idx), dtype=float), index=idx, name="load_mw"
    )
    weather = pd.DataFrame(
        {
            "temperature_2m": np.sin(np.arange(len(idx)) / 24),
            "shortwave_radiation": np.clip(
                500 * np.cos((idx.hour - 12) / 12 * np.pi), 0, None
            ),
        },
        index=idx,
    )
    return target, weather, base


def test_design_matrix_builds_with_expected_columns():
    target, weather, _ = _synthetic()
    frame = build_design_matrix(target, weather, latitude=40.0)
    for col in [
        "y", "forecast_origin", "horizon", "temperature_2m",
        "hour", "is_holiday", "target_last_known",
        "lag_same_hour_d1", "lag_same_hour_d7", "clearness_index",
    ]:
        assert col in frame.columns
    assert "y" not in feature_columns(frame)
    # day-ahead horizons sit roughly 13..37h out
    assert frame["horizon"].between(10, 40).all()


def test_no_lag_feature_leaks_future():
    target, weather, base = _synthetic()
    lag = pd.Timedelta(hours=1)
    frame = build_design_matrix(
        target, weather, gate_hour_utc=11, publication_lag=lag
    )

    origins = pd.DatetimeIndex(frame["forecast_origin"])
    cutoff = origins - lag

    for col in ["target_last_known", "lag_same_hour_d1", "lag_same_hour_d7"]:
        vals = frame[col].to_numpy()
        # recover each feature's source timestamp from the value-encoding
        src_ts = base + pd.to_timedelta(vals, unit="h")
        assert (src_ts <= cutoff).all(), f"{col} leaks future information"
