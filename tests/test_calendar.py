"""Tests for calendar features (no network)."""
import datetime as dt

import numpy as np
import pandas as pd

from energyfc.features.calendar import calendar_features, easter_sunday, pt_holidays


def test_easter_known_dates():
    assert easter_sunday(2023) == dt.date(2023, 4, 9)
    assert easter_sunday(2024) == dt.date(2024, 3, 31)
    assert easter_sunday(2025) == dt.date(2025, 4, 20)


def test_pt_holidays_contains_fixed_and_movable():
    h = pt_holidays(2025)
    assert dt.date(2025, 12, 25) in h          # Natal
    assert dt.date(2025, 4, 25) in h           # Dia da Liberdade
    assert (easter_sunday(2025) - dt.timedelta(days=2)) in h  # Sexta-feira Santa


def test_calendar_features_shape_and_bounds():
    idx = pd.date_range("2025-01-01", periods=48, freq="1h")
    df = calendar_features(idx)
    assert df["is_holiday"].iloc[0] == 1       # 1 Jan
    assert set(df["is_weekend"].unique()) <= {0, 1}
    for c in ["sin_hour", "cos_hour", "sin_doy", "cos_doy"]:
        assert df[c].abs().max() <= 1.0 + 1e-9
    # 2025-01-04 is a Saturday
    sat = df.loc[df.index.normalize() == pd.Timestamp("2025-01-04")]
    assert (sat["is_weekend"] == 1).all()
