"""Calendar features — deterministic, always leak-free.

Hour/day/month/weekend, Portuguese national holidays (incl. Easter-based
movable ones, which materially shift demand), and Fourier harmonics for the
daily/weekly/yearly cycles (smooth seasonality that both linear models and GBMs
exploit). No external 'holidays' dependency — kept self-contained.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np
import pandas as pd


def easter_sunday(year: int) -> _dt.date:
    """Gregorian Easter (Anonymous/Meeus algorithm)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month = (h + ell - 7 * m + 114) // 31
    day = ((h + ell - 7 * m + 114) % 31) + 1
    return _dt.date(year, month, day)


def pt_holidays(year: int) -> set[_dt.date]:
    """Portuguese national public holidays for ``year`` (plus Carnival, which
    is not official nationwide but strongly affects load)."""
    easter = easter_sunday(year)
    fixed = [
        (1, 1), (4, 25), (5, 1), (6, 10), (8, 15),
        (10, 5), (11, 1), (12, 1), (12, 8), (12, 25),
    ]
    days = {_dt.date(year, mo, dy) for mo, dy in fixed}
    days |= {
        easter - _dt.timedelta(days=47),  # Carnaval
        easter - _dt.timedelta(days=2),   # Sexta-feira Santa
        easter,                            # Páscoa
        easter + _dt.timedelta(days=60),  # Corpo de Deus
    }
    return days


def _holiday_mask(index: pd.DatetimeIndex) -> np.ndarray:
    years = range(index.year.min(), index.year.max() + 1)
    all_days: set[_dt.date] = set()
    for y in years:
        all_days |= pt_holidays(y)
    dates = pd.Series(index.date, index=index)
    return dates.isin(all_days).to_numpy()


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Calendar + holiday + harmonic features for an hourly index (UTC)."""
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)

    hour = index.hour.to_numpy()
    dow = index.dayofweek.to_numpy()
    doy = index.dayofyear.to_numpy()

    df = pd.DataFrame(index=index)
    df["hour"] = hour
    df["dayofweek"] = dow
    df["month"] = index.month.to_numpy()
    df["is_weekend"] = (dow >= 5).astype(int)
    df["is_holiday"] = _holiday_mask(index).astype(int)

    # Fourier harmonics: daily (24h), weekly (7d), yearly (365.25d)
    df["sin_hour"] = np.sin(2 * np.pi * hour / 24)
    df["cos_hour"] = np.cos(2 * np.pi * hour / 24)
    df["sin_dow"] = np.sin(2 * np.pi * dow / 7)
    df["cos_dow"] = np.cos(2 * np.pi * dow / 7)
    df["sin_doy"] = np.sin(2 * np.pi * doy / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * doy / 365.25)
    return df
