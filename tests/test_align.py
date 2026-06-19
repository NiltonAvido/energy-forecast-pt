"""Leak-free invariant tests — run without any network.

If these pass, the core promise of the project (backtests never peek at the
future) holds at the primitive level.
"""
import numpy as np
import pandas as pd

from energyfc.align import dayahead_origins, last_known_as_of


def _hourly_obs(start="2024-03-01", periods=24 * 30):
    idx = pd.date_range(start, periods=periods, freq="1h")  # tz-naive UTC
    # value == hours since epoch, so we can check exactly which obs was picked
    return pd.Series(np.arange(periods, dtype=float), index=idx, name="x")


def test_no_future_leak():
    obs = _hourly_obs()
    valid = pd.date_range("2024-03-10", periods=72, freq="1h")
    origins = dayahead_origins(valid, gate_hour_utc=11)
    lag = pd.Timedelta(hours=1)

    picked = last_known_as_of(obs, origins, publication_lag=lag)

    # the source timestamp of each picked value is recoverable from its value
    base = obs.index[0]
    for valid_ts, val in picked.items():
        cutoff = origins.loc[valid_ts] - lag
        picked_ts = base + pd.Timedelta(hours=int(val))
        assert picked_ts <= cutoff, (
            f"LEAK: picked {picked_ts} for cutoff {cutoff} (valid {valid_ts})"
        )


def test_matches_naive_searchsorted():
    obs = _hourly_obs()
    valid = pd.date_range("2024-03-12 03:00", periods=48, freq="1h")
    origins = dayahead_origins(valid, gate_hour_utc=11)
    lag = pd.Timedelta(hours=2)

    picked = last_known_as_of(obs, origins, publication_lag=lag)

    # brute-force reference: last obs index <= cutoff
    for valid_ts in valid:
        cutoff = origins.loc[valid_ts] - lag
        eligible = obs.loc[:cutoff]
        expected = eligible.iloc[-1] if len(eligible) else np.nan
        got = picked.loc[valid_ts]
        if np.isnan(expected):
            assert np.isnan(got)
        else:
            assert got == expected


def test_origin_is_previous_day():
    valid = pd.date_range("2024-06-15", periods=24, freq="1h")
    origins = dayahead_origins(valid, gate_hour_utc=11)
    # every hour of 2024-06-15 has origin 2024-06-14 11:00
    assert (origins == pd.Timestamp("2024-06-14 11:00")).all()
