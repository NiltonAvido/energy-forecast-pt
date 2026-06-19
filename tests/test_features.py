"""Tests for fundamental features (no network)."""
import numpy as np
import pandas as pd

from energyfc.features.fundamentals import (
    clean_spark_spread,
    clearness_index,
    residual_load,
    spark_spread,
)


def test_residual_load():
    idx = pd.date_range("2024-01-01", periods=3, freq="1h")
    load = pd.Series([100.0, 120.0, 90.0], index=idx)
    wind = pd.Series([30.0, 40.0, 10.0], index=idx)
    solar = pd.Series([0.0, 20.0, 50.0], index=idx)
    rl = residual_load(load, wind, solar)
    assert list(rl) == [70.0, 60.0, 30.0]
    assert rl.name == "residual_load_mw"


def test_spark_spread():
    idx = pd.date_range("2024-01-01", periods=2, freq="1h")
    power = pd.Series([100.0, 60.0], index=idx)  # EUR/MWh_e
    gas = pd.Series([30.0, 30.0], index=idx)     # EUR/MWh_th
    ss = spark_spread(power, gas, efficiency=0.5)
    # 100 - 30/0.5 = 40 ; 60 - 60 = 0
    assert list(ss) == [40.0, 0.0]


def test_clean_spark_spread_subtracts_carbon():
    idx = pd.date_range("2024-01-01", periods=1, freq="1h")
    power = pd.Series([100.0], index=idx)
    gas = pd.Series([30.0], index=idx)
    co2 = pd.Series([80.0], index=idx)
    ss = spark_spread(power, gas, efficiency=0.5).iloc[0]
    css = clean_spark_spread(
        power, gas, co2, efficiency=0.5, emission_t_per_mwh_th=0.2
    ).iloc[0]
    # carbon cost = 80 * 0.2 / 0.5 = 32
    assert np.isclose(ss - css, 32.0)


def test_clearness_index_night_is_zero_day_in_range():
    # midsummer, mid-latitude, full day
    idx = pd.date_range("2024-06-21 00:00", periods=24, freq="1h")
    # crude GHI bump around midday
    hours = np.arange(24)
    ghi = pd.Series(np.maximum(0.0, 700.0 * np.cos((hours - 12) / 12 * np.pi)), index=idx)
    kt = clearness_index(ghi, latitude=40.0)
    night = (idx.hour < 4) | (idx.hour > 21)
    assert (kt[night] == 0.0).all()          # no sun -> kt 0
    assert (kt >= 0).all() and (kt <= 1.2).all()
    assert kt.max() > 0.0                      # some daytime signal
