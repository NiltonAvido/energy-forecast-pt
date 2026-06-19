"""Fundamental features — cheap, physically-grounded drivers that feed the
statistical models.

Provenance (why each exists):
  * residual_load        -> the 'fundamental model input' approach of BTU's
      Electricity_price_forecasting_with_fundamental_model_input: instead of a
      full GAMS merit-order model, a lightweight merit-order *proxy* fed into
      the statistical price model. Residual load (load minus wind minus solar)
      is the canonical driver of wholesale price — the higher it is, the more
      expensive the marginal plant.
  * spark_spread / clean_spark_spread -> EM7 (Spreads and Profitability of
      Power Plants). The gross margin of a gas plant; simultaneously a strong
      price feature and the desk's profitability signal. Ties in the gas
      (MIBGAS) and carbon (EUA) series.
  * clearness_index      -> BTU's PV-output-forecast-analysis: solar forecast
      error is driven by cloud/atmosphere, which the clearness index isolates
      by normalising GHI against the deterministic clear-sky geometry.

Leak-free contract: these are pure transforms. Leak-freeness is enforced by
*what you pass in*. For a day-ahead price feature, pass the load/wind/solar
*forecasts* available at gate (or leak-free proxies) and the gas/carbon prices
resolved through ``align.last_known_as_of`` — never realised actuals from the
target hour.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SOLAR_CONSTANT = 1361.0  # W/m^2

# Defaults for an efficient CCGT. Override per the fleet you model.
DEFAULT_EFFICIENCY = 0.50            # electrical efficiency (LHV)
DEFAULT_GAS_EMISSION_T_PER_MWH_TH = 0.20  # tCO2 per MWh of *thermal* gas input


def residual_load(
    load: pd.Series, wind: pd.Series, solar: pd.Series
) -> pd.Series:
    """Residual (net) load = load - wind - solar [MW].

    The merit-order driver of price and the cheap stand-in for a fundamental
    model's output. For the price pipeline, pass day-ahead *forecasts*.
    """
    out = load.sub(wind, fill_value=np.nan).sub(solar, fill_value=np.nan)
    return out.rename("residual_load_mw")


def spark_spread(
    power_price: pd.Series,
    gas_price: pd.Series,
    efficiency: float = DEFAULT_EFFICIENCY,
) -> pd.Series:
    """Spark spread [EUR/MWh_e] = power price - gas price / efficiency.

    Gross margin of a gas plant. ``gas_price`` is the gas cost in EUR/MWh of
    thermal input (MIBGAS day-ahead is the natural Iberian source).
    """
    out = power_price - gas_price / efficiency
    return out.rename("spark_spread_eur_mwh")


def clean_spark_spread(
    power_price: pd.Series,
    gas_price: pd.Series,
    co2_price: pd.Series,
    efficiency: float = DEFAULT_EFFICIENCY,
    emission_t_per_mwh_th: float = DEFAULT_GAS_EMISSION_T_PER_MWH_TH,
) -> pd.Series:
    """Clean spark spread [EUR/MWh_e] — spark spread net of carbon cost.

    Carbon cost per MWh_e = co2_price * emission_t_per_mwh_th / efficiency,
    since producing 1 MWh_e burns 1/efficiency MWh_th of gas. ``co2_price`` is
    the EUA price in EUR/tCO2.
    """
    carbon_cost = co2_price * emission_t_per_mwh_th / efficiency
    out = power_price - gas_price / efficiency - carbon_cost
    return out.rename("clean_spark_spread_eur_mwh")


def _extraterrestrial_horizontal(index: pd.DatetimeIndex, latitude: float) -> np.ndarray:
    """Extraterrestrial irradiance on a horizontal surface [W/m^2].

    Deterministic from solar geometry (no data, no leak). Hour angle uses the
    UTC hour as a proxy for solar time — fine for Iberia (~0 deg longitude) and
    adequate for a feature; swap in true solar time if you need precision.
    """
    if index.tz is not None:
        index = index.tz_convert("UTC").tz_localize(None)
    n = index.dayofyear.to_numpy()
    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0

    ecc = 1.0 + 0.033 * np.cos(2.0 * np.pi * n / 365.0)
    decl = np.radians(23.45) * np.sin(2.0 * np.pi * (284.0 + n) / 365.0)
    omega = np.radians(15.0 * (hour - 12.0))  # hour angle
    phi = np.radians(latitude)

    cos_zenith = (
        np.sin(phi) * np.sin(decl) + np.cos(phi) * np.cos(decl) * np.cos(omega)
    )
    i0h = SOLAR_CONSTANT * ecc * cos_zenith
    return np.clip(i0h, 0.0, None)


def clearness_index(
    ghi: pd.Series, latitude: float, clip_max: float = 1.2
) -> pd.Series:
    """Clearness index kt = GHI / extraterrestrial-horizontal irradiance.

    Isolates cloud/atmosphere effects (the main solar-forecast-error driver).
    Night hours (no extraterrestrial radiation) return 0. ``ghi`` in W/m^2
    (Open-Meteo ``shortwave_radiation``).
    """
    i0h = _extraterrestrial_horizontal(pd.DatetimeIndex(ghi.index), latitude)
    with np.errstate(divide="ignore", invalid="ignore"):
        kt = np.where(i0h > 1.0, ghi.to_numpy() / i0h, 0.0)
    kt = np.clip(np.nan_to_num(kt, nan=0.0), 0.0, clip_max)
    return pd.Series(kt, index=ghi.index, name="clearness_index")
