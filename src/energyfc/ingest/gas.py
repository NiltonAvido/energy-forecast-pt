"""Gas and carbon price ingestion (drivers of the *price* target).

Why this exists: gas-fired CCGTs are frequently the marginal plant in MIBEL, so
the day-ahead electricity price tracks the gas cost of generation, and the
spark/clean-spark spread (see features.fundamentals) is both a strong price
feature and the desk's profitability signal (EM7). Carbon (EUA) is the second
fossil driver.

Sources (free, Iberian):
  * Gas    -> MIBGAS daily market results, downloadable from mibgas.es
             ("Resultados de Mercado"). The Iberian gas analogue of OMIE.
  * Carbon -> EUA front-year settlement (e.g. EEX / public trackers).

Honest status: I could not verify MIBGAS's exact file URL / column layout from
here, so this is a *format-agnostic* loader — you download the file (or point
it at a URL) and tell it which columns hold the date and the price. That keeps
the useful, correct part (turning a daily price file into a leak-free hourly
series) working today, without shipping a guessed-at endpoint. Once you confirm
the MIBGAS download, wire it into ``fetch_gas`` below.

Leak-free note: gas/carbon day-ahead prices are published daily, so for a
day-ahead *electricity* forecast they are available at gate closure. Feed the
returned series through ``align.last_known_as_of`` like any other observation;
the alignment is already solved.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_daily_price_series(
    source: str | Path,
    date_col: str,
    price_col: str,
    name: str,
    dayfirst: bool = True,
    sep: str = ";",
    decimal: str = ",",
) -> pd.Series:
    """Read a daily price file (CSV/Excel) into an hourly, tz-naive-UTC Series.

    Daily prices are forward-filled to hourly so they align on the same index
    as the targets. Defaults (``;`` separator, ``,`` decimal, day-first dates)
    match typical Iberian CSV exports — adjust as needed.

    Parameters
    ----------
    source
        Path to a .csv/.xlsx (or a URL pandas can read).
    date_col, price_col
        Column names holding the trading day and the reference price.
    name
        Output series name, e.g. 'gas_price_eur_mwh' or 'co2_price_eur_t'.
    """
    src = str(source)
    if src.lower().endswith((".xlsx", ".xls")):
        df = pd.read_excel(src)
    else:
        df = pd.read_csv(src, sep=sep, decimal=decimal)

    df = df[[date_col, price_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=dayfirst)
    daily = (
        df.set_index(date_col)[price_col]
        .sort_index()
        .astype(float)
    )
    daily.index = daily.index.tz_localize(None).normalize()

    # daily -> hourly, forward-filled across each trading day
    hourly_index = pd.date_range(
        daily.index.min(), daily.index.max() + pd.Timedelta(hours=23), freq="1h"
    )
    return daily.reindex(hourly_index, method="ffill").rename(name)


def load_gas_prices(source: str | Path, date_col: str, price_col: str) -> pd.Series:
    """MIBGAS daily reference price -> hourly series [EUR/MWh_th]."""
    return load_daily_price_series(source, date_col, price_col, "gas_price_eur_mwh")


def load_carbon_prices(source: str | Path, date_col: str, price_col: str) -> pd.Series:
    """EUA daily settlement -> hourly series [EUR/tCO2]."""
    return load_daily_price_series(source, date_col, price_col, "co2_price_eur_t")


def fetch_gas(cfg) -> pd.Series:  # pragma: no cover - needs confirmed source
    """Placeholder for an automated MIBGAS pull.

    Confirm the MIBGAS download URL/format, then implement here (likely a call
    to ``load_gas_prices`` against a downloaded file or a stable export URL).
    """
    raise NotImplementedError(
        "Confirm the MIBGAS source, then use load_gas_prices(...). "
        "For now, download the daily results manually and call load_gas_prices."
    )
