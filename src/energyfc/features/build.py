"""Design-matrix assembler — the model-ready, leak-free frame.

For a day-ahead target, this builds a frame indexed by valid time with:
  y, forecast_origin, horizon, + weather + calendar + leak-free target lags
  (+ optional fundamentals: clearness index, residual load, spreads).

Leak-free target lags (the subtle part):
  * target_last_known   -> most recent observed value at gate (origin - lag),
                           via align.last_known_as_of. One value per origin.
  * lag_same_hour_d1/d7 -> the target at the SAME HOUR on the last fully
                           complete day before the gate (d_ref = gate_day - 1),
                           and a week earlier. Because d_ref is a full day
                           before the gate, all 24 target hours are observable
                           -> leak-free, no per-hour branching.
  * neg_price_share_d1  -> (price only) share of negative-price hours on d_ref.

Weather features come from the Previous Runs feed and are already leak-free;
they join on valid time directly. Negative prices are kept as-is (no log
transform) — tree models handle them, and the negative-price share is a signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from energyfc.align import dayahead_origins, last_known_as_of
from energyfc.features.calendar import calendar_features
from energyfc.features.fundamentals import clearness_index, residual_load, spark_spread


def _same_hour_on_day(
    target: pd.Series, day_ref: pd.DatetimeIndex, hour: np.ndarray
) -> np.ndarray:
    """Look up target at (day_ref + hour) for each row."""
    lookup = pd.DatetimeIndex(day_ref) + pd.to_timedelta(hour, unit="h")
    return target.reindex(lookup).to_numpy()


def build_target_lags(
    target: pd.Series,
    valid_index: pd.DatetimeIndex,
    origins: pd.Series,
    publication_lag: pd.Timedelta = pd.Timedelta(hours=1),
    is_price: bool = False,
) -> pd.DataFrame:
    """Leak-free lag features for ``target`` on ``valid_index``."""
    target = target.sort_index()
    df = pd.DataFrame(index=valid_index)

    df["target_last_known"] = last_known_as_of(
        target, origins, publication_lag
    ).to_numpy()

    d_ref = pd.DatetimeIndex(origins.values).normalize() - pd.Timedelta(days=1)
    hour = pd.DatetimeIndex(valid_index).hour.to_numpy()
    df["lag_same_hour_d1"] = _same_hour_on_day(target, d_ref, hour)
    df["lag_same_hour_d7"] = _same_hour_on_day(
        target, d_ref - pd.Timedelta(days=6), hour
    )

    if is_price:
        # share of negative-price hours on the last complete day (leak-free)
        neg = (target < 0).astype(float)
        day = target.index.normalize()
        share_by_day = neg.groupby(day).mean()
        df["neg_price_share_d1"] = (
            pd.Series(d_ref, index=valid_index).map(share_by_day).to_numpy()
        )
    return df


def build_design_matrix(
    target: pd.Series,
    weather: pd.DataFrame,
    *,
    gate_hour_utc: int = 11,
    publication_lag: pd.Timedelta = pd.Timedelta(hours=1),
    latitude: float | None = None,
    components: dict[str, pd.Series] | None = None,
    is_price: bool = False,
    dropna: bool = True,
) -> pd.DataFrame:
    """Assemble the leak-free, model-ready frame for one target.

    Parameters
    ----------
    target
        Hourly UTC target series (load / wind / solar / price).
    weather
        Leak-free weather features (hourly UTC), e.g. from ingest.weather.
    latitude
        If given (with 'shortwave_radiation' in ``weather``), adds the solar
        clearness index.
    components
        Optional leak-free series for fundamentals, any of:
        'load','wind','solar' (-> residual_load), 'gas' (-> spark_spread).
        For the price target these should be the day-ahead *forecasts*
        available at gate.
    is_price
        Marks the price target: keeps negatives, adds negative-price share.
    """
    valid_index = target.dropna().index.intersection(weather.index).sort_values()
    origins = dayahead_origins(valid_index, gate_hour_utc=gate_hour_utc)
    horizon = (
        (pd.DatetimeIndex(valid_index) - pd.DatetimeIndex(origins.values))
        / pd.Timedelta(hours=1)
    )

    frame = pd.DataFrame(index=valid_index)
    frame["y"] = target.reindex(valid_index).to_numpy()
    frame["forecast_origin"] = origins.to_numpy()
    frame["horizon"] = np.round(horizon).astype(int)

    # weather (already leak-free) + calendar (deterministic)
    frame = frame.join(weather.reindex(valid_index), how="left")
    frame = frame.join(calendar_features(pd.DatetimeIndex(valid_index)), how="left")

    # leak-free target lags
    lags = build_target_lags(
        target, valid_index, origins, publication_lag, is_price=is_price
    )
    frame = frame.join(lags, how="left")

    # optional fundamentals
    if latitude is not None and "shortwave_radiation" in frame.columns:
        frame["clearness_index"] = clearness_index(
            frame["shortwave_radiation"], latitude
        ).to_numpy()

    if components:
        if {"load", "wind", "solar"} <= set(components):
            rl = residual_load(
                components["load"], components["wind"], components["solar"]
            ).reindex(valid_index)
            frame["residual_load_mw"] = rl.to_numpy()
        if is_price and "gas" in components:
            ss = spark_spread(target, components["gas"]).reindex(valid_index)
            # gas as a feature must be observable at gate; resolve it leak-free
            gas_known = last_known_as_of(components["gas"], origins, publication_lag)
            frame["gas_price_eur_mwh"] = gas_known.to_numpy()
            _ = ss  # spread itself uses the target; only the gas level is a feature

    if dropna:
        # require y and the core lags; weather gaps are left to the model/imputer
        frame = frame.dropna(subset=["y", "lag_same_hour_d1", "lag_same_hour_d7"])
    return frame


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Model feature columns (everything except y / origin / horizon)."""
    return [c for c in frame.columns if c not in ("y", "forecast_origin", "horizon")]
