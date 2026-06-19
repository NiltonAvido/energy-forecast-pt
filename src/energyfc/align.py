"""Leak-free alignment — the primitive every later feature is built on.

Two ideas:

1. ``dayahead_origins`` maps each valid hour to its *forecast origin*: the
   day-ahead market gate closure on the previous day. For MIBEL/OMIE this is
   ~12:00 CET on day D for all 24 hours of day D+1, i.e. roughly 11:00 UTC in
   winter / 10:00 UTC in summer. The exact gate minute is a config knob
   (``gate_hour_utc``) — confirm it against OMIE before you trust a backtest to
   the hour.

2. ``last_known_as_of`` answers, for each origin t0: *what is the most recent
   observation we could actually have seen by t0?* It respects a publication
   lag (ENTSO-E actuals are not instantaneous) and uses ``pd.merge_asof`` with
   ``direction='backward'``, so by construction no returned value postdates
   ``t0 - publication_lag``. This is the join that keeps target-lag features
   honest. (Weather features from the Previous Runs API are *already* leak-free
   and join straight on valid time — no merge_asof needed there.)

The whole point of the project's credibility is that backtests use only
information that existed at decision time. This module is where that invariant
is enforced; ``tests/test_align.py`` asserts it on synthetic data.
"""
from __future__ import annotations

import pandas as pd


def dayahead_origins(
    valid_index: pd.DatetimeIndex, gate_hour_utc: int = 11
) -> pd.Series:
    """For each valid hour, the day-ahead gate-closure timestamp (UTC).

    Returns a Series indexed by ``valid_index`` whose values are the forecast
    origins. The origin for any hour of day D+1 is day D at ``gate_hour_utc``.
    """
    if valid_index.tz is not None:
        valid_index = valid_index.tz_convert("UTC").tz_localize(None)
    prev_day = valid_index.normalize() - pd.Timedelta(days=1)
    origins = prev_day + pd.Timedelta(hours=gate_hour_utc)
    return pd.Series(origins, index=valid_index, name="forecast_origin")


def last_known_as_of(
    obs: pd.Series,
    origins: pd.Series | pd.DatetimeIndex,
    publication_lag: pd.Timedelta = pd.Timedelta(hours=1),
) -> pd.Series:
    """Most recent value of ``obs`` observable at each origin.

    Parameters
    ----------
    obs
        Observation series indexed by (tz-naive UTC) timestamp.
    origins
        Forecast-origin timestamps. If a Series, its index is preserved on the
        output (handy for re-attaching to the valid-time index).
    publication_lag
        How long after its timestamp an observation becomes available. The
        effective cutoff for each origin is ``origin - publication_lag``.

    Guarantee
    ---------
    Every returned value's source timestamp is ``<= origin - publication_lag``.
    Nothing from the future leaks in.
    """
    obs = obs.dropna().sort_index()

    if isinstance(origins, pd.DatetimeIndex):
        out_index = origins
        origin_vals = pd.DatetimeIndex(origins)
    else:
        out_index = origins.index
        origin_vals = pd.DatetimeIndex(origins.values)

    left = pd.DataFrame({"origin": origin_vals})
    left["cutoff"] = left["origin"] - publication_lag
    left = left.reset_index(drop=True)

    right = obs.rename("value").reset_index()
    right.columns = ["ts", "value"]

    merged = pd.merge_asof(
        left.sort_values("cutoff"),
        right.sort_values("ts"),
        left_on="cutoff",
        right_on="ts",
        direction="backward",
    )
    # restore the original origin order, then attach the caller's index
    merged = merged.sort_values("origin")
    result = pd.Series(merged["value"].to_numpy(), index=out_index, name=obs.name)
    return result


def build_lag_feature(
    obs: pd.Series,
    valid_index: pd.DatetimeIndex,
    gate_hour_utc: int = 11,
    publication_lag: pd.Timedelta = pd.Timedelta(hours=1),
) -> pd.Series:
    """Convenience: 'last observed value of `obs` as of the day-ahead origin'.

    A worked example of composing the two primitives. Week 2 will generalise
    this into richer lag/rolling features, but the leak-free contract is fixed
    right here.
    """
    origins = dayahead_origins(valid_index, gate_hour_utc=gate_hour_utc)
    return last_known_as_of(obs, origins, publication_lag=publication_lag)
