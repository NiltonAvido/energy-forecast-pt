"""ENTSO-E Transparency Platform ingestion (the forecast *targets*).

Pulls, for the configured bidding zone:
  * actual load                     (query_load)
  * actual solar generation  B16    (query_generation)
  * actual wind  generation  B19/B18(query_generation, summed)
  * day-ahead prices                (query_day_ahead_prices)

Everything is returned as an hourly, tz-naive UTC ``pd.Series``. Resolution is
forced to 1h (some ENTSO-E series arrive quarter-hourly) so the targets share a
single clean index. The free REST token is requested by e-mailing
transparency@entsoe.eu with subject 'RESTful API access' (granted in ~3 working
days); store it as ENTSOE_API_TOKEN.

API note: signatures here match entsoe-py 0.8.0. If you upgrade, re-check the
return shapes of query_generation (it can return MultiIndex columns such as
('Solar', 'Actual Aggregated')).
"""
from __future__ import annotations

import pandas as pd
from entsoe import EntsoePandasClient

from energyfc.config import Config

# PSR (production-source) type codes, per ENTSO-E.
PSR_SOLAR = "B16"
PSR_WIND_ONSHORE = "B19"
PSR_WIND_OFFSHORE = "B18"  # negligible in PT today, summed in defensively.


def _client(cfg: Config) -> EntsoePandasClient:
    return EntsoePandasClient(api_key=cfg.entsoe_token)


def _to_hourly_utc(obj: pd.Series | pd.DataFrame) -> pd.Series:
    """Collapse to a single hourly, tz-naive-UTC Series.

    A DataFrame (e.g. several generation sub-columns) is summed across columns
    after selecting the 'Actual Aggregated' level when present.
    """
    if isinstance(obj, pd.DataFrame):
        if isinstance(obj.columns, pd.MultiIndex):
            # keep only actually-generated quantities, drop consumption legs
            lvls = obj.columns.get_level_values(-1)
            mask = lvls.str.contains("Aggregated", case=False, na=False)
            obj = obj.loc[:, mask] if mask.any() else obj
        series = obj.sum(axis=1)
    else:
        series = obj

    series = series.sort_index()
    # normalise timezone -> UTC -> drop tz, then hourly mean
    idx = series.index
    if idx.tz is None:
        series.index = idx.tz_localize("UTC")
    series.index = series.index.tz_convert("UTC").tz_localize(None)
    return series.resample("1h").mean()


def _window(cfg: Config) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = pd.Timestamp(cfg.start, tz=cfg.tz)
    end = pd.Timestamp(cfg.end, tz=cfg.tz)
    return start, end


def fetch_load(cfg: Config) -> pd.Series:
    start, end = _window(cfg)
    df = _client(cfg).query_load(cfg.country_code, start=start, end=end)
    return _to_hourly_utc(df).rename("load_mw")


def fetch_generation(cfg: Config, psr_type: str) -> pd.Series:
    start, end = _window(cfg)
    out = _client(cfg).query_generation(
        cfg.country_code, start=start, end=end, psr_type=psr_type
    )
    return _to_hourly_utc(out)


def fetch_solar(cfg: Config) -> pd.Series:
    return fetch_generation(cfg, PSR_SOLAR).rename("solar_mw")


def fetch_wind(cfg: Config) -> pd.Series:
    wind = fetch_generation(cfg, PSR_WIND_ONSHORE)
    try:  # add offshore if the zone reports any
        wind = wind.add(fetch_generation(cfg, PSR_WIND_OFFSHORE), fill_value=0.0)
    except Exception:  # noqa: BLE001 - offshore simply absent for PT
        pass
    return wind.rename("wind_mw")


def fetch_day_ahead_price(cfg: Config) -> pd.Series:
    start, end = _window(cfg)
    s = _client(cfg).query_day_ahead_prices(cfg.country_code, start=start, end=end)
    return _to_hourly_utc(s).rename("price_eur_mwh")


def fetch_all_targets(cfg: Config) -> dict[str, pd.Series]:
    """All four target series, keyed by short name."""
    return {
        "load": fetch_load(cfg),
        "solar": fetch_solar(cfg),
        "wind": fetch_wind(cfg),
        "price": fetch_day_ahead_price(cfg),
    }


# --- day-ahead FORECASTS (leak-free fundamental inputs) ------------------
# Published before the day-ahead gate, so usable as features at gate. These
# feed the residual-load / merit-order proxy for the price model.
def fetch_load_forecast(cfg: Config) -> pd.Series:
    start, end = _window(cfg)
    df = _client(cfg).query_load_forecast(
        cfg.country_code, start=start, end=end, process_type="A01"
    )
    return _to_hourly_utc(df).rename("load_fc_mw")


def _pick_tech(df: pd.DataFrame, contains: str) -> pd.Series:
    cols = [c for c in df.columns if contains.lower() in str(c).lower()]
    return df[cols].sum(axis=1) if cols else pd.Series(dtype=float)


def fetch_wind_solar_forecast(cfg: Config) -> dict[str, pd.Series]:
    """Day-ahead solar and wind generation forecasts (hourly UTC)."""
    start, end = _window(cfg)
    df = _client(cfg).query_wind_and_solar_forecast(
        cfg.country_code, start=start, end=end, process_type="A01"
    )
    solar = _to_hourly_utc(_pick_tech(df, "Solar")).rename("solar_fc_mw")
    wind = _to_hourly_utc(_pick_tech(df, "Wind")).rename("wind_fc_mw")
    return {"solar": solar, "wind": wind}
