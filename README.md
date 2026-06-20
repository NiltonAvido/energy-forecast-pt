# energy-forecast-pt
![Dashboard de previsão day-ahead](Captura de ecrã 2026-06-20 145800.png)
Day-ahead forecasting for the Portuguese power system: predict **wind generation,
solar generation, load, and day-ahead price** at hourly resolution across the next
day, with backtests that only ever use information available at the day-ahead gate
closure.

This repo is built to look like production, not a notebook: config-driven ingestion,
a leak-free alignment primitive with tests, and (in later milestones) probabilistic
forecasts, walk-forward backtesting, experiment tracking, and a monitoring dashboard.

## The one idea that matters: no look-ahead

The single thing that separates a credible operational forecaster from a pretty
backtest is the information set. At the day-ahead gate (~12:00 CET on day *D*) you
must forecast every hour of day *D+1* using only what existed then.

- **Weather features** come from Open-Meteo's **Previous Runs API**: `<var>_previous_day1`
  is the value that was *forecast 24h before* its valid time — leak-free for a
  day-ahead horizon. ERA5 reanalysis and the hour-0 of the seamless historical-forecast
  feed are near ground-truth and would leak.
- **Target-lag features** go through `last_known_as_of` (a backward `merge_asof`),
  which guarantees no value postdates `origin - publication_lag`.

The invariant is enforced in `src/energyfc/align.py` and asserted in
`tests/test_align.py`.

## Quickstart

```bash
make setup                         # editable install + dev deps
cp .env.example .env               # then paste your ENTSO-E token
make test                          # leak-free invariant tests (no network)
make check                         # 2-day Open-Meteo smoke test
make pull                          # full raw pull -> data/raw
python scripts/build_features.py   # design matrix + seasonal-naive backtest
python scripts/train_models.py     # per-horizon LightGBM -> skill vs naive
python scripts/train_quantiles.py  # probabilistic intervals + calibration tests
python scripts/run_backtests.py    # persist results for the dashboard
pip install -e ".[dashboard]"      # streamlit + plotly
streamlit run src/energyfc/dashboard/app.py   # the monitoring dashboard
```

ENTSO-E token: email `transparency@entsoe.eu`, subject `RESTful API access`, with your
registered email in the body (granted in ~3 working days). Open-Meteo needs no key.

If `make check` errors on the `_previous_day1` variables, flip `openmeteo.base_url` in
`config/config.yaml` to the fallback host noted there and re-run — the Previous Runs
variables and the historical-forecast feed share a host on some deployments.

## Layout

```
config/config.yaml        zone, window, weather vars, sites, gas/carbon, paths
src/energyfc/
  config.py               typed config + secret loading
  ingest/entsoe.py        targets: load, solar, wind, day-ahead price -> hourly UTC
  ingest/weather.py       leak-free Previous Runs weather, per site + weighted mean
  ingest/gas.py           MIBGAS gas + EUA carbon -> leak-free hourly series
  ingest/store.py         parquet read/write (data/raw)
  align.py                day-ahead origins + leak-free merge_asof  <-- the core
  features/fundamentals.py residual load, spark/clean-spark spreads, clearness index
  features/calendar.py    hour/day/month, PT holidays, Fourier harmonics
  features/build.py       leak-free design matrix (y, origin, horizon + features)
  backtest/splits.py      walk-forward folds (expanding/rolling, embargo gap)
  backtest/runner.py      run a model across folds -> per-horizon skill
  backtest/probabilistic.py  coverage / pinball + Kupiec/Christoffersen tests
  models/lgbm.py          per-horizon LightGBM (direct multi-horizon)
  models/quantile.py      per-horizon quantile LGBM + conformalized (CQR)
  dashboard/app.py        Streamlit monitoring app (forecast/accuracy/calibration/value)
  dashboard/figures.py    Plotly figures + value KPIs (pure, tested)
  dashboard/data.py       load backtest artifacts or synthesise a demo
  evaluate/metrics.py     skill, pinball, coverage, imbalance cost, per-horizon
  evaluate/interval_tests.py  Kupiec + Christoffersen prediction-interval backtests
  evaluate/revenue.py     capture price + Cash-Flow-at-Risk for a producer
  evaluate/tails.py       peaks-over-threshold GPD for extreme price quantiles
scripts/
  check_weather.py        2-day Open-Meteo smoke test (run first)
  pull_data.py            full raw pull
  build_features.py       raw -> design matrix -> seasonal-naive backtest
  train_models.py         per-horizon LightGBM backtest -> skill vs naive
  train_quantiles.py      probabilistic backtest (raw vs CQR) + calibration tests
  run_backtests.py        persist point + quantile backtests for the dashboard
tests/                    no-look-ahead + feature + metric + backtest + model + probabilistic + dashboard invariants
```

## Roadmap

- **Week 1 (done):** ingestion + leak-free alignment. ✅
- **Added now:** fundamental price-driver features (residual load as a cheap
  merit-order proxy, spark/clean-spark spreads, solar clearness index); a
  value-aware evaluation layer (skill, pinball, coverage, asymmetric imbalance
  cost); and a forecast risk/value layer — prediction-interval backtests
  (Kupiec, Christoffersen), Cash-Flow-at-Risk for a producer, and POT-GPD
  extreme-quantile estimation. ✅
- **Week 2:** feature pipeline + walk-forward splitter on top of `align.py`,
  consuming `features/fundamentals.py`. Handle negative prices explicitly (no
  naive log transform; tree models cope, and a "negative-price hour" flag is a
  useful signal).
- **Week 2 (done):** leak-free feature pipeline (`features/build.py`, with
  calendar + holidays + harmonics + leak-free target lags), walk-forward
  splitter (`backtest/splits.py`), and a backtest runner (`backtest/runner.py`)
  that already runs the **seasonal-naive benchmark** end-to-end. The repo now
  produces forecasts and a per-horizon score. ✅
- **Week 3 (done):** per-horizon LightGBM (`models/lgbm.py`) drops into the same
  runner and beats seasonal-naive (~20% RMSE skill on synthetic data; rerun on
  real data via `scripts/train_models.py`). The price model uses residual load
  built from ENTSO-E day-ahead forecasts (the fundamental-input idea). ✅
- **Week 4 (done):** probabilistic forecasts — per-horizon quantile LightGBM
  (`models/quantile.py`, non-crossing) plus split conformal calibration (CQR).
  Validated with `backtest/probabilistic.py`: on synthetic data raw quantiles
  undercover (~74%) and FAIL the Christoffersen test; CQR pulls coverage to
  ~80% and PASSES. ✅
- **Week 6 (done):** Streamlit monitoring dashboard (`dashboard/app.py`) —
  forecast fan charts, per-horizon skill, calibration (coverage + Kupiec/
  Christoffersen), and value KPIs (capture price, CFaR proxy). Runs out-of-the-
  box on a synthetic demo; shows real results after `scripts/run_backtests.py`. ✅
- **Week 4.5 / 5 (remaining, incremental):** forecast combination (FOCCSI-style
  meta-forecaster); MLflow + DVC for run/data versioning.
- **Week 7:** GitHub Actions scheduled refresh/retrain; optional Kalman
  price/imbalance nowcaster.

## Caveats to confirm before trusting a backtest to the hour

- The OMIE day-ahead **gate hour** (`gate_hour_utc` in `align.py`, default 11) and the
  CET/CEST shift — verify against OMIE.
- The **site map and weights** in the config are placeholders; refine to the real
  installed-capacity distribution.
- ENTSO-E actuals **publication lag** (default 1h) — set it to the real reporting delay.

## References that shaped the design

Techniques borrowed from the BTU Chair of Energy Economics (Prof. Müsgens),
which publishes electricity-market forecasting code:

- [Electricity_price_forecasting_with_fundamental_model_input](https://github.com/BTU-EnerEcon/Electricity_price_forecasting_with_fundamental_model_input)
  — the "fundamental model input" idea behind `residual_load` (a lightweight
  merit-order proxy fed into the statistical price model).
- [FOCCSI](https://github.com/BTU-EnerEcon/FOCCSI) (R) — meta-forecaster /
  forecast combination, the basis for the Week-4.5 blending step.
- [PV-output-forecast-analysis](https://github.com/BTU-EnerEcon/PV-output-forecast-analysis)
  — what drives solar forecast error, motivating the clearness-index feature.
- [avoiding_negative_prices](https://github.com/BTU-EnerEcon/avoiding_negative_prices)
  — negative-price handling in the price target.

Domain framing from the EnerEconomics "Energy Trading, Portfolio and Risk
Management" lectures (BTU), mapped to project components:

- EM2/EM3 (market structure, wholesale trading) → target design (day-ahead vs
  imbalance/"desvios").
- EM7 (spreads & plant profitability) → `spark_spread` / `clean_spark_spread`.
- EM12 (performance measurement) → the value-aware `evaluate/metrics.py`.
- EM16 (price risk management) → `asymmetric_imbalance_cost`.

Caveat: the lectures carry a German-market flavour; Iberian operational
specifics (OMIE gates, Portuguese balancing, MIBGAS) come from OMIE/MIBGAS
materials.

## On the risk side (Montel "Energy Risk Modelling") — what was and wasn't taken

That course is about market risk on a trading book; this is a forecasting
project for a renewables asset manager. Only the part where risk touches a
forecaster was adopted, all in `evaluate/`:

- Coverage / independence tests → `interval_tests.py` (validate prediction
  intervals, not VaR).
- Wind-producer Cash-Flow-at-Risk → `revenue.py` (the employer-relevant piece;
  revenue = production × price, jointly dependent).
- EVT / fat tails → `tails.py` (sharper extreme price quantiles for the CFaR
  tail).

Deliberately excluded as a different desk function (trading-book market risk),
not this role: GARCH / EWMA volatility models, DCC dynamic correlations, PCA on
forward curves, VaR/ES on trading positions, calendar/cross-commodity spread
VaR, and enterprise risk management. Pulling these in would be scope creep that
does not serve a forecasting role.
