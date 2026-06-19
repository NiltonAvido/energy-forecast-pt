.PHONY: setup check pull features train quantiles backtests dashboard test clean

setup:          ## install the package + dev deps (editable)
	pip install -e ".[dev]"

check:          ## 2-day Open-Meteo smoke test (run before pull)
	python scripts/check_weather.py

pull:           ## fetch all raw data into data/raw
	python scripts/pull_data.py

features:       ## build design matrices + seasonal-naive backtest
	python scripts/build_features.py

train:          ## per-horizon LightGBM backtest -> skill vs naive
	python scripts/train_models.py

quantiles:      ## probabilistic backtest (raw vs CQR) + calibration tests
	python scripts/train_quantiles.py

backtests:      ## persist point + quantile backtests for the dashboard
	python scripts/run_backtests.py

dashboard:      ## launch the Streamlit monitoring dashboard
	streamlit run src/energyfc/dashboard/app.py

test:           ## run the invariant tests (no network)
	pytest -q

clean:
	rm -rf data/raw
