"""energyfc — day-ahead forecasting for the Portuguese power system.

Ingestion (ENTSO-E targets + Open-Meteo leak-free weather, plus MIBGAS gas /
EUA carbon), the leak-free alignment primitive, fundamental price-driver
features (residual load, spark spreads, solar clearness index), and a
value-aware evaluation layer (skill, pinball, coverage, imbalance cost).
Modelling, walk-forward backtesting, MLflow/DVC and the dashboard come next.
"""

__version__ = "0.7.0"
