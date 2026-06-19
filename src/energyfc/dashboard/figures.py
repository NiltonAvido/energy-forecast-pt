"""Dashboard figures + KPI computation — pure functions (return Plotly figs).

Kept free of Streamlit so they can be unit-tested. The app layer (app.py) just
arranges these on the page.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from energyfc.evaluate.interval_tests import backtest_interval
from energyfc.evaluate.metrics import per_horizon, rmse, skill_score
from energyfc.evaluate.revenue import capture_price

_BAND = "rgba(31,119,180,0.20)"
_LINE = "#1f77b4"


def fan_chart(qdf: pd.DataFrame, last_n: int = 168, title: str = "") -> go.Figure:
    """Actual vs median with the P10-P90 band over the last ``last_n`` hours."""
    d = qdf.sort_index().tail(last_n)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=d.index, y=d["upper"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=d.index, y=d["lower"], fill="tonexty", fillcolor=_BAND,
        line=dict(width=0), name="P10–P90", hoverinfo="skip",
    ))
    if "median" in d.columns:
        fig.add_trace(go.Scatter(x=d.index, y=d["median"], line=dict(color=_LINE), name="Forecast (median)"))
    fig.add_trace(go.Scatter(x=d.index, y=d["y_true"], line=dict(color="#111", width=1.4), name="Actual"))
    fig.update_layout(title=title, height=380, margin=dict(l=10, r=10, t=40, b=10), legend_orientation="h")
    return fig


def per_horizon_skill(point_df: pd.DataFrame) -> tuple[go.Figure, float]:
    """RMSE by horizon for model vs seasonal-naive; returns (fig, overall_skill)."""
    rmse_model = per_horizon(point_df, rmse, "horizon", "y_true", "y_pred")
    rmse_base = per_horizon(point_df, rmse, "horizon", "y_true", "y_baseline")
    overall = skill_score(point_df["y_true"], point_df["y_pred"], point_df["y_baseline"], metric=rmse)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rmse_base.index, y=rmse_base.values, name="Seasonal-naive", line=dict(color="#999")))
    fig.add_trace(go.Scatter(x=rmse_model.index, y=rmse_model.values, name="Model", line=dict(color=_LINE)))
    fig.update_layout(
        title="RMSE por horizonte (menor é melhor)", xaxis_title="Horizonte (h)",
        yaxis_title="RMSE", height=360, margin=dict(l=10, r=10, t=40, b=10), legend_orientation="h",
    )
    return fig, float(overall)


def coverage_by_horizon(qdf: pd.DataFrame, nominal: float) -> go.Figure:
    """Empirical coverage of [lower, upper] per horizon vs the nominal line."""
    inside = (qdf["y_true"] >= qdf["lower"]) & (qdf["y_true"] <= qdf["upper"])
    cov = inside.groupby(qdf["horizon"]).mean()
    fig = go.Figure()
    fig.add_trace(go.Bar(x=cov.index, y=cov.values, name="Cobertura empírica", marker_color=_LINE))
    fig.add_hline(y=nominal, line_dash="dash", line_color="#d62728", annotation_text=f"nominal {nominal:.0%}")
    fig.update_layout(
        title="Cobertura do intervalo por horizonte", xaxis_title="Horizonte (h)",
        yaxis_title="Cobertura", yaxis_range=[0, 1], height=360, margin=dict(l=10, r=10, t=40, b=10),
    )
    return fig


def calibration_table(qdf: pd.DataFrame, nominal: float) -> pd.DataFrame:
    """Empirical coverage + Kupiec/Christoffersen verdicts for the interval."""
    return backtest_interval(qdf["y_true"], qdf["lower"], qdf["upper"], nominal)


def value_kpis(production_point: pd.DataFrame, price_q: pd.DataFrame) -> dict:
    """Capture price + a transparent revenue CFaR proxy for a producer.

    Aligns a production point forecast with the price quantile forecast.
    Revenue = production x price; CFaR proxy = median revenue minus the
    revenue under the P10 price (a downside view, not a full joint copula).
    """
    df = pd.DataFrame({
        "prod": production_point["y_pred"],
        "price_med": price_q["median"],
        "price_lo": price_q["lower"],
    }).dropna()
    if df.empty:
        return {}
    cap = capture_price(df["prod"], df["price_med"])
    rev_med = float((df["prod"] * df["price_med"]).sum())
    rev_low = float((df["prod"] * df["price_lo"]).sum())
    return {
        "capture_price": cap,
        "revenue_median": rev_med,
        "revenue_p10_price": rev_low,
        "cfar_proxy": rev_med - rev_low,
        "hours": int(len(df)),
    }
