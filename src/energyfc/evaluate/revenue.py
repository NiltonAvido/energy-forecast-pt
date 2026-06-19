"""Revenue and Cash-Flow-at-Risk for a renewable producer.

Provenance: the Montel course's case study "Wind producer's Cash Flow at Risk
(CFaR)". This is the most *employer-relevant* item, because GreenVenture is a
renewable asset manager: its revenue is production x price, and the two are
negatively dependent (when it is windy/sunny everywhere, prices fall — the
cannibalisation / capture-price effect). So the revenue risk lives in the
*joint* distribution of (production, price) — exactly the two things this
project forecasts.

What this gives:
  * capture_price       -> production-weighted price (the renewables KPI vs
                           baseload)
  * realized_revenue    -> production x price
  * cash_flow_at_risk   -> downside quantile of the revenue distribution

Dependency note: ``revenue_scenarios`` multiplies *paired* production/price
draws, so the pairing must already carry the production-price dependency
(negative for renewables). Generate the pairs from jointly-sampled scenarios —
historical paired draws, or a copula (the course's rigorous route). Independent
marginal sampling would understate the risk and is wrong here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ArrayLike = np.ndarray | pd.Series


def capture_price(production: ArrayLike, price: ArrayLike) -> float:
    """Production-weighted average price [currency/MWh].

    The price a renewable asset actually captures; compare to the simple
    (time-weighted) average to see the cannibalisation discount.
    """
    prod = np.asarray(production, dtype=float)
    p = np.asarray(price, dtype=float)
    total = prod.sum()
    return float(np.nan) if total == 0 else float((prod * p).sum() / total)


def realized_revenue(production: ArrayLike, price: ArrayLike) -> float:
    """Total revenue = sum(production * price) [currency]."""
    return float((np.asarray(production, float) * np.asarray(price, float)).sum())


def revenue_scenarios(
    production_scen: np.ndarray, price_scen: np.ndarray
) -> np.ndarray:
    """Per-scenario total revenue from PAIRED (production, price) draws.

    Both arrays are shape (n_scenarios, n_periods); row i is one jointly-sampled
    future. Dependency must already be baked into the pairing.
    """
    prod = np.asarray(production_scen, dtype=float)
    price = np.asarray(price_scen, dtype=float)
    return (prod * price).sum(axis=1)


def cash_flow_at_risk(revenue_outcomes: ArrayLike, alpha: float = 0.05) -> dict:
    """CFaR at level ``alpha`` from a sample of revenue outcomes.

    Returns the expected revenue, the alpha-quantile (the bad outcome), the
    CFaR (expected minus quantile — how much revenue you could lose vs plan),
    and the Expected Shortfall (mean of the worst alpha tail).
    """
    r = np.asarray(revenue_outcomes, dtype=float)
    expected = float(r.mean())
    q = float(np.quantile(r, alpha))
    tail = r[r <= q]
    es = float(tail.mean()) if tail.size else q
    return {
        "expected_revenue": expected,
        "quantile": q,
        "cfar": expected - q,
        "expected_shortfall": es,
        "alpha": alpha,
    }
