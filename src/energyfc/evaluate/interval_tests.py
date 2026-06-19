"""Prediction-interval backtesting — Kupiec + Christoffersen.

Provenance: the Montel risk course's "Backtesting VaR/ES: coverage tests,
independence tests". Those tests are built for VaR exceedances, but they apply
verbatim to *prediction intervals*: a "hit" is an observation falling OUTSIDE
the interval. ``evaluate.metrics.coverage`` already gives the unconditional
hit rate; this module adds the formal tests:

  * Kupiec POF        -> is the hit rate statistically equal to nominal?
                         (unconditional coverage, chi-square, 1 df)
  * Christoffersen ind -> are the hits independent, or do they cluster in time?
                         (independence, chi-square, 1 df)
  * Christoffersen CC  -> both at once (conditional coverage, chi-square, 2 df)

No scipy dependency: the likelihood-ratio statistics are returned with
hard-coded chi-square critical values, which is what you report anyway.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# chi-square critical values
_CRIT = {1: {0.95: 3.841, 0.99: 6.635}, 2: {0.95: 5.991, 0.99: 9.210}}


def interval_hits(y_true, lower, upper) -> np.ndarray:
    """1 where the observation falls outside [lower, upper], else 0."""
    yt = np.asarray(y_true, dtype=float)
    out = (yt < np.asarray(lower, dtype=float)) | (yt > np.asarray(upper, dtype=float))
    return out.astype(int)


def _safe(count: float, prob: float) -> float:
    """count * log(prob), treating the 0 * log(0) limit as 0."""
    return count * np.log(prob) if count > 0 and prob > 0 else 0.0


def _result(stat: float, df: int) -> dict:
    return {
        "lr_stat": float(stat),
        "df": df,
        "reject_95": stat > _CRIT[df][0.95],
        "reject_99": stat > _CRIT[df][0.99],
    }


def kupiec_pof(hits, expected_rate: float) -> dict:
    """Unconditional coverage test. ``expected_rate`` = 1 - nominal coverage
    (e.g. 0.20 for an 80% interval). Rejecting means the interval is mis-sized.
    """
    h = np.asarray(hits, dtype=int)
    n = h.size
    x = int(h.sum())
    pi = x / n if n else 0.0
    p = expected_rate
    ll_alt = _safe(n - x, 1 - pi) + _safe(x, pi)
    ll_null = _safe(n - x, 1 - p) + _safe(x, p)
    return _result(2.0 * (ll_alt - ll_null), df=1)


def christoffersen_independence(hits) -> dict:
    """Independence test: do exceedances cluster (a sign of mis-modelled,
    time-varying error spread)? Rejecting means clustering."""
    h = np.asarray(hits, dtype=int)
    n00 = n01 = n10 = n11 = 0
    for prev, cur in zip(h[:-1], h[1:]):
        if prev == 0 and cur == 0:
            n00 += 1
        elif prev == 0 and cur == 1:
            n01 += 1
        elif prev == 1 and cur == 0:
            n10 += 1
        else:
            n11 += 1

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11) if h.size > 1 else 0.0

    ll_alt = _safe(n00, 1 - pi01) + _safe(n01, pi01) + _safe(n10, 1 - pi11) + _safe(n11, pi11)
    ll_null = _safe(n00 + n10, 1 - pi) + _safe(n01 + n11, pi)
    return _result(2.0 * (ll_alt - ll_null), df=1)


def christoffersen_cc(hits, expected_rate: float) -> dict:
    """Conditional coverage = unconditional coverage + independence (2 df)."""
    uc = kupiec_pof(hits, expected_rate)
    ind = christoffersen_independence(hits)
    return _result(uc["lr_stat"] + ind["lr_stat"], df=2)


def backtest_interval(y_true, lower, upper, nominal_coverage: float) -> pd.DataFrame:
    """One-shot report: empirical coverage plus all three tests for a band."""
    h = interval_hits(y_true, lower, upper)
    p = 1.0 - nominal_coverage
    rows = {
        "kupiec_pof": kupiec_pof(h, p),
        "christoffersen_ind": christoffersen_independence(h),
        "christoffersen_cc": christoffersen_cc(h, p),
    }
    df = pd.DataFrame(rows).T
    df.insert(0, "empirical_coverage", 1.0 - h.mean())
    df.insert(1, "nominal_coverage", nominal_coverage)
    return df
