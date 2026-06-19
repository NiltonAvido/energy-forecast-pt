"""Extreme-tail quantiles via peaks-over-threshold (GPD).

Provenance: the Montel course's EVT material (GARCH-EVT, EVT in VaR/ES) — and,
more to the point, your own research on Extreme Value Theory. Its job *in this
project* is concrete: power prices spike, and quantile-regression / conformal
intervals are unreliable in the far tail with limited data. A peaks-over-
threshold Generalised Pareto fit gives better extreme quantiles (e.g. P99 price),
which sharpens the downside tail of the CFaR in ``evaluate.revenue``.

Closed-form method-of-moments fit (no optimiser, no scipy). For heavier tails
or formal inference you would switch to MLE / probability-weighted moments, but
MoM is a clean, dependency-free baseline.
"""
from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray


def fit_gpd_pot(x: ArrayLike, threshold_quantile: float = 0.95) -> dict:
    """Fit a GPD to exceedances over the ``threshold_quantile`` of ``x``.

    Method of moments: with exceedance mean m and variance s2,
        xi  = 0.5 * (1 - m^2 / s2)
        beta = 0.5 * m * (1 + m^2 / s2)
    Returns the shape (xi), scale (beta), threshold (u), and the counts needed
    to convert tail quantiles back to the full distribution.
    """
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    u = float(np.quantile(arr, threshold_quantile))
    exc = arr[arr > u] - u
    if exc.size < 2:
        raise ValueError("Too few exceedances to fit a GPD; lower the threshold.")
    m = float(exc.mean())
    s2 = float(exc.var(ddof=1))
    if s2 == 0:
        raise ValueError("Zero exceedance variance.")
    xi = 0.5 * (1.0 - m**2 / s2)
    beta = 0.5 * m * (1.0 + m**2 / s2)
    return {"xi": xi, "beta": beta, "u": u, "n": int(arr.size), "n_exc": int(exc.size)}


def gpd_quantile(p: float, fit: dict) -> float:
    """High quantile at probability ``p`` (e.g. 0.99) from a POT-GPD fit.

        x_p = u + (beta/xi) * [ ((n/n_exc) * (1 - p))^(-xi) - 1 ]   (xi != 0)
        x_p = u - beta * ln( (n/n_exc) * (1 - p) )                  (xi  = 0)

    Valid for ``p`` above the threshold's coverage level.
    """
    u, beta, xi = fit["u"], fit["beta"], fit["xi"]
    ratio = (fit["n"] / fit["n_exc"]) * (1.0 - p)
    if abs(xi) < 1e-8:
        return float(u - beta * np.log(ratio))
    return float(u + (beta / xi) * (ratio ** (-xi) - 1.0))
