"""Tests for the risk/value evaluation layer (no network)."""
import numpy as np
import pandas as pd

from energyfc.evaluate.interval_tests import (
    christoffersen_independence,
    interval_hits,
    kupiec_pof,
)
from energyfc.evaluate.revenue import (
    capture_price,
    cash_flow_at_risk,
    revenue_scenarios,
)
from energyfc.evaluate.tails import fit_gpd_pot, gpd_quantile


# --- interval tests ------------------------------------------------------
def test_interval_hits():
    y = np.array([1.0, 5.0, 9.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([4.0, 6.0, 8.0])  # in, in, out
    assert list(interval_hits(y, lo, hi)) == [0, 0, 1]


def test_kupiec_zero_when_rate_matches():
    # 10 hits in 100 with expected rate 0.10 -> LR ~ 0, no rejection
    hits = np.array([1] * 10 + [0] * 90)
    res = kupiec_pof(hits, expected_rate=0.10)
    assert abs(res["lr_stat"]) < 1e-9
    assert not res["reject_95"]


def test_kupiec_rejects_bad_coverage():
    # 40 hits in 100 when only 5% expected -> strong rejection
    hits = np.array([1] * 40 + [0] * 60)
    res = kupiec_pof(hits, expected_rate=0.05)
    assert res["reject_99"]


def test_christoffersen_independence_runs():
    rng = np.random.default_rng(0)
    hits = (rng.random(500) < 0.1).astype(int)  # independent draws
    res = christoffersen_independence(hits)
    assert res["lr_stat"] >= 0.0
    assert not res["reject_99"]  # independent -> should not reject


# --- revenue / CFaR ------------------------------------------------------
def test_capture_price_weights_by_production():
    # all production in the cheap hour -> capture price = cheap price
    prod = np.array([2.0, 0.0])
    price = np.array([10.0, 30.0])
    assert np.isclose(capture_price(prod, price), 10.0)
    # equal production -> simple mean
    assert np.isclose(capture_price([1.0, 1.0], price), 20.0)


def test_cash_flow_at_risk():
    rev = np.arange(0.0, 100.0)  # 0..99
    res = cash_flow_at_risk(rev, alpha=0.05)
    assert res["quantile"] < res["expected_revenue"]
    assert res["cfar"] > 0
    assert res["expected_shortfall"] <= res["quantile"]


def test_revenue_scenarios_paired_product():
    prod = np.array([[1.0, 2.0], [3.0, 0.0]])
    price = np.array([[10.0, 10.0], [5.0, 5.0]])
    # row0: 1*10+2*10=30 ; row1: 3*5+0=15
    assert list(revenue_scenarios(prod, price)) == [30.0, 15.0]


# --- GPD tails -----------------------------------------------------------
def test_gpd_recovers_exponential_tail():
    # exponential exceedances => GPD shape xi ~ 0, scale ~ mean
    rng = np.random.default_rng(1)
    x = rng.exponential(scale=2.0, size=200_000)
    fit = fit_gpd_pot(x, threshold_quantile=0.90)
    assert abs(fit["xi"]) < 0.05            # near-zero shape for exponential
    # high quantile should exceed the threshold and increase with p
    q99 = gpd_quantile(0.99, fit)
    q999 = gpd_quantile(0.999, fit)
    assert q99 > fit["u"]
    assert q999 > q99
