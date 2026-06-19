"""Tests for evaluation metrics (no network)."""
import numpy as np
import pandas as pd

from energyfc.evaluate.metrics import (
    asymmetric_imbalance_cost,
    coverage,
    mae,
    per_horizon,
    pinball_loss,
    rmse,
    skill_score,
)


def test_accuracy_basics():
    y = np.array([1.0, 2.0, 3.0])
    p = np.array([1.0, 2.0, 5.0])
    assert np.isclose(mae(y, p), 2.0 / 3.0)
    assert np.isclose(rmse(y, p), np.sqrt(4.0 / 3.0))


def test_skill_score_sign():
    y = np.array([10.0, 20.0, 30.0])
    good = np.array([11.0, 19.0, 31.0])
    baseline = np.array([0.0, 0.0, 0.0])
    s = skill_score(y, good, baseline, metric=rmse)
    assert s > 0  # beats the (terrible) baseline
    # a model equal to baseline has zero skill
    assert np.isclose(skill_score(y, baseline, baseline), 0.0)


def test_pinball_loss_known_value():
    # single point, tau=0.9, under-forecast by 10 -> 0.9 * 10
    assert np.isclose(pinball_loss([100.0], [90.0], 0.9), 9.0)
    # over-forecast by 10 -> (0.9-1)* -10 = 1.0
    assert np.isclose(pinball_loss([100.0], [110.0], 0.9), 1.0)


def test_coverage():
    y = np.array([1.0, 5.0, 9.0])
    lo = np.array([0.0, 0.0, 0.0])
    hi = np.array([4.0, 6.0, 8.0])  # 1 in, 5 in, 9 out
    assert np.isclose(coverage(y, lo, hi), 2.0 / 3.0)


def test_asymmetric_imbalance_cost():
    y = np.array([100.0, 100.0])
    # first: short by 10 (pred 90), second: long by 20 (pred 120)
    p = np.array([90.0, 120.0])
    cost = asymmetric_imbalance_cost(y, p, price_short=5.0, price_long=2.0)
    # short: 10*5=50 ; long: 20*2=40 ; mean = 45
    assert np.isclose(cost, 45.0)


def test_per_horizon():
    df = pd.DataFrame(
        {
            "horizon": [1, 1, 2, 2],
            "y_true": [10.0, 12.0, 10.0, 12.0],
            "y_pred": [10.0, 12.0, 8.0, 14.0],
        }
    )
    res = per_horizon(df, mae, "horizon", "y_true", "y_pred")
    assert np.isclose(res.loc[1], 0.0)
    assert np.isclose(res.loc[2], 2.0)
