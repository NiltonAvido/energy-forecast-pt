"""Tests for dashboard data/figure helpers (no Streamlit runtime)."""
import plotly.graph_objects as go

from energyfc.dashboard import data as D
from energyfc.dashboard import figures as F


def test_demo_backtests_shape():
    bt = D.demo_backtests()
    assert set(bt) == set(D.TARGETS)
    for name, entry in bt.items():
        assert "point" in entry and "quantile" in entry
        for col in ("y_true", "y_pred", "y_baseline", "horizon"):
            assert col in entry["point"].columns
        for col in ("y_true", "lower", "upper", "median", "horizon"):
            assert col in entry["quantile"].columns


def test_get_backtests_falls_back_to_demo(tmp_path):
    artifacts, is_demo = D.get_backtests(tmp_path)   # empty dir -> demo
    assert is_demo is True
    assert artifacts


def test_figures_construct():
    bt = D.demo_backtests()
    q = bt["load"]["quantile"]
    p = bt["load"]["point"]
    assert isinstance(F.fan_chart(q), go.Figure)
    fig, skill = F.per_horizon_skill(p)
    assert isinstance(fig, go.Figure)
    assert isinstance(skill, float)
    assert isinstance(F.coverage_by_horizon(q, 0.8), go.Figure)
    tests = F.calibration_table(q, 0.8)
    assert "kupiec_pof" in tests.index


def test_value_kpis():
    bt = D.demo_backtests()
    k = F.value_kpis(bt["wind"]["point"], bt["price"]["quantile"])
    assert "capture_price" in k and "cfar_proxy" in k
    assert k["cfar_proxy"] >= 0  # P10 price gives lower revenue than median


def test_app_imports_without_running():
    # importing must not start Streamlit (all st.* calls are inside main())
    import energyfc.dashboard.app as app
    assert hasattr(app, "main")
