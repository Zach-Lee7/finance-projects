from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finance_projects.dcf.model import DCFAssumptions, Historical, run_dcf, trailing_cagr
from finance_projects.dcf.sensitivity import sensitivity_wacc_growth
from finance_projects.options.binomial import crr_price
from finance_projects.options.black_scholes import black_scholes, put_call_parity_gap
from finance_projects.options.implied_vol import implied_vol
from finance_projects.options.monte_carlo import monte_carlo_price
from finance_projects.portfolio.backtest import walk_forward
from finance_projects.portfolio.data import load_fixture
from finance_projects.portfolio.optimize import max_sharpe, risk_parity


def test_black_scholes_atm_call_known_value() -> None:
    # Hull-style ATM: S=K=100, r=0.05, q=0, σ=0.2, T=1
    res = black_scholes(100, 100, 0.05, 0.0, 0.2, 1.0)
    assert res.price == pytest.approx(10.4506, rel=1e-3)
    assert 0.5 < res.delta < 0.7
    put = black_scholes(100, 100, 0.05, 0.0, 0.2, 1.0, put=True)
    gap = put_call_parity_gap(res.price, put.price, 100, 100, 0.05, 0.0, 1.0)
    assert abs(gap) < 1e-10


def test_implied_vol_round_trip() -> None:
    vol = 0.237
    px = black_scholes(100, 105, 0.04, 0.01, vol, 0.75).price
    iv = implied_vol(px, 100, 105, 0.04, 0.01, 0.75)
    assert iv == pytest.approx(vol, rel=1e-4)


def test_binomial_converges_to_bs() -> None:
    bs = black_scholes(100, 100, 0.05, 0.0, 0.2, 1.0).price
    tree = crr_price(100, 100, 0.05, 0.0, 0.2, 1.0, steps=250, american=False)
    assert tree.price == pytest.approx(bs, rel=1e-2)


def test_american_put_ge_european() -> None:
    eu = crr_price(100, 100, 0.05, 0.0, 0.25, 1.0, steps=80, put=True, american=False)
    am = crr_price(100, 100, 0.05, 0.0, 0.25, 1.0, steps=80, put=True, american=True)
    assert am.price >= eu.price - 1e-9


def test_monte_carlo_near_bs() -> None:
    bs = black_scholes(100, 100, 0.05, 0.0, 0.2, 1.0).price
    mc = monte_carlo_price(100, 100, 0.05, 0.0, 0.2, 1.0, paths=30_000, seed=1)
    assert abs(mc.price - bs) < 4 * mc.stderr + 0.15


def _toy_hist() -> Historical:
    years = [2019, 2020, 2021, 2022, 2023]
    rev = pd.Series([100, 110, 121, 130, 140], index=years, dtype=float)
    fcf = pd.Series([10, 11, 12, 13, 14], index=years, dtype=float)
    return Historical(
        years=years,
        revenue=rev,
        fcf=fcf,
        ebit=None,
        shares=10.0,
        net_debt=20.0,
        cash=5.0,
        total_debt=25.0,
    )


def test_dcf_positive_and_monotonic_in_wacc() -> None:
    hist = _toy_hist()
    low = run_dcf(hist, DCFAssumptions(wacc=0.08, terminal_growth=0.02))
    high = run_dcf(hist, DCFAssumptions(wacc=0.12, terminal_growth=0.02))
    assert low.value_per_share > high.value_per_share
    assert low.enterprise_value > 0
    table = sensitivity_wacc_growth(hist, DCFAssumptions())
    assert table.shape[0] >= 4
    assert trailing_cagr(hist.revenue) == pytest.approx(0.0876, rel=1e-2)


def test_dcf_rejects_g_ge_wacc() -> None:
    with pytest.raises(ValueError):
        run_dcf(_toy_hist(), DCFAssumptions(wacc=0.03, terminal_growth=0.04))


def test_portfolio_weights_sum_and_backtest(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2019-01-02", periods=800)
    rets = rng.normal(0.0008, 0.012, size=(len(idx), 4))
    prices = 100 * np.exp(np.cumsum(rets, axis=0))
    df = pd.DataFrame(prices, index=idx, columns=["A", "B", "C", "D"])
    path = tmp_path / "px.csv"
    df.to_csv(path)
    loaded = load_fixture(path)
    ms = max_sharpe(loaded, rf=0.02)
    rp = risk_parity(loaded, rf=0.02)
    assert ms.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert rp.weights.sum() == pytest.approx(1.0, abs=1e-6)
    assert (ms.weights >= -1e-8).all()
    bt = walk_forward(loaded, lookback=252, method="max_sharpe", rf=0.02)
    assert "strategy" in bt.equity.columns
    assert bt.equity["strategy"].iloc[-1] > 0
