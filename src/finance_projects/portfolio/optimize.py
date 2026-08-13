"""Mean-variance, max Sharpe, min vol, HRP, and equal-risk-contribution parity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from pypfopt import EfficientFrontier, expected_returns, risk_models
from pypfopt.hierarchical_portfolio import HRPOpt
from scipy.optimize import minimize

from finance_projects import TRADING_DAYS


@dataclass
class WeightSet:
    name: str
    weights: pd.Series
    ann_return: float
    ann_vol: float
    sharpe: float


def _mu_cov(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    mu = expected_returns.mean_historical_return(prices, frequency=TRADING_DAYS)
    cov = risk_models.CovarianceShrinkage(prices, frequency=TRADING_DAYS).ledoit_wolf()
    return mu, cov


def _stats(weights: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float) -> tuple[float, float, float]:
    w = weights.reindex(mu.index).fillna(0.0).to_numpy()
    ret = float(w @ mu.to_numpy())
    vol = float(np.sqrt(w @ cov.to_numpy() @ w))
    sharpe = (ret - rf) / vol if vol > 0 else 0.0
    return ret, vol, sharpe


def _pack(name: str, raw: dict[str, float], mu: pd.Series, cov: pd.DataFrame, rf: float) -> WeightSet:
    weights = pd.Series(raw, dtype=float)
    weights = weights / weights.sum()
    ret, vol, sharpe = _stats(weights, mu, cov, rf)
    return WeightSet(name=name, weights=weights.sort_values(ascending=False), ann_return=ret, ann_vol=vol, sharpe=sharpe)


def max_sharpe(prices: pd.DataFrame, rf: float = 0.04) -> WeightSet:
    mu, cov = _mu_cov(prices)
    ef = EfficientFrontier(mu, cov)
    try:
        ef.max_sharpe(risk_free_rate=rf)
    except ValueError:
        # Tangency is undefined when every asset's mu is <= rf (short windows, high rf).
        ef = EfficientFrontier(mu, cov)
        ef.min_volatility()
    return _pack("max_sharpe", ef.clean_weights(), mu, cov, rf)


def min_volatility(prices: pd.DataFrame, rf: float = 0.04) -> WeightSet:
    mu, cov = _mu_cov(prices)
    ef = EfficientFrontier(mu, cov)
    ef.min_volatility()
    return _pack("min_volatility", ef.clean_weights(), mu, cov, rf)


def hrp(prices: pd.DataFrame, rf: float = 0.04) -> WeightSet:
    mu, cov = _mu_cov(prices)
    rets = prices.pct_change().dropna()
    model = HRPOpt(returns=rets, cov_matrix=cov)
    raw = model.optimize()
    return _pack("hrp", raw, mu, cov, rf)


def risk_parity(prices: pd.DataFrame, rf: float = 0.04) -> WeightSet:
    """Equal risk contribution (long-only). Uses Ledoit-Wolf cov from PyPortfolioOpt."""
    mu, cov = _mu_cov(prices)
    sigma = cov.to_numpy()
    n = sigma.shape[0]

    def objective(w: np.ndarray) -> float:
        mrc = sigma @ w
        rc = w * mrc
        target = rc.mean()
        return float(np.sum((rc - target) ** 2))

    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0)] * n
    w0 = np.ones(n) / n
    res = minimize(objective, w0, bounds=bounds, constraints=cons, method="SLSQP")
    if not res.success:
        raise RuntimeError(res.message)
    raw = {ticker: float(w) for ticker, w in zip(cov.index, res.x)}
    return _pack("risk_parity", raw, mu, cov, rf)


def equal_weight(prices: pd.DataFrame, rf: float = 0.04) -> WeightSet:
    mu, cov = _mu_cov(prices)
    n = len(mu)
    raw = {t: 1.0 / n for t in mu.index}
    return _pack("equal_weight", raw, mu, cov, rf)


def efficient_frontier_points(prices: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    mu, cov = _mu_cov(prices)
    rets, vols = [], []
    targets = np.linspace(float(mu.min()), float(mu.max()), n)
    for target in targets:
        ef = EfficientFrontier(mu, cov)
        try:
            ef.efficient_return(target)
            ret, vol, _ = ef.portfolio_performance()
            rets.append(ret)
            vols.append(vol)
        except Exception:
            continue
    return pd.DataFrame({"ann_vol": vols, "ann_return": rets})
