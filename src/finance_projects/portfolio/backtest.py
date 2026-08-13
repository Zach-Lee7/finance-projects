"""Quarterly walk-forward backtest vs equal weight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from finance_projects.portfolio.optimize import max_sharpe, risk_parity


@dataclass
class BacktestResult:
    equity: pd.DataFrame
    stats: pd.DataFrame
    method: str


def _perf(equity: pd.Series) -> dict[str, float]:
    rets = equity.pct_change().dropna()
    if rets.empty:
        return {"cagr": 0.0, "vol": 0.0, "sharpe": 0.0, "max_drawdown": 0.0}
    years = (equity.index[-1] - equity.index[0]).days / 365.25
    cagr = float(equity.iloc[-1] ** (1 / max(years, 1e-6)) - 1) if years > 0 else 0.0
    vol = float(rets.std() * np.sqrt(252))
    sharpe = float(rets.mean() * 252 / vol) if vol else 0.0
    dd = equity / equity.cummax() - 1.0
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "max_drawdown": float(dd.min())}


def walk_forward(
    prices: pd.DataFrame,
    lookback: int = 252,
    rebalance: str = "QE",
    method: str = "max_sharpe",
    rf: float = 0.04,
) -> BacktestResult:
    """Rebalance on quarter ends using a trailing lookback window."""
    rets = prices.pct_change().fillna(0.0)
    dates = prices.resample(rebalance).last().index.intersection(prices.index)
    dates = [d for d in dates if prices.index.get_loc(d) >= lookback]
    if len(dates) < 2:
        raise ValueError("Not enough history for walk-forward (need lookback + 2 rebalance dates)")

    w_hist = []
    for d in dates:
        loc = prices.index.get_loc(d)
        window = prices.iloc[loc - lookback : loc + 1]
        if method == "risk_parity":
            ws = risk_parity(window, rf=rf).weights
        else:
            ws = max_sharpe(window, rf=rf).weights
        w_hist.append(ws.reindex(prices.columns).fillna(0.0).rename(d))
    weights = pd.DataFrame(w_hist).reindex(prices.index).ffill().fillna(0.0)
    port = (weights.shift(1).fillna(0.0) * rets).sum(axis=1)
    eq = (1 + port).cumprod()
    eq_ew = (1 + rets.mean(axis=1)).cumprod()
    equity = pd.DataFrame({"strategy": eq, "equal_weight": eq_ew})
    stats = pd.DataFrame({col: _perf(equity[col]) for col in equity.columns}).T
    return BacktestResult(equity=equity, stats=stats, method=method)
