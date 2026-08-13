from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from finance_projects.portfolio.backtest import BacktestResult
from finance_projects.portfolio.optimize import WeightSet
from finance_projects.reporting import df_to_md, savefig, write_markdown


def write_portfolio_report(
    title: str,
    prices: pd.DataFrame,
    books: list[WeightSet],
    frontier: pd.DataFrame,
    backtest: BacktestResult,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(frontier["ann_vol"], frontier["ann_return"], lw=1.4, label="Efficient frontier")
    for book in books:
        ax.scatter(book.ann_vol, book.ann_return, s=40, zorder=3, label=book.name)
    ax.set_xlabel("Annualized volatility")
    ax.set_ylabel("Annualized return")
    ax.set_title("Mean-variance frontier vs named portfolios")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    front_plot = savefig("portfolio_frontier.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    backtest.equity.plot(ax=ax)
    ax.set_title(f"Walk-forward ({backtest.method}) vs equal weight")
    ax.set_xlabel("Date")
    ax.set_ylabel("Growth of $1")
    ax.grid(True, alpha=0.3)
    eq_plot = savefig("portfolio_walkforward.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    pd.DataFrame({b.name: b.weights for b in books}).fillna(0).plot(kind="bar", ax=ax)
    ax.set_title("Weights by method")
    ax.set_ylabel("Weight")
    ax.set_xlabel("Ticker")
    ax.grid(True, axis="y", alpha=0.3)
    w_plot = savefig("portfolio_weights.png")

    tables = []
    for b in books:
        tables.append(
            f"### {b.name}\n\nReturn {b.ann_return:.2%} · vol {b.ann_vol:.2%} · Sharpe {b.sharpe:.2f}\n\n"
            + df_to_md(b.weights.to_frame("weight"))
        )
    body = f"""
# Portfolio optimization — {title}

Long-only. Covariance is Ledoit-Wolf shrinkage via PyPortfolioOpt. Risk parity is equal risk contribution on that covariance. HRP is PyPortfolioOpt `HRPOpt`. Walk-forward rebalances on quarter-end with a 252-day lookback.

Not investment advice. Past returns are not a forecast.

## Named portfolios

{chr(10).join(tables)}

## Walk-forward

{df_to_md(backtest.stats)}

- Frontier: `{front_plot.name}`
- Equity curves: `{eq_plot.name}`
- Weights: `{w_plot.name}`
"""
    write_markdown("portfolio.md", body)
