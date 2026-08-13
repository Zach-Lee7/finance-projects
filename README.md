# Finance projects

Three recruiter-facing Python tools in one package: a **DCF from SEC filings**, a **portfolio optimizer**, and an **options pricing toolkit**. Depth over quantity — each command writes a markdown report plus charts under `reports/`.

Python 3.11+.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
fp --help
pytest
```

CLI entry point: `fp`. Not investment advice.

## 1. DCF / valuation automation

Pulls [SEC companyfacts](https://www.sec.gov/edgar/sec-api-documentation) (cached under `data/cache/`), maps XBRL tags to annual series, and builds a free-cash-flow-to-firm model.

**Mechanics**

- Revenue and operating cash flow from FY 10-K facts; FCF = OCF − |capex|
- Explicit forecast fades historical revenue CAGR toward a long-run rate
- FCF margin held at a trailing mean (override with assumptions)
- Gordon growth terminal value; mid-year discounting by default
- Two-way sensitivity: WACC × terminal g, and revenue CAGR × FCF margin
- Optional CAPM WACC from 2y weekly beta vs SPY (`--beta-wacc`)

```bash
fp dcf AAPL
fp dcf MSFT --wacc 0.085 --g 0.025 --years 7
fp dcf NVDA --beta-wacc
```

Outputs: `reports/dcf_<ticker>.md`, WACC heatmap, history plot.

EDGAR requires a descriptive User-Agent with a contact. This repo uses `finance-projects/0.1 (Zach-Lee7; zachary.lee@utahtech.edu)`.

## 2. Portfolio optimizer

Long-only mean-variance via [PyPortfolioOpt](https://pyportfolioopt.readthedocs.io/): Ledoit-Wolf covariance, max Sharpe, min volatility, hierarchical risk parity, plus an **equal-risk-contribution** solver (SLSQP on the same shrunk covariance — not a 1/n wrapper).

Walk-forward: quarter-end rebalance, 252-day lookback, vs equal weight.

```bash
fp portfolio AAPL MSFT GOOG AMZN META --start 2018-01-01
fp portfolio AAPL MSFT JPM XOM --method risk_parity
```

Outputs: `reports/portfolio.md`, frontier, weights, equity curves.

Prices come from Yahoo Finance and are cached as CSV. Tests never hit the network — they use an in-memory fixture.

## 3. Options pricing toolkit

- **Black-Scholes-Merton** with continuous dividend yield; Greeks (vega per 1.00 vol, theta per year)
- **Cox-Ross-Rubinstein** binomial: European and American, tree Greeks
- **GBM Monte Carlo** with antithetic variates and a BS control variate on calls
- **Implied vol**: Newton on vega, bisection fallback
- **Visualizer**: Greeks vs spot + price heatmap (spot × vol)

```bash
fp options price --s 100 --k 100 --r 0.05 --sigma 0.2 --t 1
fp options greeks --k 100 --sigma 0.2 --t 1
```

## Tests

Offline only. Known BS values, put-call parity, CRR → BS convergence, American ≥ European put, DCF on synthetic history, portfolio weights and walk-forward on a generated price panel.

```bash
pytest
```

## Layout

```
src/finance_projects/
  dcf/          edgar, FCF model, WACC, sensitivity, report
  portfolio/    prices, PyPortfolioOpt + ERC, walk-forward, report
  options/      BS, binomial, Monte Carlo, IV, plots
  cli.py        fp
tests/          pytest, no network
```

## Disclaimer

Research code for a portfolio. Outputs are not recommendations to buy or sell anything.
