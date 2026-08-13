# finance-projects

Python package, CLI `fp`. Three in-depth tools:

- `fp dcf` — SEC companyfacts → free-cash-flow DCF + two-way sensitivity
- `fp portfolio` — efficient frontier, max Sharpe, risk parity, walk-forward vs equal weight
- `fp options` — Black-Scholes, CRR binomial (EU/American), Monte Carlo, implied vol, Greeks plots

Not investment advice. Unit tests must pass without the network (`pytest`). Live EDGAR/Yahoo calls are opt-in.

Use a User-Agent with a real contact when hitting SEC (required by EDGAR).
