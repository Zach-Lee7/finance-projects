from __future__ import annotations

import typer

from finance_projects.reporting import ensure_reports

app = typer.Typer(no_args_is_help=True, add_completion=False)
options_app = typer.Typer(no_args_is_help=True)
app.add_typer(options_app, name="options")


@app.command()
def dcf(
    ticker: str = typer.Argument(..., help="US ticker, e.g. AAPL"),
    wacc: float = typer.Option(0.09, help="Discount rate"),
    terminal_growth: float = typer.Option(0.025, "--g", help="Gordon growth"),
    years: int = typer.Option(5, help="Explicit forecast years"),
    rf: float = typer.Option(0.04, help="Risk-free, used if --beta-wacc"),
    erp: float = typer.Option(0.05, help="Equity risk premium if --beta-wacc"),
    beta_wacc: bool = typer.Option(False, help="Estimate WACC from 2y weekly beta vs SPY"),
) -> None:
    """Pull SEC companyfacts and write a FCF DCF + sensitivity tables to reports/."""
    from finance_projects.dcf.edgar import load_historical
    from finance_projects.dcf.model import DCFAssumptions, run_dcf
    from finance_projects.dcf.report import write_dcf_report
    from finance_projects.dcf.wacc import cost_of_equity, levered_beta, wacc as wacc_fn

    ensure_reports()
    hist = load_historical(ticker.upper())
    assumptions = DCFAssumptions(forecast_years=years, wacc=wacc, terminal_growth=terminal_growth)
    if beta_wacc:
        from datetime import date, timedelta

        from finance_projects.portfolio.data import load_prices

        start = (date.today() - timedelta(days=800)).isoformat()
        close = load_prices([ticker.upper(), "SPY"], start=start)
        a = close[ticker.upper()].pct_change().dropna()
        m = close["SPY"].pct_change().dropna()
        beta = levered_beta(a, m)
        ke = cost_of_equity(rf, beta, erp)
        kd = rf + 0.015
        assumptions.wacc = wacc_fn(ke, kd, max(hist.shares, 1.0), max(hist.total_debt, 0.0), assumptions.tax_rate)
        typer.echo(f"beta={beta:.2f} ke={ke:.2%} wacc={assumptions.wacc:.2%}")
    result = run_dcf(hist, assumptions)
    write_dcf_report(ticker.upper(), hist, assumptions, result)
    typer.echo(f"{ticker.upper()} value/share {result.value_per_share:,.2f}  EV {result.enterprise_value:,.0f}")
    typer.echo("Wrote reports/dcf_*.md and charts.")
    for w in result.warnings:
        typer.echo(f"warning: {w}")


@app.command()
def portfolio(
    tickers: list[str] = typer.Argument(..., help="Universe, e.g. AAPL MSFT GOOG AMZN META"),
    start: str = typer.Option("2018-01-01"),
    rf: float = typer.Option(0.04),
    method: str = typer.Option("max_sharpe", help="Walk-forward method: max_sharpe or risk_parity"),
) -> None:
    """Frontier, max Sharpe, min vol, HRP, risk parity, and a walk-forward backtest."""
    from finance_projects.portfolio.backtest import walk_forward
    from finance_projects.portfolio.data import load_prices
    from finance_projects.portfolio.optimize import (
        equal_weight,
        efficient_frontier_points,
        hrp,
        max_sharpe,
        min_volatility,
        risk_parity,
    )
    from finance_projects.portfolio.report import write_portfolio_report

    ensure_reports()
    tickers = [t.upper() for t in tickers]
    prices = load_prices(tickers, start=start)
    books = [
        equal_weight(prices, rf),
        max_sharpe(prices, rf),
        min_volatility(prices, rf),
        hrp(prices, rf),
        risk_parity(prices, rf),
    ]
    frontier = efficient_frontier_points(prices)
    bt = walk_forward(prices, method=method, rf=rf)
    write_portfolio_report(", ".join(tickers), prices, books, frontier, bt)
    typer.echo(bt.stats.to_string(float_format=lambda x: f"{x:.2%}"))
    typer.echo("Wrote reports/portfolio.md and charts.")


@options_app.command("price")
def options_price(
    spot: float = typer.Option(100.0, "--s"),
    strike: float = typer.Option(100.0, "--k"),
    rate: float = typer.Option(0.04, "--r"),
    dividend: float = typer.Option(0.0, "--q"),
    vol: float = typer.Option(0.2, "--sigma"),
    tenor: float = typer.Option(1.0, "--t", help="Years"),
    put: bool = typer.Option(False),
    steps: int = typer.Option(200),
    paths: int = typer.Option(40_000),
) -> None:
    """Black-Scholes, CRR binomial (EU + American), Monte Carlo, implied vol round-trip."""
    from finance_projects.options.binomial import crr_price
    from finance_projects.options.black_scholes import black_scholes, put_call_parity_gap
    from finance_projects.options.implied_vol import implied_vol
    from finance_projects.options.monte_carlo import monte_carlo_price

    call = black_scholes(spot, strike, rate, dividend, vol, tenor, put=False)
    put_bs = black_scholes(spot, strike, rate, dividend, vol, tenor, put=True)
    chosen = put_bs if put else call
    eu = crr_price(spot, strike, rate, dividend, vol, tenor, steps=steps, put=put, american=False)
    am = crr_price(spot, strike, rate, dividend, vol, tenor, steps=steps, put=put, american=True)
    mc = monte_carlo_price(spot, strike, rate, dividend, vol, tenor, paths=paths, put=put)
    iv = implied_vol(chosen.price, spot, strike, rate, dividend, tenor, put=put)
    gap = put_call_parity_gap(call.price, put_bs.price, spot, strike, rate, dividend, tenor)
    typer.echo(f"BS price {chosen.price:.6f}  delta {chosen.delta:.4f}  gamma {chosen.gamma:.6f}  vega {chosen.vega:.4f}")
    typer.echo(f"BS theta {chosen.theta:.4f}  rho {chosen.rho:.4f}")
    typer.echo(f"Binomial EU {eu.price:.6f}  AM {am.price:.6f}  (steps={steps})")
    typer.echo(f"Monte Carlo {mc.price:.6f}  stderr {mc.stderr:.6f}  paths {mc.paths}")
    typer.echo(f"Implied vol from BS price {iv:.6f}  (input {vol:.6f})")
    typer.echo(f"Put-call parity gap {gap:.2e}")


@options_app.command("greeks")
def options_greeks(
    strike: float = typer.Option(100.0, "--k"),
    rate: float = typer.Option(0.04, "--r"),
    dividend: float = typer.Option(0.0, "--q"),
    vol: float = typer.Option(0.2, "--sigma"),
    tenor: float = typer.Option(1.0, "--t"),
    put: bool = typer.Option(False),
) -> None:
    """Write Greeks-vs-spot and price heatmap PNGs to reports/."""
    from finance_projects.options.visualize import plot_greeks_vs_spot, plot_price_heatmap

    ensure_reports()
    a = plot_greeks_vs_spot(strike, rate, dividend, vol, tenor, put=put)
    b = plot_price_heatmap(strike, rate, dividend, tenor, put=put)
    typer.echo(f"Wrote {a} and {b}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
