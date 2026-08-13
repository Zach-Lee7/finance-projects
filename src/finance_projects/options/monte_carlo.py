"""GBM Monte Carlo pricer with antithetic variates and optional BS control variate."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from finance_projects.options.black_scholes import black_scholes


@dataclass(frozen=True)
class MCResult:
    price: float
    stderr: float
    paths: int
    antithetic: bool
    control_variate: bool


def monte_carlo_price(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    paths: int = 50_000,
    put: bool = False,
    antithetic: bool = True,
    control_variate: bool = True,
    seed: int = 7,
) -> MCResult:
    if paths < 100:
        raise ValueError("paths must be >= 100")
    rng = np.random.default_rng(seed)
    n = paths // 2 if antithetic else paths
    z = rng.standard_normal(n)
    drift = (rate - dividend - 0.5 * vol * vol) * tenor
    shock = vol * np.sqrt(tenor)

    def terminal(noise: np.ndarray) -> np.ndarray:
        return spot * np.exp(drift + shock * noise)

    s_t = terminal(z)
    if antithetic:
        s_t = np.concatenate([s_t, terminal(-z)])
    disc = np.exp(-rate * tenor)
    payoff = np.maximum(strike - s_t, 0.0) if put else np.maximum(s_t - strike, 0.0)
    discounted = disc * payoff

    used_cv = False
    if control_variate and not put:
        # ST * e^{-rT} has known mean S e^{-qT}; use as control for the call via put-call on ST.
        control = disc * s_t
        control_mean = spot * np.exp(-dividend * tenor)
        cov = np.cov(discounted, control, ddof=1)
        beta = cov[0, 1] / cov[1, 1]
        discounted = discounted - beta * (control - control_mean)
        used_cv = True

    price = float(np.mean(discounted))
    stderr = float(np.std(discounted, ddof=1) / np.sqrt(discounted.size))
    return MCResult(
        price=price,
        stderr=stderr,
        paths=int(discounted.size),
        antithetic=antithetic,
        control_variate=used_cv,
    )


def bs_error_vs_mc(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    **mc_kwargs: object,
) -> float:
    bs = black_scholes(spot, strike, rate, dividend, vol, tenor).price
    mc = monte_carlo_price(spot, strike, rate, dividend, vol, tenor, **mc_kwargs)  # type: ignore[arg-type]
    return abs(bs - mc.price)
