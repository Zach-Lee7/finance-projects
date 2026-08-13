"""Cox-Ross-Rubinstein binomial tree. European or American."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BinomialResult:
    price: float
    delta: float
    gamma: float
    steps: int
    american: bool


def _crr_params(rate: float, dividend: float, vol: float, tenor: float, steps: int) -> tuple[float, float, float, float]:
    dt = tenor / steps
    u = float(np.exp(vol * np.sqrt(dt)))
    d = 1.0 / u
    growth = float(np.exp((rate - dividend) * dt))
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"risk-neutral p={p:.4f} outside (0,1); check inputs")
    disc = float(np.exp(-rate * dt))
    return u, d, p, disc


def price_only(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    steps: int,
    put: bool,
    american: bool,
) -> float:
    if steps < 1 or tenor <= 0:
        return max(strike - spot, 0.0) if put else max(spot - strike, 0.0)
    u, d, p, disc = _crr_params(rate, dividend, vol, tenor, steps)
    j = np.arange(steps + 1)
    spots = spot * (u**j) * (d ** (steps - j))
    payoff = np.maximum(strike - spots, 0.0) if put else np.maximum(spots - strike, 0.0)
    for n in range(steps - 1, -1, -1):
        payoff = disc * (p * payoff[1:] + (1.0 - p) * payoff[:-1])
        if american:
            spots_n = spot * (u ** np.arange(n + 1)) * (d ** (n - np.arange(n + 1)))
            exercise = (
                np.maximum(strike - spots_n, 0.0) if put else np.maximum(spots_n - strike, 0.0)
            )
            payoff = np.maximum(payoff, exercise)
    return float(payoff[0])


def crr_price(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    steps: int = 200,
    put: bool = False,
    american: bool = False,
) -> BinomialResult:
    if steps < 2:
        raise ValueError("steps must be >= 2")
    price = price_only(spot, strike, rate, dividend, vol, tenor, steps, put, american)
    dt = tenor / steps
    u, d, _, _ = _crr_params(rate, dividend, vol, tenor, steps)
    s_up, s_dn = spot * u, spot * d
    v_up = price_only(s_up, strike, rate, dividend, vol, tenor - dt, steps - 1, put, american)
    v_dn = price_only(s_dn, strike, rate, dividend, vol, tenor - dt, steps - 1, put, american)
    delta = (v_up - v_dn) / (s_up - s_dn)
    s_uu, s_dd = spot * u * u, spot * d * d
    v_uu = price_only(s_uu, strike, rate, dividend, vol, tenor - 2 * dt, steps - 2, put, american)
    v_dd = price_only(s_dd, strike, rate, dividend, vol, tenor - 2 * dt, steps - 2, put, american)
    gamma = ((v_uu - v_up) / (s_uu - s_up) - (v_dn - v_dd) / (s_dn - s_dd)) / (0.5 * (s_uu - s_dd))
    return BinomialResult(
        price=price, delta=float(delta), gamma=float(gamma), steps=steps, american=american
    )
