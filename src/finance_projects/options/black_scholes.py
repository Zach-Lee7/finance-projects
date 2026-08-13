"""Black-Scholes-Merton (continuous dividend yield)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


def _d1_d2(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
) -> tuple[float, float]:
    if tenor <= 0:
        raise ValueError("tenor must be positive")
    if vol <= 0:
        raise ValueError("vol must be positive")
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    vol_sqrt_t = vol * np.sqrt(tenor)
    d1 = (np.log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * tenor) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return float(d1), float(d2)


@dataclass(frozen=True)
class BSResult:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float
    d1: float
    d2: float


def black_scholes(
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    put: bool = False,
) -> BSResult:
    """Return price and Greeks. Vega is per 1.00 vol (not per 1%). Theta is per year."""
    d1, d2 = _d1_d2(spot, strike, rate, dividend, vol, tenor)
    disc_q = np.exp(-dividend * tenor)
    disc_r = np.exp(-rate * tenor)
    sqrt_t = np.sqrt(tenor)
    nd1 = norm.pdf(d1)
    if put:
        price = strike * disc_r * norm.cdf(-d2) - spot * disc_q * norm.cdf(-d1)
        delta = -disc_q * norm.cdf(-d1)
        theta = (
            -spot * disc_q * nd1 * vol / (2 * sqrt_t)
            + rate * strike * disc_r * norm.cdf(-d2)
            - dividend * spot * disc_q * norm.cdf(-d1)
        )
        rho = -strike * tenor * disc_r * norm.cdf(-d2)
    else:
        price = spot * disc_q * norm.cdf(d1) - strike * disc_r * norm.cdf(d2)
        delta = disc_q * norm.cdf(d1)
        theta = (
            -spot * disc_q * nd1 * vol / (2 * sqrt_t)
            - rate * strike * disc_r * norm.cdf(d2)
            + dividend * spot * disc_q * norm.cdf(d1)
        )
        rho = strike * tenor * disc_r * norm.cdf(d2)
    gamma = disc_q * nd1 / (spot * vol * sqrt_t)
    vega = spot * disc_q * nd1 * sqrt_t
    return BSResult(
        price=float(price),
        delta=float(delta),
        gamma=float(gamma),
        vega=float(vega),
        theta=float(theta),
        rho=float(rho),
        d1=d1,
        d2=d2,
    )


def put_call_parity_gap(
    call: float,
    put: float,
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    tenor: float,
) -> float:
    """C - P - (S e^{-qT} - K e^{-rT}). Zero within float noise for European BS."""
    return call - put - (spot * np.exp(-dividend * tenor) - strike * np.exp(-rate * tenor))
