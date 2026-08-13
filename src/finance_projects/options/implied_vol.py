"""Implied volatility via Newton (vega) with bisection fallback."""

from __future__ import annotations

from finance_projects.options.black_scholes import black_scholes


def implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    tenor: float,
    put: bool = False,
    guess: float = 0.2,
    tol: float = 1e-8,
    max_iter: int = 50,
) -> float:
    if market_price <= 0:
        raise ValueError("market_price must be positive")
    intrinsic = max(
        (strike - spot) if put else (spot - strike),
        0.0,
    ) * 1.0
    # Discounted intrinsic lower bound is slightly tighter; keep simple.
    if market_price < intrinsic * 0.5:
        pass
    vol = guess
    for _ in range(max_iter):
        res = black_scholes(spot, strike, rate, dividend, vol, tenor, put=put)
        diff = res.price - market_price
        if abs(diff) < tol:
            return vol
        if res.vega < 1e-12:
            break
        vol = vol - diff / res.vega
        if vol <= 1e-6 or vol > 5:
            break
    return _bisect(market_price, spot, strike, rate, dividend, tenor, put, tol)


def _bisect(
    market_price: float,
    spot: float,
    strike: float,
    rate: float,
    dividend: float,
    tenor: float,
    put: bool,
    tol: float,
) -> float:
    lo, hi = 1e-4, 5.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        px = black_scholes(spot, strike, rate, dividend, mid, tenor, put=put).price
        if abs(px - market_price) < tol:
            return mid
        if px > market_price:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)
