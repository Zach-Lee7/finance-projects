"""Free-cash-flow to firm DCF with explicit forecast and Gordon terminal value."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Historical:
    years: list[int]
    revenue: pd.Series
    fcf: pd.Series
    ebit: pd.Series | None
    shares: float
    net_debt: float
    cash: float
    total_debt: float


@dataclass
class DCFAssumptions:
    forecast_years: int = 5
    revenue_cagr: float | None = None
    fade_to_cagr: float = 0.03
    fcf_margin: float | None = None
    wacc: float = 0.09
    terminal_growth: float = 0.025
    tax_rate: float = 0.21
    mid_year: bool = True


@dataclass
class DCFResult:
    enterprise_value: float
    equity_value: float
    value_per_share: float
    pv_explicit: float
    pv_terminal: float
    implied_terminal_share: float
    projected: pd.DataFrame
    warnings: list[str] = field(default_factory=list)


def trailing_cagr(series: pd.Series, periods: int = 4) -> float:
    s = series.dropna().astype(float)
    if len(s) < 2:
        return 0.04
    n = min(periods, len(s) - 1)
    start, end = float(s.iloc[-(n + 1)]), float(s.iloc[-1])
    if start <= 0 or end <= 0:
        return 0.04
    return float((end / start) ** (1 / n) - 1)


def mean_margin(revenue: pd.Series, fcf: pd.Series, last: int = 3) -> float:
    r = revenue.dropna().astype(float).iloc[-last:]
    f = fcf.reindex(r.index).astype(float)
    aligned = pd.DataFrame({"r": r, "f": f}).dropna()
    aligned = aligned[aligned["r"] > 0]
    if aligned.empty:
        return 0.08
    return float((aligned["f"] / aligned["r"]).mean())


def project_fcf(hist: Historical, assumptions: DCFAssumptions) -> pd.DataFrame:
    last_year = int(hist.revenue.index[-1])
    last_rev = float(hist.revenue.iloc[-1])
    g0 = assumptions.revenue_cagr if assumptions.revenue_cagr is not None else trailing_cagr(hist.revenue)
    margin = assumptions.fcf_margin if assumptions.fcf_margin is not None else mean_margin(hist.revenue, hist.fcf)
    n = assumptions.forecast_years
    rows = []
    rev = last_rev
    for t in range(1, n + 1):
        w = (t - 1) / max(n - 1, 1)
        g = g0 * (1 - w) + assumptions.fade_to_cagr * w
        rev = rev * (1 + g)
        fcf = rev * margin
        rows.append({"year": last_year + t, "t": t, "growth": g, "revenue": rev, "fcf": fcf, "fcf_margin": margin})
    return pd.DataFrame(rows).set_index("year")


def discount_factor(wacc: float, t: float, mid_year: bool) -> float:
    time = t - 0.5 if mid_year else t
    return 1.0 / (1.0 + wacc) ** time


def run_dcf(hist: Historical, assumptions: DCFAssumptions) -> DCFResult:
    warnings: list[str] = []
    projected = project_fcf(hist, assumptions)
    if assumptions.wacc <= assumptions.terminal_growth:
        raise ValueError("WACC must exceed terminal growth")
    if assumptions.terminal_growth > 0.05:
        warnings.append("Terminal growth > 5% is usually aggressive versus nominal GDP.")
    pvs = []
    for _, row in projected.iterrows():
        pvs.append(row["fcf"] * discount_factor(assumptions.wacc, row["t"], assumptions.mid_year))
    projected["pv_fcf"] = pvs
    pv_explicit = float(np.sum(pvs))
    last_fcf = float(projected["fcf"].iloc[-1])
    g = assumptions.terminal_growth
    terminal_fcf = last_fcf * (1 + g)
    terminal_value = terminal_fcf / (assumptions.wacc - g)
    pv_terminal = terminal_value * discount_factor(
        assumptions.wacc, float(projected["t"].iloc[-1]), assumptions.mid_year
    )
    ev = pv_explicit + pv_terminal
    equity = ev - hist.net_debt
    if hist.shares <= 0:
        raise ValueError("shares must be positive")
    vps = equity / hist.shares
    implied = pv_terminal / ev if ev else 0.0
    if implied > 0.8:
        warnings.append("More than 80% of EV is terminal value; explicit period may be too short.")
    if last_fcf <= 0:
        warnings.append("Latest projected FCF is non-positive; Gordon terminal value is not meaningful.")
    return DCFResult(
        enterprise_value=ev,
        equity_value=equity,
        value_per_share=vps,
        pv_explicit=pv_explicit,
        pv_terminal=pv_terminal,
        implied_terminal_share=implied,
        projected=projected,
        warnings=warnings,
    )
