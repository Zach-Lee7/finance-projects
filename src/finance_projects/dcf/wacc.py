"""WACC helpers. Beta is optional; default 1.0 when returns are missing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from finance_projects import TRADING_DAYS


def levered_beta(asset_returns: pd.Series, market_returns: pd.Series) -> float:
    aligned = pd.concat([asset_returns, market_returns], axis=1, join="inner").dropna()
    aligned.columns = ["a", "m"]
    if len(aligned) < 20:
        return 1.0
    cov = np.cov(aligned["a"], aligned["m"], ddof=1)
    var_m = cov[1, 1]
    if var_m <= 0:
        return 1.0
    return float(cov[0, 1] / var_m)


def cost_of_equity(rf: float, beta: float, erp: float) -> float:
    return rf + beta * erp


def wacc(
    ke: float,
    kd: float,
    equity_value: float,
    debt_value: float,
    tax_rate: float,
) -> float:
    v = equity_value + debt_value
    if v <= 0:
        return ke
    return (equity_value / v) * ke + (debt_value / v) * kd * (1 - tax_rate)


def annualize_vol(daily_returns: pd.Series) -> float:
    return float(daily_returns.dropna().std() * np.sqrt(TRADING_DAYS))
