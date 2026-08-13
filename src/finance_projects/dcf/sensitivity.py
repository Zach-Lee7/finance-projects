"""Two-way sensitivity tables for a DCF."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pandas as pd

from finance_projects.dcf.model import DCFAssumptions, DCFResult, Historical, run_dcf


def sensitivity_wacc_growth(
    hist: Historical,
    base: DCFAssumptions,
    waccs: list[float] | None = None,
    growths: list[float] | None = None,
) -> pd.DataFrame:
    waccs = waccs or [0.07, 0.08, 0.09, 0.10, 0.11, 0.12]
    growths = growths or [0.015, 0.02, 0.025, 0.03, 0.035]
    data = {}
    for g in growths:
        col = []
        for w in waccs:
            a = deepcopy(base)
            a.wacc, a.terminal_growth = w, g
            try:
                col.append(run_dcf(hist, a).value_per_share)
            except ValueError:
                col.append(np.nan)
        data[f"g={g:.1%}"] = col
    return pd.DataFrame(data, index=[f"WACC={w:.1%}" for w in waccs])


def sensitivity_growth_margin(
    hist: Historical,
    base: DCFAssumptions,
    cagrs: list[float] | None = None,
    margins: list[float] | None = None,
) -> pd.DataFrame:
    cagrs = cagrs or [0.02, 0.04, 0.06, 0.08, 0.10]
    margins = margins or [0.04, 0.06, 0.08, 0.10, 0.12]
    data = {}
    for m in margins:
        col = []
        for c in cagrs:
            a = deepcopy(base)
            a.revenue_cagr, a.fcf_margin = c, m
            col.append(run_dcf(hist, a).value_per_share)
        data[f"m={m:.0%}"] = col
    return pd.DataFrame(data, index=[f"CAGR={c:.0%}" for c in cagrs])


def grid_stats(table: pd.DataFrame, base: DCFResult) -> dict[str, float]:
    flat = table.to_numpy(dtype=float)
    flat = flat[np.isfinite(flat)]
    return {
        "min": float(np.min(flat)),
        "median": float(np.median(flat)),
        "max": float(np.max(flat)),
        "base": base.value_per_share,
    }
