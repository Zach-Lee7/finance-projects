"""Greeks visualizer: 1D curves and a price heatmap vs spot and vol."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from finance_projects.options.black_scholes import black_scholes
from finance_projects.reporting import savefig


def plot_greeks_vs_spot(
    strike: float,
    rate: float,
    dividend: float,
    vol: float,
    tenor: float,
    put: bool = False,
    spot_min: float | None = None,
    spot_max: float | None = None,
) -> Path:
    lo = spot_min or strike * 0.6
    hi = spot_max or strike * 1.4
    spots = np.linspace(lo, hi, 80)
    delta, gamma, vega, theta = [], [], [], []
    for s in spots:
        g = black_scholes(float(s), strike, rate, dividend, vol, tenor, put=put)
        delta.append(g.delta)
        gamma.append(g.gamma)
        vega.append(g.vega)
        theta.append(g.theta)
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    series = [
        (axes[0, 0], spots, delta, "Delta"),
        (axes[0, 1], spots, gamma, "Gamma"),
        (axes[1, 0], spots, vega, "Vega (per 1.00 vol)"),
        (axes[1, 1], spots, theta, "Theta (per year)"),
    ]
    for ax, x, y, title in series:
        ax.plot(x, y, color="#1f3a5f")
        ax.axvline(strike, color="#888", lw=0.8, ls="--")
        ax.set_title(title)
        ax.set_xlabel("Spot")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
    fig.suptitle(("Put" if put else "Call") + f" Greeks vs spot  K={strike:g}  σ={vol:g}  T={tenor:g}")
    return savefig("options_greeks_vs_spot.png")


def plot_price_heatmap(
    strike: float,
    rate: float,
    dividend: float,
    tenor: float,
    put: bool = False,
) -> Path:
    spots = np.linspace(strike * 0.7, strike * 1.3, 40)
    vols = np.linspace(0.08, 0.6, 40)
    grid = np.zeros((len(vols), len(spots)))
    for i, vol in enumerate(vols):
        for j, s in enumerate(spots):
            grid[i, j] = black_scholes(float(s), strike, rate, dividend, float(vol), tenor, put=put).price
    fig, ax = plt.subplots(figsize=(8, 5.5))
    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[spots[0], spots[-1], vols[0], vols[-1]],
        cmap="viridis",
    )
    fig.colorbar(im, ax=ax, label="Option price")
    ax.set_xlabel("Spot")
    ax.set_ylabel("Volatility")
    ax.set_title(("Put" if put else "Call") + f" price heatmap  K={strike:g}  T={tenor:g}")
    return savefig("options_price_heatmap.png")
