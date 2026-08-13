from __future__ import annotations

import matplotlib.pyplot as plt

from finance_projects.dcf.model import DCFAssumptions, DCFResult, Historical
from finance_projects.dcf.sensitivity import (
    grid_stats,
    sensitivity_growth_margin,
    sensitivity_wacc_growth,
)
from finance_projects.reporting import df_to_md, savefig, write_markdown


def write_dcf_report(
    ticker: str,
    hist: Historical,
    assumptions: DCFAssumptions,
    result: DCFResult,
) -> None:
    wacc_g = sensitivity_wacc_growth(hist, assumptions)
    g_m = sensitivity_growth_margin(hist, assumptions)
    stats = grid_stats(wacc_g, result)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    im = ax.imshow(wacc_g.to_numpy(), cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(wacc_g.columns)), labels=list(wacc_g.columns), rotation=30, ha="right")
    ax.set_yticks(range(len(wacc_g.index)), labels=list(wacc_g.index))
    ax.set_title(f"{ticker} value / share — WACC vs terminal growth")
    ax.set_xlabel("Terminal growth")
    ax.set_ylabel("WACC")
    fig.colorbar(im, ax=ax, label="USD / share")
    heat = savefig(f"dcf_{ticker.lower()}_wacc_growth.png")

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(hist.revenue.index, hist.revenue.values, marker="o", label="Revenue")
    ax.plot(hist.fcf.index, hist.fcf.values, marker="o", label="FCF (OCF - |capex|)")
    ax.set_title(f"{ticker} historical revenue and FCF")
    ax.set_xlabel("Fiscal year")
    ax.set_ylabel("USD")
    ax.legend()
    ax.grid(True, alpha=0.3)
    hist_plot = savefig(f"dcf_{ticker.lower()}_history.png")

    warns = "\n".join(f"- {w}" for w in result.warnings) or "- None"
    body = f"""
# {ticker} FCF DCF

Not investment advice. Filings via SEC companyfacts. FCF = operating cash flow − |capex|.

## Headline

| Item | Value |
| --- | ---: |
| Enterprise value | {result.enterprise_value:,.0f} |
| Less net debt | {hist.net_debt:,.0f} |
| Equity value | {result.equity_value:,.0f} |
| Diluted shares | {hist.shares:,.0f} |
| **Value / share** | **{result.value_per_share:,.2f}** |
| PV explicit FCF | {result.pv_explicit:,.0f} |
| PV terminal | {result.pv_terminal:,.0f} |
| Terminal share of EV | {result.implied_terminal_share:.1%} |

Assumptions: WACC {assumptions.wacc:.2%}, terminal g {assumptions.terminal_growth:.2%}, fade-to CAGR {assumptions.fade_to_cagr:.2%}, tax {assumptions.tax_rate:.0%}, mid-year {assumptions.mid_year}.

## Warnings

{warns}

## Projected FCF

{df_to_md(result.projected.reset_index())}

## Sensitivity: WACC × terminal growth (USD / share)

{df_to_md(wacc_g)}

Grid min {stats['min']:,.2f} / median {stats['median']:,.2f} / max {stats['max']:,.2f}. Heatmap: `{heat.name}`.

## Sensitivity: revenue CAGR × FCF margin (USD / share)

{df_to_md(g_m)}

History chart: `{hist_plot.name}`.
"""
    write_markdown(f"dcf_{ticker.lower()}.md", body)
