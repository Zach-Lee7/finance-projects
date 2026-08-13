"""Price download with on-disk cache. Tests should pass a DataFrame instead."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from finance_projects import CACHE


def load_prices(
    tickers: list[str],
    start: str = "2018-01-01",
    end: str | None = None,
    cache: bool = True,
) -> pd.DataFrame:
    CACHE.mkdir(parents=True, exist_ok=True)
    key = "_".join(sorted(t.upper() for t in tickers)) + f"_{start}_{end or 'latest'}.csv"
    path = CACHE / key
    if cache and path.exists():
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df
    import yfinance as yf

    raw = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=False,
    )
    if raw.empty:
        raise ValueError("yfinance returned no rows")
    px = _close_frame(raw, tickers)
    px = px.dropna(how="all").ffill().dropna()
    px.columns = [str(c).upper() for c in px.columns]
    if cache:
        px.to_csv(path)
    return px


def _close_frame(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Normalize yfinance output across 0.2.x column layouts."""
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            px = raw["Close"]
        elif "Adj Close" in raw.columns.get_level_values(0):
            px = raw["Adj Close"]
        elif "Close" in raw.columns.get_level_values(-1):
            px = raw.xs("Close", axis=1, level=-1)
        else:
            px = raw
        if isinstance(px, pd.Series):
            px = px.to_frame(tickers[0].upper())
        return px
    if "Close" in raw.columns:
        px = raw[["Close"]].copy()
        px.columns = [tickers[0].upper()]
        return px
    px = raw.copy()
    if len(tickers) == 1 and px.shape[1] == 1:
        px.columns = [tickers[0].upper()]
    return px


def load_fixture(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    df.columns = [str(c).upper() for c in df.columns]
    return df.dropna()
