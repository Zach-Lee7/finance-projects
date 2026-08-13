"""SEC EDGAR companyfacts → annual revenue, FCF, shares, net debt."""

from __future__ import annotations

import json
from functools import lru_cache
from typing import Any

import httpx
import pandas as pd

from finance_projects import CACHE, SEC_USER_AGENT
from finance_projects.dcf.model import Historical

HEADERS = {"User-Agent": SEC_USER_AGENT, "Accept": "application/json"}

REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
]
OCF_TAGS = ["NetCashProvidedByUsedInOperatingActivities"]
CAPEX_TAGS = [
    "PaymentsToAcquirePropertyPlantAndEquipment",
    "PurchaseOfPropertyAndEquipment",
]
EBIT_TAGS = ["OperatingIncomeLoss"]
SHARES_TAGS = [
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    "WeightedAverageNumberOfSharesOutstandingBasic",
    "CommonStockSharesOutstanding",
]
CASH_TAGS = ["CashAndCashEquivalentsAtCarryingValue", "Cash"]
DEBT_TAGS = [
    "LongTermDebt",
    "LongTermDebtNoncurrent",
    "ShortTermBorrowings",
    "LongTermDebtCurrent",
    "DebtCurrent",
]


def _client() -> httpx.Client:
    return httpx.Client(headers=HEADERS, timeout=30.0, follow_redirects=True)


@lru_cache(maxsize=1)
def ticker_to_cik() -> dict[str, str]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / "company_tickers.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        with _client() as c:
            r = c.get("https://www.sec.gov/files/company_tickers.json")
            r.raise_for_status()
            path.write_bytes(r.content)
            data = r.json()
    out: dict[str, str] = {}
    for row in data.values():
        out[str(row["ticker"]).upper()] = f"{int(row['cik_str']):010d}"
    return out


def cik_for(ticker: str) -> str:
    mapping = ticker_to_cik()
    cik = mapping.get(ticker.upper())
    if not cik:
        raise KeyError(f"Ticker {ticker} not in SEC company_tickers.json")
    return cik


def fetch_companyfacts(cik: str) -> dict[str, Any]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"companyfacts-{cik}.json"
    if path.exists():
        return json.loads(path.read_text())
    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    with _client() as c:
        r = c.get(url)
        r.raise_for_status()
        path.write_bytes(r.content)
        return r.json()


def _annual_series(facts: dict[str, Any], tags: list[str]) -> pd.Series | None:
    us_gaap = facts.get("facts", {}).get("us-gaap", {})
    for tag in tags:
        node = us_gaap.get(tag)
        if not node:
            continue
        units = node.get("units", {})
        rows: list[dict[str, Any]] = []
        for key in ("USD", "shares", "USD/shares", "pure"):
            rows.extend(units.get(key) or [])
        if not rows:
            continue
        annual = []
        for row in rows:
            fp = row.get("fp")
            form = row.get("form") or ""
            if fp != "FY" and form not in {"10-K", "10-K/A"}:
                continue
            fy = row.get("fy")
            val = row.get("val")
            if fy and val is not None:
                annual.append((int(fy), float(val)))
        if not annual:
            continue
        s = pd.Series({y: v for y, v in annual}).sort_index()
        return s.groupby(level=0).last()
    return None


def historical_from_facts(facts: dict[str, Any], ticker: str) -> Historical:
    revenue = _annual_series(facts, REVENUE_TAGS)
    ocf = _annual_series(facts, OCF_TAGS)
    capex = _annual_series(facts, CAPEX_TAGS)
    ebit = _annual_series(facts, EBIT_TAGS)
    shares_s = _annual_series(facts, SHARES_TAGS)
    cash_s = _annual_series(facts, CASH_TAGS)
    debt_parts = [_annual_series(facts, [t]) for t in DEBT_TAGS]
    debt_parts = [p for p in debt_parts if p is not None]
    if revenue is None or ocf is None:
        raise ValueError(f"Missing revenue or operating cash flow in companyfacts for {ticker}")
    capex_aligned = (
        capex.reindex(ocf.index).fillna(0.0) if capex is not None else pd.Series(0.0, index=ocf.index)
    )
    fcf = ocf.reindex(revenue.index).fillna(0.0) - capex_aligned.reindex(revenue.index).abs().fillna(0.0)
    years = [int(y) for y in revenue.dropna().index.tolist()]
    shares = float(shares_s.dropna().iloc[-1]) if shares_s is not None and len(shares_s.dropna()) else 1.0
    cash = float(cash_s.dropna().iloc[-1]) if cash_s is not None and len(cash_s.dropna()) else 0.0
    if debt_parts:
        debt_df = pd.concat(debt_parts, axis=1).fillna(0.0)
        total_debt = float(debt_df.sum(axis=1).dropna().iloc[-1])
    else:
        total_debt = 0.0
    return Historical(
        years=years,
        revenue=revenue.dropna(),
        fcf=fcf,
        ebit=ebit,
        shares=shares,
        net_debt=total_debt - cash,
        cash=cash,
        total_debt=total_debt,
    )


def load_historical(ticker: str, facts: dict[str, Any] | None = None) -> Historical:
    if facts is None:
        facts = fetch_companyfacts(cik_for(ticker))
    return historical_from_facts(facts, ticker)
