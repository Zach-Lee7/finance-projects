"""Shared constants and output paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
CACHE = ROOT / "data" / "cache"

# SEC requires a descriptive User-Agent with contact.
SEC_USER_AGENT = "finance-projects/0.1 (Zach-Lee7; zachary.lee@utahtech.edu)"

TRADING_DAYS = 252
