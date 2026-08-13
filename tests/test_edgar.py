from __future__ import annotations

import json
from pathlib import Path

from finance_projects.dcf.edgar import historical_from_facts
from finance_projects.dcf.model import DCFAssumptions, run_dcf


def test_historical_from_toy_companyfacts() -> None:
    path = Path(__file__).parent / "fixtures" / "companyfacts_toy.json"
    facts = json.loads(path.read_text())
    hist = historical_from_facts(facts, "TOY")
    assert hist.years == [2020, 2021, 2022, 2023]
    assert hist.revenue.loc[2023] == 130.0
    assert hist.fcf.loc[2023] == 15.0  # 26 - 11
    assert hist.shares == 10.0
    assert hist.net_debt == 10.0  # 15 - 5
    result = run_dcf(hist, DCFAssumptions(wacc=0.09, terminal_growth=0.02))
    assert result.value_per_share > 0
