"""LangChain's standard unit tests, run on each of the eight tools."""

from __future__ import annotations

import pytest
from langchain_core.tools import BaseTool
from langchain_tests.unit_tests import ToolsUnitTests

import langchain_company_financials as pkg

EXAMPLES = {
    "SearchCompanies": {"query": "Carlsberg", "market": "DK"},
    "LatestFundamentals": {"ticker": "E00414.JP", "metric": "revenue"},
    "FundamentalsHistory": {"ticker": "AAPL", "metric": "revenue", "start": "2020-01-01", "max_rows": 5},
    "CompareCompanies": {"tickers": ["E00414.JP", "0403091220.BE"], "metric": "revenue"},
    "CompanyStatus": {"ticker": "35942894.SK"},
    "GroupStructure": {"id": "FOXF"},
    "Coverage": {},
    "DataDictionary": {},
}


class _Standard(ToolsUnitTests):
    cls: str

    @property
    def tool_constructor(self) -> type[BaseTool]:
        return getattr(pkg, self.cls)

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "ta_live_test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return EXAMPLES[self.cls]

    @property
    def init_from_env_params(self) -> tuple[dict, dict, dict]:
        return {"PIT_FUNDAMENTALS_KEY": "ta_live_env"}, {}, {"api_key": "ta_live_env"}


for _name in EXAMPLES:
    globals()[f"Test{_name}"] = type(f"Test{_name}", (_Standard,), {"cls": _name})


def test_every_tool_has_an_example() -> None:
    names = {type(tool).__name__ for tool in pkg.CompanyFinancialsToolkit().get_tools()}
    assert names == set(EXAMPLES)


@pytest.mark.parametrize("name", EXAMPLES)
def test_exported(name: str) -> None:
    assert name in pkg.__all__
