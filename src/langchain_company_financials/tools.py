"""LangChain tools for company financial statements, from Trading Agent Data."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, ClassVar, Literal

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool, BaseToolkit, ToolException
from langchain_core.utils import secret_from_env
from pydantic import BaseModel, Field, SecretStr

from langchain_company_financials._client import SERVER_URL, acall, call

_DAY = r"^\d{4}-\d{2}-\d{2}$"
_TICKER = (
    "Ticker as search_companies gives it: AAPL (United States), E00414.JP, 2330.TW, 005930.KS, or a company "
    "number with its market: 0403091220.BE, 61056416.DK, 10234957.EE, 5568502453.SE, 35942894.SK, 50003050931.LV"
)
_METRIC = "Comma-separated metrics, e.g. revenue,net_income,assets,equity. Leave out for all."
_AS_OF = "Only figures dated on or before this day, YYYY-MM-DD. Needs a licence key, except for the sample companies."
_READING = (
    " Each figure has its period end, unit, basis (consolidated or the company's own) and `filed`, the date it was on "
    "file. Values are in the currency of the filing, never converted. A field that the report does not give is absent, "
    "not zero. A quarterly row is one quarter, not a year. Name the source from `attribution` when you give figures."
)


def _key_from_env() -> Any:
    return Field(
        default_factory=secret_from_env("PIT_FUNDAMENTALS_KEY", default=None),
        description="Licence, evaluation or account key. Without one, replies cover each company's most recent year.",
    )


class SearchCompaniesInput(BaseModel):
    query: str = Field(min_length=1, max_length=120, description="Company name, securities code or company number")
    market: str | None = Field(
        default=None,
        description="Only this market: US, JP, KR, TW, BE, DK, EE, FR, LV, SE, SK, UZ, AU or NZC (New Zealand charities)",
    )


class LatestFundamentalsInput(BaseModel):
    ticker: str = Field(min_length=1, max_length=40, description=_TICKER)
    metric: str | None = Field(default=None, description=_METRIC)
    as_of: str | None = Field(default=None, pattern=_DAY, description=_AS_OF)


class FundamentalsHistoryInput(BaseModel):
    ticker: str = Field(min_length=1, max_length=40, description=_TICKER)
    metric: str | None = Field(default=None, description=_METRIC)
    start: str | None = Field(default=None, pattern=_DAY, description="Earliest period end to include, YYYY-MM-DD")
    as_of: str | None = Field(default=None, pattern=_DAY, description=_AS_OF)
    max_rows: int | None = Field(default=None, ge=1, le=250, description="Most rows to return, 1 to 250")


class CompareCompaniesInput(BaseModel):
    tickers: list[str] = Field(min_length=1, max_length=10, description="One to ten tickers, e.g. E00414.JP, 0403091220.BE")
    metric: str = Field(min_length=1, description="One to five comma-separated metrics, e.g. revenue,net_income")
    as_of: str | None = Field(default=None, pattern=_DAY, description=_AS_OF)


class CompanyStatusInput(BaseModel):
    ticker: str = Field(min_length=1, max_length=40, description=_TICKER)
    as_of: str | None = Field(default=None, pattern=_DAY, description="Status on this day, YYYY-MM-DD. Needs a licence key.")


class GroupStructureInput(BaseModel):
    id: str = Field(min_length=1, max_length=40, description="A ticker, or a 20-character LEI")


class NoInput(BaseModel):
    pass


class _FilingsTool(BaseTool):
    """What the tools share: the key, the server, and one call per run.

    A run returns the reply as JSON text for the model and as a dict in the
    tool message's `artifact`. A refusal (unknown metric, wrong key, rate
    limit) reaches the model as text; set `handle_tool_error=False` to have it
    raised as a ToolException instead.
    """

    api_key: SecretStr | None = _key_from_env()
    server_url: str = SERVER_URL
    timeout: float = 60.0
    market_notes: bool = Field(default=False, description="Add the long per-market notes to each reply")
    response_format: Literal["content", "content_and_artifact"] = "content_and_artifact"
    handle_tool_error: bool | str | Callable[[ToolException], str] | None = True

    server_tool: ClassVar[str]
    has_notes: ClassVar[bool] = True

    def _arguments(self, given: dict[str, Any]) -> dict[str, Any]:
        arguments = {name: value for name, value in given.items() if value is not None}
        if "start" in arguments:
            arguments["from"] = arguments.pop("start")
        if self.has_notes and not self.market_notes:
            arguments["compact"] = True
        return arguments

    def _call(self, given: dict[str, Any]) -> tuple[Any, ...]:
        key = self.api_key.get_secret_value() if self.api_key else None
        return self.server_url, self.server_tool, self._arguments(given), key, self.timeout

    @staticmethod
    def _both(reply: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        return json.dumps(reply, ensure_ascii=False, separators=(",", ":")), reply

    def _run(self, run_manager: CallbackManagerForToolRun | None = None, **given: Any) -> tuple[str, dict[str, Any]]:
        return self._both(call(*self._call(given)))

    async def _arun(
        self, run_manager: AsyncCallbackManagerForToolRun | None = None, **given: Any
    ) -> tuple[str, dict[str, Any]]:
        return self._both(await acall(*self._call(given)))


class SearchCompanies(_FilingsTool):
    """Find a company's ticker from its name, securities code or company number."""

    server_tool: ClassVar[str] = "search_companies"
    name: str = server_tool
    description: str = (
        "Find a company by name, securities code or company number. Returns up to 8 matches with ticker, name and market; "
        "namesakes and local subsidiaries can share a name, so check the market. Use the ticker in the other tools."
    )
    args_schema: type[BaseModel] = SearchCompaniesInput
    has_notes: ClassVar[bool] = False


class LatestFundamentals(_FilingsTool):
    """The most recent reported figures of one company."""

    server_tool: ClassVar[str] = "get_latest_fundamentals"
    name: str = server_tool
    description: str = (
        "The most recent reported financial-statement figures of one company (revenue, net income, assets, equity, "
        "liabilities, cash and more), private companies included." + _READING
        + " Each metric is its own latest value, so compare the periods before combining two of them."
    )
    args_schema: type[BaseModel] = LatestFundamentalsInput


class FundamentalsHistory(_FilingsTool):
    """One company's figures over the years, one row per metric and period."""

    server_tool: ClassVar[str] = "get_fundamentals_history"
    name: str = server_tool
    description: str = (
        "One company's reported figures over time, one row per metric and period, for trends and for what was on file on a "
        "past day. Without a licence key a company answers with its most recent reported year only, and the reply says so."
        + _READING
    )
    args_schema: type[BaseModel] = FundamentalsHistoryInput


class CompareCompanies(_FilingsTool):
    """The latest value of a few metrics for up to ten companies, side by side."""

    server_tool: ClassVar[str] = "compare_companies"
    name: str = server_tool
    description: str = (
        "The latest filed value of one to five metrics for up to ten companies, side by side, in one country or several."
        + _READING + " Compare period, currency and basis before you rank companies."
    )
    args_schema: type[BaseModel] = CompareCompaniesInput


class CompanyStatus(_FilingsTool):
    """The legal status a company register gives for a company."""

    server_tool: ClassVar[str] = "get_company_status"
    name: str = server_tool
    description: str = (
        "The legal status one company has in its register (for example active, in liquidation, bankrupt or dissolved), with "
        "the register's own label and dates. Collected for some markets; the others answer not_collected."
    )
    args_schema: type[BaseModel] = CompanyStatusInput
    has_notes: ClassVar[bool] = False


class GroupStructure(_FilingsTool):
    """Whether GLEIF's file records parents and subsidiaries for a company."""

    server_tool: ClassVar[str] = "get_group_structure"
    name: str = server_tool
    description: str = (
        "A summary of one entity in GLEIF's relationship file: whether it records a direct and an ultimate parent, and how "
        "many direct subsidiaries. Counts only, no names. Covers relationships where the child or the parent has its legal "
        "address in the United States, the United Kingdom, Germany, France, Italy or Spain."
    )
    args_schema: type[BaseModel] = GroupStructureInput
    has_notes: ClassVar[bool] = False


class Coverage(_FilingsTool):
    """The markets, their counts and dates, and the metrics."""

    server_tool: ClassVar[str] = "get_coverage"
    name: str = server_tool
    description: str = (
        "What the data covers: markets with company counts and years, the metric names, the sample companies that answer "
        "with full history, and the source notices."
    )
    args_schema: type[BaseModel] = NoInput


class DataDictionary(_FilingsTool):
    """What each detailed line item means, market by market."""

    server_tool: ClassVar[str] = "get_data_dictionary"
    name: str = server_tool
    description: str = (
        "The definition of each detailed line item (receivables, inventories, capital expenditure and others), market by "
        "market. Use it before comparing a line item between countries."
    )
    args_schema: type[BaseModel] = NoInput
    has_notes: ClassVar[bool] = False


class CompanyFinancialsToolkit(BaseToolkit):
    """All eight tools with one key and one timeout.

    Example:
        ```python
        from langchain_company_financials import CompanyFinancialsToolkit

        tools = CompanyFinancialsToolkit().get_tools()
        ```
    """

    api_key: SecretStr | None = _key_from_env()
    server_url: str = SERVER_URL
    timeout: float = 60.0

    def get_tools(self) -> list[BaseTool]:
        """The tools, ready to pass to an agent or to `bind_tools`."""
        shared: dict[str, Any] = {"api_key": self.api_key, "server_url": self.server_url, "timeout": self.timeout}
        return [
            SearchCompanies(**shared),
            LatestFundamentals(**shared),
            FundamentalsHistory(**shared),
            CompareCompanies(**shared),
            CompanyStatus(**shared),
            GroupStructure(**shared),
            Coverage(**shared),
            DataDictionary(**shared),
        ]
