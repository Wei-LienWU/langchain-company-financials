"""What each tool sends, and what it makes of an answer. No network."""

from __future__ import annotations

import json

import httpx
import pytest
from langchain_core.tools import ToolException

from langchain_company_financials import (
    CompanyFinancialsToolkit,
    CompareCompanies,
    Coverage,
    FundamentalsHistory,
    LatestFundamentals,
    SearchCompanies,
    _client,
)

REPLY = {"ticker": "E00414.JP", "data": {"revenue": {"value": 497877000000, "unit": "JPY"}}, "attribution": {"JP": "出典"}}


def answer(reply=None, *, error=False, text=None, status=200, headers=None, raw=None):
    body = raw
    if body is None:
        content = text if text is not None else json.dumps(reply, ensure_ascii=False, indent=2)
        message = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": content}], "isError": error}}
        body = f"event: message\ndata: {json.dumps(message, ensure_ascii=False)}\n\n"
    return httpx.Response(status, content=body.encode(), headers={"content-type": "text/event-stream", **(headers or {})})


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    """Answers every call with `server.answer` and keeps the requests."""
    monkeypatch.delenv("PIT_FUNDAMENTALS_KEY", raising=False)

    class Server:
        def __init__(self) -> None:
            self.seen: list[httpx.Request] = []
            self.answer = lambda: answer(REPLY)

        def __call__(self, request: httpx.Request) -> httpx.Response:
            self.seen.append(request)
            given = self.answer()
            if isinstance(given, Exception):
                raise given
            return given

        def sent(self) -> dict:
            return json.loads(self.seen[-1].content)["params"]

    it = Server()
    monkeypatch.setattr(_client, "_sync_client", lambda t: httpx.Client(timeout=t, transport=httpx.MockTransport(it)))
    monkeypatch.setattr(_client, "_async_client", lambda t: httpx.AsyncClient(timeout=t, transport=httpx.MockTransport(it)))
    return it


def test_reply_is_text_for_the_model_and_a_dict_in_the_artifact(server) -> None:
    text = LatestFundamentals().invoke({"ticker": "E00414.JP"})
    assert json.loads(text) == REPLY
    assert "出典" in text and "\n" not in text
    message = LatestFundamentals().invoke({"type": "tool_call", "id": "1", "name": "x", "args": {"ticker": "E00414.JP"}})
    assert message.artifact == REPLY and message.status == "success"


async def test_async_is_the_same(server) -> None:
    assert json.loads(await LatestFundamentals().ainvoke({"ticker": "E00414.JP"})) == REPLY


def test_arguments_sent(server) -> None:
    FundamentalsHistory().invoke({"ticker": "AAPL", "metric": "revenue", "start": "2020-01-01", "max_rows": 5})
    assert server.sent() == {
        "name": "get_fundamentals_history",
        "arguments": {"ticker": "AAPL", "metric": "revenue", "from": "2020-01-01", "max_rows": 5, "compact": True},
    }
    SearchCompanies().invoke({"query": "Carlsberg"})
    assert server.sent() == {"name": "search_companies", "arguments": {"query": "Carlsberg"}}
    CompareCompanies(market_notes=True).invoke({"tickers": ["AAPL"], "metric": "revenue"})
    assert server.sent() == {"name": "compare_companies", "arguments": {"tickers": ["AAPL"], "metric": "revenue"}}
    Coverage().invoke({})
    assert server.sent() == {"name": "get_coverage", "arguments": {"compact": True}}


def test_a_renamed_tool_still_calls_the_same_server_tool(server) -> None:
    LatestFundamentals(name="company_accounts").invoke({"ticker": "AAPL"})
    assert server.sent()["name"] == "get_latest_fundamentals"


def test_key(server, monkeypatch: pytest.MonkeyPatch) -> None:
    LatestFundamentals().invoke({"ticker": "AAPL"})
    assert "authorization" not in server.seen[-1].headers
    LatestFundamentals(api_key="ta_live_a").invoke({"ticker": "AAPL"})
    assert server.seen[-1].headers["authorization"] == "Bearer ta_live_a"
    monkeypatch.setenv("PIT_FUNDAMENTALS_KEY", "ta_live_b")
    for tool in CompanyFinancialsToolkit().get_tools():
        assert tool.api_key.get_secret_value() == "ta_live_b"
        assert "ta_live_b" not in repr(tool)


def test_bad_arguments_do_not_reach_the_server(server) -> None:
    with pytest.raises(ValueError):
        LatestFundamentals().invoke({"ticker": "AAPL", "as_of": "2024/01/01"})
    with pytest.raises(ValueError):
        CompareCompanies().invoke({"tickers": [], "metric": "revenue"})
    assert server.seen == []


@pytest.mark.parametrize(
    ("given", "says"),
    [
        (lambda: answer(text="Error: The API key was not recognised.", error=True), "not recognised"),
        (lambda: answer(status=429, raw="", headers={"retry-after": "30"}), "Try again in 30 seconds"),
        (lambda: answer(status=503, raw="busy"), "HTTP 503"),
        (lambda: answer(raw="event: message\ndata: not json\n\n"), "could not be read"),
        (lambda: answer(raw='data: {"jsonrpc":"2.0","id":1,"error":{"code":-32602,"message":"Unknown tool"}}\n\n'), "Unknown tool"),
        (lambda: httpx.ConnectTimeout("slow"), "could not be reached (ConnectTimeout)"),
    ],
)
async def test_refusals_reach_the_model_as_text(server, given, says) -> None:
    server.answer = given
    tool = LatestFundamentals(api_key="ta_live_secret")
    for text in (tool.invoke({"ticker": "AAPL"}), await tool.ainvoke({"ticker": "AAPL"})):
        assert says in text and "ta_live_secret" not in text
    message = tool.invoke({"type": "tool_call", "id": "1", "name": "x", "args": {"ticker": "AAPL"}})
    assert message.status == "error"
    with pytest.raises(ToolException):
        LatestFundamentals(handle_tool_error=False).invoke({"ticker": "AAPL"})


def test_plain_json_answers_are_read_too(server) -> None:
    message = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": json.dumps(REPLY)}]}}
    server.answer = lambda: httpx.Response(200, json=message)
    assert json.loads(LatestFundamentals().invoke({"ticker": "AAPL"})) == REPLY
