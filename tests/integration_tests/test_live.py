"""Calls to the real server. No key is needed.

    pytest tests/integration_tests
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import httpx
import pytest
from langchain.agents import create_agent
from langchain_core.language_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_tests.integration_tests import ToolsIntegrationTests

import langchain_company_financials as pkg
from langchain_company_financials._client import SERVER_URL

from ..unit_tests.test_standard import EXAMPLES

ROOT = Path(__file__).resolve().parents[2]


class _Live(ToolsIntegrationTests):
    cls: str

    @property
    def tool_constructor(self) -> type[BaseTool]:
        return getattr(pkg, self.cls)

    @property
    def tool_invoke_params_example(self) -> dict:
        return EXAMPLES[self.cls]


for _name in EXAMPLES:
    globals()[f"Test{_name}"] = type(f"Test{_name}", (_Live,), {"cls": _name})


@pytest.mark.parametrize("name", EXAMPLES)
def test_a_real_reply_is_not_a_refusal(name: str) -> None:
    tool = getattr(pkg, name)(handle_tool_error=False)
    assert isinstance(json.loads(tool.invoke(EXAMPLES[name])), dict)


def test_the_server_has_these_tools_and_takes_these_arguments() -> None:
    body = httpx.post(
        SERVER_URL,
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        headers={"Accept": "application/json, text/event-stream"},
        timeout=60,
    ).text
    line = next(part for part in body.splitlines() if part.startswith("data:"))
    server = {tool["name"]: tool["inputSchema"].get("properties", {}) for tool in json.loads(line[5:])["result"]["tools"]}
    ours = {tool.name: tool for tool in pkg.CompanyFinancialsToolkit().get_tools()}
    assert set(ours) == set(server)
    for name, tool in ours.items():
        fields = {"from" if field == "start" else field for field in tool.args}
        assert fields | ({"compact"} if tool.has_notes else set()) == set(server[name]), name


def test_in_an_agent() -> None:
    """A scripted model stands in for a real one: search, then read, then answer."""

    class Scripted(GenericFakeChatModel):
        def bind_tools(self, tools, **kwargs):
            return self

    steps = [
        AIMessage("", tool_calls=[{"name": "search_companies", "args": {"query": "Carlsberg", "market": "DK"}, "id": "1"}]),
        AIMessage("", tool_calls=[{"name": "get_latest_fundamentals", "args": {"ticker": "61056416.DK", "metric": "revenue"}, "id": "2"}]),
        AIMessage("done"),
    ]
    agent = create_agent(Scripted(messages=iter(steps)), tools=pkg.CompanyFinancialsToolkit().get_tools())
    messages = agent.invoke({"messages": [{"role": "user", "content": "What did Carlsberg report?"}]})["messages"]
    found, read = (m for m in messages if m.type == "tool")
    assert any(hit["ticker"] == "61056416.DK" for hit in found.artifact["results"])
    assert read.artifact["data"]["revenue"]["value"] > 0


def test_readme_examples_print_what_the_readme_says(capsys: pytest.CaptureFixture[str]) -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    pairs = re.findall(r"```python\n((?:(?!```).)*)```\n+```text\n((?:(?!```).)*)```", text, flags=re.S)
    assert len(pairs) >= 3
    for code, printed in pairs:
        exec(compile(code, "README.md", "exec"), {})  # noqa: S102
        assert capsys.readouterr().out.strip() == printed.strip()
