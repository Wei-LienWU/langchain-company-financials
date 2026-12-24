"""The one request behind every tool: a `tools/call` to the data server.

The server speaks the Model Context Protocol over plain HTTP and keeps no
session, so a call is a single POST that answers with one JSON-RPC message.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from langchain_core.tools import ToolException

SERVER_URL = "https://www.tradingagentapp.com/api/mcp"
_AGENT = "langchain-company-financials/0.1.0"


def _sync_client(timeout: float) -> httpx.Client:
    return httpx.Client(timeout=timeout)


def _async_client(timeout: float) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout)


def _request(tool: str, arguments: dict[str, Any], key: str | None) -> dict[str, Any]:
    headers = {"Accept": "application/json, text/event-stream", "User-Agent": _AGENT}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    return {"json": message, "headers": headers}


def _reply(response: httpx.Response) -> dict[str, Any]:
    """The tool's reply as a dict, or a ToolException that says what went wrong."""
    if response.status_code == 429:
        wait = response.headers.get("retry-after")
        raise ToolException("Too many requests to the data server." + (f" Try again in {wait} seconds." if wait else ""))
    if response.status_code >= 400:
        raise ToolException(f"The data server answered HTTP {response.status_code}.")
    body = response.text
    if "text/event-stream" in response.headers.get("content-type", ""):
        body = next((line[5:] for line in body.splitlines() if line.startswith("data:")), "")
    try:
        message = json.loads(body)
        if "error" in message:
            raise ToolException(str(message["error"].get("message", "The data server refused the call.")))
        result = message["result"]
        text = "".join(part["text"] for part in result["content"] if part.get("type") == "text")
        if result.get("isError"):
            raise ToolException(text or "The data server refused the call.")
        return json.loads(text)
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise ToolException("The data server's answer could not be read.") from error


def call(url: str, tool: str, arguments: dict[str, Any], key: str | None, timeout: float) -> dict[str, Any]:
    try:
        with _sync_client(timeout) as client:
            response = client.post(url, **_request(tool, arguments, key))
    except httpx.HTTPError as error:
        raise ToolException(f"The data server could not be reached ({type(error).__name__}).") from error
    return _reply(response)


async def acall(url: str, tool: str, arguments: dict[str, Any], key: str | None, timeout: float) -> dict[str, Any]:
    try:
        async with _async_client(timeout) as client:
            response = await client.post(url, **_request(tool, arguments, key))
    except httpx.HTTPError as error:
        raise ToolException(f"The data server could not be reached ({type(error).__name__}).") from error
    return _reply(response)
