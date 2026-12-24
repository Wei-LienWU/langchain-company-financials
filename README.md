# langchain-company-financials

LangChain tools for company financial statements. An agent can find a company by name, read its latest annual accounts, follow a figure over the years and compare companies in different countries.

The figures come from official filings: EDINET in Japan, DART in South Korea, MOPS in Taiwan, 10-K and 10-Q filings with the SEC in the United States, and the company registers of Belgium, Denmark, Estonia, France, Latvia, Slovakia and Sweden. That is about 4.3 million companies and other registered entities in 14 markets, most of them private companies. Every figure carries the date it was on file.

```bash
pip install langchain-company-financials
```

No key is needed to read a company's most recent reported year.

## In an agent

```python
from langchain.agents import create_agent
from langchain_company_financials import CompanyFinancialsToolkit

agent = create_agent("anthropic:claude-opus-5-6", tools=CompanyFinancialsToolkit().get_tools())
question = "What revenue did Ito En last report, for which year, and when was it filed?"
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
print(result["messages"][-1].content)
```

This example also needs `pip install langchain langchain-anthropic` and an Anthropic API key. Any chat model that calls tools will do, and `model.bind_tools()` and LangGraph's `ToolNode` take the same list.

## Without a model

Each tool also answers a direct call. Find a company:

```python
import json
from langchain_company_financials import SearchCompanies

found = json.loads(SearchCompanies().invoke({"query": "Ito En", "market": "JP"}))
print(found["results"][0])
```

```text
{'ticker': 'E00414.JP', 'name': '株式会社伊藤園', 'market': 'JP'}
```

Read its figures as they stood on a day:

```python
import json
from langchain_company_financials import LatestFundamentals

question = {"ticker": "E00414.JP", "metric": "revenue,net_income,equity", "as_of": "2026-12-24"}
reply = json.loads(LatestFundamentals().invoke(question))
for name, figure in sorted(reply["data"].items()):
    print(f"{name:10} {figure['value']:>15,} {figure['unit']}  year to {figure['end']}, filed {figure['filed']}")
```

```text
equity     177,951,000,000 JPY  year to 2026-04-30, filed 2026-07-21
net_income   3,466,000,000 JPY  year to 2026-04-30, filed 2026-07-21
revenue    497,877,000,000 JPY  year to 2026-04-30, filed 2026-07-21
```

Compare companies in four countries:

```python
import json
from langchain_company_financials import CompareCompanies

question = {
    "tickers": ["E00414.JP", "005930.KS", "0403091220.BE", "10234957.EE"],
    "metric": "revenue",
    "as_of": "2026-12-24",
}
for company in json.loads(CompareCompanies().invoke(question))["companies"]:
    revenue = company["values"]["revenue"]
    print(f"{company['ticker']:14} {revenue['value']:>23,.0f} {revenue['unit']}  {revenue['basis']}, filed {revenue['filed']}")
```

```text
E00414.JP              497,877,000,000 JPY  consolidated, filed 2026-07-21
005930.KS          333,605,938,000,000 KRW  consolidated, filed 2026-03-10
0403091220.BE               72,242,404 EUR  solo, filed 2026-05-26
10234957.EE                363,164,000 EUR  solo, filed 2026-06-30
```

These are ITO EN, Samsung Electronics, Solvay's Belgian parent company and Telia Eesti.

## Tools

| Class | Tool name | Question it answers |
|---|---|---|
| `SearchCompanies` | `search_companies` | Which company is this, and what is its ticker? |
| `LatestFundamentals` | `get_latest_fundamentals` | What did it last report? |
| `FundamentalsHistory` | `get_fundamentals_history` | How did a figure develop, and what was on file on a past day? |
| `CompareCompanies` | `compare_companies` | How do up to ten companies compare on up to five metrics? |
| `CompanyStatus` | `get_company_status` | Is it active, in liquidation or dissolved in its register? |
| `GroupStructure` | `get_group_structure` | Does GLEIF's file record a parent or subsidiaries? |
| `Coverage` | `get_coverage` | Which markets, years and metrics are there? |
| `DataDictionary` | `get_data_dictionary` | What does this line item include in that country? |

`CompanyFinancialsToolkit().get_tools()` returns all eight. The reply is JSON text for the model, and the same reply is a dict in the tool message's `artifact`. A refusal, such as a wrong key or a rate limit, reaches the model as text; `handle_tool_error=False` raises it as a `ToolException` instead. All tools only read, and all have an async version.

## Markets

| Market | Source | Ticker |
|---|---|---|
| Japan | Annual securities reports, EDINET | `E00414.JP` |
| South Korea | Annual reports, DART | `005930.KS` |
| Taiwan | Quarterly and annual reports, MOPS | `2330.TW` |
| United States | 10-K and 10-Q filings, SEC EDGAR | `AAPL` |
| Belgium | Annual accounts, National Bank of Belgium | `0403091220.BE` |
| Denmark | Annual reports by CVR number, Danish Business Authority | `29800758.DK` |
| Sweden | Digital annual reports, Bolagsverket | `5568502453.SE` |
| Estonia | Annual reports, e-Business Register (RIK) | `10234957.EE` |
| Slovakia | Financial statements, Register účtovných závierok (RÚZ) | `35942894.SK` |
| Latvia | Annual reports, Register of Enterprises | `50003050931.LV` |
| France | Annual accounts, INPI Registre national des entreprises | SIREN + `.FR` |
| Uzbekistan | Annual reports, openinfo.uz | `203366731.UZ` |
| Australia | Corporate tax transparency figures, ATO (tax figures, not accounts) | `88000014675.AU` |
| New Zealand | Annual returns of registered charities, Charities Register | `CC21860.NZC` |

A page for each market, with the local report's line names next to ours, is in [company-financial-statements-api](https://github.com/Wei-LienWU/company-financial-statements-api#markets).

## Reading the figures

- `filed` is the day a figure was on file, as its market records it. In Taiwan that is the statutory deadline of the report. The [methodology](https://www.tradingagentapp.com/fundamentals/methodology) has the definition for each market.
- `as_of` leaves out everything dated after a day, so a backtest sees what was on file then.
- Values are in the currency of the filing and are never converted.
- `basis` says whether a figure is the group's (`consolidated`) or the company's own (`solo`).
- A field is absent when the report does not give it. Absent is not zero.
- Quarterly rows, in the United States and Taiwan, hold one quarter, not the year to date.

## Keys

Without a key, each company answers with its most recent reported year, and about 60 sample companies with their full history. An evaluation key opens up to 1,000 companies at full history for 30 days ([request one](https://www.tradingagentapp.com/fundamentals/evaluate)), and a licence key opens full history ([plans and prices](https://www.tradingagentapp.com/pricing.md)).

```bash
export PIT_FUNDAMENTALS_KEY=ta_live_xxxxxxxx
```

Or pass it: `CompanyFinancialsToolkit(api_key="ta_live_xxxxxxxx")`.

## The same data elsewhere

- Python without LangChain: [pit-fundamentals](https://pypi.org/project/pit-fundamentals/)
- Claude, ChatGPT, Cursor, VS Code and other MCP clients: [pit-fundamentals-mcp](https://github.com/Wei-LienWU/pit-fundamentals-mcp)
- [Trading Agent Data](https://www.tradingagentapp.com/fundamentals), the product behind them

## Licence

The code is under the MIT licence. The data is not: it is supplied under the [Trading Agent Data licences](https://www.tradingagentapp.com/licences), and data read without a key under the [Free Licence](https://www.tradingagentapp.com/licences/free). Using the data means you accept them. Each reply carries the notice of its source in `attribution`; keep it with any copy of the figures.

## Development

```bash
uv sync --group test
uv run pytest tests/unit_tests          # no network
uv run pytest tests/integration_tests   # calls the server, no key needed
```

Trading Agent Data is a product of WU Capital Limited, Auckland, New Zealand (NZBN 9429053731630).
