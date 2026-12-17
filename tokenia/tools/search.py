"""The search group: web_search, through a SearXNG instance (mcp.toml [builtin.search]).

Queries are not logged: SearXNG's answer goes back to the caller and nothing is kept."""

from __future__ import annotations

import logging
from typing import Any, Literal

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError

from ..config import SearchTool as SearchConfig
from . import group_server

log = logging.getLogger("tokenia.tools.search")

INSTRUCTIONS = ("Web search (SearXNG). Search, then read the pages "
                "you need with a fetch tool; the results give only titles, links and short snippets.")


async def search(cfg: SearchConfig, http: httpx.AsyncClient, query: str, count: int | None = None, page: int = 1,
                 time_range: str | None = None, category: str = "general", language: str | None = None,
                 safesearch: int | None = None) -> str:
    """One search at SearXNG, as text a model reads easily."""
    query = query.strip()
    if not query:
        raise ToolError("query is empty")
    count = min(max(count or cfg.results, 1), cfg.max_results)
    params: dict[str, Any] = {"q": query, "format": "json", "pageno": max(page, 1), "categories": category}
    if time_range:
        params["time_range"] = time_range
    if language:
        params["language"] = language
    if safesearch is not None:
        params["safesearch"] = safesearch
    try:
        response = await http.get(cfg.searxng + "/search", params=params, timeout=cfg.timeout_seconds)
        response.raise_for_status()
        data = response.json()
    except httpx.TimeoutException:
        raise ToolError(f"web search timed out after {cfg.timeout_seconds:g} s; try again") from None
    except (httpx.HTTPError, ValueError) as exc:
        log.warning("SearXNG failed: %s", type(exc).__name__)  # never the URL: it holds the query
        raise ToolError("web search is unavailable: SearXNG is not answering") from None
    return render(data, count)


def render(data: dict[str, Any], count: int) -> str:
    lines: list[str] = []
    for answer in data.get("answers") or []:
        text = answer.get("answer") if isinstance(answer, dict) else answer
        if text:
            lines.append(f"Answer: {text}")
    for box in data.get("infoboxes") or []:
        if box.get("content"):
            lines.append(f"{box.get('infobox', 'Info')}: {box['content'].strip()[:600]}")
    results = (data.get("results") or [])[:count]
    if lines:
        lines.append("")
    for n, r in enumerate(results, 1):
        lines.append(f"{n}. {(r.get('title') or r.get('url', '')).strip()}")
        lines.append(f"   {r.get('url', '')}")
        details = " · ".join(x for x in ((r.get("publishedDate") or "")[:10], ", ".join(r.get("engines") or [])) if x)
        content = " ".join((r.get("content") or "").split())
        if content:
            lines.append(f"   {content[:400]}")
        if details:
            lines.append(f"   ({details})")
    if not results:
        down = ", ".join(e[0] for e in data.get("unresponsive_engines") or [])
        lines.append("No results." + (f" Engines not answering: {down}." if down else ""))
    if data.get("suggestions"):
        lines.append("")
        lines.append("Related searches: " + "; ".join(list(data["suggestions"])[:5]))
    return "\n".join(lines).strip()


def create(cfg: SearchConfig, http: httpx.AsyncClient) -> FastMCP:
    mcp = group_server("search", INSTRUCTIONS)

    async def web_search(query: str, count: int | None = None, page: int = 1,
                         time_range: Literal["day", "week", "month", "year"] | None = None,
                         category: Literal["general", "news", "it", "science"] = "general",
                         language: str | None = None, safesearch: Literal[0, 1, 2] | None = None) -> str:
        """Search the web. Returns numbered results: title, URL, a snippet, and date and engines when known.

        query: what to search for, as you would type it into a search engine.
        count: how many results (default {results}, at most {max_results}).
        page: the next results for the same query: 2, 3, ...
        time_range: only results from the last day, week, month or year.
        category: general (default), news, it (programming), science.
        language: a language code such as en, de or zh to prefer results in it (default: all).
        safesearch: 0 off, 1 moderate, 2 strict (default: the search service's own setting).
        """
        return await search(cfg, http, query, count, page, time_range, category, language, safesearch)

    web_search.__doc__ = (web_search.__doc__ or "").replace("{results}", str(cfg.results)).replace(
        "{max_results}", str(cfg.max_results))
    mcp.tool(structured_output=False)(web_search)  # text only: some clients read a structured copy instead
    return mcp
