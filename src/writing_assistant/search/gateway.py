"""Cached public web research for generated worlds."""

from __future__ import annotations

import json
import os
import sqlite3
from collections.abc import Callable, Iterator
from contextlib import closing
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit

import httpx

from writing_assistant.episode.library import Library

TAVILY_URL = "https://api.tavily.com/search"
TAVILY_EXTRACT_URL = "https://api.tavily.com/extract"
FIRECRAWL_SEARCH_URL = "https://api.firecrawl.dev/v2/search"
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
SEARXNG_URL = "http://127.0.0.1:8080/search?format=json"
TIMEOUT = 5.0

# The old cache lacks provider attribution and domain filters. Its entries are disposable.
_SCHEMA = """
BEGIN IMMEDIATE;
DROP TABLE IF EXISTS web_search;
CREATE TABLE IF NOT EXISTS web_cache (
    operation TEXT NOT NULL,
    key TEXT NOT NULL,
    provider TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (operation, key)
);
PRAGMA user_version = 1;
COMMIT;
"""

_DEFAULTS = {"search": "tavily,searxng,firecrawl", "fetch": "firecrawl,tavily"}
_PROVIDER_ERRORS = (httpx.HTTPError, httpx.InvalidURL, ValueError)
T = TypeVar("T")


class SearchCache:
    """Use cached answers first, then try configured providers in order."""

    def __init__(self, path: Path | None = None, *, library: Path | None = None) -> None:
        self.path = path if path is not None else Library(library).root / "cache/search.sqlite"

    def search_web(self, query: str, num_results: int = 5, include_domains: list[str] | None = None,
                   exclude_domains: list[str] | None = None) -> dict:
        """Search public references. Optional domain lists restrict results by hostname."""
        query = " ".join(query.split())
        if not query or not 1 <= num_results <= 20:
            return {"ok": False, "error": "give a query and request 1 to 20 results", "results": []}

        include, exclude = _domains(include_domains), _domains(exclude_domains)
        key = json.dumps((query.casefold(), num_results, include, exclude))
        results = self._lookup("search", key, lambda provider, token: _search(
            provider, token, query, num_results, include, exclude))
        if results is None:
            return {"ok": False, "error": "search unavailable", "results": []}
        return {"ok": True, "results": results}

    def fetch_page(self, url: str, max_chars: int = 10_000) -> dict:
        """Read the main text of a public web page, up to max_chars characters."""
        url = url.strip()
        try:
            parsed = httpx.URL(url)
        except httpx.InvalidURL:
            parsed = None
        if parsed and parsed.scheme in {"http", "https"} and parsed.host and max_chars > 0:
            text = self._lookup("fetch", url, lambda provider, token: _fetch(provider, token, url))
            if text is not None:
                return {"ok": True, "url": url, "text": text[:max_chars]}
        return {"ok": False, "error": "fetch unavailable", "url": url, "text": ""}

    def _lookup(self, operation: str, key: str, request: Callable[[str, str], T]) -> T | None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=TIMEOUT)) as db:
                if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                    db.executescript(_SCHEMA)
                hit = db.execute("SELECT value FROM web_cache WHERE operation = ? AND key = ?",
                                 (operation, key)).fetchone()
                if hit is not None:
                    return json.loads(hit[0])

                for provider, token in _providers(operation):
                    try:
                        value = request(provider, token)
                    except _PROVIDER_ERRORS:
                        continue
                    with db:
                        db.execute("INSERT OR IGNORE INTO web_cache VALUES (?, ?, ?, ?)",
                                   (operation, key, provider, json.dumps(value)))
                    return value
        except (OSError, sqlite3.Error, ValueError):
            pass
        return None


def search_web(query: str, num_results: int = 5, include_domains: list[str] | None = None,
               exclude_domains: list[str] | None = None) -> dict:
    """Search public references using the default library's cache."""
    return SearchCache().search_web(query, num_results, include_domains, exclude_domains)


def fetch_page(url: str, max_chars: int = 10_000) -> dict:
    """Read a public page using the default library's cache."""
    return SearchCache().fetch_page(url, max_chars)


def _providers(operation: str) -> Iterator[tuple[str, str]]:
    order = os.environ.get(f"{operation.upper()}_PROVIDERS", _DEFAULTS[operation])
    for provider in dict.fromkeys(p.strip().lower() for p in order.split(",")):
        if provider in {"tavily", "firecrawl"}:
            if token := os.environ.get(f"{provider.upper()}_API_KEY"):
                yield provider, token
        elif provider == "searxng" and operation == "search":
            yield provider, ""


def _json(response: httpx.Response) -> dict:
    data = response.raise_for_status().json()
    if not isinstance(data, dict) or data.get("success") is False:
        raise ValueError("invalid provider response")
    return data


def _post(url: str, token: str, body: dict) -> dict:
    return _json(httpx.post(url, headers={"Authorization": f"Bearer {token}"}, json=body, timeout=TIMEOUT))


def _domains(domains: list[str] | None) -> list[str]:
    return sorted({d.strip().casefold().rstrip(".") for d in domains or ()} - {""})


def _filtered_query(query: str, include: list[str], exclude: list[str]) -> str:
    if include:
        sites = " OR ".join(f"site:{d}" for d in include)
        query += f" ({sites})" if len(include) > 1 else f" {sites}"
    if exclude:
        query += " " + " ".join(f"-site:{d}" for d in exclude)
    return query


def _matches(host: str, domains: list[str]) -> bool:
    return any(host == d or host.endswith("." + d) for d in domains)


def _compact(text: object, limit: int) -> str:
    return " ".join(text.split())[:limit] if isinstance(text, str) else ""


def _search(provider: str, token: str, query: str, count: int,
            include: list[str], exclude: list[str]) -> list[dict[str, str]]:
    if provider == "tavily":
        body: dict[str, object] = {"query": query, "max_results": count}
        if include:
            body["include_domains"] = include
        if exclude:
            body["exclude_domains"] = exclude
        hits = _post(TAVILY_URL, token, body).get("results")
    else:
        query = _filtered_query(query, include, exclude)
        if provider == "searxng":
            url = httpx.URL(os.environ.get("SEARXNG_URL") or SEARXNG_URL)
            hits = _json(httpx.get(url.copy_merge_params({"format": "json", "q": query}),
                                   timeout=TIMEOUT, trust_env=False)).get("results")
        else:
            data = _post(FIRECRAWL_SEARCH_URL, token, {"query": query, "limit": count}).get("data")
            hits = data.get("web") if isinstance(data, dict) else None

    if not isinstance(hits, list):
        raise ValueError("invalid search response")
    results = []
    for hit in hits:
        if not isinstance(hit, dict) or not isinstance(url := hit.get("url"), str):
            continue
        # Not every engine behind SearXNG honors the query operators.
        if include or exclude:
            try:
                host = (urlsplit(url).hostname or "").casefold().rstrip(".")
            except ValueError:
                continue
            if not host or (include and not _matches(host, include)) or _matches(host, exclude):
                continue
        results.append({
            "title": _compact(hit.get("title"), 200),
            "url": url,
            "snippet": _compact(hit.get("description" if provider == "firecrawl" else "content"), 400),
        })
        if len(results) == count:
            break
    return results


def _fetch(provider: str, token: str, url: str) -> str:
    if provider == "firecrawl":
        data = _post(FIRECRAWL_SCRAPE_URL, token, {"url": url, "formats": ["markdown"], "onlyMainContent": True})
        page = data.get("data")
        text = page.get("markdown") if isinstance(page, dict) else None
    else:
        data = _post(TAVILY_EXTRACT_URL, token, {"urls": [url]})
        pages = data.get("results")
        page = pages[0] if isinstance(pages, list) and pages else None
        text = page.get("raw_content") if isinstance(page, dict) else None
    if not isinstance(text, str) or not text.strip():
        raise ValueError("provider returned no page text")
    return text
