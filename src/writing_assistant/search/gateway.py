"""Cached public web search for generated worlds."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import httpx

from writing_assistant.episode.library import Library

TAVILY_URL = "https://api.tavily.com/search"
SEARXNG_URL = "http://127.0.0.1:8080/search?format=json"
TIMEOUT = 5.0

_SCHEMA = """
CREATE TABLE IF NOT EXISTS web_search (
    query TEXT NOT NULL,
    num_results INTEGER NOT NULL,
    results TEXT NOT NULL,
    PRIMARY KEY (query, num_results)
)
"""


class SearchCache:
    """Read through to Tavily or SearXNG on a miss; only cache successful responses."""

    def __init__(self, path: Path | None = None, *, library: Path | None = None) -> None:
        self.path = path if path is not None else Library(library).root / "cache/search.sqlite"

    def search_web(self, query: str, num_results: int = 5) -> dict:
        """Search public references or real-world details. Returns titles, URLs and short snippets."""
        query = " ".join(query.split())
        if not query or not 1 <= num_results <= 20:
            return {"ok": False, "error": "give a query and request 1 to 20 results", "results": []}

        key = (query.casefold(), num_results)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=TIMEOUT)) as db:
                db.execute(_SCHEMA)
                hit = db.execute("SELECT results FROM web_search WHERE query = ? AND num_results = ?", key).fetchone()
                if hit is not None:
                    return {"ok": True, "results": json.loads(hit[0])}

                results = _search(query, num_results)
                with db:
                    db.execute("INSERT OR IGNORE INTO web_search VALUES (?, ?, ?)", (*key, json.dumps(results)))
            return {"ok": True, "results": results}
        except (httpx.HTTPError, httpx.InvalidURL, OSError, sqlite3.Error, ValueError):
            return {"ok": False, "error": "search unavailable", "results": []}


def search_web(query: str, num_results: int = 5) -> dict:
    """Search public references using the default library's cache."""
    return SearchCache().search_web(query, num_results)


def _search(query: str, num_results: int) -> list[dict[str, str]]:
    if key := os.environ.get("TAVILY_API_KEY"):
        response = httpx.post(TAVILY_URL, headers={"Authorization": f"Bearer {key}"},
                              json={"query": query, "max_results": num_results}, timeout=TIMEOUT)
    else:
        url = httpx.URL(os.environ.get("SEARXNG_URL") or SEARXNG_URL).copy_merge_params({"format": "json", "q": query})
        response = httpx.get(url, timeout=TIMEOUT, trust_env=False)
    data = response.raise_for_status().json()
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        raise ValueError("invalid search response")
    results = []
    for hit in data["results"]:
        if not isinstance(hit, dict) or not isinstance(hit.get("url"), str):
            continue
        title, content = hit.get("title"), hit.get("content")
        results.append({
            "title": " ".join(title.split())[:200] if isinstance(title, str) else "",
            "url": hit["url"],
            "snippet": " ".join(content.split())[:400] if isinstance(content, str) else "",
        })
        if len(results) == num_results:
            break
    return results
