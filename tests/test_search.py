import socket
import sqlite3
from contextlib import closing

import pytest

from writing_assistant.search import gateway

URL = "https://example.org/port"
RESULT = {"title": "Port history", "url": URL, "snippet": "Ships waited at low tide."}
UNAVAILABLE = {"ok": False, "error": "search unavailable", "results": []}


def test_searxng_cache_keys_include_count(tmp_path, monkeypatch, search_server):
    requests, _ = search_server
    monkeypatch.setenv("WA_LIBRARY", str(tmp_path))
    assert gateway.search_web("  Port    history ", 1) == {"ok": True, "results": [RESULT]}
    assert (tmp_path / "cache/search.sqlite").is_file()
    assert gateway.search_web("PORT history", 1) == {"ok": True, "results": [RESULT]}
    assert requests == [("/searx", {"language": ["en"], "format": ["json"], "q": ["Port history"]}, None)]
    assert gateway.search_web("Port history", 2) == {"ok": True, "results": [RESULT, RESULT]}
    assert len(requests) == 2


def test_search_falls_back_and_recreates_unattributed_cache(tmp_path, monkeypatch, search_server):
    requests, statuses = search_server
    statuses.extend([403, 429])
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")
    with closing(sqlite3.connect(cache.path)) as db, db:
        db.execute("CREATE TABLE web_search (query TEXT, num_results INTEGER, results TEXT)")
        db.execute("INSERT INTO web_search VALUES ('port history', 1, '[]')")

    assert cache.search_web("Port history", 1, ["example.org"], ["blocked.example.org"]) == {
        "ok": True, "results": [RESULT],
    }
    query = "Port history site:example.org -site:blocked.example.org"
    assert requests == [
        ("/search", {"query": "Port history", "max_results": 1, "include_domains": ["example.org"],
                     "exclude_domains": ["blocked.example.org"]}, "Bearer tavily-key"),
        ("/searx", {"language": ["en"], "format": ["json"], "q": [query]}, None),
        ("/v1/search", {"query": query, "limit": 1}, "Bearer firecrawl-key"),
    ]
    with closing(sqlite3.connect(cache.path)) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall() == [("web_cache",)]
        assert db.execute("SELECT provider FROM web_cache").fetchall() == [("firecrawl",)]


def test_search_provider_override_and_normalized_domain_cache_keys(tmp_path, monkeypatch, search_server):
    requests, _ = search_server
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    monkeypatch.setenv("SEARCH_PROVIDERS", "  firecrawl, Tavily ")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")
    two_hits = {"ok": True, "results": [RESULT, RESULT]}
    assert cache.search_web("Port history", 5, [" EXTRA.ORG. ", "EXAMPLE.ORG", "example.org"],
                            ["unrelated.org", "blocked.example.org"]) == two_hits
    assert cache.search_web("port history", 5, ["example.org", "extra.org"],
                            ["BLOCKED.EXAMPLE.ORG", "unrelated.org"]) == two_hits
    assert requests == [
        ("/v1/search", {"query": "Port history (site:example.org OR site:extra.org) "
                        "-site:blocked.example.org -site:unrelated.org", "limit": 5}, "Bearer firecrawl-key"),
    ]
    assert len(cache.search_web("Port history", 5, ["example.org", "extra.org"], [])["results"]) == 3
    assert len(cache.search_web("Port history", 5, ["unrelated.org"], [])["results"]) == 1
    assert len(requests) == 3


def test_search_connection_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("SEARCH_PROVIDERS", "searxng")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))  # Bound but not listening.
        monkeypatch.setenv("SEARXNG_URL", f"http://127.0.0.1:{listener.getsockname()[1]}/search")
        assert gateway.SearchCache(tmp_path / "search.sqlite").search_web("Port history") == UNAVAILABLE


def test_search_timeout(tmp_path, monkeypatch, search_server):
    _, statuses = search_server
    statuses.append(None)
    monkeypatch.setattr(gateway, "TIMEOUT", 0.05)
    assert gateway.SearchCache(tmp_path / "search.sqlite").search_web("Port history") == UNAVAILABLE


def test_fetch_falls_back_and_caches_text_for_other_lengths(tmp_path, monkeypatch, search_server):
    requests, statuses = search_server
    statuses.append(429)
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")
    assert cache.fetch_page(URL, 5) == {"ok": True, "url": URL, "text": "Ships"}
    assert cache.fetch_page(URL) == {"ok": True, "url": URL, "text": RESULT["snippet"]}
    assert requests == [
        ("/v1/scrape", {"url": URL, "formats": ["markdown"], "onlyMainContent": True}, "Bearer firecrawl-key"),
        ("/extract", {"urls": [URL]}, "Bearer tavily-key"),
    ]
    with closing(sqlite3.connect(cache.path)) as db:
        assert db.execute("SELECT operation, provider FROM web_cache").fetchall() == [("fetch", "tavily")]


@pytest.mark.parametrize("status", [403, 429, None])
def test_fetch_provider_override_and_failed_fetch_is_not_cached(status, tmp_path, monkeypatch, search_server):
    requests, statuses = search_server
    statuses.append(status)
    monkeypatch.setattr(gateway, "TIMEOUT", 0.05)
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    monkeypatch.setenv("FETCH_PROVIDERS", "tavily")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")
    assert cache.fetch_page(URL) == {"ok": False, "error": "fetch unavailable", "url": URL, "text": ""}
    assert cache.fetch_page(URL)["text"] == RESULT["snippet"]
    assert requests == [("/extract", {"urls": [URL]}, "Bearer tavily-key")] * 2


def test_fetch_connection_failure(tmp_path, monkeypatch, search_server):
    monkeypatch.setenv("FETCH_PROVIDERS", "firecrawl")
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        monkeypatch.setattr(gateway, "FIRECRAWL_SCRAPE_URL", f"http://127.0.0.1:{listener.getsockname()[1]}/v1/scrape")
        assert cache.fetch_page(URL) == {"ok": False, "error": "fetch unavailable", "url": URL, "text": ""}
