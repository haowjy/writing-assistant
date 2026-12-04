import socket

from writing_assistant.search import gateway

RESULT = {"title": "Port history", "url": "https://example.org/port", "snippet": "Ships waited at low tide."}
UNAVAILABLE = {"ok": False, "error": "search unavailable", "results": []}


def test_searxng_cache_is_persistent_and_keys_include_count(tmp_path, monkeypatch, search_server):
    requests, _ = search_server
    monkeypatch.setenv("WA_LIBRARY", str(tmp_path))
    assert gateway.search_web("  Port    history ", 1) == {"ok": True, "results": [RESULT]}
    assert (tmp_path / "cache/search.sqlite").is_file()
    assert gateway.search_web("PORT history", 1) == {"ok": True, "results": [RESULT]}
    assert len(requests) == 1
    assert requests[0] == ("GET", {"language": ["en"], "format": ["json"], "q": ["Port history"]}, None)
    assert gateway.search_web("Port history", 2) == {"ok": True, "results": [RESULT, RESULT]}
    assert len(requests) == 2


def test_tavily_selected_without_spilling_or_caching_errors(tmp_path, monkeypatch, search_server):
    requests, statuses = search_server
    statuses.extend([403, 429])
    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    cache = gateway.SearchCache(tmp_path / "search.sqlite")

    assert cache.search_web("Port history") == UNAVAILABLE
    assert cache.search_web("Port history") == UNAVAILABLE
    assert cache.search_web("Port history") == {"ok": True, "results": [RESULT, RESULT]}
    assert [(method, payload["query"], payload["max_results"], auth) for method, payload, auth in requests] == [
        ("POST", "Port history", 5, "Bearer test-key"),
    ] * 3


def test_connection_failure(tmp_path, monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))  # Bound but not listening.
        monkeypatch.setenv("SEARXNG_URL", f"http://127.0.0.1:{listener.getsockname()[1]}/search")
        assert gateway.SearchCache(tmp_path / "search.sqlite").search_web("Port history") == UNAVAILABLE


def test_search_timeout(tmp_path, monkeypatch, search_server):
    _, statuses = search_server
    statuses.append(None)
    monkeypatch.setattr(gateway, "TIMEOUT", 0.05)
    assert gateway.SearchCache(tmp_path / "search.sqlite").search_web("Port history") == UNAVAILABLE
