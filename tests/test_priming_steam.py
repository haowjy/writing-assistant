"""Offline tests for the Steam store tag crawler (`scripts/steam_crawl.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

from writing_assistant.priming.contract import Receipt

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "steam_crawl.py"
_SPEC = importlib.util.spec_from_file_location("steam_crawl", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)

PoliteClient = _MOD.PoliteClient
RobotsDisallowedError = _MOD.RobotsDisallowedError
crawl = _MOD.crawl
parse_app_page = _MOD.parse_app_page

ROBOTS_TXT = """\
Host: store.steampowered.com
User-Agent: *
Disallow: /share/
Disallow: /widget/
"""

GAME_HTML = """\
<html><head><title>Portal 2 on Steam</title></head><body>
<div class="blockbg"><a href="/games">All Games</a> &gt; <a href="/action">Action Games</a></div>
<div id="appHubAppName" class="apphub_AppName">Portal &amp; 2</div>
<script>
InitAppTagModal( 620, [{"tagid": 4182, "name": "Singleplayer [Solo]", "count": 7788, "browseable": true},
{"tagid": 1664, "name": "Puzzle", "count": 7558, "browseable": true}], [] );
</script></body></html>
"""

DLC_HTML = """\
<html><body>
<div class="blockbg"><a href="/games">All Games</a> &gt; <a href="/dlc">Downloadable Content</a></div>
<div class="game_area_dlc_bubble"></div>
<div id="appHubAppName">Some DLC</div>
<script>InitAppTagModal( 999, [{"tagid": 19, "name": "Action", "count": 10}], [] );</script>
</body></html>
"""


def test_robots_disallowed_path_refused_before_request():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.url.path)
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS_TXT)
        return httpx.Response(200, text="ok")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    pc = PoliteClient(client=http, min_interval=0.0, sleep_fn=lambda _: None)
    with pytest.raises(RobotsDisallowedError):
        pc.get("https://store.steampowered.com/widget/620/")
    assert seen == ["/robots.txt"]


def test_backoff_on_429_and_5xx():
    calls = 0
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS_TXT)
        calls += 1
        if calls == 1:
            return httpx.Response(429, headers={"Retry-After": "7"})
        if calls == 2:
            return httpx.Response(503)
        return httpx.Response(200, text="ok")

    http = httpx.Client(transport=httpx.MockTransport(handler))
    pc = PoliteClient(
        client=http,
        min_interval=0.0,
        backoff=(2.0, 4.0),
        sleep_fn=sleeps.append,
    )
    resp = pc.get("https://store.steampowered.com/app/620/")
    assert resp.status_code == 200
    assert calls == 3
    assert sleeps == [7.0, 4.0]


def test_parse_app_page_handles_brackets_entities_and_types():
    game = parse_app_page(620, GAME_HTML, "https://store.steampowered.com/app/620/Portal_2/")
    assert game["kind"] == "ok"
    assert game["type"] == "game"
    assert game["name"] == "Portal & 2"
    assert game["tags"] == [
        {"tagid": 4182, "name": "Singleplayer [Solo]", "count": 7788},
        {"tagid": 1664, "name": "Puzzle", "count": 7558},
    ]

    dlc = parse_app_page(999, DLC_HTML, "https://store.steampowered.com/app/999/")
    assert dlc["kind"] == "ok"
    assert dlc["type"] == "dlc"

    gated = parse_app_page(10, "<html></html>", "https://store.steampowered.com/agecheck/app/10/")
    assert gated["kind"] == "age_gated"

    redir = parse_app_page(11, "<html></html>", "https://store.steampowered.com/")
    assert redir["kind"] == "redirect"


def test_crawl_orders_by_review_count_applies_cutoff_resumes_and_records_receipt(tmp_path: Path):
    fetched_apps: list[int] = []
    # 4 reviewed apps in unsorted review-count order; top=3 drops appid 100 (12 reviews).
    search_html = (
        '<a href="https://store.steampowered.com/app/620/" data-ds-itemkey="App_620">'
        '<span data-tooltip-html="98% of the 50,000 user reviews for this game are positive."></span></a>'
        '<a href="https://store.steampowered.com/app/100/" data-ds-itemkey="App_100">'
        '<span data-tooltip-html="99% of the 12 user reviews for this game are positive."></span></a>'
        '<a href="https://store.steampowered.com/app/999/" data-ds-itemkey="App_999">'
        '<span data-tooltip-html="90% of the 100,000 user reviews for this game are positive."></span></a>'
        '<a href="https://store.steampowered.com/app/730/" data-ds-itemkey="App_730">'
        '<span data-tooltip-html="85% of the 2,500,000 user reviews for this game are positive."></span></a>'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS_TXT)
        if path == "/tagdata/populartags/english":
            return httpx.Response(200, json=[{"tagid": 4182, "name": "Singleplayer"}])
        if path == "/search/results/":
            assert request.url.params.get("sort_by") == "Reviews_DESC"
            start = int(request.url.params.get("start", "0"))
            if start > 0:
                return httpx.Response(200, json={"success": 1, "total_count": 4, "results_html": ""})
            return httpx.Response(200, json={"success": 1, "total_count": 4, "results_html": search_html})
        if path == "/app/730/":
            fetched_apps.append(730)
            return httpx.Response(200, text=GAME_HTML.replace("Portal &amp; 2", "CS2"))
        if path == "/app/999/":
            fetched_apps.append(999)
            return httpx.Response(200, text=DLC_HTML)
        if path == "/app/620/":
            fetched_apps.append(620)
            return httpx.Response(200, text=GAME_HTML)
        return httpx.Response(404)

    out_dir = tmp_path / "inbox" / "steam"
    log_path = tmp_path / "logs" / "steam-crawl.log"

    # First run scans all 4, picks top 3 by review count (730, 999, 620), stops after 1 game (730)
    http1 = httpx.Client(transport=httpx.MockTransport(handler))
    pc1 = PoliteClient(client=http1, min_interval=0.0, sleep_fn=lambda _: None)
    crawl(out_dir=out_dir, log_path=log_path, top=3, limit=1, client=pc1)
    assert fetched_apps == [730]
    assert not (out_dir / "crawl-complete.json").exists()

    # Resume reuses app_list.json, skips 730, skips DLC 999, fetches 620, never fetches 100
    http2 = httpx.Client(transport=httpx.MockTransport(handler))
    pc2 = PoliteClient(client=http2, min_interval=0.0, sleep_fn=lambda _: None)
    counts = crawl(out_dir=out_dir, log_path=log_path, top=3, client=pc2)
    sentinel = json.loads((out_dir / "crawl-complete.json").read_text())
    assert sentinel["rank_limit"] == 3
    assert sentinel["cutoff_review_count"] == 50000
    assert sentinel["fetched"] == 2

    assert fetched_apps == [730, 999, 620]
    assert counts["fetched"] == 2
    assert counts["not_a_game"] == 1
    assert counts["rank_limit"] == 3
    assert counts["cutoff_review_count"] == 50000
    assert counts["list_scanned"] == 4

    rows = [json.loads(line) for line in (out_dir / "apps.jsonl").read_text().splitlines()]
    assert [r["appid"] for r in rows] == [730, 620]
    assert json.loads((out_dir / "tags.json").read_text()) == [{"tagid": 4182, "name": "Singleplayer"}]

    receipt = Receipt.model_validate_json((out_dir / "receipt.json").read_text())
    assert receipt.source == "steam-store-web"
    assert receipt.private is True
    assert receipt.purpose["release"] is False
    assert receipt.purpose["local"] is True
    assert set(receipt.files) == {"tags.json", "app_list.json", "apps.jsonl"}
    assert "rank_limit=3" in receipt.notes
    assert "cutoff_review_count=50000" in receipt.notes
    assert "list_date=" in receipt.notes
    assert "sort_by=Reviews_DESC" in receipt.notes
