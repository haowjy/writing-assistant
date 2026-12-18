"""Offline tests for the Steam store tag crawler (`writing_assistant.priming.steam`)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from writing_assistant.priming.contract import Receipt
from writing_assistant.priming.steam import (
    PoliteClient,
    RobotsDisallowedError,
    crawl,
    parse_app_page,
)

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


def test_crawl_resume_skips_done_and_writes_private_receipt(tmp_path: Path):
    fetched_apps: list[int] = []
    search_html = (
        '<a data-ds-itemkey="App_620"></a>'
        '<a data-ds-itemkey="App_999"></a>'
        '<a data-ds-itemkey="App_730"></a>'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/robots.txt":
            return httpx.Response(200, text=ROBOTS_TXT)
        if path == "/tagdata/populartags/english":
            return httpx.Response(200, json=[{"tagid": 4182, "name": "Singleplayer"}])
        if path == "/search/results/":
            start = int(request.url.params.get("start", "0"))
            if start > 0:
                return httpx.Response(200, json={"success": 1, "total_count": 3, "results_html": ""})
            return httpx.Response(200, json={"success": 1, "total_count": 3, "results_html": search_html})
        if path == "/app/620/":
            fetched_apps.append(620)
            return httpx.Response(200, text=GAME_HTML)
        if path == "/app/999/":
            fetched_apps.append(999)
            return httpx.Response(200, text=DLC_HTML)
        if path == "/app/730/":
            fetched_apps.append(730)
            return httpx.Response(200, text=GAME_HTML.replace("Portal &amp; 2", "CS2"))
        return httpx.Response(404)

    out_dir = tmp_path / "inbox" / "steam"
    log_path = tmp_path / "logs" / "steam-crawl.log"

    # First run stops after 1 game (appid 620)
    http1 = httpx.Client(transport=httpx.MockTransport(handler))
    pc1 = PoliteClient(client=http1, min_interval=0.0, sleep_fn=lambda _: None)
    crawl(out_dir=out_dir, log_path=log_path, limit=1, client=pc1)
    assert fetched_apps == [620]

    # Resume finishes the rest (skips 620, skips DLC 999, fetches 730)
    http2 = httpx.Client(transport=httpx.MockTransport(handler))
    pc2 = PoliteClient(client=http2, min_interval=0.0, sleep_fn=lambda _: None)
    counts = crawl(out_dir=out_dir, log_path=log_path, client=pc2)

    assert fetched_apps == [620, 999, 730]
    assert counts["fetched"] == 2
    assert counts["not_a_game"] == 1

    rows = [json.loads(line) for line in (out_dir / "apps.jsonl").read_text().splitlines()]
    assert [r["appid"] for r in rows] == [620, 730]
    assert json.loads((out_dir / "tags.json").read_text()) == [{"tagid": 4182, "name": "Singleplayer"}]

    receipt = Receipt.model_validate_json((out_dir / "receipt.json").read_text())
    assert receipt.source == "steam-store-web"
    assert receipt.private is True
    assert receipt.purpose["release"] is False
    assert receipt.purpose["local"] is True
    assert set(receipt.files) == {"tags.json", "apps.jsonl"}
