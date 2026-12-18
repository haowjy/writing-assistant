"""Polite, resumable crawler for Steam public store tags (`steam-store-web`).

Collects the public tag catalog (`/tagdata/populartags/english`) and per-game top-20 user tags
with vote counts from `https://store.steampowered.com/app/<appid>/`, discovering games from
Steam's own store search (`category1=998`, Relevance order so the most popular/reviewed games
are crawled first).

Conditions enforced in code:
- Reads `https://store.steampowered.com/robots.txt` at start and refuses any disallowed URL.
- At most 1 request per second on a single HTTP connection, with an honest research User-Agent
  and exponential backoff on 429/5xx.
- No login, no Steam Web API key, no third-party mirrors.
- Private local output under `CP/inbox/steam/` (`purpose.release = False`, `local = True`,
  `private = True`).
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import signal
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlencode, urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from writing_assistant.priming.contract import CP, Receipt

SOURCE = "steam-store-web"
BASE_URL = "https://store.steampowered.com"
ROBOTS_URL = f"{BASE_URL}/robots.txt"
TAGS_URL = f"{BASE_URL}/tagdata/populartags/english"
SEARCH_URL = f"{BASE_URL}/search/results/"
USER_AGENT = "WritingAssistantResearchCrawler/0.1 (creative-priming taxonomy research; <=1 req/s)"
AGE_COOKIES = {
    "birthtime": "568022401",
    "wants_mature_content": "1",
    "lastagecheckage": "1-0-1988",
    "Steam_Language": "english",
}
MIN_INTERVAL = 1.05
SEARCH_PAGE_SIZE = 100
BACKOFF_SECONDS = (5.0, 15.0, 45.0, 120.0)

_APP_KEY_RE = re.compile(r'data-ds-itemkey="App_(\d+)"')
_APP_NAME_RE = re.compile(r'<div[^>]*\bid="appHubAppName"[^>]*>(.*?)</div>', re.S)
_TITLE_RE = re.compile(r"<title>(.*?)</title>", re.S)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BREADCRUMB_RE = re.compile(r'<div class="blockbg">(.*?)</div>', re.S)
_ANCHOR_TEXT_RE = re.compile(r">([^<]+)</a>")
_TAG_MODAL_RE = re.compile(r"InitAppTagModal\(\s*\d+\s*,\s*")


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def _file_info(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": h.hexdigest()}


def _atomic_write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def parse_search_results(payload: dict[str, Any]) -> tuple[list[int], int]:
    """Extract ordered, unique appids and total_count from Steam's search/results JSON."""
    html_text = payload.get("results_html") or ""
    total = int(payload.get("total_count") or 0)
    seen: set[int] = set()
    appids: list[int] = []
    for m in _APP_KEY_RE.finditer(html_text):
        aid = int(m.group(1))
        if aid not in seen:
            seen.add(aid)
            appids.append(aid)
    return appids, total


def _extract_tags(html_text: str) -> list[dict[str, Any]]:
    m = _TAG_MODAL_RE.search(html_text)
    if not m:
        return []
    try:
        raw, _ = json.JSONDecoder().raw_decode(html_text, m.end())
    except json.JSONDecodeError:
        return []
    if not isinstance(raw, list):
        return []
    tags: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict) or "tagid" not in item or "name" not in item:
            continue
        tags.append({
            "tagid": int(item["tagid"]),
            "name": html.unescape(str(item["name"])).strip(),
            "count": int(item.get("count", 0)),
        })
    return tags


def _classify_type(html_text: str, breadcrumbs: list[str]) -> str:
    bc_set = {b.strip() for b in breadcrumbs}
    if "All Soundtracks" in bc_set or "music_album_bubble" in html_text or "game_area_soundtrack_bubble" in html_text:
        return "soundtrack"
    if "Downloadable Content" in bc_set or "game_area_dlc_bubble" in html_text:
        return "dlc"
    if "All Software" in bc_set:
        return "software"
    if "game_area_demo_bubble" in html_text or "All Demos" in bc_set:
        return "demo"
    if "game_area_mod_bubble" in html_text:
        return "mod"
    if "All Videos" in bc_set or "All Movies" in bc_set:
        return "video"
    if "All Games" in bc_set:
        return "game"
    return "unknown"


def parse_app_page(appid: int, html_text: str, final_url: str) -> dict[str, Any]:
    """Parse one Steam store app page into a structured result."""
    path = urlsplit(final_url).path
    if path.startswith("/agecheck/"):
        return {"kind": "age_gated"}
    if not path.startswith("/app/"):
        return {"kind": "redirect"}

    m_name = _APP_NAME_RE.search(html_text)
    if m_name:
        name = html.unescape(_HTML_TAG_RE.sub("", m_name.group(1))).strip()
    else:
        m_title = _TITLE_RE.search(html_text)
        raw_title = html.unescape(m_title.group(1)).strip() if m_title else ""
        name = re.sub(r"\s+on Steam$", "", raw_title).strip()

    m_bc = _BREADCRUMB_RE.search(html_text)
    breadcrumbs = [html.unescape(t).strip() for t in _ANCHOR_TEXT_RE.findall(m_bc.group(1))] if m_bc else []
    app_type = _classify_type(html_text, breadcrumbs)
    tags = _extract_tags(html_text)
    return {
        "kind": "ok",
        "appid": appid,
        "name": name,
        "type": app_type,
        "tags": tags,
    }


class RobotsDisallowedError(PermissionError):
    """Raised when robots.txt forbids fetching a URL."""


class PoliteClient:
    """Single-connection, <=1 req/s HTTP client with robots.txt enforcement and 429/5xx backoff."""

    def __init__(
        self,
        *,
        base_url: str = BASE_URL,
        user_agent: str = USER_AGENT,
        min_interval: float = MIN_INTERVAL,
        timeout: float = 30.0,
        backoff: tuple[float, ...] = BACKOFF_SECONDS,
        client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        if min_interval < 1.0 and client is None:
            raise ValueError(f"min_interval must be >= 1.0s for live crawling, got {min_interval}")
        self.base_url = base_url.rstrip("/")
        self.user_agent = user_agent
        self.min_interval = min_interval
        self.backoff = backoff
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._last_req: float | None = None
        self._owns_client = client is None
        self._client = client or httpx.Client(
            headers={"User-Agent": user_agent, "Accept-Language": "en-US,en;q=0.9"},
            cookies=AGE_COOKIES,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            timeout=timeout,
            follow_redirects=True,
        )
        self.robots = self._load_robots()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> PoliteClient:
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _pace(self) -> None:
        now = self._clock()
        if self._last_req is not None:
            wait = self.min_interval - (now - self._last_req)
            if wait > 0:
                self._sleep(wait)
        self._last_req = self._clock()

    def _load_robots(self) -> RobotFileParser:
        robots_url = f"{self.base_url}/robots.txt"
        self._pace()
        resp = self._client.get(robots_url)
        if resp.status_code != 200:
            raise RuntimeError(f"failed to fetch {robots_url}: HTTP {resp.status_code}")
        rp = RobotFileParser()
        rp.set_url(robots_url)
        rp.parse(resp.text.splitlines())
        return rp

    def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
        full_url = f"{url}?{urlencode(params)}" if params else url
        if not self.robots.can_fetch(self.user_agent, full_url):
            raise RobotsDisallowedError(f"disallowed by robots.txt: {full_url}")

        last_exc: Exception | None = None
        for attempt in range(len(self.backoff) + 1):
            self._pace()
            try:
                resp = self._client.get(url, params=params)
            except httpx.HTTPError as exc:
                last_exc = exc
                if attempt < len(self.backoff):
                    self._sleep(self.backoff[attempt])
                    continue
                raise

            if resp.status_code == 429 or resp.status_code >= 500:
                if attempt < len(self.backoff):
                    retry_after = resp.headers.get("Retry-After")
                    wait = self.backoff[attempt]
                    if retry_after and retry_after.isdigit():
                        wait = max(wait, float(retry_after))
                    self._sleep(wait)
                    continue
            return resp

        assert last_exc is not None
        raise last_exc


def _load_apps_progress(path: Path) -> tuple[set[int], int, int]:
    done: set[int] = set()
    tagged = 0
    no_tags = 0
    if not path.exists():
        return done, tagged, no_tags
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "appid" not in rec:
                continue
            aid = int(rec["appid"])
            if aid in done:
                continue
            done.add(aid)
            if rec.get("tags"):
                tagged += 1
            else:
                no_tags += 1
    return done, tagged, no_tags


def _load_done_ids(path: Path) -> set[int]:
    done: set[int] = set()
    if not path.exists():
        return done
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "appid" in rec:
                done.add(int(rec["appid"]))
    return done


def _load_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"search_start": 0, "total_count": 0, "counts": {}}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"search_start": 0, "total_count": 0, "counts": {}}


def write_receipt(
    out_dir: Path,
    counts: Counter[str],
    *,
    revision: str,
    notes: str = "",
) -> Receipt:
    tags_path = out_dir / "tags.json"
    apps_path = out_dir / "apps.jsonl"
    files: dict[str, dict[str, Any]] = {}
    if tags_path.exists():
        files["tags.json"] = _file_info(tags_path)
    if apps_path.exists():
        files["apps.jsonl"] = _file_info(apps_path)

    receipt = Receipt(
        source=SOURCE,
        url=BASE_URL,
        revision=revision,
        fetched_at=_utc_now(),
        files=files,
        licence="Steam store pages (no redistribution; private local research only)",
        attribution="Valve Corporation / Steam Store",
        importer=f"writing_assistant.priming.steam@{_git_commit()}",
        counts=dict(sorted(counts.items())),
        purpose={"eval": True, "train": True, "release": False, "local": True},
        private=True,
        notes=notes,
    )
    _atomic_write_json(out_dir / "receipt.json", receipt.model_dump())
    return receipt


def fetch_tags(client: PoliteClient, out_dir: Path, *, refresh: bool = False) -> list[dict[str, Any]]:
    tags_path = out_dir / "tags.json"
    if tags_path.exists() and not refresh:
        return json.loads(tags_path.read_text(encoding="utf-8"))
    resp = client.get(f"{client.base_url}/tagdata/populartags/english")
    if resp.status_code != 200:
        raise RuntimeError(f"failed to fetch tags: HTTP {resp.status_code}")
    raw = resp.json()
    tags = [{"tagid": int(t["tagid"]), "name": str(t["name"])} for t in raw]
    _atomic_write_json(tags_path, tags)
    return tags


def crawl(
    *,
    out_dir: Path | None = None,
    log_path: Path | None = None,
    limit: int | None = None,
    min_interval: float = MIN_INTERVAL,
    refresh_tags: bool = False,
    client: PoliteClient | None = None,
    receipt_every: int = 100,
) -> dict[str, int]:
    """Run or resume the Steam store tag crawl."""
    out_dir = out_dir or (CP / "inbox" / "steam")
    log_path = log_path or (CP / "logs" / "steam-crawl.log")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    apps_path = out_dir / "apps.jsonl"
    skipped_path = out_dir / "skipped.jsonl"
    state_path = out_dir / "state.json"

    done_apps, prev_tagged, prev_no_tags = _load_apps_progress(apps_path)
    done_skipped = _load_done_ids(skipped_path)
    done = done_apps | done_skipped

    state = _load_state(state_path)
    search_start = int(state.get("search_start", 0))
    total_count = int(state.get("total_count", 0))
    counts: Counter[str] = Counter(state.get("counts", {}))
    counts["fetched"] = len(done_apps)
    counts["tagged"] = prev_tagged
    counts["no_tags"] = prev_no_tags
    revision = str(state.get("revision") or datetime.now(UTC).strftime("%Y-%m-%d"))

    stop_requested = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    old_sigint = signal.getsignal(signal.SIGINT)
    old_sigterm = signal.getsignal(signal.SIGTERM)
    if signal.getsignal(signal.SIGINT) is not None:
        try:
            signal.signal(signal.SIGINT, _handle_signal)
            signal.signal(signal.SIGTERM, _handle_signal)
        except ValueError:
            pass  # not main thread (e.g. inside a test runner)

    log_file = log_path.open("a", encoding="utf-8", buffering=1)

    def log(msg: str) -> None:
        line = f"{_utc_now()} {msg}\n"
        log_file.write(line)
        log_file.flush()

    def save_state() -> None:
        _atomic_write_json(state_path, {
            "search_start": search_start,
            "total_count": total_count,
            "revision": revision,
            "counts": dict(sorted(counts.items())),
        })

    owns_client = client is None
    active_client = client or PoliteClient(min_interval=min_interval)
    session_fetched = 0
    started = time.monotonic()

    try:
        tags = fetch_tags(active_client, out_dir, refresh=refresh_tags)
        counts["tags_catalog"] = len(tags)
        log(f"start pid={os.getpid()} out={out_dir} tags={len(tags)} resume_done={len(done)} search_start={search_start} limit={limit}")

        with apps_path.open("a", encoding="utf-8") as apps_f, skipped_path.open("a", encoding="utf-8") as skip_f:
            while not stop_requested:
                if limit is not None and session_fetched >= limit:
                    break

                params = {
                    "query": "",
                    "start": search_start,
                    "count": SEARCH_PAGE_SIZE,
                    "category1": "998",
                    "infinite": "1",
                }
                try:
                    sresp = active_client.get(f"{active_client.base_url}/search/results/", params=params)
                except RobotsDisallowedError as exc:
                    counts["errors:robots"] += 1
                    log(f"error kind=robots url={exc}")
                    break
                except httpx.HTTPError as exc:
                    kind = type(exc).__name__
                    counts[f"errors:search_{kind}"] += 1
                    log(f"error kind=search_{kind} start={search_start}")
                    break

                if sresp.status_code != 200:
                    counts[f"errors:search_http_{sresp.status_code}"] += 1
                    log(f"error kind=search_http_{sresp.status_code} start={search_start}")
                    break

                try:
                    payload = sresp.json()
                except ValueError:
                    counts["errors:search_json"] += 1
                    log(f"error kind=search_json start={search_start}")
                    break

                page_appids, page_total = parse_search_results(payload)
                if page_total:
                    total_count = page_total
                if not page_appids:
                    log(f"search_done start={search_start} total={total_count}")
                    break

                completed_page = True
                for appid in page_appids:
                    if stop_requested or (limit is not None and session_fetched >= limit):
                        completed_page = False
                        break
                    if appid in done:
                        continue

                    app_url = f"{active_client.base_url}/app/{appid}/"
                    try:
                        resp = active_client.get(app_url)
                    except RobotsDisallowedError:
                        counts["errors:robots"] += 1
                        log(f"error kind=robots appid={appid}")
                        continue
                    except httpx.HTTPError as exc:
                        kind = type(exc).__name__
                        counts[f"errors:{kind}"] += 1
                        log(f"error kind={kind} appid={appid}")
                        continue

                    if resp.status_code != 200:
                        counts[f"errors:http_{resp.status_code}"] += 1
                        log(f"error kind=http_{resp.status_code} appid={appid}")
                        continue

                    parsed = parse_app_page(appid, resp.text, str(resp.url))
                    kind = parsed["kind"]
                    if kind == "age_gated":
                        counts["age_gated"] += 1
                        skip_f.write(json.dumps({"appid": appid, "reason": "age_gated", "fetched_at": _utc_now()}) + "\n")
                        skip_f.flush()
                        done.add(appid)
                    elif kind == "redirect":
                        counts["redirect"] += 1
                        skip_f.write(json.dumps({"appid": appid, "reason": "redirect", "fetched_at": _utc_now()}) + "\n")
                        skip_f.flush()
                        done.add(appid)
                    elif parsed["type"] != "game":
                        counts["not_a_game"] += 1
                        counts[f"not_a_game:{parsed['type']}"] += 1
                        skip_f.write(json.dumps({
                            "appid": appid,
                            "reason": f"not_a_game:{parsed['type']}",
                            "fetched_at": _utc_now(),
                        }) + "\n")
                        skip_f.flush()
                        done.add(appid)
                    else:
                        row = {
                            "appid": appid,
                            "name": parsed["name"],
                            "type": parsed["type"],
                            "tags": parsed["tags"],
                            "fetched_at": _utc_now(),
                            "status": resp.status_code,
                        }
                        apps_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        apps_f.flush()
                        done.add(appid)
                        counts["fetched"] += 1
                        if parsed["tags"]:
                            counts["tagged"] += 1
                        else:
                            counts["no_tags"] += 1
                        session_fetched += 1

                        if session_fetched % 25 == 0:
                            elapsed = max(time.monotonic() - started, 1e-6)
                            rate = session_fetched / elapsed
                            err_total = sum(v for k, v in counts.items() if k.startswith("errors:"))
                            log(
                                f"progress fetched={counts['fetched']} tagged={counts['tagged']} "
                                f"no_tags={counts['no_tags']} not_a_game={counts['not_a_game']} "
                                f"age_gated={counts['age_gated']} redirect={counts['redirect']} "
                                f"errors={err_total} rate={rate:.2f}/s search_start={search_start}/{total_count}"
                            )
                        if session_fetched % receipt_every == 0:
                            save_state()
                            write_receipt(
                                out_dir,
                                counts,
                                revision=revision,
                                notes=f"search_start={search_start} total_count={total_count}",
                            )

                if completed_page:
                    search_start += len(page_appids)
                    save_state()
                    if total_count and search_start >= total_count:
                        log(f"search_done start={search_start} total={total_count}")
                        break

        save_state()
        write_receipt(
            out_dir,
            counts,
            revision=revision,
            notes=f"search_start={search_start} total_count={total_count}",
        )
        elapsed = max(time.monotonic() - started, 1e-6)
        err_total = sum(v for k, v in counts.items() if k.startswith("errors:"))
        log(
            f"stop fetched={counts['fetched']} session_fetched={session_fetched} "
            f"tagged={counts['tagged']} no_tags={counts['no_tags']} "
            f"not_a_game={counts['not_a_game']} age_gated={counts['age_gated']} "
            f"redirect={counts['redirect']} errors={err_total} "
            f"elapsed={elapsed:.1f}s search_start={search_start}/{total_count}"
        )
        return dict(sorted(counts.items()))
    finally:
        log_file.close()
        if owns_client:
            active_client.close()
        try:
            signal.signal(signal.SIGINT, old_sigint)
            signal.signal(signal.SIGTERM, old_sigterm)
        except ValueError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Crawl Steam public store tags (<=1 req/s).")
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default: CP/inbox/steam)")
    parser.add_argument("--log", type=Path, default=None, help="Log file (default: CP/logs/steam-crawl.log)")
    parser.add_argument("--limit", type=int, default=None, help="Stop after fetching N new games")
    parser.add_argument("--min-interval", type=float, default=MIN_INTERVAL, help="Seconds between requests (>=1.0)")
    parser.add_argument("--refresh-tags", action="store_true", help="Re-fetch tags.json even if present")
    args = parser.parse_args(argv)

    counts = crawl(
        out_dir=args.out,
        log_path=args.log,
        limit=args.limit,
        min_interval=args.min_interval,
        refresh_tags=args.refresh_tags,
    )
    print(json.dumps(counts, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
