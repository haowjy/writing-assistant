"""`wa-bench taxonomy-view`: a local page for browsing the taxonomy and rolling world primes.

    uv run wa-bench taxonomy-view [--port 8773] [--host 127.0.0.1]

Serves `taxonomy_view.html` beside this file and a JSON API read live from `makers/taxonomy.py`:

- `/api/sources`: every source (the sampled ones and any other CSV under `DATA/taxonomy`),
  with its branch and term counts and whether it is on disk or the built-in fallback.
- `/api/tree?source=K&path=A&path=B&q=...`: the children of one node of a source's tree, with
  the number of terms under each; `q` filters terms by substring.
- `/api/search?q=...`: terms matching across all sources, with their paths.
- `/api/roll?seed=&mode=&culture=&inspire=...&premise=&synopsis=&premise_tags=&name=&endpoint=`:
  the `world_prime`, the seeder's prompt, the hints `propose --seed` drafts one situation of
  each kind from, and the `wa-bench seed-world` command for the same prime.
- `/api/names?culture=&kind=&q=&similar_to=&limit=` and `/api/name-cultures?q=`: the seeder's
  name-lookup tools (`search_names`, `list_name_cultures`).

Every source is read once at start (the SSA name list takes seconds). Read-only and GET-only.
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from writing_assistant.makers.propose import ATTEMPTS
from writing_assistant.makers.seed import brief
from writing_assistant.makers.taxonomy import (SOURCES, Work, discovered, draws, list_name_cultures, name_index, on_disk,
                                           paths, search_names, world_prime)

PAGE = Path(__file__).with_name("taxonomy_view.html")
LIMIT = 300


def tree(key: str, prefix: list[str], q: str) -> dict:
    """Children of `prefix`: inner nodes with the number of terms under them, then terms."""
    q = q.casefold()
    depth = len(prefix)
    inner: Counter[str] = Counter()
    leaves: list[str] = []
    for path in paths(key):
        if list(path[:depth]) != prefix or len(path) <= depth or (q and q not in path[-1].casefold()):
            continue
        if len(path) == depth + 1:
            leaves.append(path[-1])
        else:
            inner[path[depth]] += 1
    return {"nodes": [{"name": n, "count": c} for n, c in sorted(inner.items())],
            "terms": leaves[:LIMIT], "more": max(0, len(leaves) - LIMIT)}


def search(q: str) -> list[dict]:
    q = q.casefold()
    out = []
    for key in discovered():
        out += [{"source": key, "path": list(p)} for p in paths(key) if q in p[-1].casefold()][:40]
        if len(out) >= LIMIT:
            break
    return out[:LIMIT]


def roll(q: dict[str, list[str]]) -> dict:
    one = {k: v[0].strip() for k, v in q.items() if v and v[0].strip()}
    seed = int(one["seed"]) if "seed" in one else random.randrange(10**6)
    mode = one.get("mode", "original")
    works = [Work(title=t.strip()) for t in q.get("inspire", []) if t.strip()]
    premise_tags = [t.strip() for t in one.get("premise_tags", "").split(",") if t.strip()]
    premise = Work(title=one["premise"], synopsis=one.get("synopsis", ""), tags=premise_tags) if "premise" in one else None
    name, endpoint, culture = one.get("name", "new-world"), one.get("endpoint", "gemma-4-26b"), one.get("culture")
    prime = world_prime(seed, mode, works, premise, culture)
    command = ["uv", "run", "wa-bench", "seed-world", name, "--endpoint", endpoint, "--seed", str(seed)]
    if mode != "original":
        command += ["--mode", mode]
    if culture:
        command += ["--culture", culture]
    for work in works:
        command += ["--inspire", work.title]
    if premise:
        command += ["--world-premise", premise.title]
        command += ["--synopsis", premise.synopsis] if premise.synopsis else []
        command += ["--premise-tags", ",".join(premise_tags)] if premise_tags else []
    # As `propose --seed` draws them: kinds shuffled, `ATTEMPTS` hints per situation, one per draft.
    kinds = ["roleplay", "advance_scene", "repair_story"]
    random.Random(seed).shuffle(kinds)
    situations = [{"kind": f"{kind} · draft {i % ATTEMPTS + 1}", "hints": hint}
                  for i, (kind, hint) in enumerate(draws(kinds, len(kinds), seed, attempts=ATTEMPTS))]
    return {"seed": seed, "prime": prime, "brief": brief(name, prime), "draws": situations, "command": shlex.join(command)}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        url = urlsplit(self.path)
        q = parse_qs(url.query)
        if url.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        try:
            if url.path == "/api/sources":
                body = [{"key": key, "on_disk": on_disk(key), "sampled": key in SOURCES,
                         "branches": len({p[0] for p in paths(key)}), "terms": len(paths(key))} for key in discovered()]
            elif url.path == "/api/tree":
                if (key := q.get("source", [""])[0]) not in discovered():
                    return self._json({"error": f"unknown source {key!r}"}, 404)
                body = tree(key, q.get("path", []), q.get("q", [""])[0])
            elif url.path == "/api/search":
                body = search(q.get("q", [""])[0]) if len(q.get("q", [""])[0]) >= 2 else []
            elif url.path == "/api/roll":
                body = roll(q)
            elif url.path == "/api/names":
                one = {k: v[0] for k, v in q.items()}
                body = search_names(culture=one.get("culture", ""), kind=one.get("kind", ""), query=one.get("q", ""),
                                    similar_to=one.get("similar_to", ""), limit=int(one.get("limit") or 50))
            elif url.path == "/api/name-cultures":
                body = list_name_cultures(q.get("q", [""])[0], limit=LIMIT)
            else:
                return self._json({"error": "not found"}, 404)
        except ValueError as exc:  # a bad seed, mode, culture, kind, or a premise with a mode
            return self._json({"error": str(exc)}, 400)
        self._json(body)

    def _json(self, body: object, status: int = 200) -> None:
        self._send(status, json.dumps(body, ensure_ascii=False).encode(), "application/json")

    def _send(self, status: int, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_: object) -> None:
        pass


def cmd_taxonomy_view(args: argparse.Namespace) -> int:
    for key in discovered():
        paths(key)
    name_index()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"taxonomy at http://{args.host}:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
