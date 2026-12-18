"""Game vocabularies for the registry: fetched once, pinned, then read from disk.

Wikidata (CC0): the video game genre, theme, mechanic and feature classes, and every game's
`P136` genres (the per-work pairs lane C's tag matrices read). IFDB (CC BY 3.0 US): the
IF Archive's SQL dump, kept unmodified. Wikipedia's "List of video game genres" (CC BY-SA 4.0)
at one revision, for section headings as genre names and their first sentences as glosses.
Nothing here calls BoardGameGeek or Steam. BGG mechanic and category names are files Jimmy
saved by hand (`taxonomy/games/bgg/`, names only, no per-game data). Steam's tag list is what
the store-page crawl (Jimmy approved it; private) has written to `CP/inbox/steam/` so far.
Either is logged absent when its file is missing.

A fetch is skipped when its receipt exists; the receipt is written last, so a file without
one is an unfinished fetch and is fetched again.
"""

from __future__ import annotations

import csv
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

from writing_assistant.episode.store import DATA
from writing_assistant.makers.taxonomy import Term
from writing_assistant.priming.contract import CP, Receipt, normalize, sha256

RAW = CP / "registry" / "raw"
RECEIPTS = CP / "registry" / "receipts"
INBOX = CP / "inbox"
UA = "writing-assistant-research/0.1 (creative-priming registry; one-off pinned fetch)"
WDQS = "https://query.wikidata.org/sparql"
IFDB_URL = "https://ifarchive.org/if-archive/info/ifdb/ifdb-archive-20261201.zip"
WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_PAGE = "List of video game genres"

# WikiProject Video games' four concept classes.
WD_CLASSES = {"genre": "Q659563", "theme": "Q42907216", "mechanic": "Q107647829", "feature": "Q55070019"}
_VOCAB_QUERY = """SELECT ?item ?label ?description ?parent WHERE {{
  ?item wdt:P31 wd:{cls} .
  OPTIONAL {{ ?item rdfs:label ?label FILTER(LANG(?label) = "en") }}
  OPTIONAL {{ ?item schema:description ?description FILTER(LANG(?description) = "en") }}
  OPTIONAL {{ ?item wdt:P279 ?parent }}
}}"""
# One query for every pair runs past WDQS's 60 s limit, so the pairs come per chunk of genres
# and their total is checked against a count.
_P136_GENRES = "SELECT DISTINCT ?genre WHERE { ?game wdt:P31 wd:Q7889 ; wdt:P136 ?genre . }"
_P136_COUNT = "SELECT (COUNT(*) AS ?n) WHERE { ?game wdt:P31 wd:Q7889 ; wdt:P136 ?genre . }"
_P136_QUERY = """SELECT ?game ?label ?genre WHERE {{
  VALUES ?genre {{ {genres} }}
  ?game wdt:P31 wd:Q7889 ; wdt:P136 ?genre .
  OPTIONAL {{ ?game rdfs:label ?label FILTER(LANG(?label) = "en") }}
}}"""
_CHUNK = 60


def _get(url: str, accept: str = "*/*", timeout: int = 300) -> bytes:
    """One GET; a 429 waits as long as the server asks (WDQS has allowed 1 request a minute)."""
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    for _ in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            wait = int(e.headers.get("Retry-After") or 65)
            print(f"429 from {url[:60]}, waiting {wait}s", file=sys.stderr, flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{url}: still rate-limited after 5 tries")


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _file(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256(path.read_bytes())}


def importer() -> str:
    from writing_assistant.priming.registry import commit
    return f"{__name__}@{commit()}"


def write_receipt(r: Receipt) -> None:
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    (RECEIPTS / f"{r.source}.json").write_text(r.model_dump_json(indent=2) + "\n")


def receipt(source: str) -> Receipt | None:
    path = RECEIPTS / f"{source}.json"
    return Receipt.model_validate_json(path.read_text()) if path.is_file() else None


def _qid(iri: str) -> str:
    return iri.rsplit("/", 1)[-1]


_last_query = 0.0
WDQS_GAP = 62  # seconds between queries: during the Dec 2026 outage WDQS allows one a minute
               # and answers an early one with a 1000 s Retry-After


def _sparql(query: str) -> list[dict[str, str]]:
    global _last_query
    time.sleep(max(0.0, _last_query + WDQS_GAP - time.monotonic()))
    _last_query = time.monotonic()
    body = _get(f"{WDQS}?{urllib.parse.urlencode({'query': query})}", "application/sparql-results+json")
    return [{k: v["value"] for k, v in b.items()} for b in json.loads(body)["results"]["bindings"]]


def fetch_wikidata(log) -> None:
    if receipt("wikidata-games"):
        log("wikidata-games: receipt present, skipped")
        return
    out = RAW / "wikidata"
    out.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    # P136 first: lane C's tag matrices wait on it.
    genres = sorted(_qid(r["genre"]) for r in _sparql(_P136_GENRES))
    rows = []
    for i in range(0, len(genres), _CHUNK):
        rows += _sparql(_P136_QUERY.format(genres=" ".join(f"wd:{g}" for g in genres[i:i + _CHUNK])))
        log(f"wikidata P136: genres {i + 1}-{min(i + _CHUNK, len(genres))} of {len(genres)}, {len(rows)} rows")
    pairs = sorted({(_qid(r["game"]), r.get("label", ""), _qid(r["genre"])) for r in rows})
    # Wikidata is live: allow the edits of the few minutes the chunks take.
    expected, got = int(_sparql(_P136_COUNT)[0]["n"]), len({(g, genre) for g, _, genre in pairs})
    counts["p136:count_query"] = expected
    if abs(got - expected) > expected // 1000:
        raise ValueError(f"P136: {got} pairs fetched, the count query says {expected}")
    with (out / "game_genre_p136.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["game_qid", "game_label", "genre_qid"])
        w.writerows(pairs)
    counts["p136:pairs"] = len(pairs)
    counts["p136:games"] = len({p[0] for p in pairs})
    log(f"wikidata P136: {counts['p136:pairs']} pairs, {counts['p136:games']} games")
    for facet, cls in WD_CLASSES.items():
        rows = _sparql(_VOCAB_QUERY.format(cls=cls))
        with (out / f"vocab_{facet}.tsv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            w.writerow(["qid", "label", "description", "parent_qid"])
            for r in sorted(rows, key=lambda r: (_qid(r["item"]), r.get("parent", ""))):
                w.writerow([_qid(r["item"]), r.get("label", ""), r.get("description", ""), _qid(r.get("parent", ""))])
        counts[f"vocab_{facet}:rows"] = len(rows)
        counts[f"vocab_{facet}:items"] = len({r["item"] for r in rows})
        log(f"wikidata {facet}: {counts[f'vocab_{facet}:items']} items")
    (out / "queries.json").write_text(json.dumps(
        {"endpoint": WDQS, "vocab": {f: _VOCAB_QUERY.format(cls=c) for f, c in WD_CLASSES.items()},
         "p136_genres": _P136_GENRES, "p136_chunk": _P136_QUERY, "p136_chunk_size": _CHUNK,
         "p136_count": _P136_COUNT}, indent=2) + "\n")
    write_receipt(Receipt(
        source="wikidata-games", url=WDQS, revision=f"WDQS live, {_now()[:10]}", fetched_at=_now(),
        files={p.name: _file(p) for p in sorted(out.iterdir())}, licence="CC0 1.0",
        attribution="Wikidata", importer=importer(), counts=counts,
        notes="Queries in queries.json. A game with several en labels appears once per label."))


def fetch_ifdb(log) -> None:
    if receipt("ifdb"):
        log("ifdb: receipt present, skipped")
        return
    out = RAW / "ifdb"
    out.mkdir(parents=True, exist_ok=True)
    path = out / IFDB_URL.rsplit("/", 1)[-1]
    path.write_bytes(_get(IFDB_URL))
    log(f"ifdb: {path.stat().st_size} bytes")
    write_receipt(Receipt(
        source="ifdb", url=IFDB_URL, revision="ifdb-archive-20261201", fetched_at=_now(),
        files={path.name: _file(path)}, licence="CC BY 3.0 US (user-contributed data; games and cover art excepted)",
        attribution="The Interactive Fiction Database (ifdb.org), via the IF Archive", importer=importer(),
        notes="Unmodified SQL dump zip."))


def fetch_wikipedia(log) -> None:
    if receipt("wikipedia-vg-genres"):
        log("wikipedia-vg-genres: receipt present, skipped")
        return
    out = RAW / "wikipedia"
    out.mkdir(parents=True, exist_ok=True)
    q = {"action": "query", "prop": "revisions", "titles": WIKI_PAGE, "rvprop": "ids|timestamp|content",
         "rvslots": "main", "format": "json", "formatversion": "2"}
    page = json.loads(_get(f"{WIKI_API}?{urllib.parse.urlencode(q)}"))["query"]["pages"][0]
    rev = page["revisions"][0]
    path = out / f"list_of_video_game_genres.{rev['revid']}.wikitext"
    path.write_text(rev["slots"]["main"]["content"], encoding="utf-8")
    log(f"wikipedia: revision {rev['revid']} ({rev['timestamp']})")
    write_receipt(Receipt(
        source="wikipedia-vg-genres", url=f"https://en.wikipedia.org/w/index.php?oldid={rev['revid']}",
        revision=f"{rev['revid']} {rev['timestamp']}", fetched_at=_now(), files={path.name: _file(path)},
        licence="CC BY-SA 4.0", attribution=f"Wikipedia contributors, \"{WIKI_PAGE}\"", importer=importer(),
        purpose={"eval": True, "train": True, "release": False},
        notes="Section headings are genre names, first sentences glosses; share-alike if glosses are published."))


def fetch(log) -> None:
    fetch_wikidata(log)
    fetch_ifdb(log)
    fetch_wikipedia(log)


# --- registry rows --------------------------------------------------------------------------
# Each reader returns (terms, skipped-by-reason) for one registry source family, from the pinned
# files above or a local file; it never fetches.

BGG = DATA / "taxonomy" / "games" / "bgg"
_PURPOSE = {"eval": True, "train": True, "release": False, "local": False}


def wikidata_terms() -> tuple[list[Term], Counter]:
    """The four Wikidata classes as sources `wikidata/vg_<class>`, `P279` edges kept where the
    parent is in any class; a path follows the first such parent within the same class."""
    skipped: Counter = Counter()
    items: dict[str, dict[str, dict]] = {}  # facet -> qid -> {label, description, parents}
    for facet in WD_CLASSES:
        with (RAW / "wikidata" / f"vocab_{facet}.tsv").open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                item = items.setdefault(facet, {}).setdefault(
                    r["qid"], {"label": r["label"], "description": r["description"], "parents": set()})
                if r["parent_qid"]:
                    item["parents"].add(r["parent_qid"])
    home = {qid: facet for facet, its in items.items() for qid in its}
    out = []
    for facet, its in items.items():
        source = f"wikidata/vg_{facet}"
        for qid, item in sorted(its.items()):
            if not item["label"] or item["label"] == qid:
                skipped[f"{source}:no English label"] += 1
                continue
            path, cur, seen = [item["label"]], item, {qid}
            while nxt := next((p for p in sorted(cur["parents"]) if p in its and p not in seen and its[p]["label"]), None):
                seen.add(nxt)
                cur = its[nxt]
                path.insert(0, cur["label"])
            parents = sorted(cur_p for cur_p in item["parents"] if cur_p in home)
            out.append(Term(term_id=f"{source}:{qid}", source=source, path=path, term=item["label"],
                            gloss=item["description"], parent_ids=[f"wikidata/vg_{home[p]}:{p}" for p in parents],
                            licence="CC0 1.0 (Wikidata)", purpose=_PURPOSE))
    return out, skipped


_STR = r"'((?:[^'\\]|\\.)*)'"
_GAMETAG = re.compile(rf"\(\d+,{_STR},(?:NULL|{_STR}),{_STR},'[^']*'\)")


def ifdb_terms(min_games: int = 2) -> tuple[list[Term], Counter]:
    """IFDB's game tags as source `ifdb/tags`: spellings merged by `normalize` (the most-used one
    named), tags on fewer than `min_games` games dropped. Streams the SQL from the zip."""
    skipped: Counter = Counter()
    games: dict[str, set[str]] = defaultdict(set)
    spellings: dict[str, Counter] = defaultdict(Counter)
    zpath = RAW / "ifdb" / IFDB_URL.rsplit("/", 1)[-1]
    with zipfile.ZipFile(zpath) as z, z.open("ifdb-archive.sql") as raw:
        inside = False  # the dump puts one row per line under `INSERT INTO `gametags` VALUES`
        for line in io.TextIOWrapper(raw, encoding="utf-8", errors="replace"):
            if line.startswith("INSERT INTO "):
                inside = line.startswith("INSERT INTO `gametags`")
            if not inside:
                continue
            if line.rstrip().endswith(";"):
                inside = False
            for game, _user, tag in _GAMETAG.findall(line):
                tag = tag.replace("\\'", "'").replace('\\"', '"').replace("\\\\", "\\").strip()
                if not tag:
                    skipped["ifdb/tags:empty"] += 1
                    continue
                key = normalize(tag)
                games[key].add(game)
                spellings[key][tag] += 1
    out = []
    for key, gs in sorted(games.items()):
        if len(gs) < min_games:
            skipped[f"ifdb/tags:on fewer than {min_games} games"] += 1
            continue
        tag = spellings[key].most_common(1)[0][0]
        out.append(Term(term_id=f"ifdb/tags:{sha256(key)[:12]}", source="ifdb/tags", path=["tag", tag], term=tag,
                        licence="CC BY 3.0 US (IFDB)", purpose=_PURPOSE))
    return out, skipped


_HEADING = re.compile(r"^(={2,5})\s*(.*?)\s*\1\s*(?:<!--.*)?$")
_NOT_GENRES = {"see also", "references", "notes", "external links", "further reading", "bibliography"}


def _plain(wikitext: str) -> str:
    """Wikitext to plain text, enough for one gloss sentence."""
    s = re.sub(r"<ref[^>]*/>|<ref[^>]*>.*?</ref>|<!--.*?-->", "", wikitext, flags=re.S)
    while (t := re.sub(r"\{\{[^{}]*\}\}", "", s)) != s:
        s = t
    s = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", s)
    s = re.sub(r"<[^>]+>|'{2,}", "", s)
    return re.sub(r"\s+", " ", s).strip()


def wikipedia_terms() -> tuple[list[Term], Counter]:
    """Headings of the pinned article as source `wikipedia/vg_genres`: the heading tree is the
    path, the section's first sentence the gloss."""
    skipped: Counter = Counter()
    (path,) = (RAW / "wikipedia").glob("*.wikitext")
    revid = path.name.split(".")[1]
    stack: list[tuple[int, str]] = []
    sections: list[tuple[list[str], list[str]]] = []  # (heading path, body lines)
    for line in path.read_text(encoding="utf-8").splitlines():
        if m := _HEADING.match(line):
            level, title = len(m[1]), _plain(m[2])
            stack = [(lv, t) for lv, t in stack if lv < level] + [(level, title)]
            sections.append(([t for _, t in stack], []))
        elif sections:
            sections[-1][1].append(line)
    out, ids = [], {}
    for heads, body in sections:
        if heads[0].casefold() in _NOT_GENRES:
            skipped["wikipedia/vg_genres:not a genre section"] += 1
            continue
        para = next((p for p in (_plain(l) for l in body if l and l[0] not in "[{|*#:=") if p), "")
        gloss = re.split(r"(?<=[.!?])\s+(?=[A-Z])", para)[0] if para else ""
        tid = f"wikipedia/vg_genres:{sha256(' > '.join(heads))[:12]}"
        ids[tuple(heads)] = tid
        out.append(Term(term_id=tid, source="wikipedia/vg_genres", path=heads, term=heads[-1], gloss=gloss,
                        parent_ids=[ids[tuple(heads[:-1])]] if tuple(heads[:-1]) in ids else [],
                        licence=f"CC BY-SA 4.0 (Wikipedia, revision {revid})", purpose=_PURPOSE))
    return out, skipped


def bgg_terms(log) -> tuple[list[Term], Counter]:
    """BoardGameGeek mechanic (and, once saved, category) names Jimmy saved by hand, as source
    `bgg-names` under branches `mechanic` and `category`. The CSVs have the scholarly shape;
    their own path (hand grouping > BGG prefix > name) follows the branch."""
    files = {"mechanic": BGG / "bgg_mechanics.csv", "category": BGG / "bgg_categories.csv"}
    present = {b: f for b, f in files.items() if f.is_file()}
    for branch in sorted(set(files) - set(present)):
        log(f"bgg-names {branch}: absent")
    out = []
    for branch, f in present.items():
        with f.open(encoding="utf-8", newline="") as fh:
            rows = [r for r in csv.DictReader(fh) if r["term"].strip()]
        ids = {r["path"]: f"bgg-names:{branch}:{sha256(normalize(r['path']))[:12]}" for r in rows}
        for r in rows:
            path = r["path"].split(" > ")
            parent = ids.get(" > ".join(path[:-1]))
            out.append(Term(term_id=ids[r["path"]], source="bgg-names", path=[branch, *path], term=path[-1],
                            gloss=r["description"].strip(), parent_ids=[parent] if parent else [],
                            licence=_BGG_LICENCE, purpose=_PURPOSE))
    if present:
        write_receipt(Receipt(
            source="bgg-names", url="https://boardgamegeek.com/browse/boardgamemechanic", revision="saved 2026-12-18",
            fetched_at=_now(), files={f.name: _file(f) for f in present.values()}, licence=_BGG_LICENCE,
            attribution="BoardGameGeek", importer=importer(),
            counts={b: sum(t.path[0] == b for t in out) for b in present},
            notes=f"absent: {sorted(set(files) - set(present))}" if len(present) < len(files) else ""))
    return out, Counter()


_BGG_LICENCE = "BGG terms; names saved manually by Jimmy (no per-game data)"
STEAM = INBOX / "steam"


def steam_terms(log) -> tuple[list[Term], Counter]:
    """Steam store tags (lane F's crawl in `inbox/steam/`) as source `steam-store-web`, if present.
    Private: never released. The crawl may still be running; the receipt counts the apps read."""
    tags = STEAM / "tags.json"
    if not tags.is_file():
        log("steam-store-web: absent")
        return [], Counter()
    rows = json.loads(tags.read_text(encoding="utf-8"))
    out = [Term(term_id=f"steam-store-web:{r['tagid']}", source="steam-store-web", path=["tag", r["name"]],
                term=r["name"], licence=_STEAM_LICENCE, purpose=_STEAM_PURPOSE) for r in rows]
    apps = STEAM / "apps.jsonl"
    n_apps = sum(1 for _ in apps.open(encoding="utf-8")) if apps.is_file() else 0
    write_receipt(Receipt(source="steam-store-web-registry", url="https://store.steampowered.com", revision=_now()[:10],
                     fetched_at=_now(), files={f.name: _file(f) for f in (tags, apps) if f.is_file()},
                     licence=_STEAM_LICENCE, attribution="Valve / Steam store pages", importer=importer(),
                     counts={"tags": len(out), "apps_read": n_apps}, purpose=_STEAM_PURPOSE, private=True,
                     notes="Vocabulary only; apps.jsonl is lane C's. The crawl may still be running."))
    return out, Counter()


_STEAM_LICENCE = "Valve IP; store pages crawled with Jimmy's approval; private"
_STEAM_PURPOSE = {"eval": True, "train": True, "release": False, "local": True}
