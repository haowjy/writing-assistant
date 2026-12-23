"""QLever Wikidata CC0 pop-culture works fetcher and leak-safe basket builder.

Queries Wikidata via QLever (https://qlever.dev/api/wikidata) for pop-culture works
across film, TV series, anime, manga, and novels/literary works, builds series-grouped
concept baskets (using P179 via ``Components``), and writes leak-safe train / loop-dev /
audit-dev shards, split vocabularies, loop-visible tag descriptions, and a receipt.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import statistics
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..contract import TAG_EDGES, split_by_edges
from ..dedup import Components
from .descriptions import DEFAULT_MAX_WORDS, truncate_words

QLEVER_WIKIDATA_ENDPOINT = "https://qlever.dev/api/wikidata"
DEFAULT_USER_AGENT = "writing-assistant-research/0.1 (creative-priming; CC0 Wikidata)"
SOURCE_NAME = "wikidata_pop"
SCHEMA_VERSION = "concept-baskets-v1"
RECENT_YEAR_MIN = 2024
RECENT_YEAR_MAX = 2026

MEDIA_CLASSES: dict[str, tuple[str, ...]] = {
    "film": ("Q11424",),
    "tv": ("Q5398426",),
    "anime": ("Q1107", "Q63952888"),
    "manga": ("Q8274", "Q21198342"),
    "novel": ("Q7725634",),
}
DEFAULT_MEDIA: tuple[str, ...] = ("film", "tv", "anime", "manga", "novel")

# High-signal conceptual properties: genre, main subject, narrative location, movement.
CONCEPT_PROPERTIES: tuple[str, ...] = ("P136", "P921", "P840", "P135")
SERIES_PROPERTY = "P179"
PUBLICATION_DATE_PROPERTY = "P577"

_QID_RE = re.compile(r"^Q\d+$")
_PID_RE = re.compile(r"^P\d+$")
_YEAR_RE = re.compile(r"^(-?\d{1,4})(?:[-T]|$)")
_RDF_LITERAL_RE = re.compile(r'^"((?:[^"\\]|\\.)*)"(?:@[A-Za-z0-9-]+|\^\^<[^>]+>)?$', re.S)
_UNESCAPE_RE = re.compile(r'\\(["\\ntr])')
_UNESCAPE_MAP = {'"': '"', "\\": "\\", "n": "\n", "t": "\t", "r": "\r"}
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})


def parse_media_arg(raw: str) -> tuple[str, ...]:
    """Parse a comma-separated list of media keys into a validated tuple."""
    items: list[str] = []
    for part in raw.split(","):
        key = part.strip().lower()
        if not key:
            continue
        if key not in MEDIA_CLASSES:
            valid = ", ".join(MEDIA_CLASSES)
            raise ValueError(f"Unknown media type {key!r}; expected one of: {valid}")
        if key not in items:
            items.append(key)
    if not items:
        raise ValueError("At least one media type must be selected")
    return tuple(items)


def extract_qid(value: str | None) -> str | None:
    """Extract a validated Wikidata QID (e.g. ``Q11424``) from an IRI or bare ID."""
    if not value:
        return None
    s = value.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1].strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if s.startswith("wd:"):
        s = s[3:]
    return s if _QID_RE.match(s) else None


def extract_pid(value: str | None) -> str | None:
    """Extract a validated Wikidata property ID (e.g. ``P136``) from an IRI or bare ID."""
    if not value:
        return None
    s = value.strip()
    if s.startswith("<") and s.endswith(">"):
        s = s[1:-1].strip()
    if "/" in s:
        s = s.rsplit("/", 1)[-1]
    if s.startswith("wdt:"):
        s = s[4:]
    return s if _PID_RE.match(s) else None


def parse_sparql_literal(raw: str | None) -> str:
    """Unwrap an RDF TSV literal (``"text"@en`` / ``"text"^^<type>``) or plain string."""
    if not raw:
        return ""
    s = raw.strip()
    if not s:
        return ""
    m = _RDF_LITERAL_RE.match(s)
    if m:
        return _UNESCAPE_RE.sub(lambda hit: _UNESCAPE_MAP[hit.group(1)], m.group(1)).strip()
    return s


def parse_year(raw: str | None) -> int | None:
    """Extract an integer year from a SPARQL year or ISO-8601 date literal."""
    text = parse_sparql_literal(raw)
    if not text:
        return None
    m = _YEAR_RE.match(text)
    if not m:
        return None
    try:
        return int(m.group(1))
    except ValueError:
        return None


def parse_sparql_tsv(text: str) -> list[dict[str, str]]:
    """Parse W3C/QLever ``text/tab-separated-values`` into row dicts keyed without ``?``."""
    lines = text.splitlines()
    if not lines:
        return []
    header = [col.strip().lstrip("?") for col in lines[0].split("\t")]
    if not any(header):
        return []
    rows: list[dict[str, str]] = []
    n_cols = len(header)
    for line in lines[1:]:
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < n_cols:
            parts.extend([""] * (n_cols - len(parts)))
        rows.append({header[i]: parts[i] for i in range(n_cols)})
    return rows


def parse_sparql_json(text: str) -> list[dict[str, str]]:
    """Parse ``application/sparql-results+json`` into row dicts matching ``parse_sparql_tsv``."""
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object in SPARQL results")
    vars_list = payload.get("head", {}).get("vars") or []
    bindings = payload.get("results", {}).get("bindings") or []
    rows: list[dict[str, str]] = []
    for binding in bindings:
        row: dict[str, str] = {}
        for var in vars_list:
            cell = binding.get(var)
            row[var] = str(cell.get("value", "")) if isinstance(cell, dict) else ""
        rows.append(row)
    return rows


def parse_sparql_response(raw: bytes | str) -> list[dict[str, str]]:
    """Auto-detect SPARQL JSON vs TSV and parse into a list of row dicts."""
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    stripped = text.lstrip()
    if stripped.startswith("{"):
        return parse_sparql_json(text)
    return parse_sparql_tsv(text)


def _pagination_clause(limit: int | None, offset: int | None) -> str:
    clauses: list[str] = []
    if limit is not None:
        clauses.append(f"LIMIT {int(limit)}")
    if offset is not None:
        clauses.append(f"OFFSET {int(offset)}")
    return ("\n" + " ".join(clauses)) if clauses else ""


def _values_wd(qids: Sequence[str]) -> str:
    validated = []
    for q in qids:
        qid = extract_qid(q)
        if qid is None:
            raise ValueError(f"Invalid Wikidata QID in query builder: {q!r}")
        validated.append(f"wd:{qid}")
    return " ".join(validated)


def build_edges_query(
    media_qids: Sequence[str],
    *,
    properties: Sequence[str] = CONCEPT_PROPERTIES,
    limit: int | None = None,
    offset: int | None = None,
) -> str:
    """Build a SPARQL query fetching distinct (work, prop, tag) edges for one media type."""
    props = " ".join(f"wdt:{extract_pid(p) or p}" for p in properties)
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT DISTINCT ?work ?prop ?tag WHERE {\n"
        f"  VALUES ?media {{ {_values_wd(media_qids)} }}\n"
        "  ?work wdt:P31 ?media .\n"
        f"  VALUES ?prop {{ {props} }}\n"
        "  ?work ?prop ?tag .\n"
        "  FILTER(isIRI(?tag))\n"
        "}"
        + _pagination_clause(limit, offset)
    )


def build_series_query(
    media_qids: Sequence[str],
    *,
    limit: int | None = None,
    offset: int | None = None,
) -> str:
    """Build a SPARQL query fetching distinct (work, series) P179 links for one media type."""
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT DISTINCT ?work ?series WHERE {\n"
        f"  VALUES ?media {{ {_values_wd(media_qids)} }}\n"
        "  ?work wdt:P31 ?media .\n"
        f"  ?work wdt:{SERIES_PROPERTY} ?series .\n"
        "  FILTER(isIRI(?series))\n"
        "}"
        + _pagination_clause(limit, offset)
    )


def build_years_query(
    media_qids: Sequence[str],
    *,
    limit: int | None = None,
    offset: int | None = None,
) -> str:
    """Build a SPARQL query fetching earliest publication year (P577) per work."""
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT ?work (MIN(YEAR(?date)) AS ?year) WHERE {\n"
        f"  VALUES ?media {{ {_values_wd(media_qids)} }}\n"
        "  ?work wdt:P31 ?media .\n"
        f"  ?work wdt:{PUBLICATION_DATE_PROPERTY} ?date .\n"
        "} GROUP BY ?work"
        + _pagination_clause(limit, offset)
    )


def build_tag_meta_query(
    media_qids: Sequence[str],
    *,
    properties: Sequence[str] = CONCEPT_PROPERTIES,
    limit: int | None = None,
    offset: int | None = None,
) -> str:
    """Build a SPARQL query fetching English labels & descriptions for all tags of one media type."""
    props = " ".join(f"wdt:{extract_pid(p) or p}" for p in properties)
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "PREFIX schema: <http://schema.org/>\n"
        "SELECT ?tag ?label ?desc WHERE {\n"
        "  {\n"
        "    SELECT DISTINCT ?tag WHERE {\n"
        f"      VALUES ?media {{ {_values_wd(media_qids)} }}\n"
        "      ?work wdt:P31 ?media .\n"
        f"      VALUES ?prop {{ {props} }}\n"
        "      ?work ?prop ?tag .\n"
        "      FILTER(isIRI(?tag))\n"
        "    }\n"
        "  }\n"
        '  OPTIONAL { ?tag rdfs:label ?label . FILTER(LANG(?label) = "en") }\n'
        '  OPTIONAL { ?tag schema:description ?desc . FILTER(LANG(?desc) = "en") }\n'
        "}"
        + _pagination_clause(limit, offset)
    )


def query_qlever(
    sparql: str,
    *,
    endpoint: str = QLEVER_WIKIDATA_ENDPOINT,
    accept: str = "text/tab-separated-values",
    user_agent: str = DEFAULT_USER_AGENT,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    backoff_s: float = 2.0,
    method: str = "POST",
    sleep_fn: Callable[[float], None] = time.sleep,
    on_retry: Callable[[int, float, Exception], None] | None = None,
) -> bytes:
    """Execute one SPARQL query against QLever with polite headers and exponential backoff."""
    method_upper = method.upper()
    if method_upper == "POST":
        url = endpoint
        data = sparql.encode("utf-8")
        headers = {
            "Accept": accept,
            "Content-Type": "application/sparql-query; charset=utf-8",
            "User-Agent": user_agent,
        }
    elif method_upper == "GET":
        sep = "&" if "?" in endpoint else "?"
        url = f"{endpoint}{sep}{urlencode({'query': sparql})}"
        data = None
        headers = {
            "Accept": accept,
            "User-Agent": user_agent,
        }
    else:
        raise ValueError(f"Unsupported HTTP method: {method!r}")

    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        req = Request(url, data=data, headers=headers, method=method_upper)
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except HTTPError as exc:
            last_err = exc
            if exc.code not in _RETRYABLE_STATUS or attempt == max_retries:
                raise
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            delay = backoff_s * (2**attempt)
            if retry_after:
                try:
                    delay = max(delay, float(retry_after))
                except ValueError:
                    pass
            if on_retry is not None:
                on_retry(attempt + 1, delay, exc)
            sleep_fn(delay)
        except (URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if attempt == max_retries:
                raise
            delay = backoff_s * (2**attempt)
            if on_retry is not None:
                on_retry(attempt + 1, delay, exc)
            sleep_fn(delay)

    assert last_err is not None
    raise last_err


def fetch_cached_query(
    cache_path: Path,
    sparql: str,
    *,
    force: bool = False,
    query_fn: Callable[[str], bytes] | None = None,
) -> Path:
    """Fetch a SPARQL query into ``cache_path`` atomically, reusing an existing non-empty file."""
    if not force and cache_path.is_file() and cache_path.stat().st_size > 0:
        return cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    runner = query_fn or query_qlever
    payload = runner(sparql)
    tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
    tmp_path.write_bytes(payload)
    os.replace(tmp_path, cache_path)
    return cache_path


def format_tag_description(
    label: str,
    description: str,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
) -> str:
    """Format a Wikidata tag's English label and description as ``Label: description``."""
    lbl = label.strip()
    desc = description.strip()
    if lbl and desc:
        return truncate_words(f"{lbl}: {desc}", max_words=max_words)
    if lbl:
        return truncate_words(lbl, max_words=max_words)
    if desc:
        return truncate_words(desc, max_words=max_words)
    return ""


def _sha256_file(path: Path) -> dict[str, Any]:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"bytes": path.stat().st_size, "sha256": h.hexdigest()}


def _write_json_atomic(path: Path, payload: Any, *, indent: int | None = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=True) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_jsonl_gz_atomic(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        for row in rows:
            line = (json.dumps(row, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            gz.write(line)
    tmp.write_bytes(buf.getvalue())
    os.replace(tmp, path)


def build_popculture_dataset(
    out_dir: Path,
    *,
    media_edges: Mapping[str, Iterable[Mapping[str, str]]],
    media_series: Mapping[str, Iterable[Mapping[str, str]]],
    media_years: Mapping[str, Iterable[Mapping[str, str]]] | None = None,
    tag_meta_rows: Iterable[Mapping[str, str]] = (),
    min_tags: int = 2,
    min_year: int | None = None,
    max_year: int | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
    endpoint: str = QLEVER_WIKIDATA_ENDPOINT,
    source_name: str = SOURCE_NAME,
    fetched_at: str | None = None,
) -> dict[str, Any]:
    """Assemble series-grouped concept baskets and write leak-safe split files + receipt.

    Anti-leakage guarantees:
    - ``train/vocab.json`` contains only tags observed in ``train``.
    - ``loop-dev/vocab.json`` contains only tags observed in ``train`` ∪ ``loop-dev``.
    - ``descriptions.json`` contains only tags observed in ``train`` ∪ ``loop-dev``.
    - No source-root ``vocab.json`` is written.
    """
    if min_tags < 1:
        raise ValueError(f"min_tags must be >= 1, got {min_tags}")

    # 1. Union-find over P179 series links (matching games.py).
    cc = Components()
    series_pairs = 0
    invalid_series = 0
    for rows in media_series.values():
        for row in rows:
            work = extract_qid(row.get("work"))
            series = extract_qid(row.get("series"))
            if work is None or series is None:
                invalid_series += 1
                continue
            cc.union(work, f"series:{series}")
            series_pairs += 1

    # 2. Earliest publication year per work (P577).
    work_year: dict[str, int] = {}
    for rows in (media_years or {}).values():
        for row in rows:
            work = extract_qid(row.get("work"))
            year = parse_year(row.get("year"))
            if work is None or year is None:
                continue
            prev = work_year.get(work)
            if prev is None or year < prev:
                work_year[work] = year

    # 3. Aggregate work -> tags & media types across all fetched media.
    work_tags: dict[str, set[str]] = defaultdict(set)
    work_media: dict[str, set[str]] = defaultdict(set)
    prop_counts: Counter[str] = Counter()
    raw_edge_rows = 0
    invalid_edge_rows = 0

    for media_name, rows in sorted(media_edges.items()):
        for row in rows:
            raw_edge_rows += 1
            work = extract_qid(row.get("work"))
            tag = extract_qid(row.get("tag"))
            if work is None or tag is None:
                invalid_edge_rows += 1
                continue
            work_tags[work].add(tag)
            work_media[work].add(media_name)
            prop = extract_pid(row.get("prop"))
            if prop is not None:
                prop_counts[prop] += 1

    # 4. Tag English labels & descriptions (first non-empty wins, deterministic order).
    tag_labels: dict[str, str] = {}
    tag_descs: dict[str, str] = {}
    for row in tag_meta_rows:
        tag = extract_qid(row.get("tag"))
        if tag is None:
            continue
        lbl = parse_sparql_literal(row.get("label"))
        desc = parse_sparql_literal(row.get("desc"))
        if lbl and tag not in tag_labels:
            tag_labels[tag] = lbl
        if desc and tag not in tag_descs:
            tag_descs[tag] = desc

    # 5. Filter works, assign deterministic groups & splits.
    skipped: Counter[str] = Counter()
    split_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in TAG_EDGES}
    split_groups: dict[str, set[str]] = {s: set() for s in TAG_EDGES}
    split_tags: dict[str, set[str]] = {s: set() for s in TAG_EDGES}
    train_support: Counter[str] = Counter()
    media_work_counts: Counter[str] = Counter()
    media_recent_counts: Counter[str] = Counter()
    works_with_year = 0
    recent_2024_2026_works = 0

    for work in sorted(work_tags):
        tags = sorted(work_tags[work])
        year = work_year.get(work)
        if min_year is not None:
            if year is None:
                skipped["missing_year"] += 1
                continue
            if year < min_year:
                skipped["before_min_year"] += 1
                continue
        if max_year is not None:
            if year is None:
                skipped["missing_year"] += 1
                continue
            if year > max_year:
                skipped["after_max_year"] += 1
                continue
        if len(tags) < min_tags:
            skipped["too_few_tags"] += 1
            continue

        group_root = cc.find(work) if work in cc.parent else work
        group_id = f"{source_name}:{group_root}"
        split = split_by_edges(group_id, TAG_EDGES)
        media_list = sorted(work_media[work])

        meta: dict[str, Any] = {"media": media_list}
        if year is not None:
            meta["year"] = year
            works_with_year += 1
            if RECENT_YEAR_MIN <= year <= RECENT_YEAR_MAX:
                recent_2024_2026_works += 1
                for m in media_list:
                    media_recent_counts[m] += 1

        for m in media_list:
            media_work_counts[m] += 1

        split_rows[split].append({
            "work": work,
            "group": group_id,
            "split": split,
            "tags": tags,
            "work_meta": meta,
        })
        split_groups[split].add(group_id)
        split_tags[split].update(tags)
        if split == "train":
            train_support.update(tags)

    # 6. Build leak-safe vocabs and descriptions (train ∪ loop-dev ONLY).
    train_tag_set = set(train_support.keys())
    loop_visible_tags = train_tag_set | split_tags["loop-dev"]
    loop_dev_only_tags = split_tags["loop-dev"] - train_tag_set
    audit_only_tags = split_tags["audit-dev"] - loop_visible_tags

    train_vocab = {
        tag: {
            "term": tag_labels.get(tag, tag),
            "train_support": int(train_support[tag]),
            "rarity": "rare" if train_support[tag] < 5 else "common",
        }
        for tag in sorted(train_tag_set)
    }
    loop_dev_vocab = dict(train_vocab)
    for tag in sorted(loop_dev_only_tags):
        loop_dev_vocab[tag] = {
            "term": tag_labels.get(tag, tag),
            "train_support": 0,
            "rarity": "unseen",
        }

    descriptions: dict[str, str] = {}
    for tag in sorted(loop_visible_tags):
        formatted = format_tag_description(
            tag_labels.get(tag, ""),
            tag_descs.get(tag, ""),
            max_words=max_words,
        )
        if formatted:
            descriptions[tag] = formatted

    train_with_desc = sum(1 for t in train_tag_set if t in descriptions)
    word_counts = [len(v.split()) for v in descriptions.values()]
    desc_payload = {
        "max_words": max_words,
        "counts": {
            "loop_visible_tags": len(loop_visible_tags),
            "loop_dev_only_tags": len(loop_dev_only_tags),
            "train_tags": len(train_tag_set),
            "train_with_description": train_with_desc,
            "train_coverage": round(train_with_desc / len(train_tag_set), 6) if train_tag_set else 0.0,
            "descriptions": len(descriptions),
            "median_description_words": float(statistics.median(word_counts)) if word_counts else 0.0,
        },
        "descriptions": descriptions,
    }

    # 7. Write split shards, split vocabs, descriptions.json, and receipt.json.
    out_dir.mkdir(parents=True, exist_ok=True)
    written_files: list[Path] = []
    for split in ("train", "loop-dev", "audit-dev"):
        shard_path = out_dir / split / "00000.jsonl.gz"
        _write_jsonl_gz_atomic(shard_path, split_rows[split])
        written_files.append(shard_path)

    train_vocab_path = out_dir / "train" / "vocab.json"
    loop_vocab_path = out_dir / "loop-dev" / "vocab.json"
    desc_path = out_dir / "descriptions.json"
    _write_json_atomic(train_vocab_path, train_vocab, indent=None)
    _write_json_atomic(loop_vocab_path, loop_dev_vocab, indent=None)
    _write_json_atomic(desc_path, desc_payload, indent=2)
    written_files.extend([train_vocab_path, loop_vocab_path, desc_path])

    file_hashes = {
        str(p.relative_to(out_dir)): _sha256_file(p)
        for p in sorted(written_files)
    }

    accepted_works = sum(len(rows) for rows in split_rows.values())
    total_groups = sum(len(gs) for gs in split_groups.values())
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_name": source_name,
        "endpoint": endpoint,
        "licence": "CC0",
        "attribution": "Wikidata contributors via QLever",
        "fetched_at": fetched_at or datetime.now(UTC).isoformat(),
        "min_tags": min_tags,
        "min_year": min_year,
        "max_year": max_year,
        "max_words": max_words,
        "media": sorted(media_edges.keys()),
        "properties": list(CONCEPT_PROPERTIES),
        "counts": {
            "raw_edge_rows": raw_edge_rows,
            "invalid_edge_rows": invalid_edge_rows,
            "series_pairs": series_pairs,
            "invalid_series_rows": invalid_series,
            "candidate_works": len(work_tags),
            "accepted_works": accepted_works,
            "total_groups": total_groups,
            "works_with_year": works_with_year,
            "recent_2024_2026_works": recent_2024_2026_works,
            "per_media_works": dict(sorted(media_work_counts.items())),
            "per_media_recent_2024_2026_works": dict(sorted(media_recent_counts.items())),
            "per_property_edges": dict(sorted(prop_counts.items())),
            "skipped": dict(sorted(skipped.items())),
            "splits": {
                split: {
                    "works": len(split_rows[split]),
                    "groups": len(split_groups[split]),
                    "unique_tags": len(split_tags[split]),
                }
                for split in ("train", "loop-dev", "audit-dev")
            },
            "train_tags": len(train_tag_set),
            "loop_dev_only_tags": len(loop_dev_only_tags),
            "loop_visible_tags": len(loop_visible_tags),
            "audit_only_tags": len(audit_only_tags),
            "loop_descriptions": len(descriptions),
            "train_with_description": train_with_desc,
            "train_description_coverage": (
                round(train_with_desc / len(train_tag_set), 6) if train_tag_set else 0.0
            ),
        },
        "files": file_hashes,
    }
    _write_json_atomic(out_dir / "receipt.json", receipt, indent=2)
    return receipt
