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
from email.utils import parsedate_to_datetime
import json
import os
from pathlib import Path
import re
import statistics
from tempfile import NamedTemporaryFile
import time
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from ..dedup import Components
from .concept_baskets import (
    SCHEMA_VERSION,
    BasketRow,
    format_tag_description,
    prepare_split_baskets,
    publish_split_baskets,
)
from .descriptions import DEFAULT_MAX_WORDS

QLEVER_WIKIDATA_ENDPOINT = "https://qlever.dev/api/wikidata"
DEFAULT_USER_AGENT = "writing-assistant-research/0.1 (creative-priming; CC0 Wikidata)"
SOURCE_NAME = "wikidata_pop"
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

_QID_RE = re.compile(r"(?:wd:|https?://www\.wikidata\.org/entity/)?(Q[1-9][0-9]*)")
_PID_RE = re.compile(r"(?:wdt:|https?://www\.wikidata\.org/prop/direct/)?(P[1-9][0-9]*)")
_YEAR_RE = re.compile(r"^(-?\d{1,4})(?:[-T]|$)")
# QLever also emits unescaped interior quotes, e.g. "called "Crystal Palace" in English"@en.
_RDF_LITERAL_RE = re.compile(r'^"(.*)"(?:@[A-Za-z0-9-]+|\^\^<[^>]+>)?$', re.S)
_UNESCAPE_RE = re.compile(r"""\\(["'\\ntrbf]|u[0-9a-fA-F]{4}|U[0-9a-fA-F]{8})""")
_UNESCAPE_MAP = {'"': '"', "'": "'", "\\": "\\", "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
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


def _extract_id(value: str | None, pattern: re.Pattern[str]) -> str | None:
    text = (value or "").strip()
    if text.startswith("<") and text.endswith(">"):
        text = text[1:-1]
    match = pattern.fullmatch(text)
    return match[1] if match else None


def extract_qid(value: str | None) -> str | None:
    return _extract_id(value, _QID_RE)


def extract_pid(value: str | None) -> str | None:
    return _extract_id(value, _PID_RE)


def _unescape(hit: re.Match[str]) -> str:
    code = hit[1]
    return _UNESCAPE_MAP[code] if len(code) == 1 else chr(int(code[1:], 16))


def parse_sparql_literal(raw: str | None) -> str:
    """Unwrap an RDF TSV literal (``"text"@en`` / ``"text"^^<type>``) or plain string."""
    if not raw:
        return ""
    s = raw.strip()
    if not s:
        return ""
    m = _RDF_LITERAL_RE.match(s)
    if m:
        return _UNESCAPE_RE.sub(_unescape, m.group(1)).strip()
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


def parse_sparql_tsv(text: str, *, columns: Sequence[str] | None = None) -> list[dict[str, str]]:
    """Parse W3C/QLever ``text/tab-separated-values`` into row dicts keyed without ``?``."""
    lines = text.replace("\r\n", "\n").split("\n")
    header = [col.strip().lstrip("?") for col in lines[0].split("\t")]
    if not any(header) or (columns and header != list(columns)):
        raise ValueError(f"Unexpected TSV header: {header!r}")
    rows: list[dict[str, str]] = []
    n_cols = len(header)
    for line in lines[1:]:
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) != n_cols:
            raise ValueError(f"Expected {n_cols} TSV fields, got {len(parts)}")
        row = dict(zip(header, parts, strict=True))
        for key in ("label", "desc"):
            if key in row:
                row[key] = parse_sparql_literal(row[key])
        rows.append(row)
    return rows


def parse_sparql_json(text: str, *, columns: Sequence[str] | None = None) -> list[dict[str, str]]:
    """Parse ``application/sparql-results+json`` into row dicts matching ``parse_sparql_tsv``."""
    payload = json.loads(text)
    if not isinstance(payload, dict):
        raise ValueError("Expected JSON object in SPARQL results")
    vars_list = payload.get("head", {}).get("vars")
    bindings = payload.get("results", {}).get("bindings")
    if not isinstance(vars_list, list) or not isinstance(bindings, list) or "exception" in payload:
        raise ValueError("Invalid SPARQL JSON response")
    if columns and vars_list != list(columns):
        raise ValueError(f"Unexpected SPARQL variables: {vars_list!r}")
    rows: list[dict[str, str]] = []
    for binding in bindings:
        row: dict[str, str] = {}
        for var in vars_list:
            cell = binding.get(var)
            row[var] = str(cell.get("value", "")) if isinstance(cell, dict) else ""
        rows.append(row)
    return rows


def parse_sparql_response(raw: bytes | str, *, columns: Sequence[str] | None = None) -> list[dict[str, str]]:
    """Auto-detect SPARQL JSON vs TSV and parse into a list of row dicts."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    stripped = text.lstrip()
    if stripped.startswith("{"):
        return parse_sparql_json(text, columns=columns)
    return parse_sparql_tsv(text, columns=columns)


def _pagination_clause(limit: int | None, offset: int | None) -> str:
    clauses: list[str] = []
    if limit is not None:
        clauses.append(f"LIMIT {int(limit)}")
    if offset is not None:
        clauses.append(f"OFFSET {int(offset)}")
    return ("\n" + " ".join(clauses)) if clauses else ""


def _values(ids: Sequence[str], prefix: str, pattern: re.Pattern[str]) -> str:
    validated = []
    for value in ids:
        identifier = _extract_id(value, pattern)
        if identifier is None:
            raise ValueError(f"Invalid Wikidata {prefix} identifier: {value!r}")
        validated.append(f"{prefix}:{identifier}")
    return " ".join(validated)


def build_edges_query(
    media_qids: Sequence[str],
    *,
    properties: Sequence[str] = CONCEPT_PROPERTIES,
    limit: int | None = None,
    offset: int | None = None,
) -> str:
    """Build a SPARQL query fetching distinct (work, prop, tag) edges for one media type."""
    props = _values(properties, "wdt", _PID_RE)
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "SELECT DISTINCT ?work ?prop ?tag WHERE {\n"
        f"  VALUES ?media {{ {_values(media_qids, 'wd', _QID_RE)} }}\n"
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
        f"  VALUES ?media {{ {_values(media_qids, 'wd', _QID_RE)} }}\n"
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
        f"  VALUES ?media {{ {_values(media_qids, 'wd', _QID_RE)} }}\n"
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
    props = _values(properties, "wdt", _PID_RE)
    return (
        "PREFIX wd: <http://www.wikidata.org/entity/>\n"
        "PREFIX wdt: <http://www.wikidata.org/prop/direct/>\n"
        "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
        "PREFIX schema: <http://schema.org/>\n"
        "SELECT ?tag ?label ?desc WHERE {\n"
        "  {\n"
        "    SELECT DISTINCT ?tag WHERE {\n"
        f"      VALUES ?media {{ {_values(media_qids, 'wd', _QID_RE)} }}\n"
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

    if max_retries < 0:
        raise ValueError("max_retries must be nonnegative")
    for attempt in range(max_retries + 1):
        req = Request(url, data=data, headers=headers, method=method_upper)
        try:
            with urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except OSError as exc:
            if attempt == max_retries:
                raise
            delay = backoff_s * (2**attempt)
            if isinstance(exc, HTTPError):
                if exc.code not in _RETRYABLE_STATUS:
                    raise
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                if retry_after:
                    try:
                        seconds = (int(retry_after) if retry_after.isdecimal()
                                   else parsedate_to_datetime(retry_after).timestamp() - time.time())
                        delay = max(delay, seconds)
                    except ValueError:
                        pass
            if on_retry is not None:
                on_retry(attempt + 1, delay, exc)
            sleep_fn(delay)


def fetch_cached_query(
    cache_path: Path,
    sparql: str,
    *,
    columns: Sequence[str],
    force: bool = False,
    query_fn: Callable[[str], bytes] = query_qlever,
) -> list[dict[str, str]]:
    """Validate results before replacing a previously successful response."""
    if not force and cache_path.is_file() and cache_path.stat().st_size:
        return parse_sparql_response(cache_path.read_bytes(), columns=columns)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = query_fn(sparql)
    rows = parse_sparql_response(payload, columns=columns)
    with NamedTemporaryFile(dir=cache_path.parent, delete=False) as tmp:
        tmp.write(payload)
    os.replace(tmp.name, cache_path)
    return rows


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

    # 1. A P179 series may itself be a work or belong to another series.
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
            cc.union(work, series)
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
            prop = extract_pid(row.get("prop"))
            if work is None or tag is None or prop not in CONCEPT_PROPERTIES:
                invalid_edge_rows += 1
                continue
            work_tags[work].add(tag)
            work_media[work].add(media_name)
            prop_counts[prop] += 1

    # 4. Tag English labels & descriptions (first non-empty wins, deterministic order).
    tag_labels: dict[str, str] = {}
    tag_descs: dict[str, str] = {}
    for row in tag_meta_rows:
        tag = extract_qid(row.get("tag"))
        if tag is None:
            continue
        lbl = row.get("label", "")
        desc = row.get("desc", "")
        if lbl and tag not in tag_labels:
            tag_labels[tag] = lbl
        if desc and tag not in tag_descs:
            tag_descs[tag] = desc

    # 5. Filter works, assign deterministic groups & splits.
    skipped: Counter[str] = Counter()
    baskets: list[BasketRow] = []
    media_work_counts: Counter[str] = Counter()
    media_recent_counts: Counter[str] = Counter()
    works_with_year = 0
    recent_2024_2026_works = 0

    for work, tags in work_tags.items():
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
        baskets.append(BasketRow(work, f"{source_name}:{cc.find(work)}", tuple(tags)))

    descriptions = {
        tag: format_tag_description(tag_labels.get(tag, ""), tag_descs.get(tag, ""), max_words=max_words)
        for tag in tag_labels.keys() | tag_descs.keys()
    }
    prepared = prepare_split_baskets(
        baskets, descriptions, labels=tag_labels, min_tags=min_tags, max_words=max_words,
    )
    counts = prepared["counts"]
    skipped.update(counts["skipped"])
    for rows in prepared["split_rows"].values():
        for row in rows:
            work = row["work"]
            media_list = sorted(work_media[work])
            media_work_counts.update(media_list)
            row["work_meta"] = {"media": media_list}
            if (year := work_year.get(work)) is not None:
                row["work_meta"]["year"] = year
                works_with_year += 1
                if RECENT_YEAR_MIN <= year <= RECENT_YEAR_MAX:
                    recent_2024_2026_works += 1
                    media_recent_counts.update(media_list)

    desc_payload = prepared["desc_payload"]
    word_counts = [len(v.split()) for v in desc_payload["descriptions"].values()]
    desc_payload["counts"]["median_description_words"] = statistics.median(word_counts) if word_counts else 0.0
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
            **counts,
            "total_groups": sum(split["groups"] for split in counts["splits"].values()),
            "works_with_year": works_with_year,
            "recent_2024_2026_works": recent_2024_2026_works,
            "per_media_works": dict(sorted(media_work_counts.items())),
            "per_media_recent_2024_2026_works": dict(sorted(media_recent_counts.items())),
            "per_property_edges": dict(sorted(prop_counts.items())),
            "skipped": dict(sorted(skipped.items())),
        },
        "files": {},
    }
    return publish_split_baskets(out_dir, prepared, receipt)
