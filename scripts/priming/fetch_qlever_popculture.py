#!/usr/bin/env python3
"""Fetch CC0 pop-culture works from Wikidata via QLever and build leak-safe concept baskets.

Covers films (Q11424), TV series (Q5398426), anime (Q1107 / Q63952888),
manga (Q8274 / Q21198342), and novels/literary works (Q7725634). Outputs
train/, loop-dev/, audit-dev/ shards, split-only vocab.json files,
loop-visible descriptions.json, and receipt.json directly compatible with
``scripts/priming/pack_track2_v3_bundle.py``.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import hashlib
import os
from pathlib import Path
import time
from typing import Any

from writing_assistant.priming.tags.descriptions import DEFAULT_MAX_WORDS
from writing_assistant.priming.tags.qlever_popculture import (
    DEFAULT_MEDIA,
    DEFAULT_USER_AGENT,
    MEDIA_CLASSES,
    QLEVER_WIKIDATA_ENDPOINT,
    build_edges_query,
    build_popculture_dataset,
    build_series_query,
    build_tag_meta_query,
    build_years_query,
    fetch_cached_query,
    parse_media_arg,
    query_qlever,
)

DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
DEFAULT_OUT_DIR = DATA_ROOT / "creative-priming/v0/concept-baskets/wikidata-popculture"

_ACCEPT_MAP = {
    "tsv": ("text/tab-separated-values", ".tsv"),
    "json": ("application/sparql-results+json", ".json"),
}


def fetch_and_build(
    out_dir: Path,
    *,
    cache_dir: Path | None = None,
    media: Sequence[str] = DEFAULT_MEDIA,
    min_year: int | None = None,
    max_year: int | None = None,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
    endpoint: str = QLEVER_WIKIDATA_ENDPOINT,
    user_agent: str = DEFAULT_USER_AGENT,
    timeout_s: float = 120.0,
    max_retries: int = 4,
    backoff_s: float = 2.0,
    request_delay_s: float = 2.0,
    method: str = "POST",
    response_format: str = "tsv",
    force_fetch: bool = False,
    query_fn: Callable[[str], bytes] | None = None,
    log_fn: Callable[[str], None] = lambda msg: print(msg, flush=True),
) -> dict[str, Any]:
    """Fetch per-media QLever queries with resumable caching and build the basket dataset."""
    if response_format not in _ACCEPT_MAP:
        raise ValueError(f"Unsupported format {response_format!r}; expected 'tsv' or 'json'")
    accept, ext = _ACCEPT_MAP[response_format]
    resolved_cache = cache_dir if cache_dir is not None else (out_dir / ".cache")
    resolved_cache.mkdir(parents=True, exist_ok=True)

    def _on_retry(attempt: int, delay: float, exc: Exception) -> None:
        log_fn(f"  [retry {attempt}/{max_retries}] {exc}; sleeping {delay:.1f}s")

    runner = query_fn or (
        lambda sparql: query_qlever(
            sparql,
            endpoint=endpoint,
            accept=accept,
            user_agent=user_agent,
            timeout_s=timeout_s,
            max_retries=max_retries,
            backoff_s=backoff_s,
            method=method,
            on_retry=_on_retry,
        )
    )

    media_edges: dict[str, list[dict[str, str]]] = {}
    media_series: dict[str, list[dict[str, str]]] = {}
    media_years: dict[str, list[dict[str, str]]] = {}
    tag_meta_rows: list[dict[str, str]] = []
    live_requests = 0

    for m in media:
        qids = MEDIA_CLASSES[m]
        queries = (
            ("edges", ("work", "prop", "tag"), build_edges_query(qids)),
            ("series", ("work", "series"), build_series_query(qids)),
            ("years", ("work", "year"), build_years_query(qids)),
            ("tag_meta", ("tag", "label", "desc"), build_tag_meta_query(qids)),
        )
        parsed: dict[str, list[dict[str, str]]] = {}
        for kind, columns, sparql in queries:
            digest = hashlib.sha256(f"{endpoint}\n{sparql}".encode()).hexdigest()[:16]
            cache_path = resolved_cache / f"{kind}_{m}_{digest}{ext}"
            cached_before = (not force_fetch) and cache_path.is_file() and cache_path.stat().st_size > 0
            if not cached_before and live_requests > 0 and request_delay_s > 0:
                time.sleep(request_delay_s)
            t0 = time.monotonic()
            rows = fetch_cached_query(
                cache_path, sparql, columns=columns, force=force_fetch, query_fn=runner,
            )
            if not cached_before:
                live_requests += 1
            dt = time.monotonic() - t0
            status = "cache" if cached_before else "fetched"
            log_fn(f"  [{m}:{kind}] {len(rows):,} rows ({status}, {dt:.2f}s) -> {cache_path.name}")
            parsed[kind] = rows

        media_edges[m] = parsed["edges"]
        media_series[m] = parsed["series"]
        media_years[m] = parsed["years"]
        tag_meta_rows.extend(parsed["tag_meta"])

    return build_popculture_dataset(
        out_dir,
        media_edges=media_edges,
        media_series=media_series,
        media_years=media_years,
        tag_meta_rows=tag_meta_rows,
        min_tags=min_tags,
        min_year=min_year,
        max_year=max_year,
        max_words=max_words,
        endpoint=endpoint,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"Output dataset directory (default: {DEFAULT_OUT_DIR}).",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Resumable raw QLever response cache directory (default: <out>/.cache).",
    )
    parser.add_argument(
        "--media",
        type=str,
        default=",".join(DEFAULT_MEDIA),
        help="Comma-separated media types to fetch (film,tv,anime,manga,novel).",
    )
    parser.add_argument(
        "--min-year",
        type=int,
        default=None,
        help="Optional minimum publication year (wdt:P577), e.g. 1900 or 2020.",
    )
    parser.add_argument(
        "--max-year",
        type=int,
        default=None,
        help="Optional maximum publication year (wdt:P577).",
    )
    parser.add_argument(
        "--min-tags",
        type=int,
        default=2,
        help="Minimum distinct concept tags per work (default: 2).",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help=f"Maximum words per tag description (default: {DEFAULT_MAX_WORDS}).",
    )
    parser.add_argument(
        "--endpoint",
        type=str,
        default=QLEVER_WIKIDATA_ENDPOINT,
        help=f"QLever SPARQL endpoint URL (default: {QLEVER_WIKIDATA_ENDPOINT}).",
    )
    parser.add_argument(
        "--method",
        choices=("POST", "GET"),
        default="POST",
        help="HTTP method for QLever queries (default: POST).",
    )
    parser.add_argument(
        "--format",
        dest="response_format",
        choices=("tsv", "json"),
        default="tsv",
        help="QLever response format (default: tsv).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-query HTTP timeout in seconds (default: 120).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=4,
        help="Max retries with exponential backoff per query (default: 4).",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=2.0,
        help="Polite delay in seconds between live HTTP requests (default: 2.0).",
    )
    parser.add_argument(
        "--force-fetch",
        action="store_true",
        help="Ignore existing cached QLever responses and re-query.",
    )
    args = parser.parse_args(argv)

    try:
        media = parse_media_arg(args.media)
    except ValueError as exc:
        parser.error(str(exc))

    out_dir = args.out.expanduser().resolve()
    cache_dir = args.cache_dir.expanduser().resolve() if args.cache_dir else None

    print(
        f"Fetching Wikidata pop-culture works via QLever ({args.endpoint}) "
        f"for media={','.join(media)} -> {out_dir}",
        flush=True,
    )
    receipt = fetch_and_build(
        out_dir,
        cache_dir=cache_dir,
        media=media,
        min_year=args.min_year,
        max_year=args.max_year,
        min_tags=args.min_tags,
        max_words=args.max_words,
        endpoint=args.endpoint,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        request_delay_s=args.request_delay,
        method=args.method,
        response_format=args.response_format,
        force_fetch=args.force_fetch,
    )

    c = receipt["counts"]
    print(
        f"\n[DONE] wikidata_pop: works={c['accepted_works']:,} "
        f"(groups={c['total_groups']:,}, with_year={c['works_with_year']:,}, "
        f"2024-2026={c['recent_2024_2026_works']:,})"
    )
    for split, st in c["splits"].items():
        print(
            f"  split={split:9s}: works={st['works']:,}, groups={st['groups']:,}, "
            f"unique_tags={st['unique_tags']:,}"
        )
    print(f"  per_media_works: {c['per_media_works']}")
    print(f"  per_media_recent_2024_2026: {c['per_media_recent_2024_2026_works']}")
    print(
        f"  tags: train={c['train_tags']:,}, loop_dev_only={c['loop_dev_only_tags']:,}, "
        f"audit_only={c['audit_only_tags']:,} (excluded from loop vocabs & descriptions)"
    )
    print(
        f"  descriptions: {c['loop_descriptions']:,}/{c['loop_visible_tags']:,} loop-visible, "
        f"train_coverage={100.0 * c['train_description_coverage']:.1f}%"
    )
    print(f"  receipt: {out_dir / 'receipt.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
