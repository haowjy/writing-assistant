#!/usr/bin/env python3
"""Build leak-safe Layer 1/2/3 concept-space basket datasets for Track 2 inductive JEPA.

Subcommands:
- ``thompson-registry``: Layer 2 Thompson Motif Index + ATU baskets from on-disk ``registry/terms.jsonl``.
- ``openalex``: Layer 3 OpenAlex CC0 work -> topic baskets from local JSONL/JSONL.GZ or polite REST API.
- ``wikidata``: Layer 1/3 Wikidata CC0 entity -> genre/subject baskets from SPARQL JSON or entity JSONL.
- ``folklore-table``: Layer 2 folktale -> motif baskets from Hagedorn/ATU CSV/TSV/JSONL or binary matrix.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any

from writing_assistant.priming.tags.concept_baskets import (
    DEFAULT_OPENALEX_API,
    DEFAULT_OPENALEX_FILTER,
    DEFAULT_WIKIDATA_PROPERTIES,
    build_folklore_motif_baskets,
    build_openalex_topic_baskets,
    build_wikidata_entity_baskets,
    fetch_openalex_works,
)
from writing_assistant.priming.tags.descriptions import DEFAULT_MAX_WORDS

DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
CP_ROOT = DATA_ROOT / "creative-priming/v0"
DEFAULT_REGISTRY_TERMS = CP_ROOT / "registry/terms.jsonl"
DEFAULT_CONCEPT_BASKETS_ROOT = CP_ROOT / "concept-baskets"


def _load_motif_descriptions_file(path: Path) -> dict[str, str]:
    if path.name.endswith(".json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and isinstance(payload.get("descriptions"), dict):
            return {str(k): str(v) for k, v in payload["descriptions"].items()}
        if isinstance(payload, dict):
            return {str(k): str(v) for k, v in payload.items() if isinstance(v, str)}
        raise ValueError(f"Unsupported JSON motif descriptions format: {path}")
    delim = "\t" if path.name.endswith(".tsv") else ","
    out: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter=delim)
        fields = list(reader.fieldnames or [])
        if len(fields) < 2:
            raise ValueError(f"Expected >=2 columns in motif descriptions file: {path}")
        id_col, desc_col = fields[0], fields[1]
        for row in reader:
            k = (row.get(id_col) or "").strip()
            v = (row.get(desc_col) or "").strip()
            if k and v:
                out[k] = v
    return out


def _print_receipt(receipt: dict[str, Any], out_dir: Path, *, dry_run: bool) -> None:
    mode = "DRY RUN" if dry_run else "BUILT"
    c = receipt["counts"]
    splits = c["splits"]
    cov_pct = 100.0 * float(c["train_description_coverage"])
    print(
        f"[{mode}] {receipt['source_name']} ({receipt['schema_version']}): "
        f"accepted={c['accepted_works']:,} works (input={c['input_rows']:,}, skipped={c['skipped']})"
    )
    for split_name in ("train", "loop-dev", "audit-dev"):
        st = splits[split_name]
        print(
            f"  {split_name:9s}: groups={st['groups']:,}, works={st['works']:,}, "
            f"unique_tags={st['unique_tags']:,}"
        )
    print(
        f"  vocab    : train_tags={c['train_tags']:,}, loop_dev_only={c['loop_dev_only_tags']:,}, "
        f"loop_visible={c['loop_visible_tags']:,}, audit_only={c['audit_only_tags']:,}"
    )
    print(
        f"  descs    : loop_descriptions={c['loop_descriptions']:,}, "
        f"train_coverage={c['train_with_description']:,}/{c['train_tags']:,} ({cov_pct:.1f}%)"
    )
    if not dry_run:
        print(f"  output   : {out_dir}")
        print(
            f"  pack     : --extra-source {receipt['source_name']}={out_dir} "
            f"--extra-descriptions {receipt['source_name']}={out_dir / 'descriptions.json'}"
        )


def _add_common_args(sub: argparse.ArgumentParser, *, default_source: str, default_subdir: str) -> None:
    sub.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_CONCEPT_BASKETS_ROOT / default_subdir,
        help=f"Output directory (default: {DEFAULT_CONCEPT_BASKETS_ROOT / default_subdir}).",
    )
    sub.add_argument(
        "--source-name",
        type=str,
        default=default_source,
        help=f"Source name for receipt and packer namespace (default: {default_source}).",
    )
    sub.add_argument("--min-tags", type=int, default=2, help="Minimum deduplicated tags per basket (default: 2).")
    sub.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help=f"Maximum words per description (default: {DEFAULT_MAX_WORDS}).",
    )
    sub.add_argument("--dry-run", action="store_true", help="Compute and print counts without writing files.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. thompson-registry
    p_th = subparsers.add_parser(
        "thompson-registry",
        help="Build Layer 2 Thompson Motif Index + ATU baskets directly from on-disk registry/terms.jsonl.",
    )
    p_th.add_argument(
        "--registry-terms",
        type=Path,
        default=DEFAULT_REGISTRY_TERMS,
        help=f"Path to registry/terms.jsonl (default: {DEFAULT_REGISTRY_TERMS}).",
    )
    p_th.add_argument(
        "--no-atu",
        action="store_true",
        help="Exclude scholarly/atu entries and build only from scholarly/thompson.",
    )
    p_th.add_argument(
        "--max-basket-size",
        type=int,
        default=64,
        help="Maximum tags per basket before deterministic chunking (default: 64).",
    )
    _add_common_args(p_th, default_source="thompson_atu", default_subdir="thompson-atu")

    # 2. openalex
    p_oa = subparsers.add_parser(
        "openalex",
        help="Build Layer 3 OpenAlex CC0 work -> topic baskets from local JSONL(.gz) or polite REST API.",
    )
    p_oa.add_argument(
        "--input",
        type=Path,
        action="append",
        default=[],
        help="Local OpenAlex works JSONL or JSONL.GZ file (repeatable).",
    )
    p_oa.add_argument("--fetch", action="store_true", help="Fetch works before building (set OPENALEX_API_KEY for cursor paging).")
    p_oa.add_argument("--max-works", type=int, default=10_000, help="Maximum works to fetch when --fetch is set.")
    p_oa.add_argument(
        "--raw-out",
        type=Path,
        default=None,
        help="Path for fetched raw OpenAlex JSONL (default: <out>/raw_openalex_works.jsonl).",
    )
    p_oa.add_argument(
        "--filter",
        type=str,
        default=DEFAULT_OPENALEX_FILTER,
        help="OpenAlex works filter expression (default: %(default)s).",
    )
    p_oa.add_argument("--mailto", type=str, default=None, help="Contact email for OpenAlex polite pool.")
    p_oa.add_argument("--per-page", type=int, default=200, help="OpenAlex API per-page size (default: 200).")
    p_oa.add_argument("--sleep", type=float, default=0.1, help="Seconds to sleep between API pages (default: 0.1).")
    p_oa.add_argument("--api-url", type=str, default=DEFAULT_OPENALEX_API, help="OpenAlex works API endpoint.")
    p_oa.add_argument("--min-topic-score", type=float, default=0.3, help="Minimum topic score threshold (default: 0.3).")
    p_oa.add_argument(
        "--registry-terms",
        type=Path,
        default=DEFAULT_REGISTRY_TERMS,
        help="Optional registry/terms.jsonl to join nonfiction/openalex/openalex_topics glosses.",
    )
    p_oa.add_argument("--no-registry-terms", action="store_true", help="Do not join registry/terms.jsonl glosses.")
    _add_common_args(p_oa, default_source="openalex", default_subdir="openalex")

    # 3. wikidata
    p_wd = subparsers.add_parser(
        "wikidata",
        help="Build Layer 1/3 Wikidata CC0 entity -> genre/subject baskets from SPARQL JSON or entity JSONL(.gz).",
    )
    p_wd.add_argument(
        "--input",
        type=Path,
        action="append",
        required=True,
        help="Wikidata SPARQL JSON or entity JSONL/JSONL.GZ file (repeatable).",
    )
    p_wd.add_argument(
        "--properties",
        type=str,
        default=",".join(DEFAULT_WIKIDATA_PROPERTIES),
        help=f"Comma-separated Wikidata properties for raw entity JSONL (default: {','.join(DEFAULT_WIKIDATA_PROPERTIES)}).",
    )
    _add_common_args(p_wd, default_source="wikidata", default_subdir="wikidata")

    # 4. folklore-table
    p_fl = subparsers.add_parser(
        "folklore-table",
        help="Build Layer 2 folktale -> motif baskets from Hagedorn/ATU CSV/TSV/JSONL or binary motif matrix.",
    )
    p_fl.add_argument("--input", type=Path, required=True, help="Local CSV, TSV, or JSONL(.gz) folktale-motif table.")
    p_fl.add_argument(
        "--format",
        choices=("auto", "long", "binary", "jsonl"),
        default="auto",
        help="Input table format (default: auto).",
    )
    p_fl.add_argument(
        "--registry-terms",
        type=Path,
        default=DEFAULT_REGISTRY_TERMS,
        help="Optional registry/terms.jsonl to join Thompson/ATU/Aarne motif glosses.",
    )
    p_fl.add_argument("--no-registry-terms", action="store_true", help="Do not join registry/terms.jsonl glosses.")
    p_fl.add_argument(
        "--motif-descriptions",
        type=Path,
        default=None,
        help="Optional JSON/CSV/TSV mapping motif ID -> description.",
    )
    _add_common_args(p_fl, default_source="folklore", default_subdir="folklore")

    args = parser.parse_args(argv)
    out_dir = args.out.expanduser().resolve()

    try:
        if args.command == "thompson-registry":
            terms_path = args.registry_terms.expanduser().resolve()
            if not terms_path.is_file():
                raise FileNotFoundError(f"Registry terms file not found: {terms_path}")
            receipt = build_folklore_motif_baskets(
                out_dir,
                terms_jsonl_path=terms_path,
                source_name=args.source_name,
                include_thompson=True,
                include_atu=not args.no_atu,
                max_basket_size=args.max_basket_size,
                min_tags=args.min_tags,
                max_words=args.max_words,
                dry_run=args.dry_run,
            )

        elif args.command == "openalex":
            inputs = [p.expanduser().resolve() for p in args.input]
            if args.fetch and args.dry_run:
                parser.error("Use --input instead of --fetch for a dry run")
            if args.fetch:
                raw_out = (args.raw_out or (out_dir / "raw_openalex_works.jsonl")).expanduser().resolve()
                state = fetch_openalex_works(
                    raw_out,
                    max_works=args.max_works,
                    filter_expr=args.filter,
                    per_page=args.per_page,
                    mailto=args.mailto,
                    api_url=args.api_url,
                    sleep_s=args.sleep,
                )
                print(
                    f"[FETCH] OpenAlex raw works: fetched={state['fetched']:,}, "
                    f"pages={state['pages']:,}, complete={state['complete']} -> {raw_out}"
                )
                inputs.append(raw_out)
            if not inputs:
                parser.error("openalex requires at least one --input file or --fetch")
            reg_path = None if args.no_registry_terms else args.registry_terms.expanduser().resolve()
            receipt = build_openalex_topic_baskets(
                inputs,
                out_dir,
                source_name=args.source_name,
                min_topic_score=args.min_topic_score,
                min_tags=args.min_tags,
                registry_terms_path=reg_path,
                max_words=args.max_words,
                dry_run=args.dry_run,
            )

        elif args.command == "wikidata":
            inputs = [p.expanduser().resolve() for p in args.input]
            props = [p.strip() for p in args.properties.split(",") if p.strip()]
            receipt = build_wikidata_entity_baskets(
                inputs,
                out_dir,
                source_name=args.source_name,
                properties=props,
                min_tags=args.min_tags,
                max_words=args.max_words,
                dry_run=args.dry_run,
            )

        elif args.command == "folklore-table":
            reg_path = None if args.no_registry_terms else args.registry_terms.expanduser().resolve()
            extra_descs = (
                _load_motif_descriptions_file(args.motif_descriptions.expanduser().resolve())
                if args.motif_descriptions is not None
                else None
            )
            receipt = build_folklore_motif_baskets(
                out_dir,
                terms_jsonl_path=reg_path,
                table_path=args.input.expanduser().resolve(),
                table_format=args.format,
                source_name=args.source_name,
                motif_descriptions=extra_descs,
                min_tags=args.min_tags,
                max_words=args.max_words,
                dry_run=args.dry_run,
            )
        else:
            parser.error(f"Unknown command: {args.command}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    _print_receipt(receipt, out_dir, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
