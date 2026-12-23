#!/usr/bin/env python3
"""Extract full-vocabulary TV Tropes lead-paragraph descriptions (and optional registry glosses).

Reads an explicit split ``vocab.json`` (e.g. ``matrix/train/vocab.json`` or
``tags-v2/tvtropes/train/vocab.json``) rather than a capped ``sample.npz``,
streams ``tvtropes.tar.gz``, and writes an atomic deterministic JSON file.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from writing_assistant.priming.tags.descriptions import (
    DEFAULT_MAX_WORDS,
    extract_tvtropes_descriptions,
    join_registry_glosses,
    load_vocab_tags,
    write_descriptions_json,
)

DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
DEFAULT_VOCAB = (
    DATA_ROOT
    / "creative-priming/v0/tracks/t2/protocol-fix/tvtropes/20000/matrix/train/vocab.json"
)
DEFAULT_ARCHIVE = DATA_ROOT / "archive-dl/tvtropes/tvtropes.tar.gz"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vocab",
        type=Path,
        default=DEFAULT_VOCAB,
        help="Path to split vocab.json (e.g. matrix/train/vocab.json) listing target tags.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Path to tvtropes.tar.gz archive.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output JSON path for extracted descriptions.",
    )
    parser.add_argument(
        "--max-words",
        type=int,
        default=DEFAULT_MAX_WORDS,
        help=f"Maximum words per description (default: {DEFAULT_MAX_WORDS}).",
    )
    parser.add_argument(
        "--registry-terms",
        type=Path,
        default=None,
        help="Optional registry/terms.jsonl path to join glosses for non-TV tags.",
    )
    parser.add_argument(
        "--registry-sources",
        type=str,
        default=None,
        help="Optional comma-separated source filter for --registry-terms.",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress every N matched TV Tropes pages (0 to disable).",
    )
    args = parser.parse_args(argv)

    vocab_path = args.vocab.expanduser().resolve()
    archive_path = args.archive.expanduser().resolve()
    out_path = args.out.expanduser().resolve()

    target_tags = load_vocab_tags(vocab_path)
    print(f"Loaded {len(target_tags):,} target tags from {vocab_path}", flush=True)

    def _progress(visited: int, found: int, total: int) -> None:
        print(f"  visited={visited:,}/{total:,} descriptions={found:,}", flush=True)

    payload = extract_tvtropes_descriptions(
        archive_path,
        target_tags,
        max_words=args.max_words,
        progress_every=args.progress_every,
        progress_cb=_progress if args.progress_every > 0 else None,
    )

    if args.registry_terms is not None:
        reg_path = args.registry_terms.expanduser().resolve()
        sources = (
            [s.strip() for s in args.registry_sources.split(",") if s.strip()]
            if args.registry_sources
            else None
        )
        reg = join_registry_glosses(
            reg_path,
            sources=sources,
            max_words=args.max_words,
        )
        merged = dict(payload["descriptions"])
        for k, v in reg["descriptions"].items():
            merged.setdefault(k, v)
        payload["descriptions"] = dict(sorted(merged.items()))
        payload["counts"]["registry_added"] = len(payload["descriptions"]) - payload["counts"]["descriptions"]
        payload["counts"]["total_descriptions"] = len(payload["descriptions"])

    write_descriptions_json(out_path, payload)
    counts = payload["counts"]
    print(
        f"Wrote {out_path}: {counts['descriptions']:,}/{counts['requested']:,} TV Tropes descriptions "
        f"({100.0 * counts['coverage']:.1f}% coverage, median {counts['median_description_words']:.1f} words)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
