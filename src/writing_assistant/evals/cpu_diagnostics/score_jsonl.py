"""CLI for CPU-only anti-slop and corpus homogenization diagnostics.

Examples:
    # Paired pilot JSONLs (uses `prose`, pairs on prompt_id + sample_idx)
    python -m writing_assistant.evals.cpu_diagnostics.score_jsonl \
        --left before_generations.jsonl --left-label before \
        --right after_generations.jsonl --right-label after \
        --out-dir /path/to/out

    # Paired dev41 JSONLs (uses `prose_text` or `prose_excerpt`, pairs on task_id)
    python -m writing_assistant.evals.cpu_diagnostics.score_jsonl \
        --left glm53-flash-base-narrative.jsonl --left-label glm53-flash \
        --right base-v3-narrative.jsonl --right-label inkling-2-small \
        --out-dir /path/to/out
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from writing_assistant.evals.cpu_diagnostics.io import (
    atomic_write_json,
    load_embeddings,
    load_jsonl_corpus,
)
from writing_assistant.evals.cpu_diagnostics.metrics import compare_corpora
from writing_assistant.evals.cpu_diagnostics.report import render_comparison_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute CPU-only held-out anti-slop & corpus homogenization diagnostics "
            "on two paired dev41 or pilot JSONL files."
        )
    )
    parser.add_argument("--left", required=True, help="Left / baseline JSONL path")
    parser.add_argument("--right", required=True, help="Right / candidate JSONL path")
    parser.add_argument("--left-label", default=None, help="Display label for left JSONL")
    parser.add_argument("--right-label", default=None, help="Display label for right JSONL")
    parser.add_argument(
        "--text-field",
        default=None,
        help="Override text field (default: auto-detect prose / prose_text / prose_excerpt)",
    )
    parser.add_argument(
        "--skip-empty",
        action="store_true",
        help="Skip rows with missing or empty prose text instead of aborting (useful for dev41 read-only advice rows)",
    )
    parser.add_argument(
        "--left-embeddings",
        default=None,
        help="Optional precomputed .npy/.npz embeddings matching --left row order",
    )
    parser.add_argument(
        "--right-embeddings",
        default=None,
        help="Optional precomputed .npy/.npz embeddings matching --right row order",
    )
    parser.add_argument(
        "--npz-key",
        default=None,
        help="Optional array key if passing .npz embedding archives",
    )
    parser.add_argument(
        "--pos-n",
        type=int,
        default=5,
        help="POS n-gram length for Shaib syntactic templates (default: 5)",
    )
    parser.add_argument(
        "--min-template-count",
        type=int,
        default=2,
        help="Minimum corpus frequency for a POS pattern to count as a template (default: 2)",
    )
    parser.add_argument(
        "--scr-tau",
        type=float,
        default=0.85,
        help="Default cosine similarity threshold for agglomerative SCR (default: 0.85)",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Directory where report.json and README.md will be written",
    )
    parser.add_argument(
        "--report-name",
        default="report.json",
        help="Filename for the JSON report inside --out-dir (default: report.json)",
    )
    parser.add_argument(
        "--title",
        default=None,
        help="Optional custom title for the generated README.md",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    left_corpus = load_jsonl_corpus(
        args.left, label=args.left_label, text_field=args.text_field, skip_empty=args.skip_empty
    )
    right_corpus = load_jsonl_corpus(
        args.right, label=args.right_label, text_field=args.text_field, skip_empty=args.skip_empty
    )

    left_emb = (
        load_embeddings(
            args.left_embeddings,
            n_expected=len(left_corpus.records),
            npz_key=args.npz_key,
        )
        if args.left_embeddings
        else None
    )
    right_emb = (
        load_embeddings(
            args.right_embeddings,
            n_expected=len(right_corpus.records),
            npz_key=args.npz_key,
        )
        if args.right_embeddings
        else None
    )

    result = compare_corpora(
        left_corpus,
        right_corpus,
        left_embeddings=left_emb,
        right_embeddings=right_emb,
        pos_n=args.pos_n,
        min_template_count=args.min_template_count,
        scr_tau=args.scr_tau,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / args.report_name
    atomic_write_json(json_path, result)

    readme_path = out_dir / "README.md"
    readme_path.write_text(
        render_comparison_markdown(result, title=args.title),
        encoding="utf-8",
    )

    print(f"Wrote {json_path}")
    print(f"Wrote {readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
