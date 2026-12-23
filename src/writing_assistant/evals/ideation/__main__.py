"""CLI for the 2-Phase Ideation & Pruning Eval (`writing_assistant.evals.ideation`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from writing_assistant.evals.ideation.benchmarks import (
    load_phase1_prompts,
    load_phase2_batches,
    validate_benchmarks,
)
from writing_assistant.evals.ideation.client import IdeationLLMClient
from writing_assistant.evals.ideation.phase1 import VALID_PHASE1_ARMS, run_phase1_eval
from writing_assistant.evals.ideation.phase2 import run_phase2_eval
from writing_assistant.evals.ideation.report import write_phase1_report, write_phase2_report


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m writing_assistant.evals.ideation",
        description="2-Phase Ideation & Pruning Eval (Phase 1 divergence + Phase 2 pruning).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # validate-benchmarks
    p_val = sub.add_parser(
        "validate-benchmarks",
        help="Validate bundled Phase 1 prompts and Phase 2 batches.",
    )
    p_val.add_argument("--phase1-path", type=Path, default=None)
    p_val.add_argument("--phase2-path", type=Path, default=None)

    # phase1
    p1 = sub.add_parser("phase1", help="Run Phase 1 divergent ideation eval.")
    p1.add_argument("--base-url", default="http://minibox:8400/v1")
    p1.add_argument("--model", default="qwen3-14b")
    p1.add_argument("--annotator-base-url", default=None)
    p1.add_argument("--annotator-model", default=None)
    p1.add_argument("--embedding-base-url", default=None)
    p1.add_argument("--embedding-model", default="qwen3-embed-0.6b")
    p1.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    p1.add_argument(
        "--annotator-thinking",
        action="store_true",
        help="Enable Qwen3 thinking mode for the annotator.",
    )
    p1.add_argument(
        "--arms",
        nargs="+",
        default=["direct", "verbalized_sampling"],
        choices=list(VALID_PHASE1_ARMS),
    )
    p1.add_argument("--samples-per-prompt", type=int, default=8)
    p1.add_argument("--limit-prompts", type=int, default=None)
    p1.add_argument("--prompts-path", type=Path, default=None)
    p1.add_argument("--use-tfidf-fallback", action="store_true")
    p1.add_argument("--skip-sui-generis", action="store_true")
    p1.add_argument("--skip-guardrails", action="store_true")
    p1.add_argument("--max-tokens", type=int, default=2048)
    p1.add_argument("--out-dir", type=Path, required=True)

    # phase2
    p2 = sub.add_parser("phase2", help="Run Phase 2 fresh-context pruning & reject-all eval.")
    p2.add_argument("--base-url", default="http://minibox:8400/v1")
    p2.add_argument("--model", default="qwen3-14b")
    p2.add_argument("--normalizer-base-url", default=None)
    p2.add_argument("--normalizer-model", default=None)
    p2.add_argument("--thinking", action="store_true", help="Enable Qwen3 thinking mode.")
    p2.add_argument("--normalize-substance", action="store_true")
    p2.add_argument("--order-swap", action="store_true")
    p2.add_argument("--arm", default=None)
    p2.add_argument("--limit-batches", type=int, default=None)
    p2.add_argument("--batches-path", type=Path, default=None)
    p2.add_argument("--max-tokens", type=int, default=2048)
    p2.add_argument("--out-dir", type=Path, required=True)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "validate-benchmarks":
        prompts = load_phase1_prompts(args.phase1_path)
        batches = load_phase2_batches(args.phase2_path)
        summary = validate_benchmarks(prompts, batches)
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "phase1":
        prompts = load_phase1_prompts(args.prompts_path)
        if args.limit_prompts is not None:
            prompts = prompts[: args.limit_prompts]

        emb_model = None if args.use_tfidf_fallback else args.embedding_model
        gen_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            embedding_base_url=args.embedding_base_url or args.base_url,
            embedding_model=emb_model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        ann_client = gen_client
        if args.annotator_base_url or args.annotator_model or args.annotator_thinking != args.thinking:
            ann_client = IdeationLLMClient(
                base_url=args.annotator_base_url or args.base_url,
                model=args.annotator_model or args.model,
                thinking=args.annotator_thinking,
                max_tokens=args.max_tokens,
            )

        report = run_phase1_eval(
            prompts,
            generator_client=gen_client,
            annotator_client=ann_client,
            arms=args.arms,
            samples_per_prompt=args.samples_per_prompt,
            out_dir=args.out_dir,
            use_tfidf_fallback=args.use_tfidf_fallback,
            skip_sui_generis=args.skip_sui_generis,
            skip_guardrails=args.skip_guardrails,
        )
        json_path, md_path = write_phase1_report(report, args.out_dir)
        print(f"Wrote Phase 1 report: {json_path} and {md_path}")
        return 0

    if args.command == "phase2":
        batches = load_phase2_batches(args.batches_path)
        if args.limit_batches is not None:
            batches = batches[: args.limit_batches]

        pruner_client = IdeationLLMClient(
            base_url=args.base_url,
            model=args.model,
            thinking=args.thinking,
            max_tokens=args.max_tokens,
        )
        norm_client = pruner_client
        if args.normalizer_base_url or args.normalizer_model:
            norm_client = IdeationLLMClient(
                base_url=args.normalizer_base_url or args.base_url,
                model=args.normalizer_model or args.model,
                thinking=False,
                max_tokens=args.max_tokens,
            )

        report = run_phase2_eval(
            batches,
            pruner_client=pruner_client,
            normalizer_client=norm_client,
            out_dir=args.out_dir,
            normalize_substance=args.normalize_substance,
            order_swap=args.order_swap,
            arm=args.arm,
        )
        json_path, md_path = write_phase2_report(report, args.out_dir)
        print(f"Wrote Phase 2 report: {json_path} and {md_path}")
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
