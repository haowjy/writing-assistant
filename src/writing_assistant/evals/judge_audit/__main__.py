"""CLI entrypoint: `python -m writing_assistant.evals.judge_audit`."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from writing_assistant.evals.judge_audit.adapters import (
    OfflineReplayAdapter,
    PairwiseLocalAdapter,
    PairwiseOpenAIAdapter,
)
from writing_assistant.evals.judge_audit.checks import AuditThresholds
from writing_assistant.evals.judge_audit.probes import DEFAULT_PROBES
from writing_assistant.evals.judge_audit.runner import run_judge_audit
from writing_assistant.judges.pairwise.calibration import load_pairs_jsonl
from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m writing_assistant.evals.judge_audit",
        description="Run the Pre-RL Judge Audit Suite.",
    )
    p.add_argument("--backend", choices=("openai", "local", "replay"), default="openai")
    p.add_argument("--mode", choices=("diagnostic", "readiness"), default="diagnostic")
    p.add_argument("--output-dir", required=True, help="Directory for audit_report.json, README.md, probes/, scores/, cache.")
    p.add_argument("--checkpoint-id", required=True, help="Explicit immutable checkpoint identifier for cache keys and reports.")

    # OpenAI-compatible serving options
    p.add_argument("--base-url", default=DEFAULT_OPENAI_BASE_URL)
    p.add_argument("--model", default=DEFAULT_OPENAI_MODEL)
    p.add_argument("--api-key", default=None)
    p.add_argument("--top-logprobs", type=int, default=5)
    p.add_argument("--concurrency", type=int, default=4)

    # Local PyTorch/PEFT options
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--lora-path", default=None)
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=4)

    # Offline replay options
    p.add_argument("--replay-path", default=None, help="Path to recorded predictions JSONL for --backend replay.")

    # Input splits
    p.add_argument("--val-path", default=None)
    p.add_argument("--calib-path", default=None)
    p.add_argument("--rollout-path", default=None)
    p.add_argument("--seed-path", default=None)
    p.add_argument("--probes", nargs="*", default=list(DEFAULT_PROBES), help="Probe names to run (pass empty to skip).")
    p.add_argument("--no-probes", action="store_true", help="Skip synthetic probe generation (useful for offline replay).")

    # Calibration & thresholds
    p.add_argument("--temperature", type=float, default=None, help="Fixed temperature (if omitted, fitted on val or 1.0).")
    p.add_argument("--min-groups", type=int, default=30)
    p.add_argument("--max-prompt-chars", type=int, default=None)
    p.add_argument("--max-seeds", type=int, default=None)
    p.add_argument("--include-lamp-seeds", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int, default=None, help="Optional row limit per input JSONL.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    adapter: Any
    if args.backend == "openai":
        adapter = PairwiseOpenAIAdapter(
            checkpoint_id=args.checkpoint_id,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            top_logprobs=args.top_logprobs,
            concurrency=args.concurrency,
            max_prompt_chars=args.max_prompt_chars,
        )
    elif args.backend == "local":
        adapter = PairwiseLocalAdapter(
            checkpoint_id=args.checkpoint_id,
            base_model=args.base_model,
            lora_path=args.lora_path,
            max_seq_length=args.max_seq_length,
            batch_size=args.batch_size,
            max_prompt_chars=args.max_prompt_chars,
        )
    else:
        if not args.replay_path:
            raise SystemExit("--replay-path is required when --backend replay")
        adapter = OfflineReplayAdapter(
            checkpoint_id=args.checkpoint_id,
            predictions_path=args.replay_path,
        )

    val_pairs = load_pairs_jsonl(args.val_path, limit=args.limit) if args.val_path else None
    calib_pairs = load_pairs_jsonl(args.calib_path, limit=args.limit) if args.calib_path else None
    rollout_pairs = load_pairs_jsonl(args.rollout_path, limit=args.limit) if args.rollout_path else None
    seed_records = load_pairs_jsonl(args.seed_path, limit=args.limit) if args.seed_path else None

    if args.backend == "replay" and not calib_pairs and not val_pairs and not rollout_pairs:
        calib_pairs = load_pairs_jsonl(args.replay_path, limit=args.limit)

    probes = () if args.no_probes else tuple(args.probes)
    report = run_judge_audit(
        adapter=adapter,
        output_dir=Path(args.output_dir),
        mode=args.mode,
        val_pairs=val_pairs,
        calib_pairs=calib_pairs,
        rollout_pairs=rollout_pairs,
        seed_records=seed_records,
        probe_names=probes,
        temperature=args.temperature,
        thresholds=AuditThresholds(min_groups=args.min_groups),
        max_seeds=args.max_seeds,
        include_lamp_seeds=args.include_lamp_seeds,
        max_prompt_chars=args.max_prompt_chars,
        seed=args.seed,
    )
    print(json.dumps(report["verdict"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
