#!/usr/bin/env python3
"""CLI for pairwise judge calibration, non-saturation check, and GGUF/PyTorch parity."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.judges.pairwise.calibration import (
    run_calibration,
    run_parity_check,
)
from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
)
from writing_assistant.priming.judge.prompts import format_fiction_messages

DEFAULT_DATA_DIR = Path("/data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Calibrate and evaluate the pairwise creative-writing judge.")
    p.add_argument("--mode", choices=("calibrate", "parity"), default="calibrate")
    p.add_argument("--backend", choices=("openai", "local"), default="openai")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for calibration.json, README.md, and caches")

    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with {val,calib,base_rollout}_pairs.jsonl")
    p.add_argument("--val", type=Path, default=None, help="Override path to val_pairs.jsonl")
    p.add_argument("--calib", type=Path, default=None, help="Override path to calib_pairs.jsonl")
    p.add_argument("--base-rollout", type=Path, default=None, help="Override path to base_rollout_pairs.jsonl")
    p.add_argument("--skip-val", action="store_true")
    p.add_argument("--skip-calib", action="store_true")
    p.add_argument("--skip-base-rollout", action="store_true")
    p.add_argument("--temperature", type=float, default=None, help="Fixed temperature T (skips fitting T on val)")
    p.add_argument("--limit", type=int, default=None, help="Optional pair limit per split")

    # OpenAI backend options
    p.add_argument("--base-url", default=DEFAULT_OPENAI_BASE_URL, help="OpenAI-compatible API base URL")
    p.add_argument("--openai-model", default=DEFAULT_OPENAI_MODEL, help="Served model name for --backend openai / parity")
    p.add_argument("--api-key", default=None)
    p.add_argument("--concurrency", type=int, default=4)

    # Local backend options
    p.add_argument("--base-model", default=DEFAULT_BASE_MODEL, help="Local HF base model for --backend local / parity")
    p.add_argument("--lora-path", type=Path, default=None, help="Optional PEFT LoRA adapter directory")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--batch-size", type=int, default=4)

    # Parity options
    p.add_argument("--parity-pairs", type=Path, default=None, help="Pairs JSONL for --mode parity (default: calib_pairs.jsonl)")
    p.add_argument("--n-pairs", type=int, default=20, help="Number of pairs to compare in --mode parity")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.mode == "parity":
        pairs_path = args.parity_pairs or args.calib or (args.data_dir / "calib_pairs.jsonl")
        report = run_parity_check(
            pairs_path=pairs_path,
            output_dir=args.output_dir,
            format_messages=format_fiction_messages,
            base_model=args.base_model,
            lora_path=args.lora_path,
            base_url=args.base_url,
            openai_model=args.openai_model,
            api_key=args.api_key,
            n_pairs=args.n_pairs,
            max_seq_length=args.max_seq_length,
            batch_size=args.batch_size,
            concurrency=args.concurrency,
        )
        print(json.dumps(report["parity"], indent=2))
        return 0

    val_path = None if args.skip_val else (args.val or (args.data_dir / "val_pairs.jsonl"))
    calib_path = None if args.skip_calib else (args.calib or (args.data_dir / "calib_pairs.jsonl"))
    rollout_path = None if args.skip_base_rollout else (args.base_rollout or (args.data_dir / "base_rollout_pairs.jsonl"))

    report = run_calibration(
        backend=args.backend,
        output_dir=args.output_dir,
        format_messages=format_fiction_messages,
        val_path=val_path,
        calib_path=calib_path,
        base_rollout_path=rollout_path,
        base_url=args.base_url,
        openai_model=args.openai_model,
        api_key=args.api_key,
        concurrency=args.concurrency,
        base_model=args.base_model,
        lora_path=args.lora_path,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        fixed_temperature=args.temperature,
        limit=args.limit,
    )
    summary = {
        "temperature": report["temperature"],
        "val_calibrated": report.get("val_calibrated", {}).get("overall"),
        "calib_calibrated": report.get("calib_calibrated", {}).get("overall"),
        "base_rollout_overall": report.get("base_rollout", {}).get("overall"),
        "readme": str(args.output_dir / "README.md"),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
