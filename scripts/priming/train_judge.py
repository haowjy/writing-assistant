#!/usr/bin/env python3
"""CLI for Qwen3-14B QLoRA pairwise judge training and GGUF LoRA export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.judges.pairwise.scoring import DEFAULT_BASE_MODEL
from writing_assistant.judges.pairwise.train_verdict import (
    DEFAULT_GGUF_BASE_MODEL_ID,
    DEFAULT_GGUF_CONVERTER,
    export_lora_to_gguf,
    train_pairwise_judge,
)
from writing_assistant.priming.judge.prompts import format_fiction_messages

DEFAULT_DATA_DIR = Path("/data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Qwen3-14B QLoRA pairwise judge or export LoRA to GGUF.")
    p.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR, help="Directory with train_pairs.jsonl and val_pairs.jsonl")
    p.add_argument("--train", type=Path, default=None, help="Override path to train_pairs.jsonl")
    p.add_argument("--val", type=Path, default=None, help="Override path to val_pairs.jsonl")
    p.add_argument("--output-dir", type=Path, required=True, help="Output directory for checkpoints, best_lora/, and logs")

    p.add_argument("--model", default=DEFAULT_BASE_MODEL, help="Base HF model or local path")
    p.add_argument("--max-seq-length", type=int, default=4096)
    p.add_argument("--no-4bit", action="store_true", help="Load base model in bf16 instead of 4-bit")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--loss-mode", choices=("ce2", "masked_lm"), default="ce2")

    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--eval-steps", type=int, default=50)
    p.add_argument("--logging-steps", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="'auto' (latest checkpoint-*), explicit checkpoint path, or '' to start fresh",
    )
    p.add_argument("--limit-train", type=int, default=None, help="Optional cap on train pairs (for smoke tests)")
    p.add_argument("--limit-val", type=int, default=None, help="Optional cap on val pairs (for smoke tests)")

    # GGUF export options
    p.add_argument("--export-gguf", action="store_true", help="Export best_lora/ to GGUF after training")
    p.add_argument("--export-only", action="store_true", help="Skip training and only convert --lora-dir to GGUF")
    p.add_argument("--lora-dir", type=Path, default=None, help="PEFT LoRA directory for --export-only (default: <output-dir>/best_lora)")
    p.add_argument("--gguf-out", type=Path, default=None, help="Output GGUF path (default: <output-dir>/judge-lora-<outtype>.gguf)")
    p.add_argument("--gguf-base-model-id", default=DEFAULT_GGUF_BASE_MODEL_ID, help="HF base model ID for convert_lora_to_gguf.py")
    p.add_argument("--gguf-base-dir", type=Path, default=None, help="Local HF base config dir (overrides --gguf-base-model-id)")
    p.add_argument("--gguf-outtype", choices=("f32", "f16", "bf16", "q8_0", "auto"), default="f16")
    p.add_argument("--gguf-converter", type=Path, default=DEFAULT_GGUF_CONVERTER)
    p.add_argument("--gguf-dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.export_only:
        lora_dir = args.lora_dir or (args.output_dir / "best_lora")
        gguf_out = args.gguf_out or (args.output_dir / f"judge-lora-{args.gguf_outtype}.gguf")
        out_path = export_lora_to_gguf(
            lora_dir,
            gguf_out,
            base_model_id=args.gguf_base_model_id,
            base_dir=args.gguf_base_dir,
            outtype=args.gguf_outtype,
            converter_path=args.gguf_converter,
            dry_run=args.gguf_dry_run,
        )
        print(json.dumps({"gguf_path": str(out_path), "dry_run": args.gguf_dry_run}, indent=2))
        return 0

    train_path = args.train or (args.data_dir / "train_pairs.jsonl")
    val_path = args.val or (args.data_dir / "val_pairs.jsonl")
    summary = train_pairwise_judge(
        train_path=train_path,
        val_path=val_path,
        output_dir=args.output_dir,
        format_messages=format_fiction_messages,
        model_name=args.model,
        max_seq_length=args.max_seq_length,
        load_in_4bit=not args.no_4bit,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        loss_mode=args.loss_mode,
        epochs=args.epochs,
        max_steps=args.max_steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        save_steps=args.save_steps,
        eval_steps=args.eval_steps,
        logging_steps=args.logging_steps,
        seed=args.seed,
        resume_from_checkpoint=args.resume_from_checkpoint,
        export_gguf=args.export_gguf,
        gguf_out=args.gguf_out,
        gguf_base_model_id=args.gguf_base_model_id,
        gguf_base_dir=args.gguf_base_dir,
        gguf_outtype=args.gguf_outtype,
        limit_train=args.limit_train,
        limit_val=args.limit_val,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
