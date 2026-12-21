#!/usr/bin/env python3
"""CLI entrypoint for the paired Writer (Qwen3-8B) + Judge (Qwen3-14B) RAL pilot ($0, RTX 3090).

Examples:
  # Run/resume a 20-step RAL pilot:
  .venv/bin/python scripts/priming/run_ral_pilot.py \
      --out /data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v1 \
      --judge-init-lora /data/jimyao/research/writing-assistant/creative-priming/v0/judge/run-v1/best_lora \
      --judge-temperature 1.25 \
      --human-pool /data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2/train_pairs.jsonl

  # Run frozen before/after evaluation only on a finished pilot checkpoint:
  .venv/bin/python scripts/priming/run_ral_pilot.py \
      --out /data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v1 \
      --judge-init-lora /data/jimyao/research/writing-assistant/creative-priming/v0/judge/run-v1/best_lora \
      --human-pool /data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2/train_pairs.jsonl \
      --eval-only
"""

from __future__ import annotations

import unsloth  # noqa: F401  # must precede transformers/peft for VRAM optimizations

import argparse
import signal
import sys
from pathlib import Path

from writing_assistant.priming.ral import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_WRITER_MODEL,
    DESCRIPTIONS_PATH,
    VOCAB_PATH,
    RALConfig,
    find_latest_completed_step,
    run_before_after_eval,
    run_ral_pilot,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints, logs, and eval")
    p.add_argument("--judge-init-lora", type=Path, required=True, help="Path to cold-start calibrated Judge LoRA")
    p.add_argument("--human-pool", type=Path, required=True, help="JSONL of human reference passages or judge pairs")
    p.add_argument("--train-prompts", type=Path, default=None, help="Optional JSONL override for train fiction prompts")
    p.add_argument("--writer-model", type=str, default=DEFAULT_WRITER_MODEL, help="Base writer model (repo@rev or path)")
    p.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL, help="Base judge model (repo@rev or path)")
    p.add_argument("--judge-temperature", type=float, default=1.0, help="Calibrated temperature T for swap-debiased score")
    # Training loop
    p.add_argument("--steps", type=int, default=20, help="Total RAL co-training steps")
    p.add_argument("--prompts-per-step", type=int, default=8, help="Prompts sampled per RAL step (B)")
    p.add_argument("--group-size", type=int, default=4, help="Rollouts per prompt (G)")
    p.add_argument("--thinking-budget", type=int, default=768, help="Stage-1 thinking-token budget before forcing </think>")
    p.add_argument("--max-prose-tokens", type=int, default=1024, help="Stage-2 prose-token budget after </think>")
    p.add_argument("--temperature", type=float, default=1.0, help="Writer sampling temperature")
    p.add_argument("--writer-lr", type=float, default=5e-6, help="Writer LoRA learning rate")
    p.add_argument("--kl-beta", type=float, default=0.02, help="KL penalty coefficient vs frozen base Qwen3-8B")
    p.add_argument("--judge-lr", type=float, default=1e-5, help="Learner Judge LoRA learning rate")
    p.add_argument("--within-group-weight", type=float, default=0.0, help="Weight on within-group pairwise win rate [0, 1]")
    # Edison RAL stabilization
    p.add_argument("--polyak-tau", type=float, default=0.05, help="Polyak EMA step size tau for Judge shadow copy")
    p.add_argument(
        "--judge-update-mode",
        choices=("frozen_ema", "online_gated"),
        default="online_gated",
        help="Judge update mode: keep cold-start EMA frozen or gate online learner updates",
    )
    p.add_argument("--gate-threshold", type=float, default=0.75, help="Judge accuracy EMA threshold to skip updates")
    p.add_argument("--gate-ema-decay", type=float, default=0.95, help="Decay for judge accuracy EMA")
    p.add_argument("--gate-warmup-steps", type=int, default=2, help="Steps before update gate can skip")
    p.add_argument("--gate-max-skip-streak", type=int, default=5, help="Max consecutive gated skips before forcing update")
    p.add_argument("--replay-capacity", type=int, default=2048, help="Sliding-window replay buffer capacity")
    p.add_argument("--replay-sample-size", type=int, default=32, help="Replay samples mixed into each judge update")
    # Guards & Track 1 priming
    p.add_argument("--min-words", type=int, default=120, help="Minimum prose word count for a valid rollout")
    p.add_argument("--length-match-tol", type=float, default=0.20, help="Word-count matching tolerance for human refs")
    p.add_argument("--descriptions", type=Path, default=DESCRIPTIONS_PATH, help="Track 1 TV Tropes descriptions JSON")
    p.add_argument("--vocab", type=Path, default=VOCAB_PATH, help="Track 1 TV Tropes vocab JSON")
    # Evaluation
    p.add_argument("--eval-only", action="store_true", help="Skip training and run frozen before/after eval only")
    p.add_argument("--no-eval", action="store_true", help="Skip automatic before/after eval after training")
    p.add_argument("--final-writer-lora", type=Path, default=None, help="Explicit Writer LoRA for --eval-only")
    p.add_argument("--eval-prompts", type=int, default=20, help="Number of loop-dev fiction prompts for eval")
    p.add_argument("--eval-samples", type=int, default=2, help="Samples per eval prompt (Before and After)")
    p.add_argument("--seed", type=int, default=0, help="Random seed")
    return p


def main() -> None:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    args = build_parser().parse_args()

    cfg = RALConfig(
        out_dir=args.out,
        judge_init_lora=args.judge_init_lora,
        human_pool_path=args.human_pool,
        train_prompts_path=args.train_prompts,
        writer_model=args.writer_model,
        judge_model=args.judge_model,
        judge_temperature=args.judge_temperature,
        num_steps=args.steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        thinking_budget=args.thinking_budget,
        max_prose_tokens=args.max_prose_tokens,
        temperature=args.temperature,
        writer_lr=args.writer_lr,
        kl_beta=args.kl_beta,
        judge_lr=args.judge_lr,
        within_group_weight=args.within_group_weight,
        polyak_tau=args.polyak_tau,
        judge_update_mode=args.judge_update_mode,
        gate_threshold=args.gate_threshold,
        gate_ema_decay=args.gate_ema_decay,
        gate_warmup_steps=args.gate_warmup_steps,
        gate_max_skip_streak=args.gate_max_skip_streak,
        replay_capacity=args.replay_capacity,
        replay_sample_size=args.replay_sample_size,
        min_words=args.min_words,
        length_match_tol=args.length_match_tol,
        descriptions_path=args.descriptions,
        vocab_path=args.vocab,
        eval_prompts=args.eval_prompts,
        eval_samples_per_prompt=args.eval_samples,
        run_eval=not args.no_eval,
        seed=args.seed,
    )

    if args.eval_only:
        final_lora = args.final_writer_lora
        if final_lora is None:
            last_step = find_latest_completed_step(cfg.out_dir)
            if last_step < 0:
                raise FileNotFoundError(
                    f"No completed step checkpoints in {cfg.out_dir}; pass --final-writer-lora"
                )
            final_lora = cfg.out_dir / f"step_{last_step:04d}" / "writer_lora"
        summary = run_before_after_eval(cfg, final_writer_lora=final_lora)
        print(
            f"[RAL eval] After vs Before win rate = {summary['head_to_head']['after_win_rate']:.1%} "
            f"(mean p={summary['head_to_head']['mean_p_after_wins']:.3f}) | "
            f"README written to {cfg.out_dir / 'eval_before_after' / 'README.md'}",
            flush=True,
        )
    else:
        run_ral_pilot(cfg)


if __name__ == "__main__":
    main()
