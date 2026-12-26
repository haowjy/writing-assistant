#!/usr/bin/env python3
"""Wave 2 synthetic/hash JEPA smoke harness (11-slot vs 6-slot vs 2-stream LRC vs Flat 512d + TC-LeWM).

SMOKE TEST ONLY — NOT A VALID ARCHITECTURAL VERDICT:
This harness always runs with synthetic characters and ``hash_ngram_embed``
(``allow_synthetic_smoke=True``). For real architectural verdicts, use
``scripts/phase2/run_v5_real_scaleup.py`` with real character sheets and a real embedder
such as ``hf:BAAI/bge-m3``.

Supports:
- ``--mode synthetic``: fast deterministic CPU run for CI & sanity verification.
- ``--trajectories <path/to/accepted.jsonl>``: real extracted trajectories paired with
  synthetic characters (enforces ``license_tier != "C_quarantine"`` fail-closed and
  propagates ``v5-research`` vs ``v5-open`` lineage into the report).

Writes ``ablation_report.json`` and ``ablation_summary.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

from writing_assistant.phase2.jepa_ablations import (
    AblationConfig,
    render_ablation_summary_md,
    run_ablation_suite,
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode",
        choices=("synthetic", "trajectories"),
        default="synthetic",
        help="Execution mode (automatically set to 'trajectories' if --trajectories is given).",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        default=None,
        help="Path to accepted.jsonl extracted trajectories (rejects C_quarantine fail-closed).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for ablation_report.json and ablation_summary.md.",
    )
    parser.add_argument("--d0", type=int, default=64, help="Stage-0 embedding dimension.")
    parser.add_argument("--num-characters", type=int, default=96)
    parser.add_argument("--num-trajectories", type=int, default=40)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--dynamics-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dynamics-lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-eligible-negatives", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "trajectories" and args.trajectories is None:
        raise ValueError("--mode trajectories requires --trajectories <path/to/accepted.jsonl>")

    cfg = AblationConfig(
        d_0=args.d0,
        num_characters=args.num_characters,
        num_trajectories=args.num_trajectories,
        epochs=args.epochs,
        dynamics_epochs=args.dynamics_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dynamics_lr=args.dynamics_lr,
        patience=args.patience,
        min_eligible_negatives=args.min_eligible_negatives,
        seed=args.seed,
        device=args.device,
    )
    print(
        "[SMOKE TEST ONLY] Running Wave 2 synthetic-character / hash_ngram_embed smoke harness "
        "(NOT a valid architectural verdict).",
        file=sys.stderr,
    )
    report = run_ablation_suite(
        cfg,
        trajectories_path=args.trajectories,
        allow_synthetic_smoke=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    report_path = args.out / "ablation_report.json"
    summary_path = args.out / "ablation_summary.md"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    summary_md = render_ablation_summary_md(report)
    summary_path.write_text(summary_md, encoding="utf-8")
    print(summary_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
