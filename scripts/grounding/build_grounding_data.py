#!/usr/bin/env python3
"""Build the Lane 2 contrastive grounding dataset (`grounding-v1`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.grounding.dataset import (
    DEFAULT_OUTPUT_DIR,
    build_grounding_dataset,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Lane 2 grounding dataset")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Destination directory for train/val/eval JSONL, manifest.json, README.md",
    )
    p.add_argument(
        "--base-url",
        type=str,
        default="http://minibox:8400/v1",
        help="OpenAI-compatible base URL for counterfactual corruption & verification",
    )
    p.add_argument(
        "--model",
        type=str,
        default="qwen3-32b",
        help="Model ID for counterfactual corruption & verification",
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="Concurrent requests to the LLM endpoint",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Run a tiny fast build (2-4 pairs per bucket) to verify end-to-end",
    )
    p.add_argument(
        "--skip-cf",
        action="store_true",
        help="Build natural + held-out slices only (no LLM counterfactual calls)",
    )
    p.add_argument(
        "--cf-scale",
        type=float,
        default=1.0,
        help="Scale factor applied only to the 5 cf_* bucket quotas",
    )
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = build_grounding_dataset(
        output_dir=args.output_dir,
        base_url=args.base_url,
        model=args.model,
        concurrency=args.concurrency,
        smoke=args.smoke,
        skip_cf=args.skip_cf,
        cf_scale=args.cf_scale,
        seed=args.seed,
    )
    print("\n=== Build Complete ===")
    print(json.dumps(manifest["counts"], indent=2))
    print("Leakage passed:", manifest["leakage_checks"]["passed"])
    print("Surface audit (CF overall):", manifest["surface_shortcut_audit"]["cf_overall"])


if __name__ == "__main__":
    main()
