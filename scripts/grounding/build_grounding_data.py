#!/usr/bin/env python3
"""Build the Lane 2 contrastive grounding dataset (`grounding-v1`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.grounding.dataset import (
    DEFAULT_OUTPUT_DIR,
    build_grounding_dataset,
    export_grounding_bundle,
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
        "--export-bundle",
        type=Path,
        default=None,
        help="Export a compact zero-leakage bundle (no LLM calls) to this directory and exit",
    )
    p.add_argument(
        "--from-bundle",
        type=Path,
        default=None,
        help="Load pre-extracted natural splits, windows, and exclusions from this bundle directory",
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
    args = p.parse_args()
    if args.export_bundle is not None and args.from_bundle is not None:
        p.error("--export-bundle and --from-bundle are mutually exclusive")
    return args


def main() -> None:
    args = parse_args()
    if args.export_bundle is not None:
        summary = export_grounding_bundle(
            bundle_dir=args.export_bundle,
            smoke=args.smoke,
            seed=args.seed,
        )
        print("\n=== Bundle Export Complete ===")
        print(json.dumps(summary, indent=2))
        print(f"Total size: {summary['total_bytes'] / (1024 * 1024):.2f} MB")
        return

    manifest = build_grounding_dataset(
        output_dir=args.output_dir,
        base_url=args.base_url,
        model=args.model,
        concurrency=args.concurrency,
        smoke=args.smoke,
        skip_cf=args.skip_cf,
        cf_scale=args.cf_scale,
        seed=args.seed,
        from_bundle=args.from_bundle,
    )
    print("\n=== Build Complete ===")
    print(json.dumps(manifest["counts"], indent=2))
    print("Leakage passed:", manifest["leakage_checks"]["passed"])
    audit = manifest["surface_shortcut_audit"]
    print("Surface audit (CF overall):", audit["cf_overall"])
    print("heldout_cf_gate_passed:", audit["heldout_cf_gate_passed"])


if __name__ == "__main__":
    main()
