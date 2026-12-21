#!/usr/bin/env python3
"""Build and verify the multi-source, uniformly-stratified pairwise judge dataset (data-v2)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.priming.judge.dataset import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_ROOT,
    DEFAULT_FIREWORKS_DIR,
    DEFAULT_MINIBOX_URL,
    DEFAULT_SUMMARIZER_MODEL,
)
from writing_assistant.priming.judge.dataset_v2 import (
    DEFAULT_V1_DIR,
    DEFAULT_V2_OUTPUT_DIR,
    build_all_v2,
    verify_dataset_v2,
    write_readme_v2,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build multi-source, uniformly-stratified judge dataset (data-v2, $0, zero leakage)."
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_V2_OUTPUT_DIR)
    parser.add_argument("--v1-dir", type=Path, default=DEFAULT_V1_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fireworks-dir", type=Path, default=DEFAULT_FIREWORKS_DIR)
    parser.add_argument("--minibox-url", type=str, default=DEFAULT_MINIBOX_URL)
    parser.add_argument("--tagger-model", type=str, default=DEFAULT_SUMMARIZER_MODEL)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tag-batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true", help="Only run verification assertions on existing output.")
    args = parser.parse_args()

    if args.verify_only:
        manifest = verify_dataset_v2(args.output_dir, args.data_root / "creative-priming/v0", args.cache_dir)
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        write_readme_v2(args.output_dir, manifest)
        print("Verification PASSED.")
    else:
        manifest = build_all_v2(
            output_dir=args.output_dir,
            v1_dir=args.v1_dir,
            cache_dir=args.cache_dir,
            data_root=args.data_root,
            fireworks_dir=args.fireworks_dir,
            minibox_url=args.minibox_url,
            tagger_model=args.tagger_model,
            concurrency=args.concurrency,
            tag_batch_size=args.tag_batch_size,
            seed=args.seed,
        )
        print("Build + Verification PASSED.")

    print(json.dumps(manifest["splits"], indent=2))
    print("Base rollout:", json.dumps(manifest["base_rollout"], indent=2))
    print("Leakage checks:", json.dumps(manifest["leakage_checks"], indent=2))


if __name__ == "__main__":
    main()
