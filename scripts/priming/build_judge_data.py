#!/usr/bin/env python3
"""Build and verify the multi-fingerprint cold-start judge dataset (data-v1)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.priming.judge.dataset import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CP_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_FIREWORKS_DIR,
    DEFAULT_MINIBOX_URL,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_SUMMARIZER_MODEL,
    build_all,
    verify_dataset,
    write_readme,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build multi-fingerprint cold-start judge dataset ($0, zero leakage).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fireworks-dir", type=Path, default=DEFAULT_FIREWORKS_DIR)
    parser.add_argument("--minibox-url", type=str, default=DEFAULT_MINIBOX_URL)
    parser.add_argument("--summarizer-model", type=str, default=DEFAULT_SUMMARIZER_MODEL)
    parser.add_argument("--summarizer-backend", choices=("minibox", "local"), default="minibox")
    parser.add_argument("--local-summarizer-model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--local-batch-size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verify-only", action="store_true", help="Only run verification assertions on existing output.")
    args = parser.parse_args()

    if args.verify_only:
        manifest = verify_dataset(args.output_dir, args.data_root / "creative-priming/v0", args.cache_dir)
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        write_readme(args.output_dir, manifest)
        print("Verification PASSED.")
    else:
        manifest = build_all(
            output_dir=args.output_dir,
            cache_dir=args.cache_dir,
            data_root=args.data_root,
            fireworks_dir=args.fireworks_dir,
            minibox_url=args.minibox_url,
            summarizer_model=args.summarizer_model,
            summarizer_backend=args.summarizer_backend,
            local_summarizer_model=args.local_summarizer_model,
            local_batch_size=args.local_batch_size,
            concurrency=args.concurrency,
            seed=args.seed,
        )
        print("Build + Verification PASSED.")

    print(json.dumps(manifest["splits"], indent=2))
    print("Base rollout:", json.dumps(manifest["base_rollout"], indent=2))
    print("Leakage checks:", json.dumps(manifest["leakage_checks"], indent=2))


if __name__ == "__main__":
    main()
