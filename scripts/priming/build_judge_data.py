#!/usr/bin/env python3
"""Build and verify the recipe-driven pairwise judge dataset ($0, zero leakage)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from writing_assistant.priming.judge.build_dataset import (
    RECIPES,
    build_dataset,
    get_recipe,
    verify_dataset,
    write_readme,
)
from writing_assistant.priming.judge.sources import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DATA_ROOT,
    DEFAULT_MINIBOX_URL,
    DEFAULT_SUMMARIZER_MODEL,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build recipe-driven pairwise judge dataset ($0, zero leakage).")
    parser.add_argument("--recipe", choices=sorted(RECIPES), default="v2", help="Declarative dataset recipe")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: recipe default)")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--fireworks-dir", type=Path, default=None, help="Optional local Fireworks dump directory")
    parser.add_argument("--minibox-url", type=str, default=DEFAULT_MINIBOX_URL)
    parser.add_argument("--tagger-model", type=str, default=DEFAULT_SUMMARIZER_MODEL)
    parser.add_argument("--summarizer-backend", choices=("minibox", "local"), default="minibox")
    parser.add_argument("--local-summarizer-model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--local-batch-size", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--tag-batch-size", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cache-only", action="store_true", help="CPU-only offline build using local caches only (no minibox/GPU/HF network calls).")
    parser.add_argument("--verify-only", action="store_true", help="Only run verification assertions on existing output.")
    args = parser.parse_args()

    recipe = get_recipe(args.recipe)
    cp_root = args.data_root / "creative-priming/v0"
    out_dir = args.output_dir or (cp_root / recipe.default_subdir)

    if args.verify_only:
        manifest = verify_dataset(
            out_dir,
            cp_root,
            args.cache_dir,
            recipe_name=recipe.name,
            max_litbench_frac=recipe.max_litbench_frac,
            enforce_gates=recipe.enforce_gates,
            max_probe_acc=recipe.max_probe_acc,
            excluded_source_ids=recipe.excluded_source_ids,
        )
        (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        write_readme(out_dir, manifest)
        print("Verification PASSED.")
    else:
        manifest = build_dataset(
            recipe_name=args.recipe,
            output_dir=out_dir,
            cache_dir=args.cache_dir,
            data_root=args.data_root,
            fireworks_dir=args.fireworks_dir,
            minibox_url=args.minibox_url,
            tagger_model=args.tagger_model,
            summarizer_backend=args.summarizer_backend,
            local_summarizer_model=args.local_summarizer_model,
            local_batch_size=args.local_batch_size,
            concurrency=args.concurrency,
            tag_batch_size=args.tag_batch_size,
            seed=args.seed,
            cache_only=args.cache_only,
        )
        print("Build + Verification PASSED.")

    print(json.dumps(manifest["splits"], indent=2))
    print("Base rollout:", json.dumps(manifest["base_rollout"], indent=2))
    print("Leakage checks:", json.dumps(manifest["leakage_checks"], indent=2))
    print("Formatting probe:", json.dumps(manifest.get("formatting_probe"), indent=2))


if __name__ == "__main__":
    main()
