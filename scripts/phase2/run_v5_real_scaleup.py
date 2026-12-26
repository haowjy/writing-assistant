#!/usr/bin/env python3
"""Wave 3 Lane 2: 4-way JEPA scale-up on real character sheets + decoupled beat-only trajectories.

Runs all 4 Wave 3 variants head-to-head:
  1. ``lrc_2stream``
  2. ``v5_slots_6``
  3. ``v5_slots_11``
  4. ``flat_512_tclewm``

Defaults to fail-closed real mode (``--embedder hf:BAAI/bge-m3``; rejects ``hash`` embedder
unless ``--allow-synthetic-smoke`` is explicitly set), multi-shard trajectory JSONLs, and
Drive-resumable embedding caches + per-variant checkpoints.

Writes ``real_scaleup_report.json`` and ``real_scaleup_summary.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
from typing import Any

from writing_assistant.phase2.jepa_ablations import (
    AblationConfig,
    VariantName,
    is_real_semantic_embedder,
    render_ablation_summary_md,
    run_ablation_suite,
)
from writing_assistant.phase2.real_sheet_dataset import (
    REAL_CHARACTER_SOURCES,
    SLOT_ROUTING_VERSION,
    build_real_sheet_dataset,
)

LOGGER = logging.getLogger(__name__)

WAVE3_VARIANTS: tuple[VariantName, ...] = (
    "lrc_2stream",
    "v5_slots_6",
    "v5_slots_11",
    "flat_512_tclewm",
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Path to frozen phase2_manifest_v1.parquet.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Root directory of multilingual-fiction datasets on disk.",
    )
    parser.add_argument(
        "--trajectories",
        type=Path,
        nargs="+",
        required=True,
        help="One or more accepted.jsonl trajectory shard paths.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for real_scaleup_report.json and real_scaleup_summary.md.",
    )
    parser.add_argument(
        "--build-track",
        choices=("v5-research", "v5-open"),
        default="v5-research",
        help="License build track (v5-open rejects B_noncommercial; C_quarantine always rejected).",
    )
    parser.add_argument(
        "--embedder",
        type=str,
        default="hf:BAAI/bge-m3",
        help="Stage-0 text embedder: 'hf:<model_id>' (default 'hf:BAAI/bge-m3') or 'hash' (requires --allow-synthetic-smoke).",
    )
    parser.add_argument(
        "--d0",
        type=int,
        default=64,
        help="Stage-0 embedding dimension for 'hash' embedder (ignored for 'hf:*').",
    )
    parser.add_argument(
        "--max-chars-per-source",
        type=int,
        default=None,
        help="Optional cap on characters per source (round-robin per franchise after skipping empty rows).",
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--dynamics-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--embed-batch-size",
        type=int,
        default=256,
        help="Batch size for GPU HF/SentenceTransformer embedding.",
    )
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--dynamics-lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--min-eligible-negatives", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional directory for embeddings_cache.npz and per-variant checkpoints (for Drive resume).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed per-variant checkpoints in --cache-dir (or --out/checkpoints).",
    )
    parser.add_argument(
        "--allow-synthetic-smoke",
        action="store_true",
        help="Allow hash_ngram_embed / synthetic smoke mode (NOT a valid architectural verdict).",
    )
    return parser.parse_args(argv)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def run_real_scaleup(
    *,
    manifest_path: Path,
    data_root: Path,
    trajectories_paths: Sequence[Path],
    out_dir: Path,
    build_track: str = "v5-research",
    embedder: str = "hf:BAAI/bge-m3",
    d_0: int = 64,
    max_chars_per_source: int | None = None,
    epochs: int = 6,
    dynamics_epochs: int = 8,
    batch_size: int = 16,
    embed_batch_size: int = 256,
    lr: float = 5e-4,
    dynamics_lr: float = 2e-3,
    patience: int = 4,
    min_eligible_negatives: int = 20,
    seed: int = 42,
    device: str = "cpu",
    cache_dir: Path | None = None,
    resume: bool = False,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Run the 4-way Wave 3 real scale-up via ``run_ablation_suite`` and write report + summary."""
    embedder_str = embedder.strip()
    if not allow_synthetic_smoke and not is_real_semantic_embedder(embedder_str):
        raise ValueError(
            f"Fail-closed provenance guard: --embedder {embedder!r} is not an allowed real "
            f"semantic embedder ('hf:<model_id>'); hash_ngram_embed and custom smoke embedders "
            f"require --allow-synthetic-smoke."
        )

    cache_path = (cache_dir / "embeddings_cache.npz") if cache_dir is not None else None
    ckpt_dir = (
        (cache_dir / "checkpoints")
        if cache_dir is not None
        else ((out_dir / "checkpoints") if resume else None)
    )

    real_bundle = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track=build_track,  # type: ignore[arg-type]
        embedder=embedder,
        d_0=d_0,
        device=device,
        embed_batch_size=embed_batch_size,
        max_chars_per_source=max_chars_per_source,
        sources=REAL_CHARACTER_SOURCES,
        trajectories_paths=trajectories_paths,
        cache_path=cache_path,
        seed=seed,
    )
    ds = real_bundle.dataset
    effective_d0 = int(ds.e0.shape[2])

    cfg = AblationConfig(
        d_0=effective_d0,
        num_characters=len(ds.splits),
        num_trajectories=len(ds.trajectories),
        epochs=epochs,
        dynamics_epochs=dynamics_epochs,
        batch_size=batch_size,
        lr=lr,
        dynamics_lr=dynamics_lr,
        patience=patience,
        min_eligible_negatives=min_eligible_negatives,
        seed=seed,
        device=device,
        variants=WAVE3_VARIANTS,
    )

    run_sig = hashlib.sha256(
        json.dumps(
            {
                "slot_routing_version": SLOT_ROUTING_VERSION,
                "dynamics_conditioning_mode": "beat_only",
                "manifest_sha256": real_bundle.manifest_sha256,
                "input_content_sha256": real_bundle.input_content_sha256,
                "trajectory_sha256": ds.trajectory_sha256,
                "embedder": real_bundle.embedder_spec,
                "d_0": effective_d0,
                "build_track": build_track,
                "max_chars_per_source": max_chars_per_source,
                "epochs": epochs,
                "dynamics_epochs": dynamics_epochs,
                "batch_size": batch_size,
                "lr": lr,
                "dynamics_lr": dynamics_lr,
                "patience": patience,
                "min_eligible_negatives": min_eligible_negatives,
                "seed": seed,
                "variants": list(WAVE3_VARIANTS),
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    suite_report = run_ablation_suite(
        cfg,
        dataset=ds,
        checkpoint_dir=ckpt_dir,
        resume=resume,
        run_signature=run_sig,
        allow_synthetic_smoke=allow_synthetic_smoke,
    )

    traj_dev = sum(1 for t in ds.trajectories if t.split == "dev")
    traj_eval = sum(1 for t in ds.trajectories if t.split == "eval")

    report: dict[str, Any] = {
        **suite_report,
        "mode": "real_scaleup_wave3",
        "embedder": real_bundle.embedder_spec,
        "lineage": {
            **suite_report["lineage"],
            "character_sources": sorted(real_bundle.counts_by_source_split.keys()),
            "num_trajectory_shards": len(trajectories_paths),
            "manifest_sha256": real_bundle.manifest_sha256,
            "input_content_sha256": real_bundle.input_content_sha256,
            "lineage_receipt": real_bundle.lineage_receipt,
        },
        "dataset_stats": {
            "total_characters": len(ds.splits),
            "counts_by_source_split": real_bundle.counts_by_source_split,
            "franchises_by_split": real_bundle.franchises_by_split,
            "slot_coverage": real_bundle.slot_coverage,
            "total_trajectories": len(ds.trajectories),
            "trajectories_by_split": {"dev": traj_dev, "eval": traj_eval},
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        out_dir / "real_scaleup_report.json",
        json.dumps(report, indent=2, sort_keys=False) + "\n",
    )
    summary_md = render_ablation_summary_md(report)
    _atomic_write_text(out_dir / "real_scaleup_summary.md", summary_md)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    report = run_real_scaleup(
        manifest_path=args.manifest,
        data_root=args.data_root,
        trajectories_paths=args.trajectories,
        out_dir=args.out,
        build_track=args.build_track,
        embedder=args.embedder,
        d_0=args.d0,
        max_chars_per_source=args.max_chars_per_source,
        epochs=args.epochs,
        dynamics_epochs=args.dynamics_epochs,
        batch_size=args.batch_size,
        embed_batch_size=args.embed_batch_size,
        lr=args.lr,
        dynamics_lr=args.dynamics_lr,
        patience=args.patience,
        min_eligible_negatives=args.min_eligible_negatives,
        seed=args.seed,
        device=args.device,
        cache_dir=args.cache_dir,
        resume=args.resume,
        allow_synthetic_smoke=args.allow_synthetic_smoke,
    )
    print(render_ablation_summary_md(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
