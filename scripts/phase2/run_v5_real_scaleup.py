#!/usr/bin/env python3
"""Wave 3 Lane 2: 3-way JEPA scale-up on real character sheets + real extracted trajectories.

Runs ONLY the 3 Wave 3 variants (``v5_slots_11`` is dropped):
  1. ``lrc_2stream``
  2. ``v5_slots_6``
  3. ``flat_512_tclewm``

Supports deterministic CPU ``hash`` embeddings or batched GPU HuggingFace/SentenceTransformer
embeddings (``hf:BAAI/bge-m3``, etc.), multi-shard trajectory JSONLs, and Drive-resumable
embedding caches + per-variant checkpoints.

Writes ``real_scaleup_report.json`` and ``real_scaleup_summary.md`` to ``--out``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import json
import logging
from pathlib import Path
import sys
from typing import Any

import torch

from writing_assistant.phase2.jepa_ablations import (
    AblationConfig,
    VariantName,
    _evaluate_heldout_representation,
    _train_and_eval_dynamics,
    _train_representation,
    build_ablation_model,
    evaluate_ablation_decision,
    has_per_id_residual_table,
)
from writing_assistant.phase2.real_sheet_dataset import (
    REAL_CHARACTER_SOURCES,
    build_real_sheet_dataset,
)

LOGGER = logging.getLogger(__name__)

WAVE3_VARIANTS: tuple[VariantName, ...] = (
    "lrc_2stream",
    "v5_slots_6",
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
        default="hash",
        help="Stage-0 text embedder: 'hash' (CPU deterministic) or 'hf:<model_id>' (e.g. 'hf:BAAI/bge-m3').",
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
        help="Optional cap on characters per source (stratified across splits, preserving multi-char franchises).",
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
    return parser.parse_args(argv)


def _fmt_opt(val: float | None, fmt: str) -> str:
    return "N/A" if val is None else format(val, fmt)


def render_real_scaleup_summary_md(report: dict[str, Any]) -> str:
    """Render Markdown summary with lineage receipt, real char counts, and 3-way table."""
    lineage = report["lineage"]
    stats = report["dataset_stats"]
    decision = report["decision"]
    lines = [
        "# Wave 3 Real Character-Sheet + Trajectory 3-Way JEPA Scale-Up",
        "",
        "## Lineage Receipt",
        "",
        f"- **Build track:** `{lineage['build_track']}`",
        f"- **Embedder:** `{report['embedder']}` (`d_0={report['config']['d_0']}`)",
        f"- **License tiers:** `{', '.join(lineage['license_tiers'])}`",
        f"- **Character sources:** `{', '.join(lineage['character_sources'])}`",
        f"- **Trajectory sources:** `{', '.join(lineage['trajectory_sources'])}` (`{lineage['num_trajectory_shards']}` shard(s))",
        f"- **Manifest SHA-256:** `{lineage['manifest_sha256']}`",
        f"- **Trajectories SHA-256:** `{lineage['trajectory_sha256']}`",
        f"- **Quarantine checked:** `{lineage['quarantine_checked']}`",
        f"- **Variants run:** `{', '.join(report['variants'].keys())}` (`v5_slots_11` dropped in Wave 3)",
        "",
        "## Real Character Counts (Per Source & Split)",
        "",
        "| Source | train | dev (loop-dev) | eval (audit-dev) | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for src, counts in sorted(stats["counts_by_source_split"].items()):
        lines.append(
            f"| `{src}` | {counts['train']} | {counts['dev']} | {counts['eval']} | {counts['total']} |"
        )
    fr = stats["franchises_by_split"]
    lines.extend(
        [
            "",
            f"- **Total real characters:** `{stats['total_characters']}` "
            f"(disjoint franchises: train={fr['train']}, dev={fr['dev']}, eval={fr['eval']})",
            f"- **Total real trajectories:** `{stats['total_trajectories']}` "
            f"(dev={stats['trajectories_by_split']['dev']}, eval={stats['trajectories_by_split']['eval']})",
            "",
            "## 3-Way Held-Out Eval Comparison",
            "",
            "| Variant | Params | Best Ep | Ep Sec | Swap Ctrl | Non-Tgt Pres | Swap Score | Frac Leak ↓ | Set Leak ↓ | Dyn ES Lift ↑ | Dyn Cos Lift ↑ | R@10 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, res in report["variants"].items():
        b = res["budget_report"]
        sw = res["counterfactual_swap_transfer"]
        lk = res["franchise_leakage_invariance"]
        dy = res["dynamics_forecast_lift"]
        best_ep_str = "N/A" if b["best_epoch"] is None else f"{b['best_epoch']}/{b['epochs_run']}"
        lines.append(
            f"| `{name}` | {b['parameter_count']:,} | {best_ep_str} | "
            f"{b['epoch_seconds']:.2f}s | {_fmt_opt(sw['wrong_target_control'], '+.3f')} | "
            f"{_fmt_opt(sw['non_target_preservation'], '.3f')} | {_fmt_opt(sw['swap_transfer_score'], '.3f')} | "
            f"{_fmt_opt(lk['franchise_leakage_acc'], '.3f')} | {_fmt_opt(lk['setting_leakage_acc'], '.3f')} | "
            f"{_fmt_opt(dy['energy_score_lift_vs_negatives'], '+.3f')} | "
            f"{_fmt_opt(dy['cosine_lift_vs_negatives'], '+.3f')} | {_fmt_opt(dy['recall_at_10'], '.3f')} |"
        )
    lines.extend(
        [
            "",
            "## Decision",
            "",
            f"- **Verdict:** `{decision['verdict']}`",
            f"- **Recommended variant:** `{decision['recommended_variant']}`",
            f"- **Recommendation:** {decision['recommendation']}",
        ]
    )
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def run_real_scaleup(
    *,
    manifest_path: Path,
    data_root: Path,
    trajectories_paths: Sequence[Path],
    out_dir: Path,
    build_track: str = "v5-research",
    embedder: str = "hash",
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
) -> dict[str, Any]:
    """Run the 3-way Wave 3 real scale-up and write report + Markdown summary."""
    cache_path = (cache_dir / "embeddings_cache.npz") if cache_dir is not None else None
    ckpt_dir = (cache_dir / "checkpoints") if cache_dir is not None else (out_dir / "checkpoints")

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
                "manifest_sha256": real_bundle.manifest_sha256,
                "trajectory_sha256": ds.trajectory_sha256,
                "embedder": real_bundle.embedder_spec,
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
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    torch_device = torch.device(device)
    variant_results: dict[str, dict[str, Any]] = {}

    for variant in WAVE3_VARIANTS:
        result_ckpt = ckpt_dir / f"variant_{variant}.json"
        if resume and result_ckpt.is_file():
            saved = json.loads(result_ckpt.read_text(encoding="utf-8"))
            if saved.get("run_signature") == run_sig and isinstance(saved.get("result"), dict):
                LOGGER.info("Resumed completed variant %s from %s", variant, result_ckpt)
                variant_results[variant] = saved["result"]
                continue

        torch.manual_seed(cfg.seed)
        model = build_ablation_model(variant, d_0=effective_d0).to(torch_device)
        if has_per_id_residual_table(model):
            raise RuntimeError(
                f"Variant {variant!r} violates zero per-ID residual table guardrail"
            )

        train_info = _train_representation(model, ds, cfg, torch_device, seed_offset=0)
        if train_info["representation_update_steps"] == 0:
            reason = train_info["unavailable_reason"]
            swap_metrics: dict[str, Any] = {
                "status": "unavailable",
                "unavailable_reason": reason,
                "target_shift_magnitude": None,
                "target_alignment_before": None,
                "target_alignment_after": None,
                "target_alignment_gain": None,
                "wrong_target_alignment_before": None,
                "wrong_target_alignment_after": None,
                "wrong_target_alignment_gain": None,
                "wrong_target_control": None,
                "non_target_preservation": None,
                "non_target_leakage": None,
                "swap_transfer_score": None,
                "n_swaps": 0,
            }
            leakage_metrics: dict[str, Any] = {
                "status": "unavailable",
                "unavailable_reason": reason,
                "probe_accuracy": None,
                "franchise_leakage_acc": None,
                "franchise_chance_accuracy": None,
                "franchise_probe_target": "franchise_id",
                "franchise_probe_method": "same_franchise_1nn_cosine",
                "n_eligible_franchise_queries": 0,
                "source_leakage_acc": None,
                "source_chance_accuracy": None,
                "setting_leakage_acc": None,
                "setting_chance_accuracy": None,
                "chance_accuracy": None,
                "excess_over_chance": None,
                "n_dev_fit": 0,
                "n_eval": 0,
            }
        else:
            swap_metrics, leakage_metrics = _evaluate_heldout_representation(
                model, ds, torch_device
            )

        dynamics_metrics = _train_and_eval_dynamics(
            model, ds.trajectories, cfg, torch_device, seed_offset=0
        )
        p_breakdown = model.parameter_breakdown()
        budget_report = {
            **p_breakdown,
            "epoch_seconds": train_info["epoch_seconds"],
            "total_train_seconds": train_info["total_train_seconds"],
            "best_epoch": train_info["best_epoch"],
            "epochs_run": train_info["epochs_run"],
            "representation_update_steps": train_info["representation_update_steps"],
            "representation_status": train_info["status"],
            "has_per_id_residual_table": False,
        }
        v_res = {
            "training": train_info,
            "counterfactual_swap_transfer": swap_metrics,
            "franchise_leakage_invariance": leakage_metrics,
            "dynamics_forecast_lift": dynamics_metrics,
            "budget_report": budget_report,
        }
        variant_results[variant] = v_res

        if cache_dir is not None or resume:
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_dir / f"{variant}.pt")
            _atomic_write_text(
                result_ckpt,
                json.dumps({"run_signature": run_sig, "result": v_res}, indent=2) + "\n",
            )

    decision = evaluate_ablation_decision(variant_results)
    traj_dev = sum(1 for t in ds.trajectories if t.split == "dev")
    traj_eval = sum(1 for t in ds.trajectories if t.split == "eval")

    report: dict[str, Any] = {
        "mode": "real_scaleup_wave3",
        "embedder": real_bundle.embedder_spec,
        "config": asdict(cfg),
        "lineage": {
            "build_track": ds.build_track,
            "license_tiers": list(ds.license_tiers),
            "character_sources": sorted(real_bundle.counts_by_source_split.keys()),
            "trajectory_sources": list(ds.trajectory_sources),
            "num_trajectory_shards": len(trajectories_paths),
            "manifest_sha256": real_bundle.manifest_sha256,
            "trajectory_sha256": ds.trajectory_sha256,
            "quarantine_checked": True,
            "lineage_receipt": real_bundle.lineage_receipt,
        },
        "dataset_stats": {
            "total_characters": len(ds.splits),
            "counts_by_source_split": real_bundle.counts_by_source_split,
            "franchises_by_split": real_bundle.franchises_by_split,
            "core_slot_coverage": real_bundle.slot_coverage,
            "total_trajectories": len(ds.trajectories),
            "trajectories_by_split": {"dev": traj_dev, "eval": traj_eval},
        },
        "variants": variant_results,
        "decision": decision,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        out_dir / "real_scaleup_report.json",
        json.dumps(report, indent=2, sort_keys=False) + "\n",
    )
    summary_md = render_real_scaleup_summary_md(report)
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
    )
    print(render_real_scaleup_summary_md(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
