#!/usr/bin/env python3
"""Evaluate CPU CSLS hubness-suppressed steering and JEPA concept-bundle evolution.

Reproduces the Track 2 JEPA steering probe cases on CPU ($0) and compares
raw_cosine vs csls vs csls_inv_support, plus evolves 6 concept bundles each
for Literature/LastMage and Film/MarginCall.
"""

from __future__ import annotations

import argparse
from collections import Counter
import heapq
from itertools import combinations
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.tags.eval import MAX_GROUPS, VERSION as PROTOCOL_VERSION
from writing_assistant.priming.tags.matrix import read_rows
from writing_assistant.priming.tags.steering import (
    CooccurrenceIndex,
    JEPACatalog,
    compute_csls_neighborhood_means,
    concept_arithmetic,
    evolve_concept_bundles,
    load_jepa_checkpoint,
    orthogonal_tangent_spread,
    rank_candidates,
    score_candidates,
    slerp,
)

DEFAULT_DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
DEFAULT_PROTOCOL_DIR = DEFAULT_DATA_ROOT / "creative-priming/v0/tracks/t2/protocol-fix"
DEFAULT_CHECKPOINT = (
    DEFAULT_DATA_ROOT / "creative-priming/v0/tracks/t2/runs/t2_jepa_tvtropes_v2/best.pt"
)
DEFAULT_OUT_DIR = (
    DEFAULT_DATA_ROOT / "creative-priming/v0/tracks/t2/runs/t2_jepa_tvtropes_v2/csls-steering-probe"
)

SLERP_PAIRS = (
    ("Literature/LastMage", "Film/MarginCall"),
    ("Film/ABulletForTheGeneral", "Manga/ThePromisedNeverland"),
    ("Film/MarginCall", "Literature/LastMage"),
)
SLERP_ALPHAS = (0.00, 0.25, 0.45, 0.65)
TANGENT_ALPHAS = (0.35, 0.60)
SCORING_MODES = ("raw_cosine", "csls", "csls_inv_support")


def _build_loop_dev_examples(matrix_dir: Path, max_groups: int = MAX_GROUPS) -> dict[str, dict[str, Any]]:
    """Reproduce deterministic loop-dev work selection and 1/3 tag masking."""
    trial: dict[str, tuple[str, str, list[str]]] = {}
    for row in read_rows(matrix_dir, "loop-dev"):
        tags = row["tags"]
        if len(tags) < 2:
            continue
        group = row["group"]
        rank = sha256(f"{PROTOCOL_VERSION}:example:{row['work']}")
        if group not in trial or rank < trial[group][0]:
            trial[group] = (rank, row["work"], tags)
    groups = heapq.nsmallest(max_groups, trial, key=lambda g: sha256(f"{PROTOCOL_VERSION}:group:{g}"))
    by_work: dict[str, dict[str, Any]] = {}
    for group in groups:
        _, work, tags = trial[group]
        order = sorted(tags, key=lambda tag: sha256(f"{PROTOCOL_VERSION}:mask:{group}:{tag}"))
        n = max(1, len(order) // 3)
        by_work[work] = {
            "group": group,
            "work": work,
            "visible": tuple(sorted(order[n:])),
            "masked": tuple(order[:n]),
        }
    return by_work


def _format_ranked(
    catalog: JEPACatalog,
    indices: list[int],
    scores: np.ndarray,
    r_k: np.ndarray,
) -> list[dict[str, Any]]:
    return [
        {
            "tag_id": catalog.tag_ids[i],
            "term": catalog.terms[i],
            "score": round(float(scores[i]), 4),
            "support": int(catalog.support[i]),
            "r_k": round(float(r_k[i]), 4),
        }
        for i in indices
    ]


def _mean_pairwise_jaccard(lists: list[list[str]]) -> float:
    if len(lists) < 2:
        return 0.0
    sets = [set(xs) for xs in lists]
    vals = []
    for a, b in combinations(sets, 2):
        union = len(a | b)
        vals.append(len(a & b) / union if union else 0.0)
    return float(sum(vals) / len(vals))


def _truncate_gloss(text: str, max_chars: int = 180) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def run_probe(
    checkpoint_path: Path,
    protocol_dir: Path,
    *,
    csls_k: int = 10,
    support_penalty: float = 0.03,
    top_k: int = 10,
    seed: int = 17,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    tv_dir = protocol_dir / "tvtropes/20000"
    matrix_dir = tv_dir / "matrix"
    panel_dir = protocol_dir / "idea-panel"

    catalog = load_jepa_checkpoint(
        checkpoint_path,
        matrix_dir / "train/vocab.json",
        vectors_path=tv_dir / "l3ae-description-16384-vectors/vectors.npy",
        sample_npz_path=tv_dir / "sample.npz",
        descriptions_path=tv_dir / "description-input-16384/tvtropes.json",
        idea_panel_labels_path=panel_dir / "labels.tsv",
        idea_panel_design_path=panel_dir / "design.json",
    )
    t_loaded = time.perf_counter()

    r_k = compute_csls_neighborhood_means(catalog.tag_vecs, k=csls_k)
    t_csls = time.perf_counter()

    cooc_index = CooccurrenceIndex.from_sample_npz(tv_dir / "sample.npz", catalog.tag_to_index)
    t_cooc = time.perf_counter()

    examples_by_work = _build_loop_dev_examples(matrix_dir)
    needed_works = {w for pair in SLERP_PAIRS for w in pair}
    for w in needed_works:
        if w not in examples_by_work:
            raise KeyError(f"Required probe work not found in loop-dev: {w}")

    work_queries: dict[str, np.ndarray] = {
        w: catalog.encode_context(examples_by_work[w]["visible"]) for w in needed_works
    }

    # 1. Work-to-work SLERP
    slerp_results: dict[str, Any] = {"pairs": [], "summary": {}}
    slerp_lists_by_mode: dict[str, list[list[dict[str, Any]]]] = {m: [] for m in SCORING_MODES}

    for src_work, dst_work in SLERP_PAIRS:
        q_src = work_queries[src_work]
        q_dst = work_queries[dst_work]
        excl = catalog.build_exclude_mask(
            visible_tags=examples_by_work[src_work]["visible"],
            exclude_head=True,
            exclude_not_idea=True,
        )
        pair_entry: dict[str, Any] = {"source": src_work, "target": dst_work, "steps": []}
        for alpha in SLERP_ALPHAS:
            q_interp = slerp(q_src, q_dst, alpha)
            step_modes: dict[str, list[dict[str, Any]]] = {}
            for mode in SCORING_MODES:
                scores = score_candidates(
                    q_interp,
                    catalog.tag_vecs,
                    mode=mode,
                    r_k_tags=r_k,
                    k=csls_k,
                    support=catalog.support,
                    support_penalty=support_penalty if mode == "csls_inv_support" else 0.0,
                    exclude_mask=excl,
                )
                ranked = _format_ranked(catalog, rank_candidates(scores, top_k=top_k), scores, r_k)
                step_modes[mode] = ranked
                slerp_lists_by_mode[mode].append(ranked)
            pair_entry["steps"].append({"alpha": alpha, "modes": step_modes})
        slerp_results["pairs"].append(pair_entry)

    for mode, lists in slerp_lists_by_mode.items():
        term_counts = Counter(item["term"] for lst in lists for item in lst)
        top_repeated = term_counts.most_common(5)
        all_supports = [item["support"] for lst in lists for item in lst]
        slerp_results["summary"][mode] = {
            "total_lists": len(lists),
            "total_slots": sum(len(lst) for lst in lists),
            "unique_tags": len(term_counts),
            "top1_repeated_term": top_repeated[0][0] if top_repeated else "",
            "top1_repeated_count": int(top_repeated[0][1]) if top_repeated else 0,
            "top5_repeated": [{"term": t, "count": int(c)} for t, c in top_repeated],
            "punch_clock_villain_count": int(term_counts.get("Punch-Clock Villain", 0)),
            "median_support": float(np.median(all_supports)) if all_supports else 0.0,
        }

    # 2. Concept arithmetic: Literature/LastMage + 0.4 Heist Episode - 0.3 Reality Warper
    arith_work = "Literature/LastMage"
    q_arith = concept_arithmetic(
        work_queries[arith_work],
        add_vecs=[(0.4, catalog.tag_vector("Main/HeistEpisode"))],
        sub_vecs=[(0.3, catalog.tag_vector("Main/RealityWarper"))],
    )
    arith_excl = catalog.build_exclude_mask(
        visible_tags=examples_by_work[arith_work]["visible"],
        exclude_head=True,
        exclude_not_idea=True,
    )
    arith_results: dict[str, Any] = {
        "formula": "Literature/LastMage + 0.4 Heist Episode - 0.3 Reality Warper",
        "modes": {},
    }
    for mode in SCORING_MODES:
        scores = score_candidates(
            q_arith,
            catalog.tag_vecs,
            mode=mode,
            r_k_tags=r_k,
            k=csls_k,
            support=catalog.support,
            support_penalty=support_penalty if mode == "csls_inv_support" else 0.0,
            exclude_mask=arith_excl,
        )
        arith_results["modes"][mode] = _format_ranked(catalog, rank_candidates(scores, top_k=top_k), scores, r_k)

    # 3. Orthogonal tangent spread around Literature/LastMage (alpha=0.35 & alpha=0.60)
    seed_work = "Literature/LastMage"
    q_seed = work_queries[seed_work]
    seed_excl = catalog.build_exclude_mask(
        visible_tags=examples_by_work[seed_work]["visible"],
        exclude_head=True,
        exclude_not_idea=True,
    )
    # Pick 4 remote works from a seeded random pool of loop-dev works by lowest cosine to q_seed
    rng = np.random.default_rng(seed)
    all_dev_works = sorted(w for w in examples_by_work if w != seed_work)
    pool_size = min(128, len(all_dev_works))
    pool_indices = rng.choice(len(all_dev_works), size=pool_size, replace=False)
    remote_candidates: list[tuple[float, str, np.ndarray]] = []
    for idx in pool_indices:
        w_name = all_dev_works[int(idx)]
        q_w = catalog.encode_context(examples_by_work[w_name]["visible"])
        remote_candidates.append((float(np.dot(q_seed, q_w)), w_name, q_w))
    remote_candidates.sort(key=lambda item: (item[0], item[1]))
    chosen_remote = remote_candidates[:4]
    remote_seed_names = [item[1] for item in chosen_remote]
    remote_vecs = np.asarray([item[2] for item in chosen_remote], dtype=np.float32)

    tangent_results: dict[str, Any] = {
        "seed_work": seed_work,
        "remote_seed_works": remote_seed_names,
        "runs": {},
    }
    for alpha in TANGENT_ALPHAS:
        alpha_key = f"alpha_{alpha:.2f}"
        tangent_results["runs"][alpha_key] = {}
        for basis_name, r_vecs in (("gaussian", None), ("remote_seeded", remote_vecs)):
            shifted = orthogonal_tangent_spread(q_seed, n_dirs=4, alpha=alpha, seed=seed, remote_vecs=r_vecs)
            mode_out: dict[str, Any] = {}
            for mode in SCORING_MODES:
                shifts_ranked: list[list[dict[str, Any]]] = []
                shift_term_lists: list[list[str]] = []
                for s_vec in shifted:
                    scores = score_candidates(
                        s_vec,
                        catalog.tag_vecs,
                        mode=mode,
                        r_k_tags=r_k,
                        k=csls_k,
                        support=catalog.support,
                        support_penalty=support_penalty if mode == "csls_inv_support" else 0.0,
                        exclude_mask=seed_excl,
                    )
                    ranked = _format_ranked(catalog, rank_candidates(scores, top_k=top_k), scores, r_k)
                    shifts_ranked.append(ranked)
                    shift_term_lists.append([item["term"] for item in ranked])
                unique_tags = len({t for lst in shift_term_lists for t in lst})
                rw_count = sum("Reality Warper" in lst for lst in shift_term_lists)
                mode_out[mode] = {
                    "mean_pairwise_jaccard": round(_mean_pairwise_jaccard(shift_term_lists), 4),
                    "unique_tags": unique_tags,
                    "total_slots": sum(len(lst) for lst in shift_term_lists),
                    "reality_warper_shift_count": rw_count,
                    "shifts": shifts_ranked,
                }
            tangent_results["runs"][alpha_key][basis_name] = mode_out

    # 4. CPU-side JEPA Concept-Bundle Evolution (6 bundles each for LastMage and MarginCall)
    t_evo_start = time.perf_counter()
    evolved_bundles: dict[str, Any] = {}
    for work_name in ("Literature/LastMage", "Film/MarginCall"):
        excl = catalog.build_exclude_mask(
            visible_tags=examples_by_work[work_name]["visible"],
            exclude_head=True,
            exclude_not_idea=True,
        )
        bundles = evolve_concept_bundles(
            work_queries[work_name],
            catalog.tag_vecs,
            r_k,
            cooc_index=cooc_index,
            support=catalog.support,
            exclude_mask=excl,
            tag_ids=catalog.tag_ids,
            terms=catalog.terms,
            descriptions=catalog.descriptions,
            n_bundles=6,
            bundle_size=4,
            csls_k=csls_k,
            support_penalty=support_penalty,
            seed=seed,
        )
        evolved_bundles[work_name] = bundles
    t_end = time.perf_counter()

    return {
        "meta": {
            "checkpoint": str(checkpoint_path),
            "epoch": catalog.epoch,
            "vocab_size": catalog.vocab_size,
            "embed_dim": catalog.embed_dim,
            "csls_k": csls_k,
            "support_penalty": support_penalty,
            "top_k": top_k,
            "seed": seed,
            "cooc_train_works": cooc_index.n_works,
            "timing_sec": {
                "load_catalog": round(t_loaded - t_start, 2),
                "compute_csls_rk": round(t_csls - t_loaded, 2),
                "build_cooc_index": round(t_cooc - t_csls, 2),
                "evolve_12_bundles": round(t_end - t_evo_start, 2),
                "total": round(t_end - t_start, 2),
            },
        },
        "slerp": slerp_results,
        "concept_arithmetic": arith_results,
        "orthogonal_tangent_spread": tangent_results,
        "evolved_concept_bundles": evolved_bundles,
    }


def render_readme(report: dict[str, Any]) -> str:
    meta = report["meta"]
    lines: list[str] = [
        "# Track 2 JEPA — CSLS Hubness-Suppressed Steering & Concept-Bundle Evolution",
        "",
        f"- **Checkpoint:** `{meta['checkpoint']}` (epoch {meta['epoch']}, CPU only, $0)",
        f"- **Catalog:** `{meta['vocab_size']:,}` tags × `{meta['embed_dim']}` dims | CSLS `k={meta['csls_k']}` | `support_penalty={meta['support_penalty']}` | `cooc_train_works={meta['cooc_train_works']:,}`",
        f"- **Runtime (CPU):** total `{meta['timing_sec']['total']:.2f}s` (load `{meta['timing_sec']['load_catalog']:.2f}s`, CSLS `r_k` `{meta['timing_sec']['compute_csls_rk']:.2f}s`, 12 evolved bundles `{meta['timing_sec']['evolve_12_bundles']:.2f}s`)",
        "- **Candidate filter (suppressed):** excludes source work's visible tags, top-1% head tags by train support, and idea-panel `not-idea` tags.",
        "",
        "## What Each Metric Means",
        "",
        "- **Top-1 repeated tag (across 12 SLERP lists):** highest number of SLERP top-10 lists in which any single trope appears. Lower means less hub collapse.",
        "- **`Punch-Clock Villain` count:** how many of the 12 SLERP lists contain the mid-frequency hub `Punch-Clock Villain` (was `10/12` under raw cosine).",
        "- **Unique tags (out of 120 SLERP slots or 40 tangent slots):** total distinct tropes surfaced across lists. Higher means broader semantic coverage.",
        "- **Cross-shift Jaccard overlap:** mean pairwise Jaccard similarity across the 4 orthogonal tangent shifts. Lower means the shifts actually escape the source basin.",
        "- **JEPA coherence / raw co-occurrence rate:** evolved bundles maximize JEPA alignment + intra-bundle cosine while penalizing Jaccard train co-occurrence rate and CSLS hubness `r_k`.",
        "",
        "## 1. Work-to-Work SLERP Hub Concentration (12 Lists, 120 Slots)",
        "",
        "| Scoring Mode | Unique Tags (/120) | Top-1 Repeated Tag | `Punch-Clock Villain` (/12) | Median Train Support |",
        "|---|---:|---|---:|---:|",
    ]
    for mode in SCORING_MODES:
        s = report["slerp"]["summary"][mode]
        lines.append(
            f"| `{mode}` | {s['unique_tags']} | {s['top1_repeated_term']} ({s['top1_repeated_count']}/12) "
            f"| {s['punch_clock_villain_count']}/12 | {s['median_support']:.0f} |"
        )

    lines.extend(["", "### Selected SLERP Midpoints (`α=0.45`, Suppressed)", ""])
    for pair in report["slerp"]["pairs"]:
        lines.append(f"#### `{pair['source']}` → `{pair['target']}` (`α=0.45`)")
        step = next(st for st in pair["steps"] if abs(st["alpha"] - 0.45) < 1e-6)
        for mode in SCORING_MODES:
            top_str = "; ".join(f"{it['term']} ({it['score']:.3f}, sup={it['support']})" for it in step["modes"][mode][:8])
            lines.append(f"- **`{mode}`:** {top_str}")
        lines.append("")

    lines.extend([
        "## 2. Concept Arithmetic",
        "",
        f"`{report['concept_arithmetic']['formula']}`",
        "",
    ])
    for mode in SCORING_MODES:
        items = report["concept_arithmetic"]["modes"][mode]
        top_str = "; ".join(f"{it['term']} ({it['score']:.3f}, sup={it['support']})" for it in items)
        lines.append(f"- **`{mode}`:** {top_str}")

    lines.extend([
        "",
        "## 3. Orthogonal Tangent Spread Around `Literature/LastMage`",
        "",
        f"Remote seed works: {', '.join(f'`{w}`' for w in report['orthogonal_tangent_spread']['remote_seed_works'])}",
        "",
        "| Alpha | Basis | Mode | Mean Pairwise Jaccard | Unique Tags (/40) | `Reality Warper` (/4 shifts) |",
        "|---:|---|---|---:|---:|---:|",
    ])
    for alpha in TANGENT_ALPHAS:
        alpha_key = f"alpha_{alpha:.2f}"
        for basis_name in ("gaussian", "remote_seeded"):
            for mode in SCORING_MODES:
                m = report["orthogonal_tangent_spread"]["runs"][alpha_key][basis_name][mode]
                lines.append(
                    f"| {alpha:.2f} | `{basis_name}` | `{mode}` | {m['mean_pairwise_jaccard']:.4f} "
                    f"| {m['unique_tags']} | {m['reality_warper_shift_count']}/4 |"
                )

    lines.extend(["", "### Example Tangent Shifts (`α=0.60`, `remote_seeded`, `csls_inv_support`)", ""])
    ex_shifts = report["orthogonal_tangent_spread"]["runs"]["alpha_0.60"]["remote_seeded"]["csls_inv_support"]["shifts"]
    for idx, (r_work, shift_items) in enumerate(
        zip(report["orthogonal_tangent_spread"]["remote_seed_works"], ex_shifts), start=1
    ):
        top_str = "; ".join(f"{it['term']} ({it['score']:.3f}, sup={it['support']})" for it in shift_items[:7])
        lines.append(f"- **Shift {idx} (`{r_work}`):** {top_str}")

    lines.extend(["", "## 4. Evolved JEPA Concept Bundles (Arm C)", ""])
    for work_name, bundles in report["evolved_concept_bundles"].items():
        lines.append(f"### `{work_name}` (6 Bundles × 4 Tropes)")
        lines.append("")
        for b in bundles:
            terms_str = " + ".join(b["terms"])
            lines.append(
                f"#### Bundle {b['rank']}: {terms_str}"
            )
            lines.append(
                f"- JEPA coherence `{b['jepa_coherence']:.3f}` (query `{b['query_cosine']:.3f}`, intra `{b['intra_jepa_cosine']:.3f}`) | "
                f"raw co-occ rate `{b['mean_raw_cooccurrence_rate']:.4f}` (mean count `{b['mean_raw_cooccurrence_count']:.2f}`, "
                f"zero-cooc pairs `{b['zero_cooccurrence_pair_frac']*100:.0f}%`) | "
                f"mean hubness `r_k={b['mean_hubness_rk']:.3f}` | max inter-bundle cos `{b['max_inter_bundle_cosine']:.3f}`"
            )
            glosses = b.get("glosses", {})
            for tid, term in zip(b["tag_ids"], b["terms"]):
                gloss = _truncate_gloss(glosses.get(tid, "")) or "(no description)"
                lines.append(f"  - **{term}** (`{tid}`): {gloss}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--protocol-dir", type=Path, default=DEFAULT_PROTOCOL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--csls-k", type=int, default=10)
    parser.add_argument("--support-penalty", type=float, default=0.03)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args(argv)

    report = run_probe(
        args.checkpoint.expanduser().resolve(),
        args.protocol_dir.expanduser().resolve(),
        csls_k=args.csls_k,
        support_penalty=args.support_penalty,
        top_k=args.top_k,
        seed=args.seed,
    )
    out_dir = args.out_dir.expanduser().resolve()
    _atomic_write_text(out_dir / "report.json", json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(out_dir / "README.md", render_readme(report))

    print(f"Wrote {out_dir / 'report.json'} and {out_dir / 'README.md'} in {report['meta']['timing_sec']['total']:.2f}s")
    for mode in SCORING_MODES:
        s = report["slerp"]["summary"][mode]
        print(
            f"  SLERP [{mode:16s}] unique={s['unique_tags']:3d}/120  "
            f"top1={s['top1_repeated_term']} ({s['top1_repeated_count']}/12)  "
            f"Punch-Clock Villain={s['punch_clock_villain_count']}/12  "
            f"median_sup={s['median_support']:.0f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
