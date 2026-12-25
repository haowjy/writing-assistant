#!/usr/bin/env python3
"""Export CPU-evolved Track 2 JEPA concept bundles to plain JSONL for the Ideation Race (Arm C).

Supports both v2 (`--protocol-dir`) and v3 (`--bundle-dir`) checkpoint/catalog layouts, plus
explicit overrides for vocab, description vectors, descriptions, and co-occurrence baskets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from writing_assistant.evals.ideation.benchmarks import load_phase1_prompts
from writing_assistant.evals.ideation.schema import IdeationPrompt
from writing_assistant.priming.tags.baskets import Baskets
from writing_assistant.priming.tags.matrix import read_rows
from writing_assistant.priming.tags.steering import (
    CooccurrenceIndex,
    JEPACatalog,
    compute_csls_neighborhood_means,
    evolve_concept_bundles,
    load_jepa_checkpoint,
)

DEFAULT_DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
DEFAULT_PROTOCOL_DIR = DEFAULT_DATA_ROOT / "creative-priming/v0/tracks/t2/protocol-fix"
DEFAULT_CHECKPOINT = (
    DEFAULT_DATA_ROOT / "creative-priming/v0/tracks/t2/runs/t2_jepa_tvtropes_v2/best.pt"
)

_TOKEN_RE = re.compile(r"[a-z]{3,}")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "over", "under",
        "must", "keep", "stay", "story", "seed", "about", "after", "before", "their",
        "there", "where", "which", "while", "whose", "within", "without", "through",
        "between", "during", "against", "not", "but", "are", "was", "were", "has",
        "have", "had", "can", "could", "would", "should", "will", "one", "two",
        "three", "all", "any", "each", "more", "most", "other", "some", "such",
        "only", "own", "same", "than", "too", "very", "just", "also", "then",
    }
)


_INDEX_PAGE_PHRASES = (
    "this is a list of",
    "useful notes",
    "list of works",
    "is an index",
    "this index",
    "sub-index",
    "an index of",
    "index for",
)
_CROSS_REFERENCE_RE = re.compile(r"\bsee (?:also )?(?:the )?(?:useful notes|this index)")
_YEAR_RE = re.compile(r"\b(?:19|20)\d\d\b")


def is_meta_or_index_tag(tag_id: str, description: str) -> bool:
    """Whether the lead of a description marks a wiki index or admin page, not a trope.

    Real tropes link to such pages ("see the Useful Notes", "see This Index ...") and carry
    navigation bars (the Character Alignment grid), so only a bar of years counts.
    """
    lead = " ".join(description.split()).lower()[:250]
    if " | " in lead[:180] and _YEAR_RE.search(lead[:180]):
        return True
    lead = _CROSS_REFERENCE_RE.sub("", lead)
    return any(phrase in lead for phrase in _INDEX_PAGE_PHRASES)


def _content_tokens(text: str) -> set[str]:
    return {t for t in _TOKEN_RE.findall(text.lower()) if t not in _STOPWORDS}


def _truncate_gloss(text: str, max_chars: int = 220) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def _prompt_seed_int(base_seed: int, prompt_id: str) -> int:
    digest = hashlib.sha256(f"{base_seed}:{prompt_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


def select_seed_tags_for_prompt(
    prompt: IdeationPrompt,
    catalog: JEPACatalog,
    *,
    base_exclude_mask: np.ndarray,
    n_seed_tags: int = 8,
    seed: int = 17,
) -> list[str]:
    """Select deterministic lexical-matched (or fallback diverse) seed tags for one prompt."""
    prompt_text = " ".join([prompt.genre_family.replace("_", " "), prompt.seed_text, *prompt.constraints])
    query_tokens = _content_tokens(prompt_text)

    scored: list[tuple[float, str]] = []
    if query_tokens:
        for idx, tag_id in enumerate(catalog.tag_ids):
            if base_exclude_mask[idx]:
                continue
            term_tokens = _content_tokens(catalog.terms[idx])
            desc_tokens = _content_tokens(catalog.descriptions.get(tag_id, ""))
            term_hits = len(query_tokens & term_tokens)
            desc_hits = len(query_tokens & desc_tokens)
            raw_overlap = 3.0 * term_hits + 1.0 * desc_hits
            if raw_overlap > 0.0:
                norm_score = raw_overlap / math.log1p(max(1, int(catalog.support[idx])) + 1.0)
                scored.append((norm_score, tag_id))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = [tid for _, tid in scored[:n_seed_tags]]

    if len(chosen) < 2:
        # Deterministic diverse fallback across non-excluded catalog tags
        avail = [i for i in range(catalog.vocab_size) if not base_exclude_mask[i]]
        rng = np.random.default_rng(_prompt_seed_int(seed, prompt.prompt_id))
        take = min(max(2, n_seed_tags), len(avail))
        picks = rng.choice(avail, size=take, replace=False)
        chosen_set = set(chosen)
        for p in picks:
            tid = catalog.tag_ids[int(p)]
            if tid not in chosen_set:
                chosen.append(tid)
                chosen_set.add(tid)
            if len(chosen) >= take:
                break

    return chosen


def build_cooc_from_matrix(matrix_dir: Path, catalog: JEPACatalog) -> CooccurrenceIndex:
    """Build CooccurrenceIndex from train split JSONL shards in a v2/v3 matrix directory."""
    values_list: list[int] = []
    offsets_list: list[int] = [0]
    for row in read_rows(matrix_dir, "train"):
        mapped = [
            catalog.tag_to_index[t] + 1
            for t in row.get("tags", ())
            if t in catalog.tag_to_index
        ]
        if mapped:
            values_list.extend(mapped)
            offsets_list.append(len(values_list))
    baskets = Baskets(
        np.asarray(values_list, dtype=np.int32),
        np.asarray(offsets_list, dtype=np.int64),
    )
    return CooccurrenceIndex.from_baskets(baskets, catalog.tag_ids, catalog.tag_to_index)


def export_bundles_for_catalog(
    prompts: Sequence[IdeationPrompt],
    catalog: JEPACatalog,
    *,
    out_path: Path,
    cooc_index: CooccurrenceIndex | None = None,
    bundles_per_prompt: int = 8,
    bundle_size: int = 4,
    csls_k: int = 10,
    support_penalty: float = 0.03,
    n_seed_tags: int = 8,
    seed: int = 17,
    max_gloss_chars: int = 220,
    min_support: int = 15,
    exclude_index_pages: bool = True,
) -> list[dict[str, Any]]:
    """Run CPU-side JEPA concept-bundle evolution for each prompt and write plain JSONL."""
    r_k = compute_csls_neighborhood_means(catalog.tag_vecs, k=csls_k)
    low_support = catalog.support < min_support
    index_pages = np.array(
        [
            exclude_index_pages and is_meta_or_index_tag(tid, catalog.descriptions.get(tid, ""))
            for tid in catalog.tag_ids
        ],
        dtype=bool,
    )

    hard_exclude = catalog.build_exclude_mask(exclude_not_idea=True) | index_pages
    # Reserve enough non-seed tags for distinct bundles even after both filters relax.
    available = int((~hard_exclude).sum())
    required = bundle_size
    while required < available and math.comb(required, bundle_size) < bundles_per_prompt:
        required += 1
    seed_limit = max(0, available - required)

    def candidate_exclude_mask(visible_tags: Sequence[str] = ()) -> np.ndarray:
        mandatory = hard_exclude | catalog.build_exclude_mask(visible_tags=visible_tags)
        without_head = mandatory | catalog.head_mask
        strict = without_head | low_support
        threshold = max(bundle_size * 2, required)
        if (~strict).sum() >= threshold:
            return strict
        if low_support.any():
            print(f"Too few candidates: ignoring min_support={min_support}", file=sys.stderr)
        return without_head if (~without_head).sum() >= threshold else mandatory

    base_exclude = candidate_exclude_mask()

    rows: list[dict[str, Any]] = []
    for prompt in prompts:
        seed_tags = select_seed_tags_for_prompt(
            prompt,
            catalog,
            base_exclude_mask=base_exclude,
            n_seed_tags=n_seed_tags,
            seed=seed,
        )[:seed_limit]
        q_vec = catalog.encode_context(seed_tags)
        exclude_mask = candidate_exclude_mask(seed_tags)

        prompt_seed = _prompt_seed_int(seed, prompt.prompt_id)
        evolved = evolve_concept_bundles(
            q_vec,
            catalog.tag_vecs,
            r_k,
            cooc_index=cooc_index,
            support=catalog.support,
            exclude_mask=exclude_mask,
            tag_ids=catalog.tag_ids,
            terms=catalog.terms,
            descriptions=catalog.descriptions,
            n_bundles=bundles_per_prompt,
            bundle_size=bundle_size,
            csls_k=csls_k,
            support_penalty=support_penalty,
            seed=prompt_seed,
        )

        for b_idx, bundle in enumerate(evolved):
            glosses = bundle.get("glosses") or {}
            concepts = [
                {
                    "id": tid,
                    "term": term,
                    "gloss": _truncate_gloss(glosses.get(tid, ""), max_chars=max_gloss_chars),
                }
                for tid, term in zip(bundle["tag_ids"], bundle["terms"])
            ]
            rows.append(
                {
                    "prompt_id": prompt.prompt_id,
                    "bundle_index": b_idx,
                    "concepts": concepts,
                    "jepa_coherence": float(bundle["jepa_coherence"]),
                    "raw_cooccurrence_rate": float(bundle["mean_raw_cooccurrence_rate"]),
                    "mean_r_k": float(bundle["mean_hubness_rk"]),
                }
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    content = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    tmp_path.write_text(content, encoding="utf-8")
    os.replace(tmp_path, out_path)
    return rows


def _resolve_catalog_paths(args: argparse.Namespace) -> dict[str, Path | None]:
    """Resolve v2 (`--protocol-dir`) or v3 (`--bundle-dir`) paths with explicit CLI overrides."""
    train_vocab = args.train_vocab
    vectors = args.vectors
    ids_path = args.ids
    sample_npz = args.sample_npz
    descriptions = args.descriptions
    panel_labels = args.idea_panel_labels
    panel_design = args.idea_panel_design
    train_matrix = args.train_matrix

    if args.bundle_dir is not None:
        bdir = args.bundle_dir.expanduser().resolve()
        train_vocab = train_vocab or (bdir / "train_vocab.json")
        if ids_path is None and (bdir / "ids.json").is_file():
            ids_path = bdir / "ids.json"
        if descriptions is None and (bdir / "descriptions.json").is_file():
            descriptions = bdir / "descriptions.json"
        if vectors is None and (bdir / "vectors.npy").is_file():
            vectors = bdir / "vectors.npy"
        if panel_labels is None and (bdir / "idea-panel/labels.tsv").is_file():
            panel_labels = bdir / "idea-panel/labels.tsv"
        if panel_design is None and (bdir / "idea-panel/design.json").is_file():
            panel_design = bdir / "idea-panel/design.json"
        if train_matrix is None and (bdir / "matrix/train").is_dir():
            train_matrix = bdir / "matrix"
    else:
        pdir = (args.protocol_dir or DEFAULT_PROTOCOL_DIR).expanduser().resolve()
        tv_dir = pdir / "tvtropes/20000"
        train_vocab = train_vocab or (tv_dir / "matrix/train/vocab.json")
        if vectors is None and (tv_dir / "l3ae-description-16384-vectors/vectors.npy").is_file():
            vectors = tv_dir / "l3ae-description-16384-vectors/vectors.npy"
        if sample_npz is None and (tv_dir / "sample.npz").is_file():
            sample_npz = tv_dir / "sample.npz"
        if descriptions is None and (tv_dir / "description-input-16384/tvtropes.json").is_file():
            descriptions = tv_dir / "description-input-16384/tvtropes.json"
        if panel_labels is None and (pdir / "idea-panel/labels.tsv").is_file():
            panel_labels = pdir / "idea-panel/labels.tsv"
        if panel_design is None and (pdir / "idea-panel/design.json").is_file():
            panel_design = pdir / "idea-panel/design.json"
        if train_matrix is None and (tv_dir / "matrix/train").is_dir():
            train_matrix = tv_dir / "matrix"

    return {
        "train_vocab": train_vocab,
        "vectors": vectors,
        "ids": ids_path,
        "sample_npz": sample_npz,
        "descriptions": descriptions,
        "idea_panel_labels": panel_labels,
        "idea_panel_design": panel_design,
        "train_matrix": train_matrix,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--protocol-dir", type=Path, default=None, help="v2 protocol-fix directory.")
    parser.add_argument("--bundle-dir", type=Path, default=None, help="v3 unpacked bundle directory.")
    parser.add_argument("--train-vocab", type=Path, default=None)
    parser.add_argument("--vectors", type=Path, default=None)
    parser.add_argument("--ids", type=Path, default=None)
    parser.add_argument("--sample-npz", type=Path, default=None)
    parser.add_argument("--descriptions", type=Path, default=None)
    parser.add_argument("--idea-panel-labels", type=Path, default=None)
    parser.add_argument("--idea-panel-design", type=Path, default=None)
    parser.add_argument("--train-matrix", type=Path, default=None)
    parser.add_argument("--prompts-path", type=Path, default=None)
    parser.add_argument("--limit-prompts", type=int, default=None)
    parser.add_argument("--bundles-per-prompt", type=int, default=8)
    parser.add_argument("--bundle-size", type=int, default=4)
    parser.add_argument("--csls-k", type=int, default=10)
    parser.add_argument("--support-penalty", type=float, default=0.03)
    parser.add_argument("--n-seed-tags", type=int, default=8)
    parser.add_argument(
        "--min-support", type=int, default=15, help="Skip tags with lower train support; 0 disables."
    )
    parser.add_argument(
        "--no-exclude-index-pages",
        dest="exclude_index_pages",
        action="store_false",
        help="Keep wiki index and admin pages.",
    )
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.min_support < 0:
        parser.error("--min-support must be nonnegative")

    prompts = load_phase1_prompts(args.prompts_path)
    if args.limit_prompts is not None:
        prompts = prompts[: args.limit_prompts]

    paths = _resolve_catalog_paths(args)
    if paths["train_vocab"] is None:
        parser.error("Could not resolve train_vocab.json; pass --protocol-dir, --bundle-dir, or --train-vocab")

    catalog = load_jepa_checkpoint(
        args.checkpoint.expanduser().resolve(),
        paths["train_vocab"].expanduser().resolve(),
        vectors_path=paths["vectors"].expanduser().resolve() if paths["vectors"] else None,
        ids_path=paths["ids"].expanduser().resolve() if paths["ids"] else None,
        sample_npz_path=paths["sample_npz"].expanduser().resolve() if paths["sample_npz"] else None,
        descriptions_path=paths["descriptions"].expanduser().resolve() if paths["descriptions"] else None,
        idea_panel_labels_path=(
            paths["idea_panel_labels"].expanduser().resolve() if paths["idea_panel_labels"] else None
        ),
        idea_panel_design_path=(
            paths["idea_panel_design"].expanduser().resolve() if paths["idea_panel_design"] else None
        ),
    )

    if paths["idea_panel_labels"]:
        print(f"Excluded {catalog.not_idea_mask.sum()} not-idea panel tags", file=sys.stderr)

    cooc_index: CooccurrenceIndex | None = None
    if paths["sample_npz"] is not None and paths["sample_npz"].is_file():
        cooc_index = CooccurrenceIndex.from_sample_npz(paths["sample_npz"], catalog.tag_to_index)
    elif paths["train_matrix"] is not None and paths["train_matrix"].is_dir():
        cooc_index = build_cooc_from_matrix(paths["train_matrix"], catalog)

    rows = export_bundles_for_catalog(
        prompts,
        catalog,
        out_path=args.out.expanduser().resolve(),
        cooc_index=cooc_index,
        bundles_per_prompt=args.bundles_per_prompt,
        bundle_size=args.bundle_size,
        csls_k=args.csls_k,
        support_penalty=args.support_penalty,
        n_seed_tags=args.n_seed_tags,
        seed=args.seed,
        min_support=args.min_support,
        exclude_index_pages=args.exclude_index_pages,
    )
    print(f"Exported {len(rows)} JEPA concept bundles for {len(prompts)} prompt(s) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
