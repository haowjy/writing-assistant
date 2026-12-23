"""Deterministic midpoint synthesis evaluation gates for the Stage B JEPA decoder.

Pure NumPy / Python implementation (no torch, no evals imports) so the same 4 gates
run identically inside the Colab notebook and offline on CPU:

1. Gate 1 — Not Parroting: flags near-copies or one-sided restatements of A or B.
2. Gate 2 — Not Snapping: measures how often decoded midpoints collapse to an existing
   catalog tag label or near-duplicate description instead of explaining an unnamed bridge.
3. Gate 3 — Not Mush: deterministic length, lexical diversity, banned vague-filler, and
   balanced dual-side semantic engagement checks, plus an optional LLM-judge rubric prompt.
4. Gate 4 — Held-Out Bridge Check: measures cosine similarity and recall@k against a
   known held-out bridge concept C relative to catalog distractors.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Mapping, Sequence

import numpy as np

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])")
_WS_RE = re.compile(r"\s+")

VAGUE_FILLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "blend_of_both",
        re.compile(
            r"\b(?:a\s+)?(?:blend|mix|mixture|combination|fusion|mashup|amalgamation)\s+"
            r"of\s+(?:both|the\s+two)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "combines_both_themes",
        re.compile(
            r"\b(?:combines?|blends?|merges?|mixes?|fuses?)\s+(?:elements\s+of\s+)?"
            r"(?:both|the\s+two)\s+(?:themes?|concepts?|tropes?|ideas?|elements?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "similar_to_both",
        re.compile(r"\bsimilar\s+to\s+both\b", re.IGNORECASE),
    ),
    (
        "shares_traits_with_both",
        re.compile(
            r"\bshares?\s+(?:elements|traits|themes|characteristics|qualities)\s+"
            r"(?:with|of)\s+both\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_general_concept",
        re.compile(
            r"\b(?:a\s+)?(?:general|broad|various|diverse)\s+"
            r"(?:narrative|story|thematic)\s+(?:concept|theme|element|idea)s?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "involves_both_ideas",
        re.compile(
            r"\b(?:this\s+)?(?:concept|trope|theme)\s+(?:involves?|is\s+about)\s+"
            r"(?:both|two)\s+(?:ideas?|concepts?|themes?|tropes?)\b",
            re.IGNORECASE,
        ),
    ),
)

MIDPOINT_MUSH_RUBRIC_PROMPT = """You are evaluating a decoded midpoint narrative concept synthesized between two source concepts.

Source Concept A ({tag_a}):
{desc_a}

Source Concept B ({tag_b}):
{desc_b}

Decoded Midpoint Explanation:
{decoded_text}

Score the decoded explanation on a 0-2 scale for each criterion and return strict JSON:
1. concrete_mechanism (0=vague filler/mush, 1=partially concrete, 2=names a specific dramatic or structural mechanism)
2. dual_synthesis (0=copies only one side or neither, 1=mentions both loosely, 2=genuinely fuses both A and B into a bridge concept)
3. non_snapping (0=just names an existing generic trope, 1=borderline, 2=describes a distinct bridge idea)

Return JSON with keys: "concrete_mechanism", "dual_synthesis", "non_snapping", "pass" (bool: all >= 1 and sum >= 4), "rationale" (1-2 sentences)."""


@dataclass(frozen=True)
class MidpointPair:
    """A midpoint query between two concepts with optional held-out bridge ground truth."""

    tag_a: str
    tag_b: str
    desc_a: str
    desc_b: str
    z_a: np.ndarray
    z_b: np.ndarray
    q_mid: np.ndarray
    bridge_tag: str | None = None
    bridge_desc: str | None = None


@dataclass(frozen=True)
class MidpointEvalThresholds:
    """Heuristics, not calibrated quality cutoffs. Similarities are text-space cosines.
    Bridge similarity is a fallback only when no valid distractor exists."""

    # Gate 1: Not Parroting
    parrot_sim_threshold: float = 0.88
    parrot_rouge_threshold: float = 0.60
    imbalance_threshold: float = 0.25
    # Gate 2: Not Snapping
    snap_sim_threshold: float = 0.88
    snap_rouge_threshold: float = 0.75
    # Gate 3: Not Mush
    min_words: int = 8
    max_words: int = 80
    min_unique_token_ratio: float = 0.45
    min_dual_sim: float = 0.25
    # Gate 4: Held-Out Bridge Check
    bridge_recall_k: int = 5
    bridge_sim_threshold: float = 0.45


def _l2_normalize_1d(vec: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= eps:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32, copy=False)


def _l2_normalize_2d(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return arr.copy()
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe = np.where(norms > eps, norms, 1.0)
    out = np.where(norms > eps, arr / safe, 0.0)
    return out.astype(np.float32, copy=False)


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = _l2_normalize_1d(a)
    nb = _l2_normalize_1d(b)
    if not np.any(na) or not np.any(nb):
        return 0.0
    return float(np.clip(np.dot(na, nb), -1.0, 1.0))


def normalize_text(text: str) -> str:
    """Lowercase and collapse non-alphanumeric runs to single spaces."""
    return _NON_ALNUM_RE.sub(" ", text.casefold()).strip()


def tokenize_words(text: str) -> list[str]:
    """Tokenize text into normalized lowercase word tokens."""
    norm = normalize_text(text)
    return norm.split() if norm else []


def normalize_tag_label(tag_or_term: str) -> str:
    """Normalize a tag ID or display term (stripping source/namespace prefixes and splitting CamelCase)."""
    raw = str(tag_or_term).strip()
    if ":" in raw:
        raw = raw.split(":", 1)[1]
    if "/" in raw:
        raw = raw.rsplit("/", 1)[-1]
    spaced = _CAMEL_BOUNDARY_RE.sub(r"\1 \2", raw)
    return normalize_text(spaced)


def rouge_l_f1(candidate: str, reference: str) -> float:
    """Token-level ROUGE-L F1 score in [0.0, 1.0] via O(min(m, n)) DP."""
    cand = tokenize_words(candidate)
    ref = tokenize_words(reference)
    if not cand or not ref:
        return 0.0
    if len(cand) < len(ref):
        short, long_ = cand, ref
    else:
        short, long_ = ref, cand

    prev = [0] * (len(short) + 1)
    for tok in long_:
        curr = [0] * (len(short) + 1)
        for j, s_tok in enumerate(short, start=1):
            if tok == s_tok:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr

    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    precision = lcs / len(cand)
    recall = lcs / len(ref)
    return float(2.0 * precision * recall / (precision + recall))


def format_mush_rubric_prompt(pair: MidpointPair, decoded_text: str) -> str:
    """Render the structured LLM-judge rubric prompt for optional Gate 3 verification."""
    return MIDPOINT_MUSH_RUBRIC_PROMPT.format(
        tag_a=pair.tag_a,
        desc_a=pair.desc_a,
        tag_b=pair.tag_b,
        desc_b=pair.desc_b,
        decoded_text=decoded_text.strip(),
    )


def evaluate_not_parroting(
    decoded_text: str,
    decoded_embedding: np.ndarray,
    desc_a: str,
    desc_b: str,
    emb_a: np.ndarray,
    emb_b: np.ndarray,
    *,
    thresholds: MidpointEvalThresholds = MidpointEvalThresholds(),
) -> dict[str, Any]:
    """Gate 1: flag near-copies or one-sided restatements of source concept A or B."""
    sim_a = _cosine_sim(decoded_embedding, emb_a)
    sim_b = _cosine_sim(decoded_embedding, emb_b)
    max_side_sim = max(sim_a, sim_b)
    imbalance = abs(sim_a - sim_b)

    rouge_a = rouge_l_f1(decoded_text, desc_a)
    rouge_b = rouge_l_f1(decoded_text, desc_b)
    max_side_rouge = max(rouge_a, rouge_b)

    reasons: list[str] = []
    if max_side_sim > thresholds.parrot_sim_threshold:
        reasons.append("high_side_sim")
    if max_side_rouge > thresholds.parrot_rouge_threshold:
        reasons.append("high_side_rouge")
    if imbalance > thresholds.imbalance_threshold:
        reasons.append("one_sided_imbalance")

    is_parroting = bool(reasons)
    return {
        "passed": not is_parroting,
        "is_parroting": is_parroting,
        "reasons": reasons,
        "sim_a": sim_a,
        "sim_b": sim_b,
        "max_side_sim": max_side_sim,
        "imbalance": imbalance,
        "rouge_a": rouge_a,
        "rouge_b": rouge_b,
        "max_side_rouge": max_side_rouge,
    }


def evaluate_not_snapping(
    decoded_text: str,
    decoded_embedding: np.ndarray,
    catalog_tag_ids: Sequence[str],
    catalog_embeddings: np.ndarray,
    *,
    catalog_terms: Sequence[str] | None = None,
    catalog_descriptions: Mapping[str, str] | None = None,
    normalized_catalog_labels: set[str] | None = None,
    thresholds: MidpointEvalThresholds = MidpointEvalThresholds(),
) -> dict[str, Any]:
    """Gate 2: check whether decoded output snaps to an existing catalog tag or description."""
    sims = _catalog_scores(_l2_normalize_2d(catalog_embeddings), _l2_normalize_1d(decoded_embedding))
    if len(catalog_tag_ids) != len(sims):
        raise ValueError("Expected one catalog embedding per tag")
    if normalized_catalog_labels is None:
        normalized_catalog_labels = _build_normalized_label_set(catalog_tag_ids, catalog_terms)
    if not np.any(decoded_embedding):
        sims[:] = -np.inf
    return _snap(decoded_text, sims, catalog_tag_ids, catalog_terms, catalog_descriptions,
                 normalized_catalog_labels, thresholds)


def _catalog_scores(catalog, query):
    if not len(catalog):
        return np.full(len(catalog), -np.inf)
    scores = catalog @ query
    scores[~np.any(catalog, axis=1)] = -np.inf
    return scores


def _snap(decoded_text, sims, catalog_tag_ids, catalog_terms, catalog_descriptions,
          normalized_catalog_labels, thresholds):
    nn_tag: str | None = None
    nn_term: str | None = None
    nn_sim = 0.0
    nn_desc_rouge = 0.0

    if np.isfinite(sims).any():
        nn_idx = int(np.argmax(sims))  # Catalog order breaks ties.
        nn_tag = str(catalog_tag_ids[nn_idx])
        nn_term = str(catalog_terms[nn_idx]) if catalog_terms is not None else nn_tag
        nn_sim = float(sims[nn_idx])
        if catalog_descriptions is not None and nn_tag in catalog_descriptions:
            nn_desc_rouge = rouge_l_f1(decoded_text, catalog_descriptions[nn_tag])

    norm_y = normalize_text(decoded_text)
    head_prefix = normalize_text(decoded_text.split(":", 1)[0]) if ":" in decoded_text else ""
    word_count = len(norm_y.split()) if norm_y else 0
    exact_label_match = bool(
        (norm_y and norm_y in normalized_catalog_labels)
        or (head_prefix and word_count <= 6 and head_prefix in normalized_catalog_labels)
    )

    reasons: list[str] = []
    if nn_sim >= thresholds.snap_sim_threshold:
        reasons.append("catalog_nn_sim")
    if exact_label_match:
        reasons.append("exact_catalog_label")
    if nn_desc_rouge >= thresholds.snap_rouge_threshold:
        reasons.append("catalog_desc_copy")

    snapped = bool(reasons)
    return {
        "passed": not snapped,
        "snapped": snapped,
        "reasons": reasons,
        "nn_tag": nn_tag,
        "nn_term": nn_term,
        "nn_sim": nn_sim,
        "nn_desc_rouge": nn_desc_rouge,
        "exact_label_match": exact_label_match,
    }


def evaluate_not_mush(
    decoded_text: str,
    sim_a: float,
    sim_b: float,
    *,
    thresholds: MidpointEvalThresholds = MidpointEvalThresholds(),
) -> dict[str, Any]:
    """Gate 3: deterministic length, lexical diversity, vague-filler, and dual-side checks."""
    tokens = tokenize_words(decoded_text)
    word_count = len(tokens)
    unique_ratio = (len(set(tokens)) / word_count) if word_count > 0 else 0.0
    min_dual_sim = min(float(sim_a), float(sim_b))

    matched_fillers = [
        name for name, pat in VAGUE_FILLER_PATTERNS if pat.search(decoded_text) is not None
    ]

    reasons: list[str] = []
    if word_count == 0:
        reasons.append("empty")
    elif word_count < thresholds.min_words:
        reasons.append("too_short")
    elif word_count > thresholds.max_words:
        reasons.append("too_long")

    if word_count > 0 and unique_ratio < thresholds.min_unique_token_ratio:
        reasons.append("low_lexical_diversity")
    if matched_fillers:
        reasons.append("vague_filler_template")
    if min_dual_sim < thresholds.min_dual_sim:
        reasons.append("weak_dual_engagement")

    is_mush = bool(reasons)
    return {
        "passed": not is_mush,
        "is_mush": is_mush,
        "reasons": reasons,
        "word_count": word_count,
        "unique_token_ratio": unique_ratio,
        "matched_fillers": matched_fillers,
        "min_dual_sim": min_dual_sim,
    }


def evaluate_bridge_check(
    decoded_text: str,
    decoded_embedding: np.ndarray,
    bridge_embedding: np.ndarray,
    *,
    distractor_embeddings: np.ndarray | None = None,
    bridge_desc: str | None = None,
    recall_ks: Sequence[int] = (1, 5, 10),
    thresholds: MidpointEvalThresholds = MidpointEvalThresholds(),
) -> dict[str, Any]:
    """Gate 4: measure similarity and retrieval rank of a held-out bridge concept C."""
    e_y = _l2_normalize_1d(decoded_embedding)
    e_c = _l2_normalize_1d(bridge_embedding)
    scores = np.empty(0)
    if distractor_embeddings is not None and len(distractor_embeddings):
        scores = _catalog_scores(_l2_normalize_2d(distractor_embeddings), e_y)
    return _bridge(decoded_text, e_y, e_c, scores, bridge_desc, recall_ks, thresholds)


def _bridge(decoded_text, e_y, e_c, scores, bridge_desc, recall_ks, thresholds):
    bridge_cos = _cosine_sim(e_y, e_c)
    bridge_rouge = rouge_l_f1(decoded_text, bridge_desc) if bridge_desc else None

    ks_sorted = sorted({int(k) for k in recall_ks if int(k) > 0})
    if thresholds.bridge_recall_k not in ks_sorted:
        ks_sorted = sorted(set(ks_sorted) | {int(thresholds.bridge_recall_k)})

    scores = scores[np.isfinite(scores)]
    pool_size = len(scores) + 1
    valid = bool(decoded_text.strip() and np.any(e_y) and np.any(e_c))
    # Conservative ranking: ties (including float32 rounding) count against C.
    rank = 1 + int(np.sum(scores >= bridge_cos - 1e-6)) if valid else None
    if not len(scores):
        valid = valid and bridge_cos >= thresholds.bridge_sim_threshold
        rank = 1 if valid else None
    recall_at_k = {str(k): bool(valid and rank <= k) for k in ks_sorted}
    passed = recall_at_k[str(thresholds.bridge_recall_k)]
    mrr = 1.0 / rank if valid else 0.0

    return {
        "passed": passed,
        "bridge_cos": bridge_cos,
        "bridge_rank": rank,
        "pool_size": pool_size,
        "bridge_mrr": mrr,
        "recall_at_k": recall_at_k,
        "bridge_rouge_l": bridge_rouge,
    }


def _build_normalized_label_set(
    catalog_tag_ids: Sequence[str],
    catalog_terms: Sequence[str] | None = None,
) -> set[str]:
    labels: set[str] = set()
    for tag in catalog_tag_ids:
        labels.add(normalize_text(tag))
        labels.add(normalize_text(tag.rsplit("/", 1)[-1]))
        norm = normalize_tag_label(tag)
        if norm:
            labels.add(norm)
    if catalog_terms is not None:
        for term in catalog_terms:
            norm = normalize_text(str(term))
            if norm:
                labels.add(norm)
    return labels


def evaluate_midpoint_decodings(
    pairs: Sequence[MidpointPair],
    decoded_texts: Sequence[str],
    decoded_embeddings: np.ndarray,
    *,
    catalog_tag_ids: Sequence[str],
    catalog_embeddings: np.ndarray,
    catalog_terms: Sequence[str] | None = None,
    catalog_descriptions: Mapping[str, str] | None = None,
    side_embeddings: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    bridge_embeddings: Sequence[np.ndarray | None] | None = None,
    thresholds: MidpointEvalThresholds = MidpointEvalThresholds(),
    recall_ks: Sequence[int] = (1, 5, 10),
) -> dict[str, Any]:
    """Run all 4 midpoint synthesis gates across a batch of decoded midpoint explanations."""
    n = len(pairs)
    dec_emb = _l2_normalize_2d(decoded_embeddings)
    if len(dec_emb) != n:
        raise ValueError("Expected one decoded embedding per pair")
    if len(decoded_texts) != n:
        raise ValueError(f"Expected {n} decoded_texts, got {len(decoded_texts)}")
    if side_embeddings is not None and len(side_embeddings) != n:
        raise ValueError(f"Expected {n} side_embeddings, got {len(side_embeddings)}")
    if bridge_embeddings is not None and len(bridge_embeddings) != n:
        raise ValueError(f"Expected {n} bridge_embeddings, got {len(bridge_embeddings)}")

    cat_emb = _l2_normalize_2d(catalog_embeddings)
    if len(cat_emb) != len(catalog_tag_ids):
        raise ValueError("Expected one catalog embedding per tag")
    tag_to_cat_idx = {str(tag): i for i, tag in enumerate(catalog_tag_ids)}
    norm_labels = _build_normalized_label_set(catalog_tag_ids, catalog_terms)
    ks_sorted = sorted(set(int(k) for k in recall_ks if int(k) > 0) | {int(thresholds.bridge_recall_k)})

    examples: list[dict[str, Any]] = []
    g1_pass = 0
    g2_pass = 0
    g3_pass = 0
    g4_pass = 0
    all_pass = 0
    exact_label_hits = 0
    filler_hits = 0

    max_side_sims: list[float] = []
    max_side_rouges: list[float] = []
    imbalances: list[float] = []
    nn_sims: list[float] = []
    word_counts: list[int] = []
    min_dual_sims: list[float] = []

    bridge_cos_list: list[float] = []
    bridge_mrr_list: list[float] = []
    bridge_recall_hits: dict[str, int] = {str(k): 0 for k in ks_sorted}

    for i, pair in enumerate(pairs):
        y_text = str(decoded_texts[i])
        e_y = dec_emb[i]
        if side_embeddings is not None:
            e_a, e_b = side_embeddings[i]
        else:
            e_a, e_b = pair.z_a, pair.z_b

        g1 = evaluate_not_parroting(
            y_text,
            e_y,
            pair.desc_a,
            pair.desc_b,
            e_a,
            e_b,
            thresholds=thresholds,
        )
        # C is the held-out semantic target, not a distractor or a nearest-tag
        # snap. Naming any catalog label outright still counts as snapping.
        scores = _catalog_scores(cat_emb, e_y)
        if pair.bridge_tag in tag_to_cat_idx:
            scores[tag_to_cat_idx[pair.bridge_tag]] = -np.inf
        g2 = _snap(y_text, scores if np.any(e_y) else np.empty(0), catalog_tag_ids, catalog_terms, catalog_descriptions,
                   norm_labels, thresholds)
        g3 = evaluate_not_mush(
            y_text,
            g1["sim_a"],
            g1["sim_b"],
            thresholds=thresholds,
        )

        # Resolve bridge embedding if available
        e_bridge: np.ndarray | None = None
        if bridge_embeddings is not None and bridge_embeddings[i] is not None:
            e_bridge = bridge_embeddings[i]
        elif pair.bridge_tag is not None and pair.bridge_tag in tag_to_cat_idx:
            e_bridge = cat_emb[tag_to_cat_idx[pair.bridge_tag]]

        g4: dict[str, Any] | None = None
        if e_bridge is not None:
            for tag in (pair.tag_a, pair.tag_b):
                if tag in tag_to_cat_idx:
                    scores[tag_to_cat_idx[tag]] = -np.inf
            g4 = _bridge(y_text, e_y, e_bridge, scores, pair.bridge_desc, ks_sorted, thresholds)

        g1_pass += int(g1["passed"])
        g2_pass += int(g2["passed"])
        g3_pass += int(g3["passed"])
        exact_label_hits += int(g2["exact_label_match"])
        filler_hits += int(bool(g3["matched_fillers"]))

        max_side_sims.append(float(g1["max_side_sim"]))
        max_side_rouges.append(float(g1["max_side_rouge"]))
        imbalances.append(float(g1["imbalance"]))
        nn_sims.append(float(g2["nn_sim"]))
        word_counts.append(int(g3["word_count"]))
        min_dual_sims.append(float(g3["min_dual_sim"]))

        pair_all_passed = bool(g1["passed"] and g2["passed"] and g3["passed"])
        if g4 is not None:
            g4_pass += int(g4["passed"])
            bridge_cos_list.append(float(g4["bridge_cos"]))
            bridge_mrr_list.append(float(g4["bridge_mrr"]))
            for k_str, hit in g4["recall_at_k"].items():
                bridge_recall_hits[k_str] += int(bool(hit))
            pair_all_passed = pair_all_passed and bool(g4["passed"])
        all_pass += int(pair_all_passed)

        examples.append({
            "tag_a": pair.tag_a,
            "tag_b": pair.tag_b,
            "bridge_tag": pair.bridge_tag,
            "decoded_text": y_text,
            "gate1_not_parroting": g1,
            "gate2_not_snapping": g2,
            "gate3_not_mush": g3,
            "gate4_bridge_check": g4,
            "all_passed": pair_all_passed,
        })

    n_bridge = len(bridge_cos_list)
    denom = float(n) if n > 0 else 1.0
    b_denom = float(n_bridge) if n_bridge > 0 else 1.0

    return {
        "n_pairs": n,
        "thresholds": asdict(thresholds),
        "gates": {
            "gate1_not_parroting": {
                "pass_rate": g1_pass / denom if n else 0.0,
                "parrot_rate": (n - g1_pass) / denom if n else 0.0,
                "mean_max_side_sim": float(np.mean(max_side_sims)) if max_side_sims else 0.0,
                "mean_max_side_rouge": float(np.mean(max_side_rouges)) if max_side_rouges else 0.0,
                "mean_imbalance": float(np.mean(imbalances)) if imbalances else 0.0,
            },
            "gate2_not_snapping": {
                "pass_rate": g2_pass / denom if n else 0.0,
                "snap_rate": (n - g2_pass) / denom if n else 0.0,
                "exact_label_match_rate": exact_label_hits / denom if n else 0.0,
                "mean_nn_sim": float(np.mean(nn_sims)) if nn_sims else 0.0,
            },
            "gate3_not_mush": {
                "pass_rate": g3_pass / denom if n else 0.0,
                "mush_rate": (n - g3_pass) / denom if n else 0.0,
                "filler_rate": filler_hits / denom if n else 0.0,
                "mean_word_count": float(np.mean(word_counts)) if word_counts else 0.0,
                "mean_min_dual_sim": float(np.mean(min_dual_sims)) if min_dual_sims else 0.0,
            },
            "gate4_bridge_check": {
                "n_bridge_pairs": n_bridge,
                "pass_rate": g4_pass / b_denom if n_bridge else 0.0,
                "mean_bridge_cos": float(np.mean(bridge_cos_list)) if bridge_cos_list else 0.0,
                "mean_bridge_mrr": float(np.mean(bridge_mrr_list)) if bridge_mrr_list else 0.0,
                "bridge_recall_at_k": {
                    k_str: (hits / b_denom if n_bridge else 0.0)
                    for k_str, hits in bridge_recall_hits.items()
                },
            },
        },
        "all_gates_pass_rate": all_pass / denom if n else 0.0,
        "examples": examples,
    }


def _md_escape(text: str, max_chars: int = 120) -> str:
    cleaned = _WS_RE.sub(" ", text).strip().replace("|", "\\|")
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def format_midpoint_eval_markdown(
    summary: Mapping[str, Any],
    *,
    max_examples: int = 8,
) -> str:
    """Render a plain-English Markdown summary table and verbatim example table."""
    gates = summary["gates"]
    g1 = gates["gate1_not_parroting"]
    g2 = gates["gate2_not_snapping"]
    g3 = gates["gate3_not_mush"]
    g4 = gates["gate4_bridge_check"]
    n_pairs = int(summary["n_pairs"])
    rec_k = str(summary["thresholds"]["bridge_recall_k"])
    bridge_rk = g4["bridge_recall_at_k"].get(rec_k, 0.0)

    lines = [
        f"### Midpoint Synthesis Evaluation Gates ({n_pairs} held-out pairs)",
        "",
        "| Gate | Pass Rate | Primary Failure / Signal | Detail |",
        "|---|---:|---:|---|",
        (
            f"| 1. Not Parroting | {g1['pass_rate']:.1%} | parrot={g1['parrot_rate']:.1%} | "
            f"mean max-side cos={g1['mean_max_side_sim']:.3f}, ROUGE-L={g1['mean_max_side_rouge']:.3f}, "
            f"imbalance={g1['mean_imbalance']:.3f} |"
        ),
        (
            f"| 2. Not Snapping | {g2['pass_rate']:.1%} | snap={g2['snap_rate']:.1%} | "
            f"mean catalog NN cos={g2['mean_nn_sim']:.3f}, exact-label={g2['exact_label_match_rate']:.1%} |"
        ),
        (
            f"| 3. Not Mush | {g3['pass_rate']:.1%} | mush={g3['mush_rate']:.1%} | "
            f"filler={g3['filler_rate']:.1%}, mean words={g3['mean_word_count']:.1f}, "
            f"min-dual cos={g3['mean_min_dual_sim']:.3f} |"
        ),
        (
            f"| 4. Bridge Check ({g4['n_bridge_pairs']} pairs) | {g4['pass_rate']:.1%} | "
            f"R@{rec_k}={bridge_rk:.1%} | mean bridge cos={g4['mean_bridge_cos']:.3f}, "
            f"MRR={g4['mean_bridge_mrr']:.3f} |"
        ),
        f"| **All Gates Combined** | **{summary['all_gates_pass_rate']:.1%}** | — | Gates 1–3 (+ Gate 4 when bridge present) |",
    ]

    examples = summary.get("examples") or []
    if examples and max_examples > 0:
        lines.extend([
            "",
            "### Sample Midpoint Decodings",
            "",
            "| Pair (A + B) | Bridge C | Nearest Catalog Snap | Decoded Midpoint Explanation | Gates (1/2/3/4) |",
            "|---|---|---|---|---|",
        ])
        for ex in examples[:max_examples]:
            eg1 = ex["gate1_not_parroting"]
            eg2 = ex["gate2_not_snapping"]
            eg3 = ex["gate3_not_mush"]
            eg4 = ex["gate4_bridge_check"]
            snap_str = (
                f"{ex['gate2_not_snapping']['nn_term']} ({eg2['nn_sim']:.2f})"
                if eg2["nn_term"] is not None
                else "—"
            )
            bridge_str = str(ex["bridge_tag"]) if ex["bridge_tag"] else "—"
            verdict = "/".join([
                "P" if eg1["passed"] else "F",
                "P" if eg2["passed"] else "F",
                "P" if eg3["passed"] else "F",
                ("P" if eg4["passed"] else "F") if eg4 is not None else "-",
            ])
            lines.append(
                f"| {_md_escape(ex['tag_a'], 32)} + {_md_escape(ex['tag_b'], 32)} | "
                f"{_md_escape(bridge_str, 32)} | {_md_escape(snap_str, 36)} | "
                f"{_md_escape(ex['decoded_text'], 110)} | `{verdict}` |"
            )

    return "\n".join(lines) + "\n"
