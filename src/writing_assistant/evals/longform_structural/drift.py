"""Chapter-to-chapter voice & homogenization drift (+ optional LUAR hook)."""

from __future__ import annotations

import gzip
from typing import Any, Callable

import numpy as np

from writing_assistant.evals.cpu_diagnostics.io import StoryRecord
from writing_assistant.evals.cpu_diagnostics.metrics import (
    compute_elias_collapse,
    compute_scr_and_spread,
    compute_shaib_metrics,
    compute_surface_craft,
    encode_token_sequences,
    jaccard_bigram_sim_matrix,
    l2_normalize_rows,
    rougel_f1,
    tag_pos_documents,
    tfidf_cosine_matrix,
    tokenize_words,
)


def compute_luar_trajectory(
    texts: list[str],
    *,
    luar_embeddings: np.ndarray | None = None,
    luar_embedder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute optional LUAR authorship-embedding drift across chapters Ch.1 -> Ch.N."""
    emb: np.ndarray | None = None
    source = "none"
    if luar_embeddings is not None:
        emb = np.asarray(luar_embeddings, dtype=np.float32)
        source = "precomputed"
    elif luar_embedder is not None:
        emb = np.asarray(luar_embedder(texts), dtype=np.float32)
        source = "callable_hook"

    if emb is None:
        return {"available": False, "reason": "not_configured"}

    if emb.ndim != 2 or emb.shape[0] != len(texts):
        raise ValueError(
            f"LUAR embeddings must have shape ({len(texts)}, D), got {emb.shape}"
        )
    if not np.isfinite(emb).all() or not np.all(np.linalg.norm(emb, axis=1) > 0):
        raise ValueError("LUAR requires finite, nonzero chapter vectors")
    normed = l2_normalize_rows(emb)
    sim = np.clip(normed @ normed.T, -1.0, 1.0).astype(np.float64)
    np.fill_diagonal(sim, 1.0)
    n = len(texts)
    cos_to_ch1 = [float(sim[0, i]) for i in range(n)]
    adj_cos = [None if i == 0 else float(sim[i - 1, i]) for i in range(n)]
    triu_i, triu_j = np.triu_indices(n, k=1)
    pair_mean = float(np.mean(sim[triu_i, triu_j])) if triu_i.size else 1.0
    drift = float(cos_to_ch1[-1] - cos_to_ch1[1]) if n >= 3 else 0.0
    return {
        "available": True,
        "source": source,
        "embedding_dim": int(normed.shape[1]),
        "pairwise_cosine_mean": pair_mean,
        "cosine_to_ch1": cos_to_ch1,
        "adjacent_cosine": adj_cos,
        "drift_last_minus_ch2": drift,
    }


def compute_chapter_drift(
    chapters: list[dict[str, Any]],
    *,
    luar_embeddings: np.ndarray | None = None,
    luar_embedder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run `cpu_diagnostics` per chapter (Ch.1 -> Ch.N) + chapter-vs-chapter drift.

    Tags all chapters with spaCy ONCE and reuses the POS tags across manuscript-wide
    and per-chapter Shaib metrics.
    """
    texts = [str(c["text"]) for c in chapters]
    n = len(texts)
    if n == 0:
        return {"n_chapters": 0, "per_chapter": [], "drift_summary": {}, "luar": {"available": False}}

    # Single spaCy POS-tagging pass for both manuscript-wide and per-chapter Shaib metrics
    pos_seqs, tok_texts = tag_pos_documents(texts)

    # Manuscript-wide cpu_diagnostics
    manuscript_shaib = compute_shaib_metrics(
        texts, min_template_count=2, pretagged=(pos_seqs, tok_texts)
    )
    manuscript_elias = compute_elias_collapse(texts)
    manuscript_scr = compute_scr_and_spread(texts)
    cross_ch_rates = manuscript_shaib["cross_doc_templates_per_token_by_doc"]
    top_shared_templates = [
        {
            "chapter_count": row["doc_count"],
            "count": row["count"],
            "pos_pattern": row["pos_pattern"],
            "examples": row["examples"],
        }
        for row in manuscript_shaib["top_shared_templates"]
    ]

    # Chapter-vs-chapter similarity matrices
    tfidf_sim = tfidf_cosine_matrix(texts)
    jaccard_sim = jaccard_bigram_sim_matrix(texts)
    int_docs = encode_token_sequences([tokenize_words(t) for t in texts])

    per_chapter: list[dict[str, Any]] = []
    cum_chunks: list[str] = []

    for idx, ch in enumerate(chapters):
        txt = texts[idx]
        cum_chunks.append(txt)
        cum_bytes = "\n\n".join(cum_chunks).encode("utf-8")
        cum_cr = (
            len(cum_bytes) / max(1, len(gzip.compress(cum_bytes, compresslevel=9)))
            if cum_bytes
            else 1.0
        )

        ch_shaib = compute_shaib_metrics(
            [txt],
            min_template_count=2,
            pretagged=([pos_seqs[idx]], [tok_texts[idx]]),
        )
        ch_elias = compute_elias_collapse([txt])
        ch_surface = compute_surface_craft(
            [
                StoryRecord(
                    pair_key=f"ch_{ch['chapter_num']:03d}",
                    prompt_id=f"ch_{ch['chapter_num']:03d}",
                    text=txt,
                    text_field="text",
                )
            ]
        )

        cos_ch1 = float(tfidf_sim[0, idx])
        adj_cos = None if idx == 0 else float(tfidf_sim[idx - 1, idx])
        jac_ch1 = float(jaccard_sim[0, idx])
        adj_jac = None if idx == 0 else float(jaccard_sim[idx - 1, idx])
        rougel_ch1 = 1.0 if idx == 0 else float(rougel_f1(int_docs[0], int_docs[idx]))
        adj_rougel = None if idx == 0 else float(rougel_f1(int_docs[idx - 1], int_docs[idx]))

        per_chapter.append(
            {
                "chapter_num": int(ch["chapter_num"]),
                "pov_character": ch["pov_character"],
                "word_count": int(len(txt.split())),
                "shaib_template_rate": float(ch_shaib["template_rate"]),
                "shaib_templates_per_token": float(ch_shaib["templates_per_token"]),
                "cross_chapter_templates_per_token": float(cross_ch_rates[idx]),
                "compression_ratio_gzip": float(ch_shaib["compression_ratio_gzip"]),
                "cumulative_compression_ratio_gzip": float(cum_cr),
                "ngram_diversity_score": float(ch_shaib["ngram_diversity_score"]),
                "distinct_1": float(ch_shaib["distinct_1"]),
                "distinct_2": float(ch_shaib["distinct_2"]),
                "distinct_3": float(ch_shaib["distinct_3"]),
                "distinct_4": float(ch_shaib["distinct_4"]),
                "elias_total_hits": int(ch_elias["total_hits"]),
                "elias_rate_per_1k_words": float(ch_elias["rate_per_1k_words"]),
                "elias_ppm": float(ch_elias["ppm"]),
                "not_but_strict_per_1k_words": float(ch_surface["not_but_strict_per_1k_words"]),
                "markdown_heading_count": int(ch_surface["markdown_heading_count"]),
                "cosine_to_ch1": cos_ch1,
                "adjacent_cosine": adj_cos,
                "jaccard_bigram_to_ch1": jac_ch1,
                "adjacent_jaccard_bigram": adj_jac,
                "rougel_to_ch1": rougel_ch1,
                "adjacent_rougel": adj_rougel,
            }
        )

    luar_res = compute_luar_trajectory(
        texts, luar_embeddings=luar_embeddings, luar_embedder=luar_embedder
    )
    if luar_res.get("available"):
        for idx, row in enumerate(per_chapter):
            row["luar_cosine_to_ch1"] = luar_res["cosine_to_ch1"][idx]
            row["luar_adjacent_cosine"] = luar_res["adjacent_cosine"][idx]

    def _delta(key: str) -> float:
        return float(per_chapter[-1][key] - per_chapter[0][key]) if n >= 2 else 0.0

    def _half_delta(key: str) -> float:
        if n < 2:
            return 0.0
        mid = n // 2
        early = [float(r[key]) for r in per_chapter[:mid]]
        late = [float(r[key]) for r in per_chapter[mid:]]
        return float(np.mean(late) - np.mean(early))

    adj_cos_vals = [float(r["adjacent_cosine"]) for r in per_chapter if r["adjacent_cosine"] is not None]
    adj_rl_vals = [float(r["adjacent_rougel"]) for r in per_chapter if r["adjacent_rougel"] is not None]

    drift_summary = {
        "shaib_templates_per_token_delta_last_minus_first": _delta("shaib_templates_per_token"),
        "shaib_templates_per_token_delta_late_minus_early": _half_delta("shaib_templates_per_token"),
        "cross_chapter_templates_per_token_delta_last_minus_first": _delta(
            "cross_chapter_templates_per_token"
        ),
        "compression_ratio_gzip_delta_last_minus_first": _delta("compression_ratio_gzip"),
        "cumulative_compression_ratio_gzip_final": float(
            per_chapter[-1]["cumulative_compression_ratio_gzip"]
        ),
        "ngram_diversity_delta_last_minus_first": _delta("ngram_diversity_score"),
        "elias_rate_per_1k_delta_last_minus_first": _delta("elias_rate_per_1k_words"),
        "not_but_strict_per_1k_delta_last_minus_first": _delta("not_but_strict_per_1k_words"),
        "cosine_to_ch1_last": float(per_chapter[-1]["cosine_to_ch1"]),
        "cosine_to_ch1_drift_last_minus_ch2": (
            float(per_chapter[-1]["cosine_to_ch1"] - per_chapter[1]["cosine_to_ch1"])
            if n >= 3
            else 0.0
        ),
        "adjacent_cosine_mean": float(np.mean(adj_cos_vals)) if adj_cos_vals else 1.0,
        "adjacent_rougel_mean": float(np.mean(adj_rl_vals)) if adj_rl_vals else 1.0,
    }

    return {
        "n_chapters": n,
        "total_words": int(sum(r["word_count"] for r in per_chapter)),
        "manuscript_shaib": manuscript_shaib,
        "manuscript_elias": manuscript_elias,
        "manuscript_scr": manuscript_scr,
        "top_shared_cross_chapter_templates": top_shared_templates,
        "per_chapter": per_chapter,
        "drift_summary": drift_summary,
        "luar": luar_res,
    }
