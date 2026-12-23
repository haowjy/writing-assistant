"""Tests for Part A CPU anti-slop & homogenization diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from writing_assistant.evals.cpu_diagnostics.io import load_embeddings, load_jsonl_corpus
from writing_assistant.evals.cpu_diagnostics.metrics import (
    ELIAS_CORE_TOKENS,
    compare_corpora,
    compute_aistoryhub_cliches,
    compute_elias_collapse,
    compute_filter_and_emotion_rates,
    compute_lexical_alternation,
    compute_moral_ending_rate,
    compute_scr_and_spread,
    compute_shaib_metrics,
    compute_surface_craft,
)
from writing_assistant.evals.cpu_diagnostics.score_jsonl import main as cli_main


def test_shaib_metrics_detect_syntactic_and_lexical_collapse() -> None:
    collapsed = [
        "The quiet lantern hummed in the attic. The old watchman listened to the rain on the glass. "
        "The quiet lantern hummed in the hall. The old watchman listened to the wind on the roof."
        for _ in range(4)
    ]
    diverse = [
        "Three crates of salted herring slid across the wet pier while Marta argued with the harbormaster about berth fees.",
        "Whenever August turns dry, irrigation canals shrink until gravel bars divide the valley floor into shallow pools.",
        "Did anyone check whether the brass valve under Boiler Four actually shut after midnight? Nobody wrote it in the log.",
        "Crowded trams rattle past the tannery gates; inside, apprentice stitchers sort rawhide strips by thickness and grain.",
    ]

    res_col = compute_shaib_metrics(collapsed, pos_n=5, min_template_count=2)
    res_div = compute_shaib_metrics(diverse, pos_n=5, min_template_count=2)

    assert res_col["template_rate"] > res_div["template_rate"]
    assert res_col["templates_per_token"] > res_div["templates_per_token"]
    assert res_col["compression_ratio_gzip"] > res_div["compression_ratio_gzip"]
    assert res_col["homogenization_rougel"] > res_div["homogenization_rougel"]
    assert res_col["ngram_diversity_score"] < res_div["ngram_diversity_score"]
    assert len(res_col["top_repeated_templates"]) > 0


def test_elias_11_token_collapse_exact_counts() -> None:
    assert len(ELIAS_CORE_TOKENS) == 11
    stories = [
        "Elias walked past the lighthouse toward the clockmaker's shop while Mara waited.",
        "The quiet librarian spoke to the fisherman and the mayor near the pier.",
        "No collapse words appear anywhere inside this plain domestic story about apples.",
    ]
    res = compute_elias_collapse(stories)
    assert res["n_stories"] == 3
    assert res["stories_with_hit"] == 2
    assert pytest.approx(res["story_hit_rate"], abs=1e-6) == 2 / 3
    assert res["total_hits"] == 7
    triggered_names = {item["token"] for item in res["top_triggered_tokens"]}
    assert triggered_names == {"elias", "lighthouse", "clockmaker", "mara", "librarian", "fisherman", "mayor"}
    assert res["rate_per_1k_words"] > 0
    assert res["ppm"] == pytest.approx(res["rate_per_1k_words"] * 1000.0, rel=1e-6)


def test_scr_with_precomputed_embeddings_and_tfidf_fallback(tmp_path: Path) -> None:
    texts = [
        "Prompt A sample 0 about maritime trade and oak barrels.",
        "Prompt A sample 1 about maritime trade and oak barrels.",
        "Prompt B sample 0 about orbital mechanics and thruster burns.",
        "Prompt B sample 1 about pottery kilns and stoneware ash glaze.",
    ]
    prompt_ids = ["pA", "pA", "pB", "pB"]

    # Precomputed embeddings: pA samples identical (cos=1.0 -> 1 cluster), pB samples orthogonal (cos=0.0 -> 2 clusters)
    emb = np.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    npy_path = tmp_path / "jina.npy"
    np.save(npy_path, emb)
    loaded_npy = load_embeddings(npy_path, n_expected=4)
    assert loaded_npy.shape == (4, 3)

    npz_path = tmp_path / "jina.npz"
    np.savez(npz_path, embeddings=emb)
    loaded_npz = load_embeddings(npz_path, n_expected=4)
    assert np.allclose(loaded_npz, emb)

    res_emb = compute_scr_and_spread(texts, prompt_ids=prompt_ids, embeddings=loaded_npy, tau_default=0.85)
    assert res_emb["embedding_source"] == "precomputed"
    assert res_emb["n_multi_sample_prompts"] == 2
    assert res_emb["prompt_scr_at_default"] == pytest.approx(0.5)
    assert res_emb["within_prompt_cosine"]["mean"] == pytest.approx(0.5)
    assert res_emb["across_prompt_cosine_null"]["mean"] == pytest.approx(0.0)
    assert res_emb["within_minus_across_cosine_gap"] == pytest.approx(0.5)

    # TF-IDF/SVD CPU fallback
    res_fb = compute_scr_and_spread(texts, prompt_ids=prompt_ids, embeddings=None, tau_default=0.85)
    assert res_fb["embedding_source"] == "tfidf_svd_fallback"
    assert res_fb["vendi_score"] >= 1.0
    assert res_fb["jaccard_bigram_prompt_scr"] == pytest.approx(0.5)


def test_surface_craft_and_paired_cli_for_pilot_and_dev41(tmp_path: Path) -> None:
    # 1. Pilot JSONL format (`prose`, `prompt_id`, `sample_idx`)
    p_left = tmp_path / "before_generations.jsonl"
    p_right = tmp_path / "after_generations.jsonl"
    p_left.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "generation_key": "k1",
                        "prompt_id": "wp:1",
                        "sample_idx": 0,
                        "prose": "It was not anger, but quiet grief that kept him awake by the door.",
                    }
                ),
                json.dumps(
                    {
                        "generation_key": "k2",
                        "prompt_id": "wp:1",
                        "sample_idx": 1,
                        "prose": "She closed the ledger and poured cold tea into a chipped mug.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    p_right.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "generation_key": "k3",
                        "prompt_id": "wp:1",
                        "sample_idx": 0,
                        "prose": "## Chapter One\nIt was not pride, but stubborn habit. Elias looked out.",
                    }
                ),
                json.dumps(
                    {
                        "generation_key": "k4",
                        "prompt_id": "wp:1",
                        "sample_idx": 1,
                        "prose": "She folded the receipt twice and slipped it under the brass saucer.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    out_pilot = tmp_path / "out_pilot"
    rc = cli_main(
        [
            "--left",
            str(p_left),
            "--left-label",
            "before",
            "--right",
            str(p_right),
            "--right-label",
            "after",
            "--out-dir",
            str(out_pilot),
        ]
    )
    assert rc == 0
    rep = json.loads((out_pilot / "report.json").read_text(encoding="utf-8"))
    readme = (out_pilot / "README.md").read_text(encoding="utf-8")
    assert rep["pairing"]["n_paired"] == 2
    assert rep["left"]["schema"] == "pilot"
    assert rep["right"]["surface_craft"]["markdown_heading_count"] == 1
    assert rep["left"]["surface_craft"]["not_but_strict_count"] == 1
    assert rep["right"]["elias"]["stories_with_hit"] == 1
    assert rep["left"]["lexical_alternation"]["content_lag1_autocorr"]["n_valid"] == 2
    assert "lexical_content_lag1_autocorr" in rep["deltas_right_minus_left"]
    assert "What each metric measures (plain English)" in readme
    assert "content_lag1_autocorr" in readme

    # 2. dev41 JSONL format (`prose_excerpt` + `prose_words`, plus `prose_text` preference)
    d_left = tmp_path / "dev41_left.jsonl"
    d_right = tmp_path / "dev41_right.jsonl"
    d_left.write_text(
        json.dumps(
            {
                "task_id": "dev4-000/build_world",
                "model": "m-left",
                "prose_words": 800,
                "prose_excerpt": "Morning mist curled over the dockyard cranes as the bell rang.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    d_right.write_text(
        json.dumps(
            {
                "task_id": "dev4-000/build_world",
                "model": "m-right",
                "prose_words": 650,
                "prose_text": "Morning mist curled over the dockyard cranes while gulls wheeled above the slipway.",
                "prose_excerpt": "Morning mist curled.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    lc = load_jsonl_corpus(d_left)
    rc_corp = load_jsonl_corpus(d_right)
    assert lc.schema == "dev41" and lc.text_field == "prose_excerpt" and lc.is_excerpt is True
    assert rc_corp.schema == "dev41" and rc_corp.text_field == "prose_text" and rc_corp.is_excerpt is False

    cmp_res = compare_corpora(lc, rc_corp)
    assert cmp_res["pairing"]["n_paired"] == 1
    assert cmp_res["pairing"]["reported_prose_word_count_delta"]["delta_mean_right_minus_left"] == pytest.approx(-150.0)
    surf = compute_surface_craft(lc.records)
    assert surf["reported_prose_words"]["mean"] == pytest.approx(800.0)


def test_paired_scores_align_texts_and_embeddings_before_scoring(tmp_path):
    path = tmp_path / "rows.jsonl"
    a = {"prompt_id": "a", "prose": "Quiet morning."}
    b = {"prompt_id": "b", "prose": "Cold night."}
    extra = {"prompt_id": "x", "prose": "Elias."}
    path.write_text("\n".join(map(json.dumps, [extra, a, b])))
    left = load_jsonl_corpus(path)
    path.write_text("\n".join(map(json.dumps, [b, a])))
    right = load_jsonl_corpus(path)
    result = compare_corpora(
        left, right, left_embeddings=np.array([[0, 1], [1, 0], [1, 0]]),
        right_embeddings=np.array([[1, 0], [1, 0]]),
    )
    assert result["pairing"]["left_only_count"] == 1
    assert result["deltas_right_minus_left"]["elias_story_hit_rate"] == 0
    assert result["deltas_right_minus_left"]["scr_pairwise_cosine_mean"] == 0


def test_custom_prompt_scr_threshold_and_negative_cosines():
    result = compute_scr_and_spread(
        ["first", "second"], ["p", "p"], np.array([[1, 0], [-1, 0]]), tau_default=0.825
    )
    assert result["prompt_scr_at_default"] == 0
    assert result["vendi_score"] == pytest.approx(1)


def test_skip_empty_flag_skips_blank_advice_rows(tmp_path: Path) -> None:
    left = tmp_path / "left.jsonl"
    right = tmp_path / "right.jsonl"
    rows_l = [
        {"task_id": "dev4-001/scene", "prose_text": "Rain tapped on the tin roof all afternoon."},
        {"task_id": "dev4-002/proposed-2", "prose_text": ""},
    ]
    rows_r = [
        {"task_id": "dev4-001/scene", "prose_text": "Cold rain drummed against the shutters."},
        {"task_id": "dev4-002/proposed-2", "prose_text": "   "},
    ]
    left.write_text("\n".join(map(json.dumps, rows_l)) + "\n", encoding="utf-8")
    right.write_text("\n".join(map(json.dumps, rows_r)) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Missing or empty"):
        load_jsonl_corpus(left)

    loaded = load_jsonl_corpus(left, skip_empty=True)
    assert len(loaded.records) == 1
    assert loaded.skipped_empty_count == 1

    out_dir = tmp_path / "out_skip"
    rc = cli_main(["--left", str(left), "--right", str(right), "--skip-empty", "--out-dir", str(out_dir)])
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert rep["pairing"]["n_paired"] == 1


def test_aistoryhub_cliches_filter_emotions_and_moral_endings() -> None:
    texts = [
        (
            "Marcus Chen paused. Elara spoke in a voice barely above a whisper. "
            "He felt a sudden rush of grief and saw her hand shake. "
            "Sometimes, grief is the price of staying."
        ),
        (
            "She boiled water on the tin stove and stacked three plates beside the sink. "
            "A reed bent outside the window near the brick lane."
        ),
    ]

    ai = compute_aistoryhub_cliches(texts)
    assert ai["corpus_entry_count"] == 758
    assert ai["matchable_names_count"] == 86
    # Longest-first alternation matches "Marcus Chen" as one hit (not separate "Marcus" + "Chen"),
    # and case-sensitive name matching ignores lowercase "reed".
    hit_terms = {row["term"] for row in ai["top_triggered_terms"]}
    assert "Marcus Chen" in hit_terms
    assert "Elara" in hit_terms
    assert "voice barely above a whisper" in hit_terms
    assert "Reed" not in hit_terms
    assert ai["names_and_personas"]["total_hits"] == 2
    assert ai["red_confidence"]["stories_with_hit"] == 1
    assert ai["fiction_phrases"]["stories_with_hit"] == 1

    fe = compute_filter_and_emotion_rates(texts)
    assert fe["filter_verbs_perception"]["total_hits"] == 2  # felt, saw
    assert fe["named_emotions"]["total_hits"] == 2  # grief x2

    mo = compute_moral_ending_rate(texts)
    assert mo["stories_with_hit"] == 1
    assert mo["story_hit_rate"] == pytest.approx(0.5)
    assert mo["pattern_counts"]["opening_gnomic"] == 1
    assert mo["pattern_counts"]["lesson_or_reminder"] == 1


def test_lexical_alternation_separates_alternating_vs_clustered_and_handles_degenerate() -> None:
    alternating = [
        "The dog in the yard by a tree on the hill with a bell.",
    ]
    clustered = [
        "Cold iron gates groaned loudly while three silver hounds barked fiercely; "
        "she and he were in it for the sake of them, yet she would not go.",
    ]
    res_alt = compute_lexical_alternation(alternating)
    res_clu = compute_lexical_alternation(clustered)

    # Alternating function/content tokens -> negative lag-1 autocorr; clustered runs -> higher/positive.
    assert res_alt["content_lag1_autocorr"]["mean"] < -0.5
    assert res_clu["content_lag1_autocorr"]["mean"] > res_alt["content_lag1_autocorr"]["mean"]

    for key in ("content_lag1_autocorr", "wordlen_lag1_autocorr", "negzipf_lag1_autocorr"):
        assert -1.0 <= res_clu[key]["mean"] <= 1.0
    assert res_alt["clause_final_negzipf_cv"]["n_valid"] == 0
    assert res_clu["clause_final_negzipf_cv"]["n_valid"] == 1

    rich_clauses = [
        "Rain hammered the roof, cold and relentless. Wait\u2026 (a dark room). "
        '"Go!" she cried, gripping the brass latch tightly.',
    ]
    res_rich = compute_lexical_alternation(rich_clauses)
    assert res_rich["clause_final_negzipf_cv"]["n_valid"] == 1
    assert res_rich["clause_final_negzipf_cv"]["mean"] >= 0.0

    # Empty, too-short, and all-OOV passages must not crash or emit NaN, and stay excluded from means.
    degenerate = compute_lexical_alternation(["", "Hi.", "Xylar, Vorak, Zenth."])
    assert degenerate["n_stories"] == 3
    assert degenerate["negzipf_lag1_autocorr"]["n_valid"] == 0
    assert degenerate["negzipf_lag1_autocorr"]["mean"] is None
