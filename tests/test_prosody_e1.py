"""Unit tests for E1 acoustic/prosodic AI-fiction fingerprint (no audio deps required)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from writing_assistant.evals.prosody.e1_audio_prosody import (
    ACOUSTIC_FEATURES,
    ORTHO_FEATURES,
    TEXT_ALL_FEATURES,
    TEXT_ALT_FEATURES,
    benjamini_hochberg,
    burstiness,
    compute_acoustic_features,
    compute_confound_correlations,
    compute_paired_feature_stats,
    compute_residualized_acoustic_stats,
    count_words,
    extract_orthographic_features,
    normalize_typography,
    run_orthogonality_cv,
    split_sentences,
    tokenize_for_alignment,
    truncate_sentence_prefix,
)


def test_normalize_typography() -> None:
    raw = (
        "## Chapter One\n\n"
        "*No, God left a long time ago,* I thought—and then\u2026\n"
        "\u201cDon\u2019t look back,\u201d she whispered _softly_.\n"
        "A **bold** move--really."
    )
    norm = normalize_typography(raw)
    assert norm == (
        "Chapter One No, God left a long time ago, I thought - and then... "
        '"Don\'t look back," she whispered softly. A bold move - really.'
    )


def test_split_and_truncate_sentence_prefix() -> None:
    text = (
        'Dr. Vance opened the door. "Wait here," she said. '
        "The corridor stretched into darkness with flickering fluorescent lamps along the ceiling. "
        "Footsteps echoed from the stairwell far below, steady and unhurried."
    )
    sents = split_sentences(text)
    assert len(sents) == 4
    assert sents[0] == "Dr. Vance opened the door."
    assert sents[1] == '"Wait here," she said.'

    trunc = truncate_sentence_prefix(text, max_words=20, min_words=5)
    assert trunc.endswith(".")
    assert count_words(trunc) <= 20
    assert "Footsteps" not in trunc


def test_burstiness_formula() -> None:
    # Constant intervals: sigma = 0 -> B = -1.0
    assert burstiness([10.0, 10.0, 10.0, 10.0]) == pytest.approx(-1.0)
    # Single element -> 0.0
    assert burstiness([5.0]) == 0.0
    # Highly bursty: sigma > mu -> B > 0
    b_high = burstiness([1.0, 1.0, 1.0, 1.0, 40.0])
    assert b_high > 0.2
    # Exact check: values [2, 6] -> mu=4, sigma=2 -> B = (2-4)/(2+4) = -1/3
    assert burstiness([2.0, 6.0]) == pytest.approx(-1.0 / 3.0)


def test_tokenize_for_alignment() -> None:
    text = '"Don\'t touch the rush-light," Mara said in 1984. Café!'
    toks = tokenize_for_alignment(text)
    words = [w for w, _ in toks]
    cf = [c for _, c in toks]
    assert words == ["don't", "touch", "the", "rush", "light", "mara", "said", "in", "*", "cafe"]
    # 'light,' -> clause-final; '*.' (1984.) -> clause-final; 'cafe!' -> clause-final
    assert cf[4] is True
    assert cf[3] is False
    assert cf[8] is True
    assert cf[9] is True


def test_extract_orthographic_features() -> None:
    text = (
        '"Stop right there," Mara shouted. The rain hammered the slate roof, '
        "cold and relentless. She gripped the iron latch and waited."
    )
    feats = extract_orthographic_features(text)
    assert set(feats.keys()) == set(TEXT_ALL_FEATURES)
    assert len(ORTHO_FEATURES) == 11
    assert len(TEXT_ALT_FEATURES) == 4
    assert len(TEXT_ALL_FEATURES) == 15
    assert feats["word_count"] == 21.0
    assert feats["comma_per_100w"] == pytest.approx(2.0 / 0.21)
    assert 0.0 < feats["dialogue_quote_frac"] < 0.5
    assert feats["gzip_ratio"] > 0.0
    assert 0.5 < feats["distinct_2"] <= 1.0
    assert 0.3 < feats["content_word_frac"] < 0.9
    for key in ("content_lag1_autocorr", "wordlen_lag1_autocorr", "negzipf_lag1_autocorr"):
        assert -1.0 <= feats[key] <= 1.0
    # 5 clause-final words ('there,', 'shouted.', 'roof,', 'relentless.', 'waited.') -> positive CV
    assert feats["clause_final_negzipf_cv"] > 0.0

    short_feats = extract_orthographic_features("The rain fell. She waited.")
    assert short_feats["clause_final_negzipf_cv"] == 0.0


def test_compute_acoustic_features_synthetic() -> None:
    # 6 words with a 0.30s pause between word 2 and word 3
    intervals = [
        (0.10, 0.35, "the", False),
        (0.36, 0.70, "rain", False),
        (0.71, 1.05, "fell,", True),
        (1.35, 1.60, "and", False),
        (1.61, 1.95, "mara", False),
        (1.96, 2.35, "waited.", True),
    ]
    proms = np.array([0.2, 0.9, 1.5, 0.3, 1.0, 1.6])
    bounds = np.array([0.1, 0.2, 0.9, 0.1, 0.2, 1.0])
    raw_pitch = np.array([0.0, 150.0, 180.0, 210.0, 240.0, 195.0, 0.0])

    feats = compute_acoustic_features(intervals, proms, bounds, raw_pitch)
    assert set(feats.keys()) == set(ACOUSTIC_FEATURES)
    assert feats["prom_high_frac"] == pytest.approx(2.0 / 6.0)
    assert feats["clause_final_prom_mean"] == pytest.approx(1.55)
    assert feats["clause_final_minus_internal_prom"] > 0.5
    # One pause of 0.30s across 6 words -> 1 / 0.06 = 16.667 per 100w
    assert feats["pause_rate_per_100w"] == pytest.approx(100.0 / 6.0)
    assert feats["pause_dur_mean"] == pytest.approx(0.30)
    # Two breath units of length 3 each -> mean=3, burstiness=-1.0
    assert feats["breath_unit_len_mean"] == pytest.approx(3.0)
    assert feats["breath_unit_burstiness"] == pytest.approx(-1.0)
    assert feats["f0_semitone_iqr"] > 0.0
    assert math.isfinite(feats["prom_entropy_3way"])


def _make_synthetic_paired_rows(
    n: int = 80,
    *,
    ortho_signal: float = 0.6,
    text_alt_signal: float = 0.7,
    acoustic_signal: float = 1.0,
) -> list[dict]:
    rng = np.random.default_rng(123)
    rows = []
    for i in range(n):
        bucket = "prose_narration" if i % 2 == 0 else "prose_dialogue"
        h_text = {f: float(rng.normal(0.0, 1.0)) for f in TEXT_ALL_FEATURES}
        a_text = {f: float(rng.normal(0.0, 1.0)) for f in TEXT_ALL_FEATURES}
        # Inject orthographic shift on burstiness and text-alternation shift on content_lag1_autocorr
        h_text["sent_len_words_burstiness"] += ortho_signal
        h_text["content_lag1_autocorr"] += text_alt_signal

        h_ac = {f: float(rng.normal(0.0, 1.0)) for f in ACOUSTIC_FEATURES}
        a_ac = {f: float(rng.normal(0.0, 1.0)) for f in ACOUSTIC_FEATURES}
        # Confounded by orthographic burstiness
        h_ac["breath_unit_burstiness"] = 2.0 * h_text["sent_len_words_burstiness"] + float(rng.normal(0, 0.2))
        a_ac["breath_unit_burstiness"] = 2.0 * a_text["sent_len_words_burstiness"] + float(rng.normal(0, 0.2))
        # Confounded by text-level content alternation
        h_ac["prom_lag1_autocorr"] = 1.5 * h_text["content_lag1_autocorr"] + float(rng.normal(0, 0.2))
        a_ac["prom_lag1_autocorr"] = 1.5 * a_text["content_lag1_autocorr"] + float(rng.normal(0, 0.2))
        # Truly orthogonal acoustic signal
        h_ac["prom_cv"] += acoustic_signal

        rows.append(
            {
                "pair_id": f"p_{i:03d}",
                "bucket": bucket,
                "subsource": "storyscope:test",
                "ai_family": "storyscope",
                "chosen_source": "litbench",
                "human_text": "Human sample.",
                "ai_text": "AI sample.",
                "human": {**h_text, **h_ac},
                "ai": {**a_text, **a_ac},
            }
        )
    return rows


def test_paired_stats_residualization_and_orthogonality_cv() -> None:
    assert benjamini_hochberg([0.001, 0.04, 0.5]) == pytest.approx([0.003, 0.06, 0.5])

    rows = _make_synthetic_paired_rows(n=100, ortho_signal=0.6, text_alt_signal=0.6, acoustic_signal=1.6)
    fstats = {r["feature"]: r for r in compute_paired_feature_stats(rows, TEXT_ALL_FEATURES + ACOUSTIC_FEATURES)}
    assert fstats["prom_cv"]["cohens_d"] > 0.5
    assert fstats["prom_cv"]["fdr_q"] < 0.01
    assert fstats["content_lag1_autocorr"]["group"] == "text_alternation"
    assert fstats["content_lag1_autocorr"]["cohens_d"] > 0.3

    resid = {r["feature"]: r for r in compute_residualized_acoustic_stats(rows)}
    # Confounded features should drop near zero after residualizing out full text_all covariates
    assert abs(resid["breath_unit_burstiness"]["resid_cohens_d"]) < 0.25
    assert abs(resid["prom_lag1_autocorr"]["resid_cohens_d"]) < 0.25
    # Orthogonal acoustic feature should retain strong residual Cohen's d and HC3 OLS intercept p/q
    assert resid["prom_cv"]["df"] == 100 - (len(TEXT_ALL_FEATURES) + 1)
    assert resid["prom_cv"]["resid_cohens_d"] > 0.5
    assert resid["prom_cv"]["resid_hc3_p"] < 0.001
    assert resid["prom_cv"]["resid_ols_p"] < 0.001
    assert resid["prom_cv"]["resid_fdr_q"] < 0.01

    corrs = {
        (c["acoustic_feature"], c["text_feature"]): c
        for c in compute_confound_correlations(rows)
    }
    assert corrs[("prom_lag1_autocorr", "content_lag1_autocorr")]["pooled_spearman_r"] > 0.8

    cv = run_orthogonality_cv(rows, n_splits=5, n_boot=300, seed=7)
    assert cv["text_all"]["roc_auc"] > cv["ortho_only"]["roc_auc"]
    assert cv["combined_all"]["roc_auc"] > cv["text_all"]["roc_auc"]
    assert cv["delta_auc_vs_ortho"]["ci95_low"] > 0.0
    assert cv["delta_auc_vs_text_all"]["ci95_low"] > 0.0
