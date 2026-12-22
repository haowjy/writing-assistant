"""Unit tests for writing_assistant.evals.prosody (CPU-only, no torch required)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from writing_assistant.evals.prosody.crowdsourced import (
    align_crowdsourced_to_helsinki,
    compute_agreement_metrics,
    load_crowdsourced_annotations,
)
from writing_assistant.evals.prosody.e0_extract import (
    ATTENTION_KEYS,
    aggregate_subwords_surprisal,
    aggregate_token_matrix_to_words,
    align_words_to_subwords,
    compute_vwa_norm_numpy,
    identify_sink_positions,
    parse_hidden_layers,
)
from writing_assistant.evals.prosody.e0_probe import (
    evaluate_attention_metric,
    evaluate_hidden_state_probes,
    partial_spearman_rho,
    run_e0_probe,
)
from writing_assistant.evals.prosody.helsinki import (
    deduplicate_test_utterances,
    load_helsinki_split,
    reconstruct_utterance_text,
    stratum_mask,
    tag_utterances_pos,
    word_majority_baseline,
)


def _write_helsinki_file(path: Path, blocks: list[tuple[str, list[tuple[str, str, str, str, str]]]]) -> Path:
    lines: list[str] = []
    for fid, rows in blocks:
        lines.append(f"<file>\t{fid}.txt")
        for r in rows:
            lines.append("\t".join(r))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_helsinki_parse_dedup_baseline_and_pos(tmp_path: Path) -> None:
    train_p = _write_helsinki_file(
        tmp_path / "train.txt",
        [
            (
                "100_200_0001_0001",
                [
                    ("The", "0", "0", "0.05", "0.0"),
                    ("bright", "2", "0", "2.10", "0.2"),
                    ("fox", "1", "2", "1.20", "1.5"),
                    (".", "NA", "NA", "NA", "NA"),
                ],
            ),
            (
                "100_200_0001_0002",
                [
                    ("The", "0", "0", "0.10", "0.0"),
                    ("bright", "2", "0", "2.40", "0.1"),
                    ("dog", "2", "2", "1.90", "1.6"),
                    ("!", "NA", "NA", "NA", "NA"),
                ],
            ),
        ],
    )
    test_p = _write_helsinki_file(
        tmp_path / "test.txt",
        [
            # Exact duplicate of train utterance 1 (different speaker/punct).
            (
                "300_400_0001_0001",
                [
                    ("the", "0", "0", "0.02", "0.0"),
                    ("bright", "2", "0", "2.00", "0.1"),
                    ("fox", "1", "2", "1.10", "1.4"),
                    (",", "0", "0", "0.15", "0.0"),  # punctuation with non-NA noise must be excluded
                ],
            ),
            # Unique test utterance with an OOV NA word and pre-punct word.
            (
                "300_400_0001_0002",
                [
                    ("The", "0", "0", "0.05", "0.0"),
                    ("bright", "2", "0", "2.50", "0.3"),
                    (",", "NA", "0", "NA", "0.4"),
                    ("Mr", "NA", "NA", "NA", "NA"),  # unaligned word -> excluded from labeled_words
                    ("wolf", "2", "0", "2.30", "0.1"),
                    ("ran", "1", "2", "1.10", "1.8"),
                    (".", "NA", "NA", "NA", "NA"),
                ],
            ),
        ],
    )

    train_utts = load_helsinki_split(train_p)
    test_utts = load_helsinki_split(test_p)
    assert len(train_utts) == 2
    assert len(test_utts) == 2
    assert test_utts[0].speaker_id == "300"
    assert test_utts[0].chapter_id == "400"
    # Comma with non-NA noise is still punctuation, not a labeled word.
    assert [t.text for t in test_utts[0].labeled_words] == ["the", "bright", "fox"]
    # OOV "Mr" with NA is excluded from labeled_words.
    assert [t.text for t in test_utts[1].labeled_words] == ["The", "bright", "wolf", "ran"]

    kept, dropped = deduplicate_test_utterances(test_utts, train_utts)
    assert [u.file_id for u in dropped] == ["300_400_0001_0001"]
    assert [u.file_id for u in kept] == ["300_400_0001_0002"]

    metas = tag_utterances_pos(kept)
    assert len(metas) == 1
    m = metas[0]
    assert [w.word for w in m] == ["The", "bright", "wolf", "ran"]
    assert m[0].is_function and not m[0].is_content
    assert m[1].is_content and m[1].is_pre_punct and not m[1].is_utterance_final
    assert m[2].is_internal_content
    assert m[3].is_utterance_final and not m[3].is_internal_content
    assert m[0].rel_pos == pytest.approx(0.0)
    assert m[-1].rel_pos == pytest.approx(1.0)

    # Word-majority baseline: "the"->0 (correct), "bright"->2 (correct), "wolf"->OOV->default 2 (correct), "ran"->OOV->default 2 (2way ok, 3way wrong).
    base = word_majority_baseline(train_utts, kept, test_metas=metas)
    assert base["all"]["n"] == 4
    assert base["all"]["oov_rate"] == pytest.approx(0.5)
    assert base["all"]["acc_2way"] == pytest.approx(1.0)
    assert base["all"]["acc_3way"] == pytest.approx(0.75)
    assert base["function"]["n"] == 1
    assert base["internal_content"]["n"] == 2


def test_word_subword_alignment_and_sinks(tmp_path: Path) -> None:
    p = _write_helsinki_file(
        tmp_path / "u.txt",
        [
            (
                "1_2_3_4",
                [
                    ("He", "0", "0", "0.1", "0.0"),
                    ("didn't", "1", "0", "1.2", "0.1"),
                    ("want", "1", "0", "1.0", "0.0"),
                    ("unbelievably", "2", "0", "2.8", "0.1"),
                    (",", "NA", "NA", "NA", "NA"),
                    ("hot", "2", "0", "2.1", "0.0"),
                    ("stew", "2", "2", "2.5", "1.7"),
                    (".", "NA", "NA", "NA", "NA"),
                ],
            )
        ],
    )
    utt = load_helsinki_split(p)[0]
    text, token_spans = reconstruct_utterance_text(utt)
    assert text == "He didn't want unbelievably, hot stew."
    for tok, (s, e) in zip(utt.tokens, token_spans, strict=True):
        assert text[s:e] == tok.text

    # Simulated BPE tokenizer with BOS (0,0), leading-space subwords, contraction & multi-subword split.
    # Text indices:
    # "He" (0,2), " didn" (2,7), "'t" (7,9), " want" (9,14), " un" (14,17), "believ" (17,23),
    # "ably" (23,27), "," (27,28), " hot" (28,32), " stew" (32,37), "." (37,38)
    offsets = [
        (0, 0),    # 0: BOS
        (0, 2),    # 1: "He"
        (2, 7),    # 2: " didn"
        (7, 9),    # 3: "'t"
        (9, 14),   # 4: " want"
        (14, 17),  # 5: " un"
        (17, 23),  # 6: "believ"
        (23, 27),  # 7: "ably"
        (27, 28),  # 8: ","
        (28, 32),  # 9: " hot"
        (32, 37),  # 10: " stew"
        (37, 38),  # 11: "."
    ]
    word_subwords = align_words_to_subwords(token_spans, utt.labeled_word_indices, offsets)
    assert word_subwords == [[1], [2, 3], [4], [5, 6, 7], [9], [10]]

    sinks = identify_sink_positions(token_spans, utt.tokens, offsets)
    # BOS (0), "," (8), and "." (11) are sinks; all word subwords are non-sinks.
    assert sinks.tolist() == [True, False, False, False, False, False, False, False, True, False, False, True]

    # Surprisal aggregation: token 0 is NaN, token 1..11 finite.
    tok_surp = np.array([np.nan, 1.0, 2.0, 3.0, 1.5, 1.0, 2.0, 3.0, 0.5, 4.0, 5.0, 0.2], dtype=np.float32)
    s_sum, s_mean, is_first = aggregate_subwords_surprisal(tok_surp, word_subwords)
    assert not np.any(is_first)  # BOS was token 0, so word 0 starts at token 1
    assert s_sum[1] == pytest.approx(5.0)
    assert s_mean[1] == pytest.approx(2.5)
    assert s_sum[3] == pytest.approx(6.0)
    assert s_mean[3] == pytest.approx(2.0)


def test_vwa_norm_exact_identity_gqa_and_sinks() -> None:
    rng = np.random.default_rng(42)
    seq_len = 7
    num_heads = 4
    num_kv_heads = 2
    head_dim = 8
    hidden_size = 32

    # Build causal row-stochastic attention weights [H_q, T, T].
    raw_logits = rng.normal(size=(num_heads, seq_len, seq_len))
    causal = np.tril(np.ones((seq_len, seq_len), dtype=bool))
    raw_logits = np.where(causal[None, :, :], raw_logits, -1e9)
    exp_l = np.exp(raw_logits - raw_logits.max(axis=-1, keepdims=True))
    attn = exp_l / exp_l.sum(axis=-1, keepdims=True)

    v_proj_out = rng.normal(size=(seq_len, num_kv_heads * head_dim))
    o_proj_weight = rng.normal(size=(hidden_size, num_heads * head_dim))
    # Position 0 (BOS) and positions 4, 6 (punctuation) are sinks.
    sink_mask = np.array([True, False, False, False, True, False, True], dtype=bool)

    fast = compute_vwa_norm_numpy(
        attn, v_proj_out, o_proj_weight, num_heads, num_kv_heads, sink_mask
    )

    # Naive explicit computation of ||alpha_{ij} * (W_O^(h) @ v_j^(h_kv))||_2.
    n_rep = num_heads // num_kv_heads
    v_heads = v_proj_out.reshape(seq_len, num_kv_heads, head_dim)
    o_heads = o_proj_weight.reshape(hidden_size, num_heads, head_dim)

    expected_vwa_strict_nosink = np.full((num_heads, seq_len), np.nan)
    expected_vwa_incl_nosink = np.full((num_heads, seq_len), np.nan)
    expected_raw_strict_nosink = np.full((num_heads, seq_len), np.nan)
    expected_raw_strict_allsink = np.full((num_heads, seq_len), np.nan)

    for h in range(num_heads):
        h_kv = h // n_rep
        for j in range(seq_len):
            wo_vj = o_heads[:, h, :] @ v_heads[j, h_kv, :]  # [hidden_size]
            strict_ns = [i for i in range(j + 1, seq_len) if not sink_mask[i]]
            incl_ns = [i for i in range(j, seq_len) if not sink_mask[i]]
            strict_all = list(range(j + 1, seq_len))

            if strict_ns:
                expected_vwa_strict_nosink[h, j] = np.mean(
                    [np.linalg.norm(attn[h, i, j] * wo_vj) for i in strict_ns]
                )
                expected_raw_strict_nosink[h, j] = np.mean([attn[h, i, j] for i in strict_ns])
            if incl_ns:
                expected_vwa_incl_nosink[h, j] = np.mean(
                    [np.linalg.norm(attn[h, i, j] * wo_vj) for i in incl_ns]
                )
            if strict_all:
                expected_raw_strict_allsink[h, j] = np.mean([attn[h, i, j] for i in strict_all])

    np.testing.assert_allclose(fast["vwa_strict_nosink"], expected_vwa_strict_nosink, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(fast["vwa_incl_nosink"], expected_vwa_incl_nosink, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(fast["raw_strict_nosink"], expected_raw_strict_nosink, rtol=1e-5, atol=1e-5, equal_nan=True)
    np.testing.assert_allclose(fast["raw_strict_allsink"], expected_raw_strict_allsink, rtol=1e-5, atol=1e-5, equal_nan=True)

    # Final token (pos 6) has no strictly-later query -> must be NaN.
    assert np.all(np.isnan(fast["vwa_strict_nosink"][:, -1]))
    assert np.all(np.isnan(fast["raw_strict_allsink"][:, -1]))
    # Pos 5 has only sink pos 6 after it -> strict_nosink is NaN, but strict_allsink is finite!
    assert np.all(np.isnan(fast["vwa_strict_nosink"][:, 5]))
    assert np.all(np.isfinite(fast["raw_strict_allsink"][:, 5]))

    # Subword aggregation handles NaN cleanly without injecting zeros.
    word_arr = aggregate_token_matrix_to_words(fast["vwa_strict_nosink"], [[1, 2], [5], [6]])
    assert word_arr.shape == (3, num_heads)
    assert np.all(np.isfinite(word_arr[0]))
    assert np.all(np.isnan(word_arr[1]))
    assert np.all(np.isnan(word_arr[2]))

    assert parse_hidden_layers("auto", 28) == list(range(29))
    assert len(parse_hidden_layers("auto", 36)) == 10
    assert parse_hidden_layers("0, 12, 36", 36) == [0, 12, 36]

    # Unequal-width GQA case (like Qwen3-0.6B where num_heads * head_dim != hidden_size).
    nh_u, nkv_u, hd_u, hs_u, t_u = 8, 2, 6, 19, 6
    logits_u = rng.normal(size=(nh_u, t_u, t_u))
    causal_u = np.tril(np.ones((t_u, t_u), dtype=bool))
    logits_u = np.where(causal_u[None, :, :], logits_u, -1e9)
    exp_u = np.exp(logits_u - logits_u.max(axis=-1, keepdims=True))
    attn_u = exp_u / exp_u.sum(axis=-1, keepdims=True)
    v_u = rng.normal(size=(t_u, nkv_u * hd_u))
    o_u = rng.normal(size=(hs_u, nh_u * hd_u))
    sink_u = np.array([True, False, False, False, False, True], dtype=bool)
    fast_u = compute_vwa_norm_numpy(attn_u, v_u, o_u, nh_u, nkv_u, sink_u)
    vh_u = v_u.reshape(t_u, nkv_u, hd_u)
    oh_u = o_u.reshape(hs_u, nh_u, hd_u)
    exp_vwa_u = np.full((nh_u, t_u), np.nan)
    for h in range(nh_u):
        h_kv = h // (nh_u // nkv_u)
        for j in range(t_u):
            wo_vj = oh_u[:, h, :] @ vh_u[j, h_kv, :]
            qs = [i for i in range(j + 1, t_u) if not sink_u[i]]
            if qs:
                exp_vwa_u[h, j] = np.mean([np.linalg.norm(attn_u[h, i, j] * wo_vj) for i in qs])
    np.testing.assert_allclose(fast_u["vwa_strict_nosink"], exp_vwa_u, rtol=1e-5, atol=1e-5, equal_nan=True)


def test_partial_spearman_removes_confound() -> None:
    rng = np.random.default_rng(7)
    n = 400
    confound = rng.normal(size=n)
    # x and y are correlated ONLY through confound.
    x = 2.0 * confound + rng.normal(scale=0.5, size=n)
    y = 2.0 * confound + rng.normal(scale=0.5, size=n)
    prho, _ = partial_spearman_rho(x, y, confound[:, None])
    assert abs(prho) < 0.12

    # Add true direct signal on top of confound.
    signal = rng.normal(size=n)
    x2 = confound + signal
    y2 = confound + signal + rng.normal(scale=0.2, size=n)
    prho2, _ = partial_spearman_rho(x2, y2, confound[:, None])
    assert prho2 > 0.85


def test_e0_probe_end_to_end_synthetic_shards(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    # Build synthetic Helsinki train (speakers 10, 11) and test (speakers 20, 21, 22, 23).
    words_template = ["The", "bright", "silver", "river", "flowed", "quietly", "through", "valleys"]
    train_blocks = []
    test_blocks = []
    for spk in [10, 11]:
        for u in range(8):
            fid = f"{spk}_1_{u:04d}_0000"
            rows = []
            for wi, w in enumerate(words_template):
                pc = float(rng.uniform(0.0, 2.5))
                pd = 0 if pc < 0.6 else (1 if pc < 1.5 else 2)
                rows.append((w, str(pd), "0", f"{pc:.3f}", "0.0"))
            rows.append((".", "NA", "NA", "NA", "NA"))
            train_blocks.append((fid, rows))
    for spk in [20, 21, 22, 23]:
        for u in range(6):
            fid = f"{spk}_2_{u:04d}_0000"
            rows = []
            for wi, w in enumerate(words_template):
                pc = float(rng.uniform(0.0, 2.5))
                pd = 0 if pc < 0.6 else (1 if pc < 1.5 else 2)
                rows.append((w, str(pd), "0", f"{pc:.3f}", "0.0"))
            rows.append((".", "NA", "NA", "NA", "NA"))
            test_blocks.append((fid, rows))

    train_split = _write_helsinki_file(tmp_path / "train.txt", train_blocks)
    test_split = _write_helsinki_file(tmp_path / "test.txt", test_blocks)

    def _write_synthetic_shards(split_path: Path, out_dir: Path, extract_attn: bool) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        utts = load_helsinki_split(split_path)
        meta_rows = []
        y_list = []
        for utt in utts:
            for w_idx, tok in enumerate(utt.labeled_words):
                assert tok.prom_disc is not None and tok.prom_cont is not None
                meta_rows.append(
                    {
                        "file_id": utt.file_id,
                        "speaker_id": utt.speaker_id,
                        "word_idx": w_idx,
                        "word": tok.text,
                        "prom_disc": tok.prom_disc,
                        "prom_cont": tok.prom_cont,
                        "n_subwords": 1,
                        "is_first_token": w_idx == 0,
                    }
                )
                y_list.append(tok.prom_cont)
        n = len(meta_rows)
        y = np.asarray(y_list, dtype=np.float32)

        # Embed linear signal in layer 1 hidden states and in head (L=1, H=1) of vwa_strict_nosink.
        hidden = rng.normal(scale=0.5, size=(n, 2, 16)).astype(np.float16)
        hidden[:, 1, 0] = (y + rng.normal(scale=0.1, size=n)).astype(np.float16)
        surp = (0.5 * y + rng.normal(scale=0.5, size=n)).astype(np.float32)
        arrays: dict[str, np.ndarray] = {
            "surprisal_sum": surp,
            "surprisal_mean": surp,
            "hidden_states": hidden,
        }
        if extract_attn:
            for k in ATTENTION_KEYS:
                arr = rng.normal(scale=0.5, size=(n, 2, 2)).astype(np.float16)
                if k == "vwa_strict_nosink":
                    arr[:, 1, 1] = (y + rng.normal(scale=0.15, size=n)).astype(np.float16)
                arrays[k] = arr
        with (out_dir / "shard_0000.npz").open("wb") as f:
            np.savez(f, **arrays)
        with (out_dir / "shard_0000.meta.jsonl").open("w", encoding="utf-8") as f:
            for r in meta_rows:
                f.write(json.dumps(r) + "\n")
        manifest = {
            "model_name": "synthetic-qwen",
            "split_path": str(split_path),
            "n_utterances": len(utts),
            "n_shards": 1,
            "shard_size": 256,
            "extract_attention": extract_attn,
            "hidden_layers": [0, 1],
            "num_layers": 2,
            "num_heads": 2,
            "num_kv_heads": 1,
            "hidden_size": 16,
            "completed_shards": [0],
        }
        (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    tr_dir = tmp_path / "tr_shards"
    te_dir = tmp_path / "te_shards"
    rep_dir = tmp_path / "report"
    _write_synthetic_shards(train_split, tr_dir, extract_attn=False)
    _write_synthetic_shards(test_split, te_dir, extract_attn=True)

    report = run_e0_probe(
        test_shards_dir=te_dir,
        test_split_path=test_split,
        out_dir=rep_dir,
        train_shards_dir=tr_dir,
        train_split_path=train_split,
        ridge_alpha=1.0,
    )
    assert report["speaker_overlap_count"] == 0
    assert (rep_dir / "report.json").is_file()
    assert (rep_dir / "README.md").is_file()
    # Layer 1 hidden-state probe should recover strong positive correlation.
    assert report["hidden_state_probes"]["best_by_stratum"]["all"]["layer"] == 1
    assert report["hidden_state_probes"]["best_by_stratum"]["all"]["ridge_spearman_rho"] > 0.85
    # VWA split-half CV should recover head (1, 1) cleanly.
    vwa_cv = report["attention"]["internal_content"]["vwa_strict_nosink"]["split_half_cv_best_head"]
    assert vwa_cv["a_selected_head"] == [1, 1]
    assert vwa_cv["b_selected_head"] == [1, 1]
    assert vwa_cv["held_out_aligned_partial_rho_mean"] > 0.8


def test_crowdsourced_alignment_and_metrics(tmp_path: Path) -> None:
    h_path = _write_helsinki_file(
        tmp_path / "train_100.txt",
        [
            (
                "50_10_0001_0000",
                [
                    ("My", "0", "0", "0.10", "0.0"),
                    ("dear", "1", "0", "1.10", "0.0"),
                    ("child", "2", "1", "2.60", "0.9"),
                    ("won't", "1", "0", "0.90", "0.0"),
                    ("leave", "2", "2", "2.30", "1.5"),
                    (".", "NA", "NA", "NA", "NA"),
                ],
            )
        ],
    )
    crowd_json = tmp_path / "crowd.json"
    crowd_json.write_text(
        json.dumps(
            {
                "000000": {
                    "country": "US",
                    "language": "en",
                    "annotations": [
                        {
                            "stem": "50_10_0001_0000",
                            "score": [0.0, 0.0, 1.0, 0.0, 1.0],
                            "words": [["my", 0.0, 0.1], ["dear", 0.1, 0.3], ["child", 0.3, 0.6], ["wont", 0.6, 0.8], ["leave", 0.8, 1.1]],
                        }
                    ],
                },
                "000001": {
                    "country": "US",
                    "language": "en",
                    "annotations": [
                        {
                            "stem": "50_10_0001_0000",
                            "score": [0.0, 1.0, 1.0, 0.0, 1.0],
                            "words": [["my", 0.0, 0.1], ["dear", 0.1, 0.3], ["child", 0.3, 0.6], ["wont", 0.6, 0.8], ["leave", 0.8, 1.1]],
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    crowd = load_crowdsourced_annotations(crowd_json)
    utts = load_helsinki_split(h_path)
    pairs, summary = align_crowdsourced_to_helsinki(crowd, utts)
    assert summary["n_exact_1to1"] == 1
    assert summary["n_aligned_words"] == 5
    metrics = compute_agreement_metrics(pairs, min_raters=1)
    assert metrics["all"]["n_words"] == 5
    assert metrics["all"]["spearman_rho_cont"] > 0.8
    assert metrics["all"]["roc_auc_cwt_to_human"] == pytest.approx(1.0)
