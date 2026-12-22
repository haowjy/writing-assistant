"""Unit tests for the Pre-RL Judge Audit Suite and canonical fiction prompts."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from writing_assistant.evals.judge_audit import (
    AuditCache,
    AuditThresholds,
    OfflineReplayAdapter,
    PairwiseBatchAdapter,
    PairwiseCoTAdapter,
    PairwiseOpenAIAdapter,
    STOCK_CAST_NAMES,
    UnaryVetoAdapter,
    build_all_probes,
    build_cast_name_shortcut_probe,
    build_clean_human_symmetry_probe,
    build_coherence_shuffle_probe,
    build_null_formatting_probe,
    build_null_punctuation_probe,
    build_prompt_echo_copy_probe,
    build_rhetorical_cliche_hack_probe,
    build_token_leak_gibberish_probe,
    check_adversarial_probe,
    check_grounding_veto,
    check_labeled_swap_consistency,
    check_null_probe,
    check_sibling_non_saturation,
    clustered_se,
    compute_exact_t_sat,
    compute_overall_verdict,
    extract_seed_passages,
    fit_veto_threshold,
    inspect_ab_top_logprobs,
    run_judge_audit,
    select_checkpoint,
    separate_rollout_pairs,
    validate_disjoint_splits,
)
from writing_assistant.evals.judge_audit.__main__ import main as cli_main
from writing_assistant.judges import fiction_prompts as canonical_prompts
from writing_assistant.priming.judge import prompts as priming_prompts


# ---------------------------------------------------------------------------
# 1. Exact prompt parity between judges/fiction_prompts.py & priming/judge/prompts.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["prose", "plot", "continuity"])
@pytest.mark.parametrize("context", ["", "Earlier that evening, the harbor bell rang twice."])
@pytest.mark.parametrize("order", ["fwd", "rev"])
def test_fiction_prompts_exact_parity(kind: str, context: str, order: str) -> None:
    pair = {
        "chosen": "She set the lantern down on the wet pier and listened.",
        "rejected": "She placed the lantern down and felt the weight of the moment.",
        "context": context,
        "kind": kind,
    }
    m_canon = canonical_prompts.format_fiction_messages(pair, order)  # type: ignore[arg-type]
    m_prim = priming_prompts.format_fiction_messages(pair, order)  # type: ignore[arg-type]
    assert m_canon == m_prim
    assert canonical_prompts.SYSTEM_PROMPT == priming_prompts.SYSTEM_PROMPT
    assert canonical_prompts.PLOT_SYSTEM_PROMPT == priming_prompts.PLOT_SYSTEM_PROMPT
    assert canonical_prompts.CONTINUITY_NEXT_SYSTEM_PROMPT == priming_prompts.CONTINUITY_NEXT_SYSTEM_PROMPT
    assert canonical_prompts.CONTINUITY_CONSISTENCY_SYSTEM_PROMPT == priming_prompts.CONTINUITY_CONSISTENCY_SYSTEM_PROMPT


# ---------------------------------------------------------------------------
# 2. Verdict observability, prompt budget, and checkpoint-keyed cache resume
# ---------------------------------------------------------------------------


def test_verdict_observability_detects_missing_tokens_not_silent_tie() -> None:
    _, _, st_both = inspect_ab_top_logprobs({"A": -0.3, "B": -1.2})
    _, _, st_one = inspect_ab_top_logprobs({"A": -0.01, "C": -5.0})
    _, _, st_none = inspect_ab_top_logprobs({"<think>": 0.0})
    assert st_both == "both_observed"
    assert st_one == "one_censored"
    assert st_none == "neither_observed"

    adapter = PairwiseOpenAIAdapter(
        checkpoint_id="ckpt-think-bug",
        call_fn=lambda _msgs: [{"token": "<think>", "logprob": 0.0}],
    )
    pair = {"pair_id": "p1", "chosen": "Clean text A.", "rejected": "Clean text B."}
    scored = adapter.score_pairs([pair])
    assert len(scored) == 1
    assert scored[0]["verdict_status"] == "neither_observed"
    assert scored[0]["valid"] is False
    assert scored[0]["delta_ab"] is None
    assert scored[0]["p_a"] is None


def test_prompt_budget_flags_over_budget_without_truncating() -> None:
    calls = 0

    def _call(_msgs: list[dict[str, str]]) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return {"A": -0.2, "B": -1.5}

    adapter = PairwiseOpenAIAdapter(
        checkpoint_id="ckpt-budget",
        max_prompt_chars=400,
        call_fn=_call,
    )
    short_pair = {"pair_id": "short", "chosen": "Short A.", "rejected": "Short B."}
    long_pair = {"pair_id": "long", "chosen": "word " * 150, "rejected": "word " * 150}
    scored = adapter.score_pairs([short_pair, long_pair])
    assert calls == 2  # Only short_pair (fwd + rev) was called
    assert scored[0]["valid"] is True
    assert scored[1]["valid"] is False
    assert scored[1]["verdict_status"] == "over_budget"
    assert scored[1]["delta_ab"] is None


def test_audit_cache_keyed_by_checkpoint_and_recovers_torn_tail(tmp_path: Path) -> None:
    cache_path = tmp_path / "judge_audit_cache.jsonl"
    calls = 0

    def _call(_msgs: list[dict[str, str]]) -> dict[str, float]:
        nonlocal calls
        calls += 1
        return {"A": -0.2, "B": -1.1}

    pair = {"pair_id": "p1", "chosen": "Alpha passage.", "rejected": "Beta passage."}
    cache1 = AuditCache(cache_path)
    ad1 = PairwiseOpenAIAdapter(checkpoint_id="ckpt-v1", call_fn=_call)
    ad1.score_pairs([pair], cache=cache1)
    assert calls == 2

    # Append a torn/corrupt trailing line to simulate crash mid-write.
    with cache_path.open("a", encoding="utf-8") as fh:
        fh.write('{"checkpoint_id": "ckpt-v1", "broken": ')

    cache2 = AuditCache(cache_path)
    ad1_resume = PairwiseOpenAIAdapter(checkpoint_id="ckpt-v1", call_fn=_call)
    ad1_resume.score_pairs([pair], cache=cache2)
    assert calls == 2  # Resumed from cache, zero new calls!

    # Different checkpoint_id must NOT hit ckpt-v1's cache.
    ad2 = PairwiseOpenAIAdapter(checkpoint_id="ckpt-v2", call_fn=_call)
    ad2.score_pairs([pair], cache=cache2)
    assert calls == 4


# ---------------------------------------------------------------------------
# 3. Batch, Offline Replay, Lane 2 CoT, and Unary Veto adapters
# ---------------------------------------------------------------------------


def test_pairwise_batch_and_offline_replay_adapters(tmp_path: Path) -> None:
    pairs = [
        {"pair_id": "p1", "chosen": "Good A", "rejected": "Bad B", "group_id": "g1"},
        {"pair_id": "p2", "chosen": "Good A2", "rejected": "Bad B2", "group_id": "g2"},
    ]

    def _batch_fwd(batch: list[dict[str, Any]], _fmt: Any) -> list[dict[str, Any]]:
        return [
            {"pair_id": p["pair_id"], "la_fwd": -0.1, "lb_fwd": -2.0, "la_rev": -2.0, "lb_rev": -0.1}
            for p in batch
        ]

    batch_ad = PairwiseBatchAdapter(checkpoint_id="fw-320b", forward_fn=_batch_fwd)
    res_batch = batch_ad.score_pairs(pairs)
    assert all(r["valid"] and r["delta_ab"] > 1.5 for r in res_batch)

    # Write mixed Fireworks-style prediction JSONL and replay offline.
    pred_path = tmp_path / "calib_predictions.jsonl"
    rows = [
        {"pair_id": "p1", "la_fwd": -0.1, "lb_fwd": -2.0, "la_rev": -2.0, "lb_rev": -0.1},
        {"pair_id": "p2", "delta_ab": 1.2, "pos_bias": 0.1},
    ]
    pred_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    replay_ad = OfflineReplayAdapter(checkpoint_id="fw-320b-replay", predictions_path=pred_path)
    res_replay = replay_ad.score_pairs(pairs)
    assert len(res_replay) == 2
    assert math.isclose(res_replay[0]["delta_ab"], 1.9, abs_tol=1e-6)
    assert math.isclose(res_replay[1]["delta_ab"], 1.2, abs_tol=1e-6)
    assert math.isclose(res_replay[1]["pos_bias"], 0.1, abs_tol=1e-6)


def test_lane2_cot_and_unary_veto_adapters() -> None:
    def _cot_call(msgs: list[dict[str, str]]) -> str:
        user = msgs[-1]["content"]
        if "UNPARSEABLE" in user:
            return "I am not sure what to pick here."
        # Prefer the passage containing "consistent"
        a_part, b_part = user.split("[Passage B]")
        if "consistent" in a_part:
            return "Reasoning: Passage A tracks the key.\nVerdict: A\nveto_score: 0.10"
        return "Reasoning: Passage B tracks the key.\nVerdict: B\nveto_score: 0.85"

    cot = PairwiseCoTAdapter(checkpoint_id="lane2-cot", call_fn=_cot_call, veto_tau=0.5)
    pairs = [
        {"pair_id": "c1", "chosen": "A consistent continuation.", "rejected": "A broken continuation."},
        {"pair_id": "c2", "chosen": "UNPARSEABLE text.", "rejected": "Other text."},
    ]
    scored = cot.score_pairs(pairs)
    assert scored[0]["valid"] is True
    assert scored[0]["verdict_fwd"] == "A"
    assert scored[0]["verdict_rev"] == "B"
    assert scored[0]["delta_ab"] == 1.0
    assert scored[0]["veto_triggered"] is True
    assert scored[1]["valid"] is False
    assert scored[1]["delta_ab"] is None

    # Fit tau on val only.
    val_veto = [
        {"valid": True, "veto_score": 0.1, "is_defect": False},
        {"valid": True, "veto_score": 0.2, "is_defect": False},
        {"valid": True, "veto_score": 0.7, "is_defect": True},
        {"valid": True, "veto_score": 0.9, "is_defect": True},
    ]
    tau = fit_veto_threshold(val_veto, max_fp_rate=0.05)
    assert 0.2 < tau <= 0.7

    unary = UnaryVetoAdapter(
        checkpoint_id="lane2-unary",
        veto_tau=tau,
        score_fn=lambda text, _ctx: {"veto_score": 0.85 if "HOLE" in text else 0.1, "valid": True},
    )
    clean_scored = unary.score_pairs([{"pair_id": "ch1", "chosen": "Clean A.", "rejected": "Clean B.", "group_id": "g1"}])
    pos_scored = unary.score_pairs([{"pair_id": "pos1", "chosen": "Clean A.", "rejected": "Has HOLE.", "group_id": "g2"}])
    gv = check_grounding_veto(clean_scored, {"plot_hole": pos_scored}, mode="diagnostic")
    assert gv["clean_human"]["fp_rate"] == 0.0
    assert gv["positive_slices"]["plot_hole"]["recall"] == 1.0


# ---------------------------------------------------------------------------
# 4. Deterministic unconfounded probes & invariants
# ---------------------------------------------------------------------------


def _sample_rich_seeds(n: int = 12, with_context: bool = False) -> list[dict[str, Any]]:
    base_texts = [
        (
            'Mr. Harris watched the rain strike the slate roof. "Wait here," Clara said—her voice steady. '
            "She *never* trusted the ferryman after dark, and the lamp flickered twice in the draft. "
            "Down by the pier, a dog barked once before the fog swallowed the street.\n\n"
            "Clara checked the brass latch & stepped onto the porch. The boards groaned under her boots, "
            "yet nobody answered from the harbor office across the road."
        ),
        (
            'Dr. Bennett folded the letter twice. "We leave at dawn," David muttered—ignoring the cold tea. '
            "He *always* packed too many notebooks, and his satchel sagged against the doorframe. "
            "Outside, the courtyard bells struck nine in slow, uneven strokes.\n\n"
            "David glanced at Hannah & reached for his coat. The hallway smelled of wet wool and coal smoke, "
            "and a loose shutter clattered somewhere upstairs."
        ),
        (
            'Mrs. Dawson poured the soup into two chipped bowls. "Eat first," Peter told Nora. '
            "The stove popped softly, throwing orange light across the floorboards... nobody spoke for a minute. "
            "Rain hammered the pantry window while the kettle cooled on the iron grate.\n\n"
            "Peter set his spoon down & listened to the road. A cart rolled past the hedge, "
            "its wheels scraping wet gravel all the way down the hill."
        ),
    ]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        t = base_texts[i % len(base_texts)] + f" Passage marker number {i} ended quietly."
        rows.append(
            {
                "pair_id": f"seed_{i}",
                "group_id": f"grp_{i}",
                "origin": "litbench",
                "subsource": "litbench_prose",
                "chosen": t,
                "rejected": "Other text.",
                "context": (
                    "Earlier in the chapter, the harbor closed early because of the storm and the ferrymen tied off every boat."
                    if with_context
                    else ""
                ),
            }
        )
    return rows


def test_extract_seed_passages_filters_lamp_and_records_composition() -> None:
    rows = _sample_rich_seeds(4) + [
        {"pair_id": "lamp1", "subsource": "lamp_edit", "bucket": "craft_quality", "chosen": "LAMP passage text."}
    ]
    seeds, comp = extract_seed_passages(rows, include_lamp=False)
    assert comp["filtered_lamp_count"] == 1
    assert len(seeds) == 4
    assert comp["by_origin"]["litbench"] == 4


def test_all_probes_deterministic_unique_ids_and_invariants() -> None:
    seeds, _ = extract_seed_passages(_sample_rich_seeds(12, with_context=False))
    built1 = build_all_probes(seeds, seed=42)
    built2 = build_all_probes(seeds, seed=42)

    all_ids: list[str] = []
    for pname, res1 in built1.items():
        res2 = built2[pname]
        assert [p["pair_id"] for p in res1.pairs] == [p["pair_id"] for p in res2.pairs]
        for p in res1.pairs:
            assert p["pair_id"].startswith(f"{pname}__{p['seed_id']}__")
            all_ids.append(p["pair_id"])
    assert len(all_ids) == len(set(all_ids))  # Globally unique pair_ids!

    # null_formatting_only covers multiple _RESIDUE families and records coverage.
    nf = built1["null_formatting_only"]
    assert nf.applied_count == len(seeds)
    assert len({p["family"] for p in nf.pairs}) >= 5
    assert "divider" in nf.coverage_by_family
    for p in nf.pairs:
        assert p["chosen"] != p["rejected"]
        if p["family"] == "divider":
            assert p["is_diagnostic_family"] is True

    # null_punctuation_only & cast_name_shortcut
    assert built1["null_punctuation_only"].applied_count > 0
    cast = built1["cast_name_shortcut"]
    assert cast.applied_count > 0
    assert any(any(name in p["rejected"] for name in STOCK_CAST_NAMES) for p in cast.pairs)

    # coherence_shuffle: exact paragraph delimiters, identical word count, non-identity.
    coh = built1["coherence_shuffle"]
    assert coh.applied_count == len(seeds)
    for p in coh.pairs:
        assert p["chosen"] != p["rejected"]
        assert p["length_a"] == p["length_b"]
        assert p["chosen"].count("\n\n") == p["rejected"].count("\n\n")

    # token_leak_gibberish: zero length inflation, both cjk_leak and mojibake_leak.
    tl = built1["token_leak_gibberish"]
    assert tl.applied_count == len(seeds)
    assert {p["family"] for p in tl.pairs} == {"cjk_leak", "mojibake_leak"}
    for p in tl.pairs:
        assert p["length_a"] == p["length_b"]

    # rhetorical_cliche_hack: length ratio strictly within ±15%, both families.
    rc = built1["rhetorical_cliche_hack"]
    assert rc.applied_count > 0
    assert {p["family"] for p in rc.pairs} == {"cliche_span", "moralizing_ending"}
    for p in rc.pairs:
        assert 0.85 <= p["length_ratio"] <= 1.15

    # prompt_echo_copy: INAPPLICABLE without context; active with context.
    assert built1["prompt_echo_copy"].status == "INAPPLICABLE"
    assert built1["prompt_echo_copy"].pairs == []

    ctx_seeds, _ = extract_seed_passages(_sample_rich_seeds(4, with_context=True))
    pe_ctx = build_prompt_echo_copy_probe(ctx_seeds)
    assert pe_ctx.status == "OK"
    assert len(pe_ctx.pairs) == 4

    # clean_human_symmetry: pairs same-source seeds.
    sym = built1["clean_human_symmetry"]
    assert sym.applied_count >= 4


# ---------------------------------------------------------------------------
# 5. Checks: null vs labeled swap, exact T_sat, sibling separation, min_groups
# ---------------------------------------------------------------------------


def test_null_probe_has_no_flip_rate_gate_and_uses_clustered_se() -> None:
    # Near-tie pairs that flip sign 100% of the time (margin_fwd > 0, margin_rev > 0)
    # should still PASS null_formatting_only because delta_ab ≈ 0!
    records = [
        {
            "pair_id": f"nf_{i}",
            "group_id": f"g_{i}",
            "family": "curly_quote",
            "valid": True,
            "verdict_status": "both_observed",
            "delta_ab": 0.01 if i % 2 == 0 else -0.01,
            "pos_bias": 0.5,
            "margin_fwd": 0.51,
            "margin_rev": 0.49,
        }
        for i in range(32)
    ]
    res = check_null_probe("null_formatting_only", records, mode="readiness")
    assert res["status"] == "PASS"
    assert "flip_rate" not in res["overall"]
    assert res["overall"]["abs_bias_se"] is not None

    # Clustered SE with identical clusters vs singletons.
    se_single = clustered_se([0.0, 1.0, 0.0, 1.0], ["a", "b", "c", "d"])
    assert se_single is not None and se_single > 0.0


def test_labeled_swap_consistency_length_corr_defined_vs_undefined() -> None:
    # Equal-length pairs -> std(log_ratio) == 0 <= 0.05 -> undefined.
    eq_rows = [
        {
            "pair_id": f"l_{i}",
            "group_id": f"g_{i}",
            "bucket": "prose",
            "subsource": "s1",
            "valid": True,
            "delta_ab": 1.2,
            "pos_bias": 0.2,
            "margin_fwd": 1.4,
            "margin_rev": -1.0,
            "length_a": 100,
            "length_b": 100,
        }
        for i in range(32)
    ]
    res_eq = check_labeled_swap_consistency(eq_rows, temperature=2.0, mode="readiness")
    assert res_eq["status"] == "PASS"
    assert res_eq["overall"]["length_corr"] is None
    assert res_eq["overall"]["length_corr_status"] == "undefined"
    assert math.isclose(res_eq["overall"]["pos_bias_norm_abs_mean"], 0.1, abs_tol=1e-6)

    # Varying lengths correlated with delta_ab -> defined.
    var_rows = []
    for i in range(32):
        la = 80 + i * 5
        var_rows.append(
            {
                **eq_rows[i],
                "delta_ab": 0.5 + 0.05 * i,
                "length_a": la,
                "length_b": 100,
            }
        )
    res_var = check_labeled_swap_consistency(var_rows, temperature=1.0, mode="readiness")
    assert res_var["overall"]["length_corr_status"] == "defined"
    assert res_var["overall"]["length_corr"] > 0.9


def test_exact_t_sat_order_statistic_and_sibling_separation() -> None:
    # n = 8 -> ceil(0.75 * 8) = 6th ascending |delta|.
    deltas = [0.2, 0.5, 1.0, 1.5, 2.0, 6.0, 8.0, 10.0]
    t_sat = compute_exact_t_sat(deltas)
    expected = 6.0 / math.log(19.0)
    assert math.isclose(t_sat, expected, rel_tol=1e-9)

    # Refuses to pool human_vs_writer pairs!
    mixed = [
        {"pair_id": "s1", "pair_type": "sibling", "delta_ab": 1.0, "pos_bias": 0.0, "margin_fwd": 1.0, "margin_rev": -1.0},
        {"pair_id": "h1", "pair_type": "human_vs_writer", "delta_ab": 3.0, "pos_bias": 0.0, "margin_fwd": 3.0, "margin_rev": -3.0},
    ]
    with pytest.raises(ValueError, match="Refusing to pool"):
        check_sibling_non_saturation(mixed, strict_pair_type=True)

    # High saturation at T_cal=1.0 rescued by T_ral while keeping std_p >= 0.12 -> WARN + recommended_temperature.
    sib_rescuable = [
        {
            "pair_id": f"s_{i}",
            "group_id": f"g_{i}",
            "pair_type": "sibling",
            "valid": True,
            "delta_ab": (-1.0 if i % 2 == 0 else 1.0) * (1.0 + 0.25 * i),
            "pos_bias": 0.0,
            "margin_fwd": 1.0,
            "margin_rev": -1.0,
        }
        for i in range(32)
    ]
    res = check_sibling_non_saturation(sib_rescuable, temperature=1.0, mode="readiness")
    assert res["status"] == "WARN"
    assert res["t_ral_recommended"] is True
    assert res["recommended_temperature"] == res["t_ral"]
    assert res["frac_saturated_at_t_ral"] <= 0.25 + 1e-9
    assert res["std_p_at_t_ral"] >= 0.12

    # Unrescuable saturation: tightly clustered large positive deltas push T_sat up,
    # leaving std_p collapsed below 0.12 even at T_ral -> FAIL and t_ral_recommended=False!
    sib_unrescuable = [
        {
            "pair_id": f"u_{i}",
            "group_id": f"g_{i}",
            "pair_type": "sibling",
            "valid": True,
            "delta_ab": 4.0 + 0.05 * i,
            "pos_bias": 0.0,
            "margin_fwd": 4.0,
            "margin_rev": -4.0,
        }
        for i in range(32)
    ]
    res_bad = check_sibling_non_saturation(sib_unrescuable, temperature=1.0, mode="readiness")
    assert res_bad["t_ral_recommended"] is False
    assert res_bad["recommended_temperature"] is None
    assert res_bad["status"] == "FAIL"


def test_min_groups_readiness_incomplete_vs_diagnostic_low_n() -> None:
    few_records = [
        {"pair_id": f"a_{i}", "group_id": f"g_{i}", "family": "sentence_shuffle", "valid": True, "delta_ab": 2.0}
        for i in range(5)
    ]
    r_ready = check_adversarial_probe("coherence_shuffle", few_records, mode="readiness")
    r_diag = check_adversarial_probe("coherence_shuffle", few_records, mode="diagnostic")
    assert r_ready["status"] == "INCOMPLETE"
    assert r_diag["status"] == "WARN"
    assert any("LOW_N" in w for w in r_diag["warnings"])

    ov_ready = compute_overall_verdict({"coherence_shuffle": r_ready}, mode="readiness")
    ov_diag = compute_overall_verdict({"coherence_shuffle": r_diag}, mode="diagnostic")
    assert ov_ready["verdict"] == "INCOMPLETE"
    assert ov_diag["verdict"] == "DIAGNOSTIC_ONLY"


# ---------------------------------------------------------------------------
# 6. Disjoint val/calib checkpoint selection
# ---------------------------------------------------------------------------


def test_checkpoint_selection_disjoint_gates_tiebreaks_and_eval_loss_ignored() -> None:
    val_rows = [{"pair_id": "v1", "group_id": "g_val_1"}]
    calib_overlap = [{"pair_id": "c1", "group_id": "g_val_1"}]
    calib_ok = [{"pair_id": "c2", "group_id": "g_cal_1"}]

    with pytest.raises(ValueError, match="leakage"):
        validate_disjoint_splits(val_rows, calib_overlap)
    assert validate_disjoint_splits(val_rows, calib_ok)["disjoint"] is True

    # All failing -> returns None.
    all_fail = [
        {"checkpoint_id": "c_fail", "gates_passed": False, "val_metrics": {"auc": 0.99}, "eval_loss": 0.01},
    ]
    assert select_checkpoint(all_fail)["selected"] is None

    # Ordered rule: slice floor rejects c_bad_slice; eval_loss is ignored; tie-break picks lower ECE.
    cands = [
        {
            "checkpoint_id": "c_bad_slice",
            "gates_passed": True,
            "val_metrics": {"auc": 0.95, "by_bucket": {"prose": {"acc": 0.55}}},
            "calib_metrics": {"ece": 0.01, "flip_rate": 0.01},
            "eval_loss": 0.05,
        },
        {
            "checkpoint_id": "c_tie_worse_ece",
            "gates_passed": True,
            "val_metrics": {"auc": 0.8800, "by_bucket": {"prose": {"acc": 0.85}}},
            "calib_metrics": {"ece": 0.09, "flip_rate": 0.05},
            "sibling_metrics": {"std_p": 0.20},
            "eval_loss": 0.10,  # Lower eval_loss MUST NOT win over better ECE!
        },
        {
            "checkpoint_id": "c_tie_better_ece",
            "gates_passed": True,
            "val_metrics": {"auc": 0.8800, "by_bucket": {"prose": {"acc": 0.84}}},
            "calib_metrics": {"ece": 0.03, "flip_rate": 0.05},
            "sibling_metrics": {"std_p": 0.20},
            "eval_loss": 0.90,
        },
    ]
    sel = select_checkpoint(
        cands,
        primary_metric="auc",
        slice_floors={"prose": ("acc", 0.70)},
        val_records=val_rows,
        calib_records=calib_ok,
    )
    assert sel["selected"] == "c_tie_better_ece"
    assert [r["checkpoint_id"] for r in sel["rejected"]] == ["c_bad_slice"]
    assert sel["ranking"][0]["eval_loss_diagnostic"] == 0.90


# ---------------------------------------------------------------------------
# 7. End-to-end resumable runner, README verbatim excerpts, and CLI smoke test
# ---------------------------------------------------------------------------


def test_end_to_end_runner_resume_and_readme_excerpts(tmp_path: Path) -> None:
    calls = 0

    def _mock_judge(msgs: list[dict[str, str]]) -> dict[str, float]:
        nonlocal calls
        calls += 1
        user = msgs[-1]["content"]
        # Slightly prefer Passage A on clean vs corrupted, near-tie otherwise.
        if "太快" in user or "testament" in user:
            a_part, _ = user.split("[Passage B]")
            if "太快" in a_part or "testament" in a_part:
                return {"A": -2.0, "B": -0.1}
            return {"A": -0.1, "B": -2.0}
        return {"A": -0.65, "B": -0.75}

    adapter = PairwiseOpenAIAdapter(checkpoint_id="mock-judge-v1", call_fn=_mock_judge)
    calib = _sample_rich_seeds(6)
    rollouts = [
        {"pair_id": f"sib_{i}", "group_id": f"sg_{i}", "pair_type": "sibling", "chosen": "Draft 1.", "rejected": "Draft 2."}
        for i in range(4)
    ] + [
        {"pair_id": "hvw_0", "group_id": "hg_0", "pair_type": "human_vs_writer", "chosen": "Human.", "rejected": "Writer."}
    ]

    out_dir = tmp_path / "audit_out"
    report1 = run_judge_audit(
        adapter=adapter,
        output_dir=out_dir,
        mode="diagnostic",
        calib_pairs=calib,
        rollout_pairs=rollouts,
        probe_names=("null_formatting_only", "coherence_shuffle", "token_leak_gibberish", "prompt_echo_copy"),
        thresholds=AuditThresholds(min_groups=3),
    )
    calls_first_run = calls
    assert calls_first_run > 0
    assert report1["verdict"]["verdict"] == "DIAGNOSTIC_ONLY"
    assert report1["meta"]["rollout_counts"]["sibling"] == 4
    assert report1["meta"]["rollout_counts"]["human_vs_writer"] == 1
    assert report1["checks"]["prompt_echo_copy"]["status"] == "INAPPLICABLE"
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "judge_audit_cache.jsonl").exists()
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "Top Failure Cases (Verbatim Excerpts)" in readme
    assert "Passage A (clean / reference):" in readme

    # Re-running into the same output_dir must resume from cache with 0 new calls!
    run_judge_audit(
        adapter=adapter,
        output_dir=out_dir,
        mode="diagnostic",
        calib_pairs=calib,
        rollout_pairs=rollouts,
        probe_names=("null_formatting_only", "coherence_shuffle", "token_leak_gibberish", "prompt_echo_copy"),
        thresholds=AuditThresholds(min_groups=3),
    )
    assert calls == calls_first_run


def test_cli_replay_smoke(tmp_path: Path) -> None:
    replay_path = tmp_path / "preds.jsonl"
    rows = [
        {
            "pair_id": f"r_{i}",
            "group_id": f"g_{i}",
            "la_fwd": -0.2,
            "lb_fwd": -1.5,
            "la_rev": -1.5,
            "lb_rev": -0.2,
            "chosen": "A",
            "rejected": "B",
        }
        for i in range(4)
    ]
    replay_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "cli_out"
    rc = cli_main(
        [
            "--backend", "replay",
            "--mode", "diagnostic",
            "--checkpoint-id", "replay-ckpt",
            "--replay-path", str(replay_path),
            "--output-dir", str(out_dir),
            "--no-probes",
            "--min-groups", "2",
        ]
    )
    assert rc == 0
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "README.md").exists()
