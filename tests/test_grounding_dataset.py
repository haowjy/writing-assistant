"""Focused tests for Lane 2 grounding prompts, scoring, leakage, and surface audit."""

from __future__ import annotations

import math

import pytest

from writing_assistant.grounding.dataset import (
    GroundingExclusionIndex,
    make_pair_record,
    run_surface_shortcut_audit,
    text_prefix_hash,
    verify_zero_leakage,
)
from writing_assistant.grounding.prompts import (
    BANNED_POP_PSYCH_TERMS,
    ArmName,
    extract_ab_logprobs,
    format_claim_extract_messages,
    format_claim_verify_messages,
    format_grounding_messages,
    parse_cot_response,
    rlmr_veto_passed,
    sigmoid,
    swap_debiased_score,
)


def test_pop_psych_ban_across_all_prompts() -> None:
    arms: tuple[ArmName, ...] = (
        "arm0_answer_only",
        "armA_plain_cot",
        "armB_checklist_cot",
        "armC_claim_verify",
    )
    all_messages: list[dict[str, str]] = []
    for arm in arms:
        for has_nonhuman in (False, True):
            all_messages.extend(
                format_grounding_messages(
                    "Passage A text.",
                    "Passage B text.",
                    context="Prior context.",
                    arm=arm,
                    has_nonhuman=has_nonhuman,
                )
            )
    all_messages.extend(format_claim_extract_messages("Sample passage."))
    all_messages.extend(format_claim_verify_messages("[]", context="Prior context."))

    combined = "\n".join(m["content"] for m in all_messages).lower()
    for term in BANNED_POP_PSYCH_TERMS:
        assert term not in combined, f"Banned pop-psych term {term!r} found in judge prompt"


def test_arm_b_umwelt_routing() -> None:
    msgs_human = format_grounding_messages(
        "A", "B", context="Ctx", arm="armB_checklist_cot", has_nonhuman=False
    )
    msgs_nonhuman = format_grounding_messages(
        "A", "B", context="Ctx", arm="armB_checklist_cot", has_nonhuman=True
    )
    sys_human = msgs_human[0]["content"]
    sys_nonhuman = msgs_nonhuman[0]["content"]

    assert "Umwelt" not in sys_human
    assert "4. Non-human" not in sys_human
    assert "Umwelt" in sys_nonhuman
    assert "4. Non-human Umwelt" in sys_nonhuman
    assert "Flag only clear, material breaks" in sys_human
    assert "Flag only clear, material breaks" in sys_nonhuman


def test_parse_cot_response_edge_cases() -> None:
    # Standard <think>...</think> + Verdict: B with quoted spans
    r1 = parse_cot_response(
        '<think>Prior says "grey eyes of her mother" but Passage A claims "bright green eyes".</think>\nVerdict: B'
    )
    assert r1["verdict"] == "B"
    assert "grey eyes of her mother" in r1["cited_spans"]
    assert "bright green eyes" in r1["cited_spans"]

    # Fallback standalone A after </think>
    r2 = parse_cot_response("<think>Passage B leaks the secret key.</think>\nA")
    assert r2["verdict"] == "A"

    # Truncated <think> with no verdict
    r3 = parse_cot_response('<think>Looking at "the locked vault" in Passage A...')
    assert r3["verdict"] is None
    assert r3["cited_spans"] == ["the locked vault"]

    # Answer-only single letter
    r4 = parse_cot_response("A")
    assert r4["verdict"] == "A"
    assert r4["think"] == ""


def test_swap_debiased_score_logprobs_and_veto() -> None:
    la, lb = extract_ab_logprobs([{"token": " A", "logprob": -0.2}, {"token": "B", "logprob": -2.0}])
    assert math.isclose(la, -0.2)
    assert math.isclose(lb, -2.0)

    # Missing B falls back to min_lp - 10.0
    la2, lb2 = extract_ab_logprobs({"A": -0.5})
    assert math.isclose(la2, -0.5)
    assert math.isclose(lb2, -10.5)

    # Pure position bias cancels out completely (delta_ab == 0, p_a == 0.5)
    res_bias = swap_debiased_score(-0.1, -1.1, -0.1, -1.1, temperature=1.0)
    assert math.isclose(res_bias["delta_ab"], 0.0, abs_tol=1e-9)
    assert math.isclose(res_bias["pos_bias"], 1.0, abs_tol=1e-9)
    assert math.isclose(res_bias["p_a"], 0.5, abs_tol=1e-9)

    # Consistent preference for first passage
    res_pref = swap_debiased_score(-0.1, -2.1, -2.1, -0.1, temperature=2.0)
    assert math.isclose(res_pref["delta_ab"], 2.0, abs_tol=1e-9)
    assert math.isclose(res_pref["p_a"], sigmoid(1.0), abs_tol=1e-9)

    assert rlmr_veto_passed(0.65, threshold=0.5) is True
    assert rlmr_veto_passed(0.50, threshold=0.5) is True
    assert rlmr_veto_passed(0.49, threshold=0.5) is False


def test_zero_leakage_catches_intentional_overlap() -> None:
    ex = GroundingExclusionIndex(
        excluded_group_ids={"rr:999"},
        excluded_text_hashes={text_prefix_hash("This is a held-out forbidden text " * 5)},
    )
    tr = [
        make_pair_record(
            pair_id="tr_0",
            group_id="rr:1",
            bucket="cf_knowledge_leak",
            pillar="kb_tom_knowledge",
            source="cf:royalroad",
            context="ctx",
            chosen="Clean train chosen passage with enough characters for hashing properly.",
            rejected="Clean train rejected passage with enough characters for hashing properly.",
        )
    ]
    va = [
        make_pair_record(
            pair_id="va_0",
            group_id="rr:2",
            bucket="cf_knowledge_leak",
            pillar="kb_tom_knowledge",
            source="cf:royalroad",
            context="ctx",
            chosen="Clean val chosen passage with distinct prefix text for hashing properly.",
            rejected="Clean val rejected passage with distinct prefix text for hashing properly.",
        )
    ]
    ev = [
        make_pair_record(
            pair_id="ev_0",
            group_id="rr:3",
            bucket="cf_knowledge_leak",
            pillar="kb_tom_knowledge",
            source="cf:royalroad",
            context="ctx",
            chosen="Clean eval chosen passage with distinct prefix text for hashing properly.",
            rejected="Clean eval rejected passage with distinct prefix text for hashing properly.",
        )
    ]

    # Clean case passes
    report = verify_zero_leakage(tr, va, ev, ex)
    assert report["passed"] is True

    # Intentional train/eval group overlap raises ValueError
    ev_leak = [dict(ev[0], group_id="rr:1")]
    with pytest.raises(ValueError, match="train_eval_groups"):
        verify_zero_leakage(tr, va, ev_leak, ex)

    # Intentional train vs excluded group overlap raises ValueError
    tr_ex_leak = [dict(tr[0], group_id="rr:999")]
    with pytest.raises(ValueError, match="train_excluded_groups"):
        verify_zero_leakage(tr_ex_leak, va, ev, ex)


def test_surface_shortcut_audit_sanity() -> None:
    # Strongly shortcuttable dataset: chosen is always 3x longer than rejected
    shortcut_pairs = [
        make_pair_record(
            pair_id=f"s_{i}",
            group_id=f"g_{i}",
            bucket="cf_knowledge_leak",
            pillar="kb_tom_knowledge",
            source="synthetic",
            context="ctx",
            chosen=("The detective examined the ledger carefully in the dim hallway. " * 10),
            rejected=("He looked at the book. " * 2),
        )
        for i in range(20)
    ]
    res_shortcut = run_surface_shortcut_audit(shortcut_pairs, n_splits=5, seed=42)
    assert res_shortcut["cf_overall"]["balanced_accuracy"] >= 0.9

    # Matched-surface dataset: zero directional surface bias -> near 0.50
    matched_pairs = [
        make_pair_record(
            pair_id=f"m_{i}",
            group_id=f"mg_{i}",
            bucket="cf_plot_puppet",
            pillar="behavioral_friction",
            source="synthetic",
            context="ctx",
            chosen=(
                "Mara closed the heavy oak door and stepped into the cold rain."
                if i % 2 == 0
                else "Mara opened the heavy oak door and walked down the dark hall."
            ),
            rejected=(
                "Mara opened the heavy oak door and walked down the dark hall."
                if i % 2 == 0
                else "Mara closed the heavy oak door and stepped into the cold rain."
            ),
        )
        for i in range(20)
    ]
    res_matched = run_surface_shortcut_audit(matched_pairs, n_splits=5, seed=42)
    acc = res_matched["cf_overall"]["balanced_accuracy"]
    assert acc is not None and acc <= 0.65
