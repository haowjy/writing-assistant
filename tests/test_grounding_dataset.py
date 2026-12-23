"""Focused tests for Lane 2 grounding prompts, scoring, leakage, and surface audit."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from writing_assistant.grounding.dataset import (
    GroundingExclusionIndex,
    SceneWindow,
    _assign_by_quotas,
    _cap_windows,
    _cf_cache_key,
    _cf_length_bounds,
    _load_bundle,
    build_grounding_dataset,
    export_grounding_bundle,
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


def test_swap_debiased_score_logprobs() -> None:
    la, lb = extract_ab_logprobs([{"token": " A", "logprob": -0.2}, {"token": "B", "logprob": -2.0}])
    assert math.isclose(la, -0.2)
    assert math.isclose(lb, -2.0)

    assert extract_ab_logprobs({"A": -0.5}) == (-0.5, None)

    # Pure position bias cancels out completely (delta_ab == 0, p_a == 0.5)
    res_bias = swap_debiased_score(-0.1, -1.1, -0.1, -1.1, temperature=1.0)
    assert math.isclose(res_bias["delta_ab"], 0.0, abs_tol=1e-9)
    assert math.isclose(res_bias["pos_bias"], 1.0, abs_tol=1e-9)
    assert math.isclose(res_bias["p_a"], 0.5, abs_tol=1e-9)

    # Consistent preference for first passage
    res_pref = swap_debiased_score(-0.1, -2.1, -2.1, -0.1, temperature=2.0)
    assert math.isclose(res_pref["delta_ab"], 2.0, abs_tol=1e-9)
    assert math.isclose(res_pref["p_a"], sigmoid(1.0), abs_tol=1e-9)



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


def test_bundle_export_load_roundtrip_skip_cf(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import random

    from writing_assistant.grounding import dataset as ds_mod

    # Synthetic exclusions: one forbidden group and one forbidden text
    forbidden_text = "Forbidden held out passage that must never enter the exported bundle pool. " * 4
    ex = GroundingExclusionIndex(
        excluded_group_ids={"rr:banned"},
        excluded_text_hashes={text_prefix_hash(forbidden_text)},
    )
    monkeypatch.setattr(ds_mod, "load_grounding_exclusions", lambda *a, **kw: ex)

    tr_pair = make_pair_record(
        pair_id="ff_tr_0",
        group_id="ff:tr0",
        bucket="flawed_fictions_short",
        pillar="established_facts_causal",
        source="kahuja/flawed-fictions",
        context="",
        chosen="Clean train chosen text from flawed fictions with enough words for hashing.",
        rejected="Clean train rejected text from flawed fictions with enough words for hashing.",
    )
    va_pair = make_pair_record(
        pair_id="ff_va_0",
        group_id="ff:va0",
        bucket="flawed_fictions_short",
        pillar="established_facts_causal",
        source="kahuja/flawed-fictions",
        context="",
        chosen="Clean val chosen text from flawed fictions with distinct prefix for hashing.",
        rejected="Clean val rejected text from flawed fictions with distinct prefix for hashing.",
    )
    ev_pair = make_pair_record(
        pair_id="lcb_0",
        group_id="lcb_v0:0",
        bucket="longform_continuity_v0",
        pillar="established_facts_kb",
        source="silica-sapiens/longform-continuity-bench-v0",
        context="Earlier chapter context.",
        chosen="Clean eval chosen text from longform continuity with distinct prefix hash.",
        rejected="Clean eval rejected text from longform continuity with distinct prefix hash.",
    )
    monkeypatch.setattr(
        ds_mod,
        "load_flawed_fictions",
        lambda *a, **kw: {"train": [tr_pair], "val": [va_pair], "eval": []},
    )
    monkeypatch.setattr(
        ds_mod,
        "load_chapterbreak_ao3",
        lambda *a, **kw: {"train": [], "val": [], "eval": []},
    )
    monkeypatch.setattr(ds_mod, "load_longform_continuity_v0", lambda *a, **kw: [ev_pair])
    monkeypatch.setattr(ds_mod, "load_dev41_transfer", lambda *a, **kw: [])

    rr_windows = [
        SceneWindow(
            group_id="rr:banned",
            source="royalroad",
            context="ctx",
            scene="This window has a banned group id and must be stripped during export.",
            has_nonhuman=False,
        ),
        SceneWindow(
            group_id="rr:nonhuman_1",
            source="royalroad",
            context="Prior wolf pack context.",
            scene="The wolf sniffed the cold wind, claws digging into frozen bark as the pack moved.",
            has_nonhuman=True,
        ),
        SceneWindow(
            group_id="rr:human_1",
            source="royalroad",
            context="Prior human tavern context.",
            scene="Elena set the pewter cup beside the candle and watched the doorway across the room.",
            has_nonhuman=False,
        ),
    ]
    ms_windows = [
        SceneWindow(
            group_id="ms:forbidden_text",
            source="moviesum",
            context="ctx",
            scene=forbidden_text,
            has_nonhuman=False,
        ),
        SceneWindow(
            group_id="ms:human_1",
            source="moviesum",
            context="Prior station context.",
            scene="DETECTIVE: \"You left the locker unlocked.\" MARA: \"Nobody knew the number.\"",
            has_nonhuman=False,
        ),
    ]
    monkeypatch.setattr(ds_mod, "_extract_royalroad_windows", lambda *a, **kw: rr_windows)
    monkeypatch.setattr(ds_mod, "_extract_moviesum_windows", lambda *a, **kw: ms_windows)

    bundle_dir = tmp_path / "bundle"
    export_summary = export_grounding_bundle(
        bundle_dir=bundle_dir,
        smoke=True,
        seed=7,
        max_rr_windows=10,
        max_ms_windows=10,
        cp_root=tmp_path / "missing_cp",
        cache_dir=tmp_path / "missing_cache",
        data_v2_dir=tmp_path / "missing_data_v2",
        local_cache_dir=tmp_path / "missing_local",
        dev41_eval_path=tmp_path / "missing_dev41.jsonl",
        dev41_runs_dir=tmp_path / "missing_runs",
    )

    assert (bundle_dir / "natural_splits.json").exists()
    assert (bundle_dir / "windows.jsonl").exists()
    assert (bundle_dir / "exclusions_meta.json").exists()
    assert export_summary["window_counts"]["total"] == 3
    assert export_summary["window_counts"]["has_nonhuman"] == 1
    assert export_summary["leakage_checks"]["passed"] is True

    # Ensure cap helper preserves has_nonhuman=True windows first
    capped = _cap_windows(rr_windows[1:] + ms_windows[1:], 1, random.Random(7))
    assert len(capped) == 1 and capped[0].has_nonhuman is True

    # Loading from bundle must never call raw cache loaders
    def _fail(*args: object, **kwargs: object) -> object:
        raise AssertionError("Raw cache loader must not be called in --from-bundle mode")

    monkeypatch.setattr(ds_mod, "load_grounding_exclusions", _fail)
    monkeypatch.setattr(ds_mod, "load_flawed_fictions", _fail)
    monkeypatch.setattr(ds_mod, "_extract_royalroad_windows", _fail)

    out_dir = tmp_path / "out"
    manifest = build_grounding_dataset(
        output_dir=out_dir,
        smoke=True,
        skip_cf=True,
        seed=7,
        from_bundle=bundle_dir,
    )
    assert manifest["leakage_checks"]["passed"] is True
    assert manifest["counts"] == export_summary["natural_counts"]
    assert (out_dir / "train_pairs.jsonl").exists()
    assert (out_dir / "val_pairs.jsonl").exists()
    assert (out_dir / "eval_pairs.jsonl").exists()
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "README.md").exists()

    # Verify clean_human_fp was not duplicated
    eval_rows = [json.loads(line) for line in (out_dir / "eval_pairs.jsonl").read_text().splitlines() if line.strip()]
    clean_fp_ids = [r["pair_id"] for r in eval_rows if r["bucket"] == "clean_human_fp"]
    assert len(clean_fp_ids) == len(set(clean_fp_ids))

    # Loaded bundle exclusions still catch intentional overlap
    _, _, loaded_ex = _load_bundle(bundle_dir)
    leaked_tr = [dict(tr_pair, group_id="rr:banned")]
    with pytest.raises(ValueError, match="train_excluded_groups"):
        verify_zero_leakage(leaked_tr, [va_pair], [ev_pair], loaded_ex)


def test_assign_by_quotas_eval_first() -> None:
    import random

    ex = GroundingExclusionIndex()
    items = [
        make_pair_record(
            pair_id=f"p_{i}",
            group_id=f"g:{i}",
            bucket="flawed_fictions_long",
            pillar="established_facts_causal",
            source="kahuja/flawed-fictions",
            context="",
            chosen=f"Chosen story passage number {i} with distinct opening text for hashing.",
            rejected=f"Rejected story passage number {i} with distinct opening text for hashing.",
        )
        for i in range(60)
    ]

    # Only 60 available for (train=40, val=15, eval=45): eval must fill all 45 first,
    # then val fills 15, leaving train with 0.
    splits = _assign_by_quotas(items, (40, 15, 45), ex, random.Random(42))
    assert len(splits["eval"]) == 45
    assert len(splits["val"]) == 15
    assert len(splits["train"]) == 0


def test_surface_shortcut_audit_length_balanced_cf() -> None:
    base_sents = [
        "Mara crossed the wet courtyard toward the stone arch.",
        "She paused beside the iron lantern to check the latch.",
        "Rain drummed steadily against the slate roof overhead.",
        "Inside the hall, a single ledger lay open on the table.",
        "Footsteps echoed once from the gallery above her head.",
        "She closed the cover quietly and slipped the key away.",
    ]
    longer_extra = "She glanced back at the narrow door behind her before moving on."

    pairs: list[dict[str, object]] = []
    for i in range(40):
        chosen = " ".join(base_sents)
        if i % 2 == 0:
            # Longer rejected (~1.1x)
            rejected = f"{chosen} {longer_extra}"
            mode = "longer"
        else:
            # Shorter rejected (~0.9x)
            rejected = " ".join(base_sents[:-1])
            mode = "shorter"
        pairs.append(
            make_pair_record(
                pair_id=f"cf_{i:04d}",
                group_id=f"rr:{i}",
                bucket="cf_knowledge_leak",
                pillar="kb_tom_knowledge",
                source="cf:royalroad",
                context="Prior scene context.",
                chosen=chosen,
                rejected=rejected,
                extra_meta={"length_mode": mode},
            )
        )

    res = run_surface_shortcut_audit(pairs, n_splits=5, seed=42)
    acc = res["cf_overall"]["balanced_accuracy"]
    assert acc is not None and acc <= 0.65
    bucket_acc = res["per_bucket"]["cf_knowledge_leak"]["balanced_accuracy"]
    assert bucket_acc is not None and bucket_acc <= 0.65


def test_cf_length_mode_cache_keys_and_bounds() -> None:
    w = SceneWindow(
        group_id="rr:42",
        source="royalroad",
        context="Prior context.",
        scene="Original scene body.",
        has_nonhuman=False,
    )
    k_long = _cf_cache_key("cf_knowledge_leak", w, "qwen3-32b", "longer")
    k_short = _cf_cache_key("cf_knowledge_leak", w, "qwen3-32b", "shorter")
    assert k_long != k_short

    assert _cf_length_bounds("cf_knowledge_leak", "longer") == (1.00, 1.14)
    assert _cf_length_bounds("cf_therapy_speak", "longer") == (1.00, 1.16)
    assert _cf_length_bounds("cf_knowledge_leak", "shorter") == (0.84, 0.995)
    assert _cf_length_bounds("cf_therapy_speak", "shorter") == (0.84, 0.995)


def test_story_clusters_and_shingles(tmp_path):
    import random

    import pyarrow as pa

    from writing_assistant.grounding import dataset as ds

    story = " ".join(f"word{i}" for i in range(120))
    versions = [story, "An English Folk-Tale by Joseph Jacobs " + story.upper()]
    path = tmp_path / "stories.parquet"
    ds.pq.write_table(
        pa.table(
            {
                "story": versions * 2,
                "example_id": list(range(4)),
                "cont_error": [0, 0, 1, 1],
                "cont_error_expl": [""] * 4,
                "cont_error_lines": [""] * 4,
                "contradicted_lines": [""] * 4,
            }
        ),
        path,
    )
    pairs = ds._load_flawed_fictions_file(
        path, bucket="ff", max_words=200, rng=random.Random(42)
    )
    assert len(pairs) == 2 and pairs[0]["group_id"] == pairs[1]["group_id"]
    with pytest.raises(RuntimeError, match="train_eval_shingles"):
        verify_zero_leakage(
            [{"context": story}],
            [],
            [{"rejected": versions[1]}],
            GroundingExclusionIndex(),
        )


def test_heldout_surface_gate():
    from writing_assistant.grounding import dataset as ds

    cf = [{"bucket": "cf_length", "chosen": "word " * 60, "rejected": "short"}] * 30
    audit = ds.run_split_surface_shortcut_audit(cf, [], cf)
    assert audit["eval_cf_cv"] == audit["train_to_eval_cf"] == 1
    assert audit["heldout_cf_gate_passed"] is False
    inverted = [dict(p, chosen=p["rejected"], rejected=p["chosen"]) for p in cf]
    assert ds.run_split_surface_shortcut_audit(cf, [], inverted)["train_to_eval_cf"] == 0
    assert audit["eval_per_bucket"]["cf_length"]["n_pairs"] == 30
    assert (
        ds.run_split_surface_shortcut_audit(cf, [], cf[:3])["heldout_cf_gate_passed"]
        is None
    )


def test_standalone_controls():
    from writing_assistant.grounding import dataset as ds

    windows = [
        SceneWindow(f"rr:{i}", "rr", "prior", f"story{i} " * 30, False)
        for i in range(12)
    ]
    windows.insert(0, SceneWindow("rr:too_long", "rr", "prior", "long " * 36, False))
    splits = {"train": [], "val": [], "eval": []}
    ds._allocate_controls(splits, windows, ds.SMOKE_QUOTAS["clean_human_fp"])
    controls = splits["eval"] + splits["val"]
    assert len(splits["val"]) == 2 and len(controls) == 6
    assert len({g for p in controls for g in p["group_id"].split("__")}) == 12
    assert all(p["context"] == "" and p["chosen"] != p["rejected"] for p in controls)
    assert all("too_long" not in p["group_id"] for p in controls)
