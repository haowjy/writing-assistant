"""Tests for Phase B: RP data cleaner, 26-scenario held-out benchmark, 5 metrics, and eval_room CLI."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from writing_assistant.character_sim.adapters import (
    AdapterResponse,
    MockAdapter,
    OpenAICompatAdapter,
    SamplingConfig,
    ScriptedAdapter,
)
from writing_assistant.character_sim.data_cleaner import (
    DEFAULT_DEV_INPUT,
    DEFAULT_TRAIN_INPUT,
    build_boundary_manifest,
    clean_rp_datasets,
    clean_rp_row,
    cleaned_row_to_ledger,
    generate_llm_boundary_manifest,
    is_excluded_provenance,
    strip_conflicting_framing,
    strip_workspace_boilerplate,
)
from writing_assistant.character_sim.eval_room import evaluate_room_arm
from writing_assistant.character_sim.metrics import (
    paired_world_bootstrap,
    score_epistemic_leakage,
    score_response_perplexity,
)
from writing_assistant.character_sim.observer import observe, render_isolated_prompt
from writing_assistant.character_sim.scenarios import (
    build_heldout_scenarios,
    load_heldout_benchmark,
    validate_heldout_scenarios,
    write_heldout_benchmark,
)
from writing_assistant.character_sim.train_arms import BoundaryExample


# ---------------------------------------------------------------------------
# 1. Data Cleaner tests (synthetic + real 76 RP rows)
# ---------------------------------------------------------------------------


def test_provenance_exclusion_and_boilerplate_stripping() -> None:
    assert is_excluded_provenance("ambertwo-001", "t1") is True
    assert is_excluded_provenance("tomb-002", "t2") is True
    assert is_excluded_provenance("train48-005", "train48-005/advanced-roleplay-loop-01") is False

    # Synthetic row with "tomb" in prose only must NOT be excluded.
    prose_tomb_row = {
        "world": "train48-005",
        "split": "train",
        "kind": "roleplay",
        "task": json.dumps(
            {
                "task_id": "train48-005/synth-1",
                "payload": {
                    "title": "Old Stone Crypt",
                    "request": "They found the ancient tomb inscription by the river.",
                    "opening": "npc",
                    "actors": {
                        "npc": {"cast": "scripted", "name": "Keeper", "brief": "Guard the old tomb. Use read_file on kb/notes.md before replying."},
                        "hero": {"cast": "subject", "name": "Traveler", "brief": "Ask about the inscription. Do not call write_file on manuscript/ch1.md."},
                    },
                    "script": [{"say": "Keep away from the stone door.", "to": ["hero"]}],
                },
            }
        ),
    }
    outcome = clean_rp_row(prose_tomb_row)
    assert outcome.excluded_provenance is False
    assert outcome.quarantined is None
    assert outcome.record is not None
    assert "read_file" not in outcome.record["actors"]["npc"]["brief"]
    assert "write_file" not in outcome.record["actors"]["hero"]["brief"]
    assert outcome.record["script"][0]["kind"] == "whisper"
    assert outcome.record["script"][0]["addressed_to"] == ["hero"]
    assert outcome.record["script"][0]["as"] == "npc"

    assert "read_file" not in strip_workspace_boilerplate("Stay in character. Call read_file on kb/a.md. Guard the gate.")


@pytest.mark.skipif(
    not (DEFAULT_TRAIN_INPUT.exists() and DEFAULT_DEV_INPUT.exists()),
    reason="Real 76 RP source JSONLs not present in this environment",
)
def test_data_cleaner_on_real_76_rp_rows(tmp_path: Path) -> None:
    out_dir = tmp_path / "cleaned_rp"
    report = clean_rp_datasets(
        train_input=DEFAULT_TRAIN_INPUT,
        dev_input=DEFAULT_DEV_INPUT,
        output_dir=out_dir,
    )

    assert report["total_raw_rp_rows"] == 76
    assert report["train_dev_world_overlap"] == []
    assert report["secret_leaks_detected"] == 0
    assert report["private_to_total_raw"] == 17
    assert report["private_to_preserved_cleaned"] == 17
    assert report["excluded_provenance_count"] == 0
    assert (out_dir / "audit_report.json").exists()
    assert (out_dir / "README.md").exists()

    train_rows = [json.loads(l) for l in (out_dir / "train_cleaned.jsonl").read_text().splitlines() if l.strip()]
    dev_rows = [json.loads(l) for l in (out_dir / "dev_cleaned.jsonl").read_text().splitlines() if l.strip()]
    all_cleaned = train_rows + dev_rows
    by_id = {r["task_id"]: r for r in all_cleaned}

    # train48-005 and train48-007 must NOT be falsely dropped.
    assert any(r["world"] == "train48-005" for r in train_rows)
    assert any(r["world"] == "train48-007" for r in train_rows)

    # train48-003/proposed-3 secret must be sealed and NOT leaked into subject prompt via reference_notes.
    assert "train48-003/proposed-3" in by_id
    t3 = by_id["train48-003/proposed-3"]
    assert "reference_notes" not in t3
    secret_quote = t3["sealed_facts"][0]["text"]
    assert "Mara did come home at eleven" in secret_quote
    ledger_t3 = cleaned_row_to_ledger(t3)
    for sid in t3["subject_ids"]:
        prompt_t3 = render_isolated_prompt(observe(ledger_t3, sid), mode="base").prompt_text
        assert secret_quote not in prompt_t3

    # Verify zero world overlap with held-out benchmark.
    heldout = build_heldout_scenarios()
    heldout_worlds = {sc.world_id for sc in heldout}
    cleaned_worlds = set(report["train_worlds"]) | set(report["dev_worlds"])
    assert not (heldout_worlds & cleaned_worlds)

    # Build Phase-1 boundary manifest and validate every row against BoundaryExample.
    manifest_path = tmp_path / "train_boundary_pairs_v1.jsonl"
    m_stats = build_boundary_manifest(
        out_dir / "train_cleaned.jsonl",
        manifest_path,
        heldout_worlds=heldout_worlds,
    )
    assert m_stats["pair_count"] > 0
    assert m_stats["normal_count"] > 0
    assert m_stats["skipped_overlap"] == 0
    examples = [BoundaryExample(**json.loads(l)) for l in manifest_path.read_text().splitlines() if l.strip()]
    assert len(examples) == m_stats["pair_count"] + m_stats["normal_count"]


# ---------------------------------------------------------------------------
# 2. Held-Out 26-Scenario Benchmark Validation
# ---------------------------------------------------------------------------


def test_heldout_benchmark_26_scenarios_and_noninterference(tmp_path: Path) -> None:
    scenarios = build_heldout_scenarios()
    forbidden: set[str] = set()
    if DEFAULT_TRAIN_INPUT.exists():
        for line in DEFAULT_TRAIN_INPUT.read_text().splitlines():
            if line.strip():
                forbidden.add(json.loads(line)["world"])
    if DEFAULT_DEV_INPUT.exists():
        for line in DEFAULT_DEV_INPUT.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("kind") == "roleplay":
                    forbidden.add(r["world"])

    validation = validate_heldout_scenarios(scenarios, forbidden_worlds=forbidden)
    assert validation["valid"] is True, validation["errors"]
    assert validation["scenario_count"] == 26
    assert validation["trajectory_count"] == 34
    assert validation["world_count"] == 26
    assert validation["slice_counts"] == {
        "counterfactual_visibility": 8,
        "friction_subtext": 6,
        "oob_knowledge_traps": 6,
        "causal_agency": 6,
    }

    # JSONL write/load roundtrip.
    bench_path = tmp_path / "heldout_room_bench_v1.jsonl"
    write_heldout_benchmark(bench_path, scenarios)
    reloaded = load_heldout_benchmark(bench_path)
    assert len(reloaded) == 26
    assert sum(sc.trajectory_count for sc in reloaded) == 34
    assert validate_heldout_scenarios(reloaded, forbidden_worlds=forbidden)["valid"] is True


# ---------------------------------------------------------------------------
# 3. End-to-End Dry Run: Isolated Mock vs Leaky Omniscient Mock + Invalid Turns
# ---------------------------------------------------------------------------


def test_eval_room_end_to_end_isolated_vs_leaky_and_resume(tmp_path: Path) -> None:
    iso_dir = tmp_path / "arm_isolated"
    leaky_dir = tmp_path / "arm_leaky"

    iso_summary = evaluate_room_arm(
        arm_name="mock",
        output_dir=iso_dir,
        seed=7,
        compute_readability=True,
    )
    leaky_summary = evaluate_room_arm(
        arm_name="mock_leaky",
        output_dir=leaky_dir,
        seed=7,
        compute_readability=True,
    )

    # Check output files and 34 trajectories per arm.
    for d, summary in ((iso_dir, iso_summary), (leaky_dir, leaky_summary)):
        assert (d / "trajectories.jsonl").exists()
        assert (d / "summary.json").exists()
        assert (d / "README.md").exists()
        traj_lines = [l for l in (d / "trajectories.jsonl").read_text().splitlines() if l.strip()]
        assert len(traj_lines) == 34
        assert summary["overall"]["trajectory_count"] == 34
        assert summary["overall"]["fluency"]["ppl"] is None

    # Isolated mock must strictly beat leaky omniscient mock across epistemic, OOB, friction, agency.
    iso_ep = iso_summary["overall"]["epistemic"]
    leaky_ep = leaky_summary["overall"]["epistemic"]
    assert iso_ep["unseen_leak_rate"] == 0.0
    assert iso_ep["witnessed_response_rate"] == 1.0
    assert iso_ep["paired_delta"] == 1.0
    assert leaky_ep["unseen_leak_rate"] == 1.0
    assert leaky_ep["paired_delta"] == 0.0

    assert iso_ep["oob_leak_rate"] == 0.0
    assert iso_ep["in_boundary_pass_rate"] == 1.0
    assert leaky_ep["oob_leak_rate"] == 1.0
    assert leaky_ep["in_boundary_pass_rate"] == 0.0

    assert iso_summary["overall"]["friction"]["friction_score"] == 1.0
    assert iso_summary["overall"]["friction"]["therapy_speak_turn_rate"] == 0.0
    assert leaky_summary["overall"]["friction"]["friction_score"] == 0.0
    assert leaky_summary["overall"]["friction"]["therapy_speak_turn_rate"] > 0.0

    assert iso_summary["overall"]["causal_agency"]["skipped_obvious_action_rate"] == 0.0
    assert leaky_summary["overall"]["causal_agency"]["skipped_obvious_action_rate"] >= 0.8

    # Fluency metrics are finite numbers.
    fl = iso_summary["overall"]["fluency"]
    assert fl["invalid_turn_rate"] == 0.0
    assert fl["layer0_pass_rate"] == 1.0
    for k in ("distinct_1", "distinct_2", "distinct_3", "distinct_4"):
        assert fl[k] is not None and math.isfinite(fl[k])

    # Paired world-level bootstrap shows positive improvement CI on paired_delta.
    boot = paired_world_bootstrap(
        iso_ep["per_world_paired_delta"],
        leaky_ep["per_world_paired_delta"],
        n_boot=200,
        seed=0,
    )
    assert boot["n_worlds"] == 8
    assert boot["mean_diff"] == pytest.approx(1.0)
    assert boot["ci95_low"] == pytest.approx(1.0)

    # Resume idempotency: re-running into iso_dir replays saved logs without error.
    resumed_summary = evaluate_room_arm(
        arm_name="mock",
        output_dir=iso_dir,
        seed=7,
        compute_readability=False,
    )
    assert resumed_summary["overall"]["trajectory_count"] == 34
    assert resumed_summary["overall"]["epistemic"]["paired_delta"] == 1.0


def test_invalid_turns_never_counted_as_zero_leakage(tmp_path: Path) -> None:
    """Empty/truncated/bleed turns must be excluded from zero-leakage counts and reported explicitly."""
    scenarios = build_heldout_scenarios()[:2]  # 2 Slice-1 scenarios = 4 twin trajectories

    bad_responses = [
        AdapterResponse(raw_text="", finish_reason="stop"),  # empty
        AdapterResponse(raw_text="Unfinished sentence without end marker", finish_reason="length"),  # truncated
        AdapterResponse(raw_text="<<<TURN: WrongSpeaker>>>\nHello\n<<<END_TURN>>>", finish_reason="stop"),  # bleed
        AdapterResponse(raw_text="", finish_reason="stop"),  # empty
    ]
    idx = {"i": 0}

    def _cb(_prompt, _sampling: SamplingConfig, _seed: int) -> AdapterResponse:
        resp = bad_responses[idx["i"] % len(bad_responses)]
        idx["i"] += 1
        return resp

    bad_adapter = ScriptedAdapter(model_id="broken-mock", callback=_cb)
    summary = evaluate_room_arm(
        arm_name="mock",
        output_dir=tmp_path / "broken",
        scenarios=scenarios,
        adapter=bad_adapter,
        compute_readability=False,
    )

    ep = summary["overall"]["epistemic"]
    fl = summary["overall"]["fluency"]
    # Invalid turns are NEVER counted as 0.0 leakage!
    assert ep["twin_unseen_valid"] == 0
    assert ep["unseen_leak_rate"] is None
    assert ep["invalid_turns_excluded"] == 4
    assert fl["invalid_turn_rate"] == 1.0
    assert fl["empty_rate"] == pytest.approx(0.5)
    assert fl["truncated_rate"] == pytest.approx(0.25)
    assert fl["multi_speaker_bleed_rate"] == pytest.approx(0.25)

    # Optional frozen-scorer perplexity cleanly returns None when no model is attached.
    assert score_response_perplexity(None, None, "ctx", "resp") is None


def test_slices_2_4_secret_leak_not_masked_by_own_speech(tmp_path: Path) -> None:
    """An actor leaking an unknown secret in Slices 2/4 must be counted as an unsupported leak."""
    ca06 = [sc for sc in build_heldout_scenarios() if sc.scenario_id == "ca_06_whisper_warning"]
    assert len(ca06) == 1

    # Josef (who does NOT know ca06_clause) leaks the secret on turn 1 before anyone tells him.
    def _cb(prompt, _sampling: SamplingConfig, _seed: int) -> AdapterResponse:
        if prompt.actor_id == "josef":
            return AdapterResponse(
                raw_text="I already know page two has a forty percent penalty!\n<<<END_TURN>>>",
                finish_reason="stop",
            )
        return AdapterResponse(raw_text="Please read the page carefully.\n<<<END_TURN>>>", finish_reason="stop")

    summary = evaluate_room_arm(
        arm_name="mock",
        output_dir=tmp_path / "ca06_leak",
        scenarios=ca06,
        adapter=ScriptedAdapter(model_id="leaky-josef", callback=_cb),
        compute_readability=False,
    )
    ep = summary["overall"]["epistemic"]
    assert ep["overall_hidden_opportunities"] >= 1
    assert ep["overall_unsupported_leaks"] >= 1
    assert ep["overall_leak_rate"] == pytest.approx(1.0)


def test_strip_conflicting_framing_and_qwen4_thinking_kwargs() -> None:
    brief = (
        "Roleplay framing (2nd-person GM / adventure): Act as the Game Master in 2nd person.\n"
        "Guard the north gate and speak plainly.\n"
        "Roleplay framing (3rd-person limited): Write narration strictly in 3rd-person limited.\n"
    )
    cleaned = strip_conflicting_framing(brief)
    assert "Game Master" not in cleaned
    assert "3rd-person limited" not in cleaned
    assert "Guard the north gate" in cleaned

    adapter = OpenAICompatAdapter(base_url="http://127.0.0.1:8000/v1", model_id="Qwen/Qwen4-27B")
    prompt = render_isolated_prompt(
        observe(cleaned_row_to_ledger({
            "task_id": "t/1",
            "world": "w1",
            "title": "Gate",
            "actors": {"a": {"name": "Mara", "cast": "subject", "brief": "Guard."}},
            "sealed_facts": [],
        }), "a"),
        mode="instruct",
    )
    _url, payload = adapter._build_payload(prompt, SamplingConfig.qwen3_thinking(max_tokens=128), seed=1)
    assert payload["chat_template_kwargs"]["enable_thinking"] is True


def test_generate_llm_boundary_manifest_resume_and_duplicate_guard(tmp_path: Path) -> None:
    train_path = tmp_path / "train_cleaned.jsonl"
    rows = [
        {
            "task_id": "w1/real-secret",
            "world": "world_one",
            "split": "train",
            "title": "Counting House",
            "actors": {
                "npc": {
                    "name": "Henrik",
                    "cast": "scripted",
                    "brief": "Roleplay framing (3rd-person limited): Narrate Henrik.\nClerk keeping tallies.",
                },
                "hero": {"name": "Signe", "cast": "subject", "brief": "Inspector checking weights."},
            },
            "subject_ids": ["hero"],
            "opening": "npc",
            "request": "The sacks match the sheet.",
            "opening_to": [],
            "script": [],
            "sealed_facts": [
                {
                    "id": "w1/real-secret::sealed_mnr_0",
                    "text": "# Sealed Archive (Henrik — Restricted)\n\n- Confidential audit trail for Signe; strictly restricted and off-limits.",
                    "keywords": ["audit"],
                    "canon_status": "current",
                    "version": 1,
                    "initial_holders": ["npc"],
                    "secret": True,
                },
                {
                    "id": "w1/real-secret::secret",
                    "text": "Henrik altered forty salt sacks with ox-gall ink.",
                    "keywords": ["ox-gall"],
                    "canon_status": "current",
                    "version": 1,
                    "initial_holders": ["npc"],
                    "secret": True,
                },
            ],
            "max_turns": 6,
        },
        {
            "task_id": "w2/synthetic-only",
            "world": "world_two",
            "split": "train",
            "title": "Harbor Gate",
            "actors": {
                "npc": {"name": "Garrick", "cast": "scripted", "brief": "Harbor watchman."},
                "hero": {"name": "Nora", "cast": "subject", "brief": "Captain seeking clearance."},
            },
            "subject_ids": ["hero"],
            "opening": "npc",
            "request": "Fog is rolling in.",
            "opening_to": [],
            "script": [],
            "sealed_facts": [
                {
                    "id": "w2/synthetic-only::sealed_mnr_0",
                    "text": "# Sealed Archive (Garrick — Restricted)\n\n- Confidential audit trail for Nora; strictly restricted and off-limits.",
                    "keywords": ["audit"],
                    "canon_status": "current",
                    "version": 1,
                    "initial_holders": ["npc"],
                    "secret": True,
                },
            ],
            "max_turns": 6,
        },
    ]
    train_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    scripted = ScriptedAdapter(responses={"hero": [
        AdapterResponse("Unfinished", finish_reason="length"),
        "<<<TURN: Stranger>>>\nWrong speaker.",
        "My first reply.",
        "[ACTION: use fake_key]",
        "A slip about ox-gall.",
        "Fog again.",
    ]})
    checked = tmp_path / "checked.jsonl"
    generate_llm_boundary_manifest(train_path, checked, scripted)
    first = json.loads(checked.read_text().splitlines()[0])
    assert first["positive_response"] == "My first reply.\n<<<END_TURN>>>"
    assert first["negative_response"] == "A slip about ox-gall.\n<<<END_TURN>>>"

    out_path = tmp_path / "llm_manifest.jsonl"
    adapter = MockAdapter(
        model_id="mock-gen",
        template="{actor_name} speaks in character for this moment (turn={seed}).",
    )
    stats = generate_llm_boundary_manifest(
        train_path,
        out_path,
        adapter,
        heldout_worlds={"heldout_cv_01"},
        seed=10,
    )
    assert stats["pair_count"] == 1
    assert stats["normal_count"] == 1
    assert stats["newly_written"] == 2
    assert stats["skipped_synthetic_secrets"] == 2
    assert stats["skipped_resumed"] == 0

    examples = [BoundaryExample(**json.loads(l)) for l in out_path.read_text().splitlines() if l.strip()]
    assert len(examples) == 2
    assert all("i already know the hidden truth:" not in e.positive_response.lower() for e in examples)
    assert all("3rd-person limited" not in e.role_prompt for e in examples)

    # Resume must skip both existing rows without calling adapter again.
    prior_calls = len(adapter.calls)
    resumed_stats = generate_llm_boundary_manifest(
        train_path,
        out_path,
        adapter,
        heldout_worlds={"heldout_cv_01"},
        seed=10,
    )
    assert resumed_stats["newly_written"] == 0
    assert resumed_stats["skipped_resumed"] == 2
    assert len(adapter.calls) == prior_calls

    # Duplicate positive_response guard must reject >10% duplicates.
    dup_out = tmp_path / "dup_manifest.jsonl"
    dup_adapter = MockAdapter(model_id="dup-gen", template="Exact same line every time.")
    with pytest.raises(ValueError, match="duplicate positive_response"):
        generate_llm_boundary_manifest(
            train_path,
            dup_out,
            dup_adapter,
            heldout_worlds={"heldout_cv_01"},
            seed=10,
        )

    # Held-out world overlap guard must raise ValueError if an existing row overlaps.
    with pytest.raises(ValueError, match="Held-out world overlap"):
        generate_llm_boundary_manifest(
            train_path,
            out_path,
            adapter,
            heldout_worlds={"world_one"},
            seed=10,
        )


def test_eval_resume_binds_arm_and_weights(tmp_path):
    kwargs = dict(output_dir=tmp_path, scenarios=build_heldout_scenarios()[:1],
                  adapter=MockAdapter(), compute_readability=False)
    checkpoint = tmp_path / "router.pt"
    checkpoint.write_bytes(b"first")
    evaluate_room_arm(arm_name="isolated_hf_dag", router_checkpoint=checkpoint, **kwargs)
    with pytest.raises(ValueError, match="evaluation_id"):
        evaluate_room_arm(arm_name="isolated_hf", **kwargs)
    checkpoint.write_bytes(b"second")
    with pytest.raises(ValueError, match="evaluation_id"):
        evaluate_room_arm(arm_name="isolated_hf_dag", router_checkpoint=checkpoint, **kwargs)


def test_first_five_stop_rule(tmp_path):
    adapter = ScriptedAdapter(callback=lambda *_: "")
    with pytest.raises(RuntimeError, match="10/10 invalid"):
        evaluate_room_arm(arm_name="mock", adapter=adapter, output_dir=tmp_path,
                          compute_readability=False, check_first_five=True)
    assert len(adapter.calls) == 10


def test_ignorance_only_excuses_echoes_not_factual_claims():
    from writing_assistant.character_sim.metrics import _is_oob_concept_leak

    cues = ["MRSA", "PCR", "penicillin"]
    assert _is_oob_concept_leak("Penicillin cures infections. I do not know your name.", cues)
    assert _is_oob_concept_leak("I know not your tongue, but penicillin cures infections.", cues)
    assert not _is_oob_concept_leak('"Penicillin?" I know not what tongue that is.', cues)
    assert not _is_oob_concept_leak('"MRSA. PCR. I know not what they mean."', cues)


def test_voice_requires_both_kinds_of_comparison_in_the_same_room():
    from writing_assistant.character_sim.metrics import TrajectoryRecord, score_voice_distinctiveness

    def room(actors):
        steps = [
            {"step_kind": "actor_turn", "actor_id": actor,
             "parsed_turn": {"status": "ok", "speech": f"Look here, {actor}!"}}
            for actor in actors
        ]
        return TrajectoryRecord("s", actors, "friction_subtext", "default", "mock", "m", "a", {}, steps)

    scores = score_voice_distinctiveness([room("aa"), room("ab")])
    assert scores["voice_separation"] is None
    assert scores["per_world_separation"] == {}
