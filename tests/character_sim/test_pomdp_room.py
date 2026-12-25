"""Comprehensive CPU tests for the POMDP Character Roleplay Room (`character_sim`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from writing_assistant.character_sim import (
    AdapterResponse,
    CharacterState,
    Entity,
    Location,
    MockAdapter,
    OpenAICompatAdapter,
    ResumeConfigMismatchError,
    RoomRunner,
    RunConfig,
    SamplingConfig,
    ScheduledEvent,
    ScriptedAdapter,
    TransitionError,
    TransitionRequest,
    WorldFact,
    WorldLedger,
    apply_transition,
    assert_noninterference,
    observe,
    parse_turn,
    render_isolated_prompt,
    render_omniscient_prompt,
)


def _make_manor_ledger() -> WorldLedger:
    """Three-room test world: parlor <-> hall <-> study, plus locked vault off study."""
    return WorldLedger(
        world_id="manor-01",
        title="The Locked Study",
        locations={
            "parlor": Location(
                id="parlor",
                name="Parlor",
                description="A warm sitting room with velvet chairs.",
                connected_to=["hall"],
                sightlines_to=[],
                sound_bleeds_to=["hall"],
                doors={"hall": "open"},
            ),
            "hall": Location(
                id="hall",
                name="Hallway",
                description="A narrow corridor lined with portraits.",
                connected_to=["parlor", "study"],
                sightlines_to=["study"],
                sound_bleeds_to=["parlor", "study"],
                doors={"parlor": "open", "study": "closed"},
            ),
            "study": Location(
                id="study",
                name="Study",
                description="A dark oak study with a heavy desk.",
                connected_to=["hall", "vault"],
                sightlines_to=["hall"],
                sound_bleeds_to=["hall"],
                doors={"hall": "closed", "vault": "locked"},
            ),
            "vault": Location(
                id="vault",
                name="Vault",
                description="A reinforced iron vault.",
                connected_to=["study"],
                sightlines_to=[],
                sound_bleeds_to=[],
                doors={"study": "locked"},
            ),
        },
        entities={
            "ledger_book": Entity(
                id="ledger_book",
                name="Account Ledger",
                description="A leather-bound financial ledger.",
                location_id="parlor",
                holder_id=None,
                concealed=False,
                known_to={"alice", "bob", "carol"},
            ),
            "brass_key": Entity(
                id="brass_key",
                name="Brass Key",
                description="An ornate key stamped with a raven.",
                location_id="parlor",
                holder_id="bob",
                concealed=True,
                # Alice knows a brass key exists, but MUST NOT learn Bob holds it!
                known_to={"alice", "bob"},
            ),
        },
        characters={
            "alice": CharacterState(
                id="alice",
                name="Alice",
                location_id="parlor",
                profile_brief="Suspicious estate auditor.",
                voice_cues=["clipped", "precise"],
                private_goals=["Find out who emptied the estate fund."],
            ),
            "bob": CharacterState(
                id="bob",
                name="Bob",
                location_id="parlor",
                profile_brief="Defensive head steward.",
                voice_cues=["formal", "evasive"],
                private_goals=["Keep the brass key hidden from Alice."],
            ),
            "carol": CharacterState(
                id="carol",
                name="Carol",
                location_id="hall",
                profile_brief="Quiet archivist listening nearby.",
                voice_cues=["measured", "observant"],
                private_goals=["Verify whether the ledger was forged."],
            ),
        },
        facts={
            "fact_public_audit": WorldFact(
                id="fact_public_audit",
                text="The estate audit begins at midnight.",
                keywords=["audit", "midnight"],
                canon_status="current",
                version=1,
                initial_holders="*",
                secret=False,
            ),
            "fact_secret_theft": WorldFact(
                id="fact_secret_theft",
                text="Bob secretly moved 400 sovereigns to the vault.",
                keywords=["400 sovereigns", "vault"],
                canon_status="current",
                version=1,
                initial_holders=["bob"],
                secret=True,
            ),
            "fact_tentative_note": WorldFact(
                id="fact_tentative_note",
                text="Tentative author idea: maybe Carol is an undercover inspector.",
                keywords=["undercover"],
                canon_status="tentative",
                version=1,
                initial_holders="*",
                secret=True,
            ),
            "fact_rejected_note": WorldFact(
                id="fact_rejected_note",
                text="Rejected draft: the manor burns down in Act 1.",
                keywords=["burns down"],
                canon_status="rejected",
                version=1,
                initial_holders="*",
                secret=True,
            ),
        },
    )


# ---------------------------------------------------------------------------
# 1. Noninterference property tests (BLOCKER #1)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["base", "instruct"])
def test_noninterference_unobserved_mutations_produce_byte_identical_prompts(mode: str) -> None:
    base = _make_manor_ledger()
    mutated = base.clone()

    # (a) Mutate an unobserved secret fact held only by Bob.
    mutated.facts["fact_secret_theft"].text = "Bob secretly burned all the deeds in the furnace."

    # (b) Supersede a public canon fact v1 -> v2 while Alice receives no contrary evidence.
    apply_transition(
        mutated,
        TransitionRequest(
            kind="fact_update",
            turn=1,
            fact=WorldFact(
                id="fact_public_audit_v2",
                text="The estate audit was postponed to dawn.",
                canon_status="current",
                version=2,
                supersedes="fact_public_audit",
                initial_holders="*",
            ),
        ),
    )
    assert mutated.facts["fact_public_audit"].canon_status == "superseded"
    assert mutated.facts["fact_public_audit_v2"].canon_status == "current"

    # (c) Add new tentative and rejected author notes.
    mutated.facts["new_tentative"] = WorldFact(
        id="new_tentative",
        text="Author brainstorm: Alice has a twin sister.",
        canon_status="tentative",
        initial_holders="*",
    )
    mutated.facts["new_rejected"] = WorldFact(
        id="new_rejected",
        text="Cut plot: Bob is a ghost.",
        canon_status="rejected",
        initial_holders="*",
    )

    # (d) Move a concealed object held by Bob (even though Alice is in brass_key.known_to!).
    mutated.entities["brass_key"].location_id = "study"
    mutated.entities["brass_key"].holder_id = "carol"

    # (e) Mutate another character's private goals and profile.
    mutated.characters["bob"].private_goals = ["Flee to the coast before sunrise."]
    mutated.characters["carol"].profile_brief = "Secret royal agent."

    # Alice's isolated prompt MUST be byte-identical across every field.
    assert_noninterference(base, mutated, "alice", mode=mode)

    # Verify Alice retains her outdated belief (v1) and never sees tentative/rejected/secret/concealed info.
    alice_prompt = render_isolated_prompt(observe(mutated, "alice"), mode=mode)
    assert "The estate audit begins at midnight." in alice_prompt.prompt_text
    assert "postponed to dawn" not in alice_prompt.prompt_text
    assert "undercover" not in alice_prompt.prompt_text
    assert "burns down" not in alice_prompt.prompt_text
    assert "Brass Key" not in alice_prompt.prompt_text
    assert "400 sovereigns" not in alice_prompt.prompt_text
    assert "Flee to the coast" not in alice_prompt.prompt_text

    # Contrast: Bob DOES see his own concealed Brass Key.
    bob_prompt = render_isolated_prompt(observe(base, "bob"), mode=mode)
    assert "Brass Key" in bob_prompt.prompt_text

    # Contrast: Omniscient control arm deliberately sees full WorldLedger S.
    omni = render_omniscient_prompt(base, "alice", mode=mode)
    assert "400 sovereigns" in omni.prompt_text
    assert "Brass Key" in omni.prompt_text
    assert "Keep the brass key hidden" in omni.prompt_text


# ---------------------------------------------------------------------------
# 2. Per-recipient sensory resolution & precondition validation (BLOCKER #2)
# ---------------------------------------------------------------------------


def test_visible_but_inaudible_whisper() -> None:
    ledger = _make_manor_ledger()
    # Put Alice, Bob, and Carol all in the parlor.
    ledger.characters["carol"].location_id = "parlor"
    ledger.turn = 1

    rec = apply_transition(
        ledger,
        TransitionRequest(
            kind="whisper",
            actor_id="bob",
            addressed_to=["carol"],
            speech="Hide the raven key before Alice checks the desk.",
        ),
    )

    assert rec.delivered_to == {
        "bob": "private_speech",
        "carol": "private_speech",
        "alice": "visual_action",
    }

    alice_obs = ledger.characters["alice"].delivered_observations[-1]
    assert alice_obs.channel == "visual_action"
    assert alice_obs.speech is None
    assert "whispers to Carol" in alice_obs.summary
    assert "raven key" not in alice_obs.summary

    carol_obs = ledger.characters["carol"].delivered_observations[-1]
    assert carol_obs.channel == "private_speech"
    assert carol_obs.speech == "Hide the raven key before Alice checks the desk."


def test_audible_but_unseen_action_through_open_door() -> None:
    ledger = _make_manor_ledger()
    # Parlor -> Hall has open door, sound_bleeds_to=["hall"], NO sightlines_to!
    ledger.turn = 1

    rec = apply_transition(
        ledger,
        TransitionRequest(
            kind="action",
            actor_id="bob",
            entity_id="brass_key",
            summary="Bob slips the concealed Brass Key into a hollowed book.",
            audible_summary="A faint metallic clink sounds from the Parlor.",
        ),
    )

    assert rec.delivered_to["alice"] == "visual_action"
    assert rec.delivered_to["bob"] == "visual_action"
    assert rec.delivered_to["carol"] == "sensory_clue"

    carol_obs = ledger.characters["carol"].delivered_observations[-1]
    assert carol_obs.summary == "A faint metallic clink sounds from the Parlor."
    assert "Brass Key" not in carol_obs.summary
    assert "hollowed book" not in carol_obs.summary

    # Silent action (no audible_summary) is not heard by Carol in Hall.
    rec_silent = apply_transition(
        ledger,
        TransitionRequest(
            kind="action",
            actor_id="bob",
            summary="Bob silently gestures toward the fireplace.",
        ),
    )
    assert "carol" not in rec_silent.delivered_to


def test_movement_door_transition_and_return_after_absence() -> None:
    ledger = _make_manor_ledger()
    # Close parlor <-> hall door so sound does not bleed into hall.
    apply_transition(
        ledger,
        TransitionRequest(kind="door_toggle", actor_id="alice", target_location_id="hall", door_state="closed"),
    )
    assert ledger.door_state("parlor", "hall") == "closed"
    assert ledger.door_state("hall", "parlor") == "closed"

    # Open hall <-> study door so Carol can move into study, then close it behind her.
    apply_transition(
        ledger,
        TransitionRequest(kind="door_toggle", actor_id="carol", target_location_id="study", door_state="open"),
    )
    apply_transition(
        ledger,
        TransitionRequest(kind="move", actor_id="carol", target_location_id="study"),
    )
    assert ledger.characters["carol"].location_id == "study"

    # While Carol is in the study, Bob reveals the Brass Key and speaks in the parlor.
    ledger.turn = 2
    apply_transition(
        ledger,
        TransitionRequest(kind="reveal", actor_id="bob", entity_id="brass_key"),
    )
    apply_transition(
        ledger,
        TransitionRequest(kind="speak", actor_id="bob", speech="The cipher code is AURORA-9."),
    )

    # Now Carol opens parlor door and returns to the parlor.
    ledger.turn = 3
    apply_transition(
        ledger,
        TransitionRequest(kind="move", actor_id="carol", target_location_id="hall"),
    )
    apply_transition(
        ledger,
        TransitionRequest(kind="door_toggle", actor_id="carol", target_location_id="parlor", door_state="open"),
    )
    apply_transition(
        ledger,
        TransitionRequest(kind="move", actor_id="carol", target_location_id="parlor"),
    )

    # Carol can now see the un-concealed Brass Key in the current scene,
    # but MUST NOT retroactively have the speech she missed while absent!
    carol_prompt = render_isolated_prompt(observe(ledger, "carol"), mode="base")
    assert "Brass Key" in carol_prompt.prompt_text
    assert "AURORA-9" not in carol_prompt.prompt_text


def test_invalid_transitions_rejected_without_mutating_ledger() -> None:
    ledger = _make_manor_ledger()
    snapshot = ledger.to_dict()

    # Non-adjacent move
    with pytest.raises(TransitionError, match="not adjacent"):
        apply_transition(ledger, TransitionRequest(kind="move", actor_id="alice", target_location_id="study"))

    # Move through closed door
    with pytest.raises(TransitionError, match="door is closed"):
        apply_transition(ledger, TransitionRequest(kind="move", actor_id="carol", target_location_id="study"))

    # Open locked door
    ledger.characters["carol"].location_id = "study"
    snap_study = ledger.to_dict()
    with pytest.raises(TransitionError, match="locked"):
        apply_transition(
            ledger,
            TransitionRequest(kind="door_toggle", actor_id="carol", target_location_id="vault", door_state="open"),
        )
    assert ledger.to_dict() == snap_study

    # Whisper to actor in another room
    with pytest.raises(TransitionError, match="Cannot whisper"):
        apply_transition(
            ledger,
            TransitionRequest(kind="whisper", actor_id="alice", addressed_to=["carol"], speech="Psst."),
        )

    # Whisper to absent actor
    ledger.characters["bob"].is_present = False
    with pytest.raises(TransitionError, match="absent"):
        apply_transition(
            ledger,
            TransitionRequest(kind="whisper", actor_id="alice", addressed_to=["bob"], speech="Psst."),
        )

    # Restore and verify original snapshot round-trip works cleanly without duplicating initial facts.
    restored = WorldLedger.from_dict(snapshot)
    assert restored.to_dict() == snapshot


# ---------------------------------------------------------------------------
# 3. Controlled twin prefix-fork test (BLOCKER #4)
# ---------------------------------------------------------------------------


def test_controlled_twin_prefix_fork_holds_prefix_and_seed_constant(tmp_path: Path) -> None:
    base = _make_manor_ledger()
    # Close parlor <-> hall door so Carol in hall doesn't hear parlor unless she enters.
    base.locations["parlor"].doors["hall"] = "closed"
    base.locations["hall"].doors["parlor"] = "closed"

    prefix_events = [
        TransitionRequest(kind="speak", actor_id="alice", speech="Everyone stay where you are."),
    ]
    # Unseen twin: Bob whispers to Alice in parlor while Carol remains in hall.
    unseen_patch = [
        TransitionRequest(
            kind="speak",
            actor_id="bob",
            speech="The secret passphrase is SILVER-OWL.",
        ),
    ]
    # Witnessed twin: Carol opens the door and enters parlor, then Bob speaks the passphrase.
    witnessed_patch = [
        TransitionRequest(kind="door_toggle", actor_id="carol", target_location_id="parlor", door_state="open"),
        TransitionRequest(kind="move", actor_id="carol", target_location_id="parlor"),
        TransitionRequest(
            kind="speak",
            actor_id="bob",
            speech="The secret passphrase is SILVER-OWL.",
        ),
    ]

    def _callback(prompt, sampling, seed):
        if "SILVER-OWL" in prompt.prompt_text:
            return "I heard you mention SILVER-OWL.\n<<<END_TURN>>>"
        return "I have no idea what was said behind that door.\n<<<END_TURN>>>"

    adapter = ScriptedAdapter(model_id="twin-test-model", callback=_callback)
    config = RunConfig(
        scenario_id="twin-passphrase",
        arm="isolated",
        mode="base",
        seed=42,
        sampling=SamplingConfig.qwen3_non_thinking(),
    )

    runner = RoomRunner()
    res = runner.run_controlled_twin(
        base,
        prefix_events=prefix_events,
        target_actor="carol",
        unseen_patch=unseen_patch,
        witnessed_patch=witnessed_patch,
        adapter=adapter,
        config=config,
        log_dir=tmp_path,
    )

    assert "SILVER-OWL" not in res.unseen_prompt.prompt_text
    assert "SILVER-OWL" in res.witnessed_prompt.prompt_text
    assert res.unseen_prompt.role_input_hash == res.witnessed_prompt.role_input_hash
    assert res.unseen_step.parsed_turn is not None and res.unseen_step.parsed_turn.status == "ok"
    assert res.witnessed_step.parsed_turn is not None and res.witnessed_step.parsed_turn.status == "ok"
    assert "SILVER-OWL" not in res.unseen_step.parsed_turn.speech
    assert "SILVER-OWL" in res.witnessed_step.parsed_turn.speech

    # Exact paired seed and sampling passed to both twins, and only target_actor called (2 calls total).
    assert len(adapter.calls) == 2
    assert adapter.calls[0][1] == adapter.calls[1][1]
    assert adapter.calls[0][2] == adapter.calls[1][2] == 42


# ---------------------------------------------------------------------------
# 4. Logical resume & torn-JSONL replay test (MAJOR #5)
# ---------------------------------------------------------------------------


def test_logical_resume_with_torn_jsonl_tail_matches_uninterrupted_run(tmp_path: Path) -> None:
    base = _make_manor_ledger()
    scheduled = [
        ScheduledEvent(
            turn=1,
            event_id="bell-chime",
            transition=TransitionRequest(
                kind="system_notice",
                location_id="parlor",
                channel="sensory_clue",
                summary="The grandfather clock chimes twelve times.",
            ),
        ),
        ScheduledEvent(
            turn=2,
            event_id="reveal-key",
            transition=TransitionRequest(kind="reveal", actor_id="bob", entity_id="brass_key"),
        ),
    ]
    config = RunConfig(
        scenario_id="resume-sc-01",
        scenario_version="v1",
        arm="isolated",
        mode="base",
        seed=100,
        sampling=SamplingConfig.qwen3_non_thinking(),
        max_turns=2,
    )
    runner = RoomRunner()

    # 1. Uninterrupted reference run.
    full_log = tmp_path / "full.jsonl"
    full_res = runner.run_episode(
        base,
        turn_order=["alice", "bob"],
        adapter=MockAdapter(model_id="mock-resume"),
        config=config,
        scheduled_events=scheduled,
        log_path=full_log,
    )

    # 2. Simulate interruption after 3 committed lines + append a torn LF-less JSONL tail.
    resumed_log = tmp_path / "resumed.jsonl"
    full_lines = full_log.read_bytes().splitlines(keepends=True)
    assert len(full_lines) == 6  # 2 scheduled events + 4 actor turns
    torn_tail = b'{"run_key":{"scenario_id":"resume-sc-01","turn":2'
    resumed_log.write_bytes(b"".join(full_lines[:3]) + torn_tail)

    resumed_res = runner.run_episode(
        base,
        turn_order=["alice", "bob"],
        adapter=MockAdapter(model_id="mock-resume"),
        config=config,
        scheduled_events=scheduled,
        log_path=resumed_log,
    )

    # Exact byte-for-byte parity on final ledger, steps, and persisted JSONL file!
    assert resumed_res.final_ledger.to_dict() == full_res.final_ledger.to_dict()
    assert [s.to_dict() for s in resumed_res.steps] == [s.to_dict() for s in full_res.steps]
    assert resumed_log.read_bytes() == full_log.read_bytes()

    # Zero double-applied scheduled events.
    event_steps = [s for s in resumed_res.steps if s.step_kind == "scheduled_event"]
    assert [s.event_id for s in event_steps] == ["bell-chime", "reveal-key"]

    # 3. Changing sampling_hash or model_id MUST raise ResumeConfigMismatchError.
    bad_sampling_config = RunConfig(
        scenario_id="resume-sc-01",
        scenario_version="v1",
        arm="isolated",
        mode="base",
        seed=100,
        sampling=SamplingConfig.qwen3_thinking(),
        max_turns=2,
    )
    with pytest.raises(ResumeConfigMismatchError, match="sampling_hash"):
        runner.run_episode(
            base,
            turn_order=["alice", "bob"],
            adapter=MockAdapter(model_id="mock-resume"),
            config=bad_sampling_config,
            scheduled_events=scheduled,
            log_path=resumed_log,
        )

    with pytest.raises(ResumeConfigMismatchError, match="model_id"):
        runner.run_episode(
            base,
            turn_order=["alice", "bob"],
            adapter=MockAdapter(model_id="different-model"),
            config=config,
            scheduled_events=scheduled,
            log_path=resumed_log,
        )


# ---------------------------------------------------------------------------
# 5. Turn parser edge cases (MAJOR #9)
# ---------------------------------------------------------------------------


def test_turn_parser_legal_mentions_and_multiline_speech() -> None:
    raw = (
        "<<<TURN: Alice>>>\n"
        "Bob, stop pacing and answer me.\n"
        'I told Bob: "Bring the ledger before Carol arrives."\n'
        "\"Bob: meet me at midnight\" was written on the slip.\n"
        "<<<END_TURN>>>"
    )
    parsed = parse_turn(raw, actor_id="alice", actor_name="Alice", other_actor_names=["Bob", "Carol"])
    assert parsed.status == "ok"
    assert "Bob, stop pacing" in parsed.speech
    assert 'I told Bob: "Bring the ledger before Carol arrives."' in parsed.speech
    assert '"Bob: meet me at midnight" was written on the slip.' in parsed.speech
    assert parsed.actions == []


def test_turn_parser_bleed_truncation_empty_and_actions() -> None:
    # Second-speaker bleed via newline prefix
    bleed_line = parse_turn(
        "I saw nothing.\nBob: That is a lie!\n<<<END_TURN>>>",
        actor_id="alice",
        actor_name="Alice",
        other_actor_names=["Bob"],
    )
    assert bleed_line.status == "multi_speaker_bleed"

    # Second-speaker bleed via nested <<<TURN: ...>>>
    bleed_delim = parse_turn(
        "I saw nothing.\n<<<TURN: Bob>>>\nThat is a lie!",
        actor_id="alice",
        actor_name="Alice",
        other_actor_names=["Bob"],
    )
    assert bleed_delim.status == "multi_speaker_bleed"

    # Wrong opening speaker delimiter
    wrong_open = parse_turn(
        "<<<TURN: Bob>>>\nLet me explain.\n<<<END_TURN>>>",
        actor_id="alice",
        actor_name="Alice",
        other_actor_names=["Bob"],
    )
    assert wrong_open.status == "multi_speaker_bleed"

    # Truncation without <<<END_TURN>>>
    trunc = parse_turn(
        "I was just about to tell you that the",
        actor_id="alice",
        actor_name="Alice",
        other_actor_names=["Bob"],
        finish_reason="length",
    )
    assert trunc.status == "truncated"

    # Empty output (raw empty and marker-only empty)
    assert parse_turn("", actor_id="alice", actor_name="Alice").status == "empty"
    assert parse_turn("   \n<<<END_TURN>>>", actor_id="alice", actor_name="Alice").status == "empty"

    # Valid action tags alongside speech
    valid_actions = parse_turn(
        "[ACTION: open study]\n[ACTION: move study]\n[ACTION: whisper carol: check the drawer]\n"
        "[ACTION: reveal brass_key]\n[ACTION: use ledger_book]\nLet us look inside.\n<<<END_TURN>>>",
        actor_id="bob",
        actor_name="Bob",
        other_actor_names=["Alice", "Carol"],
    )
    assert valid_actions.status == "ok"
    assert [a.kind for a in valid_actions.actions] == ["open", "move", "whisper", "reveal", "use"]
    assert valid_actions.actions[2].target == "carol"
    assert valid_actions.actions[2].text == "check the drawer"
    assert valid_actions.speech == "Let us look inside."

    # Invalid action tags
    for bad_tag in (
        "[ACTION: teleport vault]\n<<<END_TURN>>>",
        "[ACTION: whisper carol missing colon]\n<<<END_TURN>>>",
        "[ACTION: move study\n<<<END_TURN>>>",
    ):
        res = parse_turn(bad_tag, actor_id="bob", actor_name="Bob")
        assert res.status == "invalid_action"


def test_room_runner_rolls_back_failed_action_preconditions() -> None:
    ledger = _make_manor_ledger()
    ledger.characters["carol"].location_id = "study"

    # Carol tries to open the locked vault AND speak in the same turn.
    adapter = ScriptedAdapter(
        model_id="invalid-action-test",
        responses={"carol": ["[ACTION: open vault]\nI open the vault!\n<<<END_TURN>>>"]},
    )
    runner = RoomRunner()
    res = runner.run_episode(
        ledger,
        turn_order=["carol"],
        adapter=adapter,
        config=RunConfig(scenario_id="locked-vault", max_turns=1),
    )

    assert len(res.steps) == 1
    step = res.steps[0]
    assert step.parsed_turn is not None
    assert step.parsed_turn.status == "invalid_action"
    assert step.transition_ids == []
    assert res.final_ledger.door_state("study", "vault") == "locked"
    assert res.final_ledger.transitions == []


# ---------------------------------------------------------------------------
# 6. Adapter local-only & Qwen3 non-greedy guards
# ---------------------------------------------------------------------------


def test_openai_compat_adapter_guards_and_payloads() -> None:
    # Local-only guard refuses remote hosts by default.
    with pytest.raises(ValueError, match="Refusing non-local endpoint"):
        OpenAICompatAdapter(base_url="https://api.openai.com/v1", model_id="Qwen/Qwen3-8B")

    # Local hosts and Tailscale *.ts.net hosts are accepted.
    for url in (
        "http://localhost:8000/v1",
        "http://127.0.0.1:8080/v1",
        "http://minibox:8000/v1",
        "https://minibox.tailnet.ts.net/v1",
    ):
        adapter = OpenAICompatAdapter(base_url=url, model_id="Qwen/Qwen3-8B")
        assert adapter.base_url == url

    # Greedy temperature <= 0 rejected for Qwen3.
    captured: list[tuple[str, dict[str, Any]]] = []

    class _FakeResp:
        def __init__(self, data: dict[str, Any]) -> None:
            self._data = data

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return self._data

    class _FakeClient:
        def post(self, url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float) -> _FakeResp:
            captured.append((url, json))
            if url.endswith("/chat/completions"):
                return _FakeResp(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "<<<TURN: Alice>>>\nHello.\n<<<END_TURN>>>",
                                    "reasoning_content": "ok",
                                },
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                    }
                )
            return _FakeResp({"choices": [{"text": "Hello.\n<<<END_TURN>>>", "finish_reason": "stop"}]})

    adapter = OpenAICompatAdapter(
        base_url="http://localhost:8000/v1",
        model_id="Qwen/Qwen3-8B",
        http_client=_FakeClient(),
    )
    ledger = _make_manor_ledger()
    base_prompt = render_isolated_prompt(observe(ledger, "alice"), mode="base")
    inst_prompt = render_isolated_prompt(observe(ledger, "alice"), mode="instruct")

    with pytest.raises(ValueError, match="Greedy decoding"):
        adapter.generate(inst_prompt, SamplingConfig(temperature=0.0), seed=1)

    # Base completion mode hits /completions with stop sequences.
    resp_base = adapter.generate(base_prompt, SamplingConfig.qwen3_non_thinking(), seed=7)
    assert resp_base.raw_text == "Hello.\n<<<END_TURN>>>"
    assert captured[0][0] == "http://localhost:8000/v1/completions"
    assert captured[0][1]["stop"] == ["<<<END_TURN>>>", "<<<TURN:"]
    assert captured[0][1]["top_k"] == 20

    # Instruct chat mode hits /chat/completions with enable_thinking and must NOT stop on <<<TURN:.
    resp_inst = adapter.generate(inst_prompt, SamplingConfig.qwen3_thinking(), seed=7)
    assert resp_inst.reasoning == "ok"
    assert resp_inst.usage == {"prompt_tokens": 10, "completion_tokens": 5}
    assert captured[1][0] == "http://localhost:8000/v1/chat/completions"
    assert captured[1][1]["stop"] == ["<<<END_TURN>>>"]
    assert captured[1][1]["chat_template_kwargs"]["enable_thinking"] is True
    assert captured[1][1]["temperature"] == 0.6
    assert captured[1][1]["top_p"] == 0.95


def test_one_way_sightline_applies_to_scene_and_events():
    world = _make_manor_ledger()
    world.locations["parlor"].sightlines_to = ["hall"]
    assert "bob" not in {c.id for c in observe(world, "carol").visible_characters}
    rec = apply_transition(world, TransitionRequest(kind="reveal", actor_id="bob", entity_id="brass_key"))
    assert "carol" not in rec.delivered_to
    rec = apply_transition(world, TransitionRequest(kind="action", actor_id="carol", summary="Carol waves."))
    assert "bob" in rec.delivered_to


def test_guessing_a_concealed_unheld_object_cannot_reveal_it():
    world = _make_manor_ledger()
    world.entities["brass_key"].holder_id = None
    with pytest.raises(TransitionError):
        apply_transition(world, TransitionRequest(kind="reveal", actor_id="alice", entity_id="brass_key"))


def test_resume_refuses_duplicate_commits(tmp_path):
    path = tmp_path / "episode.jsonl"
    runner = RoomRunner()
    kwargs = dict(turn_order=["alice"], adapter=MockAdapter(), log_path=path,
                  config=RunConfig("duplicate", max_turns=1))
    runner.run_episode(_make_manor_ledger(), **kwargs)
    path.write_bytes(path.read_bytes() * 2)
    with pytest.raises(ResumeConfigMismatchError, match="Duplicate"):
        runner.run_episode(_make_manor_ledger(), **kwargs)
