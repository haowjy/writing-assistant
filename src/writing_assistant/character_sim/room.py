"""Multi-turn POMDP Character Roleplay Room runner with controlled twins and logical resume.

Persists one committed transition record per step via `writing_assistant.append_log`
bound to `(scenario_id, scenario_version, model_id, arm, sampling_hash, seed, twin, turn)`,
so interrupted runs recover cleanly from torn JSONL tails without double-applying
scheduled events or mixing incompatible model/sampling configs. Use one writer per
log path; concurrent runs must use distinct output directories.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from writing_assistant.append_log import append_jsonl_record, read_records
from writing_assistant.character_sim.adapters import ActorAdapter, SamplingConfig
from writing_assistant.character_sim.ledger import (
    TransitionError,
    TransitionRecord,
    TransitionRequest,
    WorldLedger,
    apply_transition,
)
from writing_assistant.character_sim.observer import (
    PromptMode,
    RenderedPrompt,
    observe,
    render_isolated_prompt,
    render_omniscient_prompt,
)
from writing_assistant.character_sim.turn_parser import ParsedAction, ParsedTurn, parse_turn

ArmMode = Literal["isolated", "omniscient"]
StepKind = Literal["scheduled_event", "actor_turn"]


class ResumeConfigMismatchError(ValueError):
    """Raised when resuming a JSONL log whose run_key does not match the current config."""


@dataclass(frozen=True)
class ScheduledEvent:
    turn: int
    transition: TransitionRequest
    event_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": int(self.turn),
            "transition": self.transition.to_dict(),
            "event_id": self.event_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScheduledEvent:
        return cls(
            turn=int(data["turn"]),
            transition=TransitionRequest.from_dict(data["transition"]),
            event_id=str(data.get("event_id", "")),
        )


@dataclass(frozen=True)
class RunConfig:
    scenario_id: str
    scenario_version: str = "v1"
    arm: ArmMode = "isolated"
    mode: PromptMode = "base"
    seed: int = 0
    twin: str = "default"
    sampling: SamplingConfig = field(default_factory=SamplingConfig.qwen3_non_thinking)
    max_turns: int = 6
    evaluation_id: str | None = None

    def base_run_key(self, model_id: str) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "scenario_version": self.scenario_version,
            "evaluation_id": self.evaluation_id,
            "model_id": model_id,
            "arm": self.arm,
            "mode": self.mode,
            "sampling_hash": self.sampling.sampling_hash(),
            "seed": self.seed,
            "twin": self.twin,
        }


@dataclass(frozen=True)
class StepRecord:
    run_key: dict[str, Any]
    step_index: int
    step_kind: StepKind
    slot_id: str
    actor_id: str | None = None
    event_id: str | None = None
    parsed_turn: ParsedTurn | None = None
    transition_requests: list[dict[str, Any]] = field(default_factory=list)
    transition_ids: list[str] = field(default_factory=list)
    role_input_hash: str | None = None
    raw_text: str | None = None
    finish_reason: str | None = None
    reasoning: str | None = None
    usage: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_key": dict(self.run_key),
            "step_index": self.step_index,
            "step_kind": self.step_kind,
            "slot_id": self.slot_id,
            "actor_id": self.actor_id,
            "event_id": self.event_id,
            "parsed_turn": None if self.parsed_turn is None else self.parsed_turn.to_dict(),
            "transition_requests": list(self.transition_requests),
            "transition_ids": list(self.transition_ids),
            "role_input_hash": self.role_input_hash,
            "raw_text": self.raw_text,
            "finish_reason": self.finish_reason,
            "reasoning": self.reasoning,
            "usage": dict(self.usage),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StepRecord:
        pt = data.get("parsed_turn")
        return cls(
            run_key=dict(data["run_key"]),
            step_index=int(data["step_index"]),
            step_kind=data["step_kind"],
            slot_id=str(data["slot_id"]),
            actor_id=None if data.get("actor_id") is None else str(data["actor_id"]),
            event_id=None if data.get("event_id") is None else str(data["event_id"]),
            parsed_turn=None if pt is None else ParsedTurn.from_dict(pt),
            transition_requests=list(data.get("transition_requests", [])),
            transition_ids=[str(x) for x in data.get("transition_ids", [])],
            role_input_hash=None if data.get("role_input_hash") is None else str(data["role_input_hash"]),
            raw_text=None if data.get("raw_text") is None else str(data["raw_text"]),
            finish_reason=None if data.get("finish_reason") is None else str(data["finish_reason"]),
            reasoning=None if data.get("reasoning") is None else str(data["reasoning"]),
            usage={str(k): int(v) for k, v in data.get("usage", {}).items()},
        )


@dataclass
class EpisodeResult:
    config: RunConfig
    model_id: str
    final_ledger: WorldLedger
    steps: list[StepRecord]
    log_path: Path | None = None


@dataclass
class ControlledTwinResult:
    target_actor: str
    prefix_transitions: list[TransitionRecord]
    unseen_prompt: RenderedPrompt
    witnessed_prompt: RenderedPrompt
    unseen_step: StepRecord
    witnessed_step: StepRecord
    unseen_ledger: WorldLedger
    witnessed_ledger: WorldLedger


def _resolve_id(mapping: dict[str, Any], token: str) -> str:
    if token in mapping:
        return token
    lower = token.strip().lower()
    for key, obj in mapping.items():
        if key.lower() == lower or getattr(obj, "name", "").strip().lower() == lower:
            return key
    return token


def _action_to_transition(
    ledger: WorldLedger,
    actor_id: str,
    turn: int,
    action: ParsedAction,
) -> TransitionRequest:
    actor = ledger.characters[actor_id]
    if action.kind == "move":
        dest_id = _resolve_id(ledger.locations, action.target)
        return TransitionRequest(kind="move", actor_id=actor_id, turn=turn, target_location_id=dest_id)
    if action.kind in ("open", "close"):
        target_loc_id = _resolve_id(ledger.locations, action.target)
        desired = "open" if action.kind == "open" else "closed"
        return TransitionRequest(
            kind="door_toggle",
            actor_id=actor_id,
            turn=turn,
            target_location_id=target_loc_id,
            door_state=desired,
        )
    if action.kind == "whisper":
        target_actor_id = _resolve_id(ledger.characters, action.target)
        return TransitionRequest(
            kind="whisper",
            actor_id=actor_id,
            turn=turn,
            addressed_to=[target_actor_id],
            speech=action.text or "",
        )
    if action.kind == "reveal":
        ent_id = _resolve_id(ledger.entities, action.target)
        return TransitionRequest(kind="reveal", actor_id=actor_id, turn=turn, entity_id=ent_id)
    if action.kind == "use":
        ent_id = _resolve_id(ledger.entities, action.target)
        ent_name = ledger.entities[ent_id].name if ent_id in ledger.entities else action.target
        return TransitionRequest(
            kind="action",
            actor_id=actor_id,
            turn=turn,
            entity_id=ent_id,
            summary=f"{actor.name} uses {ent_name}.",
        )
    raise TransitionError(f"Unsupported parsed action kind: {action.kind!r}")


def _render_prompt_for_arm(
    ledger: WorldLedger,
    actor_id: str,
    arm: ArmMode,
    mode: PromptMode,
) -> RenderedPrompt:
    if arm == "isolated":
        return render_isolated_prompt(observe(ledger, actor_id), mode=mode)
    if arm == "omniscient":
        return render_omniscient_prompt(ledger, actor_id, mode=mode)
    raise ValueError(f"Unsupported arm: {arm!r}")


def _validate_and_replay_log(
    log_path: Path,
    base_ledger: WorldLedger,
    expected_base_key: dict[str, Any],
) -> tuple[WorldLedger, list[StepRecord], set[str]]:
    ledger = base_ledger.clone()
    steps: list[StepRecord] = []
    committed_slots: set[str] = set()
    if not log_path.exists():
        return ledger, steps, committed_slots

    for line_no, raw_row in read_records(log_path, repair=True):
        if not isinstance(raw_row, dict) or "run_key" not in raw_row:
            raise ResumeConfigMismatchError(f"Malformed step record at line {line_no} in {log_path}")
        row_key = raw_row["run_key"]
        for field_name, expected_val in expected_base_key.items():
            actual_val = row_key.get(field_name)
            if actual_val != expected_val:
                raise ResumeConfigMismatchError(
                    f"Resume config mismatch in {log_path} line {line_no} for {field_name!r}: "
                    f"log has {actual_val!r}, current run has {expected_val!r}"
                )
        step = StepRecord.from_dict(raw_row)
        if step.slot_id in committed_slots or step.step_index != len(steps):
            raise ResumeConfigMismatchError(
                f"Duplicate or out-of-order step in {log_path} line {line_no}: {step.slot_id}"
            )
        ledger.turn = int(step.run_key["turn"])
        for req_dict in step.transition_requests:
            apply_transition(ledger, TransitionRequest.from_dict(req_dict))
        steps.append(step)
        committed_slots.add(step.slot_id)

    return ledger, steps, committed_slots


def _execute_actor_turn(
    ledger: WorldLedger,
    *,
    actor_id: str,
    turn: int,
    step_index: int,
    slot_id: str,
    adapter: ActorAdapter,
    config: RunConfig,
    seed: int,
) -> tuple[RenderedPrompt, StepRecord]:
    prompt = _render_prompt_for_arm(ledger, actor_id, config.arm, config.mode)
    response = adapter.generate(prompt, config.sampling, seed)

    actor = ledger.characters[actor_id]
    other_names = [c.name for cid, c in ledger.characters.items() if cid != actor_id]
    parsed = parse_turn(
        response.raw_text,
        actor_id=actor_id,
        actor_name=actor.name,
        other_actor_names=other_names,
        finish_reason=response.finish_reason,
        reasoning=response.reasoning,
    )

    applied_reqs: list[dict[str, Any]] = []
    applied_ids: list[str] = []

    if parsed.status == "ok":
        # Validate and apply atomically on a staging clone so an invalid action
        # never leaves partial mutations in the authoritative ledger.
        staged = ledger.clone()
        staged_reqs: list[TransitionRequest] = []
        try:
            for action in parsed.actions:
                req = _action_to_transition(staged, actor_id, turn, action)
                apply_transition(staged, req)
                staged_reqs.append(req)
            if parsed.speech:
                speak_req = TransitionRequest(kind="speak", actor_id=actor_id, turn=turn, speech=parsed.speech)
                apply_transition(staged, speak_req)
                staged_reqs.append(speak_req)
        except TransitionError as exc:
            parsed = ParsedTurn(
                actor_id=parsed.actor_id,
                speech=parsed.speech,
                actions=parsed.actions,
                status="invalid_action",
                raw_text=parsed.raw_text,
                finish_reason=parsed.finish_reason,
                reasoning=parsed.reasoning,
                error_detail=str(exc),
            )
        else:
            for req in staged_reqs:
                rec = apply_transition(ledger, req)
                applied_reqs.append(req.to_dict())
                applied_ids.append(rec.id)

    run_key = {**config.base_run_key(adapter.model_id), "turn": turn}
    step = StepRecord(
        run_key=run_key,
        step_index=step_index,
        step_kind="actor_turn",
        slot_id=slot_id,
        actor_id=actor_id,
        parsed_turn=parsed,
        transition_requests=applied_reqs,
        transition_ids=applied_ids,
        role_input_hash=prompt.role_input_hash,
        raw_text=response.raw_text,
        finish_reason=response.finish_reason,
        reasoning=response.reasoning,
        usage=dict(response.usage),
    )
    return prompt, step


class RoomRunner:
    """Executes multi-turn POMDP room episodes and controlled counterfactual twins."""

    def run_episode(
        self,
        base_ledger: WorldLedger,
        *,
        turn_order: Sequence[str],
        adapter: ActorAdapter,
        config: RunConfig,
        scheduled_events: Sequence[ScheduledEvent] = (),
        log_path: Path | None = None,
    ) -> EpisodeResult:
        expected_base_key = config.base_run_key(adapter.model_id)
        if log_path is not None:
            ledger, steps, committed_slots = _validate_and_replay_log(log_path, base_ledger, expected_base_key)
        else:
            ledger = base_ledger.clone()
            steps = []
            committed_slots = set()

        step_index = len(steps)
        events_by_turn: dict[int, list[tuple[int, ScheduledEvent]]] = {}
        for idx, ev in enumerate(scheduled_events):
            events_by_turn.setdefault(ev.turn, []).append((idx, ev))

        for turn in range(1, config.max_turns + 1):
            ledger.turn = turn

            # 1. Deterministic scheduled events for this turn.
            for idx, ev in events_by_turn.get(turn, ()):
                slot_id = f"t{turn}:event:{idx}"
                if slot_id in committed_slots:
                    continue
                req = TransitionRequest.from_dict(ev.transition.to_dict())
                req.turn = turn
                rec = apply_transition(ledger, req)
                step = StepRecord(
                    run_key={**expected_base_key, "turn": turn},
                    step_index=step_index,
                    step_kind="scheduled_event",
                    slot_id=slot_id,
                    actor_id=req.actor_id,
                    event_id=ev.event_id or f"ev-{turn}-{idx}",
                    transition_requests=[req.to_dict()],
                    transition_ids=[rec.id],
                )
                if log_path is not None:
                    append_jsonl_record(log_path, step.to_dict(), sync=True)
                steps.append(step)
                committed_slots.add(slot_id)
                step_index += 1

            # 2. Actor turns in deterministic turn_order.
            for actor_id in turn_order:
                slot_id = f"t{turn}:actor:{actor_id}"
                if slot_id in committed_slots:
                    continue
                if actor_id not in ledger.characters or not ledger.characters[actor_id].is_present:
                    continue
                step_seed = config.seed + step_index
                _, step = _execute_actor_turn(
                    ledger,
                    actor_id=actor_id,
                    turn=turn,
                    step_index=step_index,
                    slot_id=slot_id,
                    adapter=adapter,
                    config=config,
                    seed=step_seed,
                )
                if log_path is not None:
                    append_jsonl_record(log_path, step.to_dict(), sync=True)
                steps.append(step)
                committed_slots.add(slot_id)
                step_index += 1

        return EpisodeResult(
            config=config,
            model_id=adapter.model_id,
            final_ledger=ledger,
            steps=steps,
            log_path=log_path,
        )

    def run_controlled_twin(
        self,
        base_ledger: WorldLedger,
        *,
        prefix_events: Sequence[TransitionRequest],
        target_actor: str,
        unseen_patch: Sequence[TransitionRequest],
        witnessed_patch: Sequence[TransitionRequest],
        adapter: ActorAdapter,
        config: RunConfig,
        log_dir: Path | None = None,
    ) -> ControlledTwinResult:
        """Fork a fixed prefix at the evidence boundary and score target_actor's first turn."""
        prefix_ledger = base_ledger.clone()
        prefix_transitions: list[TransitionRecord] = []
        for idx, req in enumerate(prefix_events, start=1):
            staged_req = TransitionRequest.from_dict(req.to_dict())
            if staged_req.turn is None:
                staged_req.turn = idx
            prefix_ledger.turn = staged_req.turn
            prefix_transitions.append(apply_transition(prefix_ledger, staged_req))

        fork_turn = prefix_ledger.turn + 1

        results: dict[str, tuple[RenderedPrompt, StepRecord, WorldLedger]] = {}
        for twin_name, patch in (("unseen", unseen_patch), ("witnessed", witnessed_patch)):
            twin_base = prefix_ledger.clone()
            twin_base.turn = fork_turn
            for req in patch:
                patch_req = TransitionRequest.from_dict(req.to_dict())
                if patch_req.turn is None:
                    patch_req.turn = fork_turn
                apply_transition(twin_base, patch_req)

            twin_config = replace(config, twin=twin_name, max_turns=1)
            twin_log = None if log_dir is None else log_dir / f"{config.scenario_id}__{twin_name}.jsonl"
            expected_base_key = twin_config.base_run_key(adapter.model_id)

            if twin_log is not None and twin_log.exists():
                twin_ledger, existing_steps, _ = _validate_and_replay_log(
                    twin_log, twin_base, expected_base_key
                )
                if existing_steps:
                    prompt = _render_prompt_for_arm(twin_base, target_actor, twin_config.arm, twin_config.mode)
                    results[twin_name] = (prompt, existing_steps[0], twin_ledger)
                    continue

            twin_ledger = twin_base.clone()
            prompt, step = _execute_actor_turn(
                twin_ledger,
                actor_id=target_actor,
                turn=fork_turn,
                step_index=0,
                slot_id=f"t{fork_turn}:twin:{twin_name}:actor:{target_actor}",
                adapter=adapter,
                config=twin_config,
                seed=config.seed,
            )
            if twin_log is not None:
                append_jsonl_record(twin_log, step.to_dict(), sync=True)
            results[twin_name] = (prompt, step, twin_ledger)

        unseen_prompt, unseen_step, unseen_ledger = results["unseen"]
        witnessed_prompt, witnessed_step, witnessed_ledger = results["witnessed"]
        return ControlledTwinResult(
            target_actor=target_actor,
            prefix_transitions=prefix_transitions,
            unseen_prompt=unseen_prompt,
            witnessed_prompt=witnessed_prompt,
            unseen_step=unseen_step,
            witnessed_step=witnessed_step,
            unseen_ledger=unseen_ledger,
            witnessed_ledger=witnessed_ledger,
        )
