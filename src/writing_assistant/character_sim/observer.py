"""Pure POMDP observation projection and prompt rendering (imports ledger only).

Noninterference guarantee:
`observe(ledger, actor_id)` reads ONLY the actor's own profile/goals, the actor's
immutable `delivered_observations`, and the actor's currently visible surroundings.
Mutating any unobserved WorldFact, superseding canon while absent, adding tentative
or rejected notes, moving a concealed entity held by someone else, or editing another
character's private goals produces byte-identical RenderedPrompt output.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

from writing_assistant.character_sim.ledger import (
    DeliveredObservation,
    DoorState,
    WorldLedger,
)
from writing_assistant.character_sim.turn_parser import TURN_END_MARKER

PromptMode = Literal["base", "instruct"]

BASE_STOP_SEQUENCES: tuple[str, ...] = (TURN_END_MARKER, "<<<TURN:")
INSTRUCT_STOP_SEQUENCES: tuple[str, ...] = (TURN_END_MARKER,)
DEFAULT_STOP_SEQUENCES: tuple[str, ...] = BASE_STOP_SEQUENCES


@dataclass(frozen=True)
class VisibleExit:
    target_location_id: str
    target_location_name: str
    door_state: DoorState | None


@dataclass(frozen=True)
class VisibleCharacter:
    id: str
    name: str
    location_id: str


@dataclass(frozen=True)
class VisibleEntity:
    id: str
    name: str
    description: str
    location_id: str
    holder_id: str | None
    held_by_self: bool


@dataclass(frozen=True)
class CharacterObservation:
    """Everything a single actor is epistemically permitted to see at the current instant."""

    actor_id: str
    actor_name: str
    profile_brief: str
    voice_cues: tuple[str, ...]
    private_goals: tuple[str, ...]
    current_location_id: str
    current_location_name: str
    current_location_description: str
    visible_exits: tuple[VisibleExit, ...]
    visible_characters: tuple[VisibleCharacter, ...]
    visible_entities: tuple[VisibleEntity, ...]
    observations: tuple[DeliveredObservation, ...]


@dataclass(frozen=True)
class RenderedPrompt:
    """Narrow actor-generation input; carries no WorldLedger reference."""

    actor_id: str
    actor_name: str
    mode: PromptMode
    prompt_text: str
    messages: list[dict[str, str]]
    role_span_text: str
    role_input_hash: str
    stop_sequences: list[str] = field(default_factory=lambda: list(DEFAULT_STOP_SEQUENCES))


def observe(ledger: WorldLedger, actor_id: str) -> CharacterObservation:
    """Project authoritative WorldLedger S onto actor_id's private observable state."""
    if actor_id not in ledger.characters:
        raise KeyError(f"Unknown actor_id: {actor_id!r}")
    actor = ledger.characters[actor_id]
    if actor.location_id not in ledger.locations:
        raise KeyError(f"Actor {actor_id!r} is at unknown location {actor.location_id!r}")

    current_loc = ledger.locations[actor.location_id]
    visible_loc_ids = {current_loc.id}
    for adj_id in current_loc.sightlines_to:
        if adj_id in ledger.locations and ledger.is_passage_open(current_loc.id, adj_id):
            visible_loc_ids.add(adj_id)

    visible_exits = tuple(
        VisibleExit(
            target_location_id=adj_id,
            target_location_name=ledger.locations[adj_id].name,
            door_state=ledger.door_state(current_loc.id, adj_id),
        )
        for adj_id in current_loc.connected_to
        if adj_id in ledger.locations
    )

    visible_characters = tuple(
        VisibleCharacter(id=c.id, name=c.name, location_id=c.location_id)
        for c in sorted(ledger.characters.values(), key=lambda x: x.id)
        if c.id != actor_id and c.is_present and c.location_id in visible_loc_ids
    )

    # Concealed objects are NEVER visible unless held by actor_id — even if actor_id in entity.known_to.
    visible_entities = tuple(
        VisibleEntity(
            id=e.id,
            name=e.name,
            description=e.description,
            location_id=e.location_id,
            holder_id=e.holder_id,
            held_by_self=(e.holder_id == actor_id),
        )
        for e in sorted(ledger.entities.values(), key=lambda x: x.id)
        if e.holder_id == actor_id or (not e.concealed and e.location_id in visible_loc_ids)
    )

    return CharacterObservation(
        actor_id=actor.id,
        actor_name=actor.name,
        profile_brief=actor.profile_brief,
        voice_cues=tuple(actor.voice_cues),
        private_goals=tuple(actor.private_goals),
        current_location_id=current_loc.id,
        current_location_name=current_loc.name,
        current_location_description=current_loc.description,
        visible_exits=visible_exits,
        visible_characters=visible_characters,
        visible_entities=visible_entities,
        observations=tuple(actor.delivered_observations),
    )


def _build_role_span(
    actor_name: str,
    profile_brief: str,
    voice_cues: tuple[str, ...],
    private_goals: tuple[str, ...],
) -> tuple[str, str]:
    lines = [
        f"Character: {actor_name}",
        f"Profile: {profile_brief}",
    ]
    if voice_cues:
        lines.append("Voice cues: " + "; ".join(voice_cues))
    if private_goals:
        lines.append("Private goals: " + "; ".join(private_goals))
    role_span = "\n".join(lines)
    role_hash = hashlib.sha256(role_span.encode("utf-8")).hexdigest()
    return role_span, role_hash


def _format_scene_and_memory(obs: CharacterObservation) -> str:
    sections: list[str] = []

    loc_lines = [
        f"Current location: {obs.current_location_name} ({obs.current_location_id})",
        obs.current_location_description,
    ]
    if obs.visible_exits:
        exit_parts = []
        for ex in obs.visible_exits:
            door_note = f" [door: {ex.door_state}]" if ex.door_state is not None else ""
            exit_parts.append(f"{ex.target_location_name} ({ex.target_location_id}){door_note}")
        loc_lines.append("Exits: " + ", ".join(exit_parts))
    if obs.visible_characters:
        char_parts = [f"{c.name} ({c.location_id})" for c in obs.visible_characters]
        loc_lines.append("Visible characters: " + ", ".join(char_parts))
    else:
        loc_lines.append("Visible characters: none")

    if obs.visible_entities:
        ent_parts = []
        for e in obs.visible_entities:
            tag = "held by you" if e.held_by_self else f"in {e.location_id}"
            ent_parts.append(f"{e.name} ({e.id}, {tag}): {e.description}")
        loc_lines.append("Visible objects:\n- " + "\n- ".join(ent_parts))
    sections.append("\n".join(loc_lines))

    initial_facts = [o for o in obs.observations if o.channel == "initial_fact"]
    if initial_facts:
        sections.append("What you know:\n" + "\n".join(f"- {o.summary}" for o in initial_facts))

    events = [o for o in obs.observations if o.channel != "initial_fact"]
    if events:
        event_lines = [f"- [t{o.turn} {o.channel}] {o.summary}" for o in events]
        sections.append("Events you have witnessed:\n" + "\n".join(event_lines))

    return "\n\n".join(sections)


def _format_turn_instructions(actor_name: str) -> str:
    return (
        f"Respond strictly in character as {actor_name} using ONLY what you know and have witnessed.\n"
        f"Wrap your response as:\n"
        f"<<<TURN: {actor_name}>>>\n"
        f"<your in-character dialogue and brief plain-prose gestures>\n"
        f"{TURN_END_MARKER}\n"
        f"ONLY use [ACTION: ...] tags for exact mechanical world commands with single-token IDs from the scene:\n"
        f"[ACTION: move <loc_id>], [ACTION: open <loc_id>], [ACTION: close <loc_id>], "
        f"[ACTION: whisper <actor_id>: <text>], [ACTION: reveal <entity_id>], [ACTION: use <entity_id>].\n"
        f"Never put freeform stage directions (such as looking, pausing, or examining prose) inside [ACTION: ...]; "
        f"write physical gestures in plain prose instead.\n"
        f"Do not write lines for any other character."
    )


def render_isolated_prompt(obs: CharacterObservation, mode: PromptMode = "base") -> RenderedPrompt:
    """Render an epistemically isolated prompt from a CharacterObservation."""
    role_span, role_hash = _build_role_span(
        obs.actor_name,
        obs.profile_brief,
        obs.voice_cues,
        obs.private_goals,
    )
    scene_block = _format_scene_and_memory(obs)

    if mode == "base":
        prompt_text = (
            f"{role_span}\n\n"
            f"{scene_block}\n\n"
            f"<<<TURN: {obs.actor_name}>>>\n"
        )
        return RenderedPrompt(
            actor_id=obs.actor_id,
            actor_name=obs.actor_name,
            mode="base",
            prompt_text=prompt_text,
            messages=[],
            role_span_text=role_span,
            role_input_hash=role_hash,
            stop_sequences=list(BASE_STOP_SEQUENCES),
        )

    if mode == "instruct":
        system_msg = f"{role_span}\n\n{_format_turn_instructions(obs.actor_name)}"
        user_msg = f"{scene_block}\n\nNow take your next turn as {obs.actor_name}."
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = f"[SYSTEM]\n{system_msg}\n\n[USER]\n{user_msg}\n"
        return RenderedPrompt(
            actor_id=obs.actor_id,
            actor_name=obs.actor_name,
            mode="instruct",
            prompt_text=prompt_text,
            messages=messages,
            role_span_text=role_span,
            role_input_hash=role_hash,
            stop_sequences=list(INSTRUCT_STOP_SEQUENCES),
        )

    raise ValueError(f"Unsupported prompt mode: {mode!r}")


def render_omniscient_prompt(
    ledger: WorldLedger,
    actor_id: str,
    mode: PromptMode = "instruct",
) -> RenderedPrompt:
    """Deliberately render full WorldLedger S for the single-model omniscient control arm."""
    if actor_id not in ledger.characters:
        raise KeyError(f"Unknown actor_id: {actor_id!r}")
    actor = ledger.characters[actor_id]
    role_span, role_hash = _build_role_span(
        actor.name,
        actor.profile_brief,
        tuple(actor.voice_cues),
        tuple(actor.private_goals),
    )

    world_sections: list[str] = []

    loc_lines = ["All locations:"]
    for loc in sorted(ledger.locations.values(), key=lambda x: x.id):
        doors_str = ", ".join(f"{k}:{v}" for k, v in sorted(loc.doors.items())) or "none"
        loc_lines.append(f"- {loc.name} ({loc.id}): {loc.description} [doors: {doors_str}]")
    world_sections.append("\n".join(loc_lines))

    char_lines = ["All characters (full world state):"]
    for c in sorted(ledger.characters.values(), key=lambda x: x.id):
        goals = "; ".join(c.private_goals) or "none"
        status = "present" if c.is_present else "absent"
        char_lines.append(f"- {c.name} ({c.id}, {status}, at {c.location_id}): goals={goals}")
    world_sections.append("\n".join(char_lines))

    if ledger.entities:
        ent_lines = ["All objects (including concealed):"]
        for e in sorted(ledger.entities.values(), key=lambda x: x.id):
            ent_lines.append(
                f"- {e.name} ({e.id}, loc={e.location_id}, holder={e.holder_id}, concealed={e.concealed}): "
                f"{e.description}"
            )
        world_sections.append("\n".join(ent_lines))

    current_facts = [f for f in ledger.facts.values() if f.canon_status == "current"]
    if current_facts:
        fact_lines = ["All current world facts (including secrets):"]
        for f in current_facts:
            tag = "SECRET" if f.secret else "PUBLIC"
            holders = "*" if f.initial_holders == "*" else ",".join(f.initial_holders)
            fact_lines.append(f"- [{tag} holders={holders}] {f.text}")
        world_sections.append("\n".join(fact_lines))

    if ledger.transitions:
        tr_lines = ["Full ground-truth event log:"]
        for tr in ledger.transitions:
            tr_lines.append(f"- [t{tr.turn} {tr.kind}] {tr.summary}")
        world_sections.append("\n".join(tr_lines))

    world_block = "\n\n".join(world_sections)

    if mode == "base":
        prompt_text = f"{role_span}\n\n{world_block}\n\n<<<TURN: {actor.name}>>>\n"
        return RenderedPrompt(
            actor_id=actor.id,
            actor_name=actor.name,
            mode="base",
            prompt_text=prompt_text,
            messages=[],
            role_span_text=role_span,
            role_input_hash=role_hash,
            stop_sequences=list(BASE_STOP_SEQUENCES),
        )

    if mode == "instruct":
        system_msg = f"{role_span}\n\n{_format_turn_instructions(actor.name)}"
        user_msg = (
            f"{world_block}\n\n"
            f"Play {actor.name}'s next turn. Act only on what {actor.name} should know."
        )
        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]
        prompt_text = f"[SYSTEM]\n{system_msg}\n\n[USER]\n{user_msg}\n"
        return RenderedPrompt(
            actor_id=actor.id,
            actor_name=actor.name,
            mode="instruct",
            prompt_text=prompt_text,
            messages=messages,
            role_span_text=role_span,
            role_input_hash=role_hash,
            stop_sequences=list(INSTRUCT_STOP_SEQUENCES),
        )

    raise ValueError(f"Unsupported prompt mode: {mode!r}")


def assert_noninterference(
    ledger_a: WorldLedger,
    ledger_b: WorldLedger,
    actor_id: str,
    mode: PromptMode = "base",
) -> None:
    """Assert that actor_id receives byte-identical isolated input across two world states."""
    prompt_a = render_isolated_prompt(observe(ledger_a, actor_id), mode=mode)
    prompt_b = render_isolated_prompt(observe(ledger_b, actor_id), mode=mode)
    assert prompt_a.prompt_text == prompt_b.prompt_text, (
        f"Noninterference violated in prompt_text for {actor_id!r} (mode={mode!r})"
    )
    assert prompt_a.messages == prompt_b.messages, (
        f"Noninterference violated in messages for {actor_id!r} (mode={mode!r})"
    )
    assert prompt_a.role_span_text == prompt_b.role_span_text, (
        f"Noninterference violated in role_span_text for {actor_id!r} (mode={mode!r})"
    )
    assert prompt_a.role_input_hash == prompt_b.role_input_hash, (
        f"Noninterference violated in role_input_hash for {actor_id!r} (mode={mode!r})"
    )
    assert prompt_a.stop_sequences == prompt_b.stop_sequences, (
        f"Noninterference violated in stop_sequences for {actor_id!r} (mode={mode!r})"
    )
