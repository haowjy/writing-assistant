from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Literal

from .character_sheet import CharacterSheetV5, alias_replacer


@dataclass
class CompiledCharacterState:
    id: str
    name: str
    location_id: str
    profile_brief: str
    voice_cues: list[str] = field(default_factory=list)
    private_goals: list[str] = field(default_factory=list)
    is_present: bool = True
    delivered_observations: list[dict] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class CompiledWorldFact:
    id: str
    text: str
    keywords: list[str] = field(default_factory=list)
    canon_status: str = "current"
    version: int = 1
    supersedes: str | None = None
    initial_holders: list[str] | Literal["*"] = field(default_factory=list)
    secret: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CompiledActorBundle:
    character_state: CompiledCharacterState
    public_world_facts: list[CompiledWorldFact]
    private_facts: list[CompiledWorldFact]
    author_only_notes: dict[str, str]


def _available_summary(axes: dict, slot: str) -> str:
    axis = axes.get(slot)
    if axis is None or axis.status == "unavailable":
        return ""
    return axis.summary_text


def compile_character_sheet_to_actor(
    sheet: CharacterSheetV5, *, actor_id: str, location_id: str,
    scene_private_goals: Sequence[str] = (), secret_backstory_facts: Sequence[str] = (),
    public_setting_rules: Sequence[str] = (), anonymize_alias: str | None = None,
    future_arc_notes: str = "",
) -> CompiledActorBundle:
    """Background summaries must be public. Supply secrets separately, never as setting rules."""
    axes = sheet.axes
    name = anonymize_alias or sheet.display_name
    render = alias_replacer({sheet.display_name: name} if anonymize_alias else {})
    profile = [axes["psychology"].summary_text]
    for want in axes["psychology"].conflicting_wants:
        profile.append(f"{want.pole_a} / {want.pole_b}. {want.tension_note}".strip())
    profile.extend([
        axes["socioeconomic_background"].summary_text,
        axes["decision_policy"].summary_text,
        _available_summary(axes, "relationships_bonds"),
        _available_summary(axes, "capabilities_leverage"),
    ])
    voice = axes["voice"].summary_text
    actor = CompiledCharacterState(
        actor_id, name, location_id, render("\n".join(filter(None, profile))),
        [render(voice)] if voice else [], list(map(render, scene_private_goals)),
    )
    public = [
        CompiledWorldFact(f"{actor_id}:rule:{i}", render(rule), initial_holders="*")
        for i, rule in enumerate(public_setting_rules)
    ]
    private = [
        CompiledWorldFact(f"{actor_id}:private:{i}", render(text), initial_holders=[actor_id], secret=True)
        for i, text in enumerate((*secret_backstory_facts, *scene_private_goals))
    ]
    notes = {
        "theme": axes["theme"].summary_text,
        "narrative_role_arc_stage": _available_summary(axes, "narrative_role_arc_stage"),
        "cultural_tradition_era": _available_summary(axes, "cultural_tradition_era"),
        "tone_register": _available_summary(axes, "tone_register"),
        "future_arc_notes": future_arc_notes,
        "offscreen_preoccupation": "\n".join(
            item.offscreen_preoccupation
            for axis in axes.values()
            for item in (axis, *axis.conflicting_wants)
            if item.offscreen_preoccupation
        ),
    }
    return CompiledActorBundle(actor, public, private, notes)


class MiniPOMDPLedger:
    def __init__(self, bundles: Sequence[CompiledActorBundle]):
        characters: dict[str, CompiledCharacterState] = {}
        facts: dict[str, CompiledWorldFact] = {}
        for b in bundles:
            actor_id = b.character_state.id
            if actor_id in characters:
                raise ValueError(f"Duplicate actor_id: {actor_id!r}")
            characters[actor_id] = CompiledCharacterState(**b.character_state.to_dict())
            for fact in b.private_facts:
                if not fact.secret or fact.initial_holders != [actor_id]:
                    raise ValueError(
                        f"Private fact {fact.id!r} must have secret=True and initial_holders={[actor_id]!r}"
                    )
            for fact in (*b.public_world_facts, *b.private_facts):
                if fact.id in facts:
                    raise ValueError(f"Duplicate fact_id: {fact.id!r}")
                facts[fact.id] = fact
        self.characters = characters
        self.facts = facts
        self.next_seq = 1
        self.deliver_initial_facts()

    def deliver_initial_facts(self):
        for fact in self.facts.values():
            if fact.canon_status != "current":
                continue
            holders = self.characters if fact.initial_holders == "*" else fact.initial_holders
            for holder in holders:
                if holder not in self.characters:
                    continue
                observations = self.characters[holder].delivered_observations
                if any(o["channel"] == "initial_fact" and o["fact_id"] == fact.id for o in observations):
                    continue
                observations.append(dict(
                    turn=0, seq=self.next_seq, channel="initial_fact", actor_id=None,
                    location_id=None, summary=fact.text, speech=None,
                    provenance_id=fact.id, fact_id=fact.id, addressed_to=[],
                ))
                self.next_seq += 1

    def render_prompt(self, actor_id: str) -> str:
        actor = self.characters[actor_id]
        return "\n".join([
            actor.name, actor.profile_brief, *actor.voice_cues, *actor.private_goals,
            *(obs["summary"] for obs in actor.delivered_observations),
        ])
