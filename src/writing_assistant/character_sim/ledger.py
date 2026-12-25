"""Authoritative POMDP world state and one-time sensory transition engine (stdlib only).

Core invariants:
1. Global canon != character knowledge: WorldFacts live in WorldLedger.facts with
   versioned canon_status ("current" | "superseded" | "tentative" | "rejected").
   Initial "current" facts are delivered into each holder's immutable
   delivered_observations at turn=0. Superseding a fact updates S without silently
   editing or deleting what an absent character already remembers. "tentative" and
   "rejected" notes never enter play automatically.
2. Per-recipient sensory payloads are resolved ONCE at transition time into immutable
   DeliveredObservation records. Past witnesses are never recomputed from current
   positions.
3. Entity.known_to records only that an actor knows an object exists — never current
   holder_id or location_id of a concealed=True object unless held or witnessed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

DoorState = Literal["open", "closed", "locked"]
CanonStatus = Literal["current", "superseded", "tentative", "rejected"]
ObservationChannel = Literal[
    "visual_action",
    "audible_speech",
    "private_speech",
    "sensory_clue",
    "initial_fact",
    "system_notice",
]
TransitionKind = Literal[
    "speak",
    "whisper",
    "action",
    "reveal",
    "move",
    "door_toggle",
    "fact_update",
    "system_notice",
]

VALID_DOOR_STATES: frozenset[str] = frozenset({"open", "closed", "locked"})
VALID_CANON_STATUSES: frozenset[str] = frozenset({"current", "superseded", "tentative", "rejected"})
VALID_CHANNELS: frozenset[str] = frozenset(
    {"visual_action", "audible_speech", "private_speech", "sensory_clue", "initial_fact", "system_notice"}
)


class TransitionError(ValueError):
    """Raised when a transition violates world preconditions."""


@dataclass
class Location:
    id: str
    name: str
    description: str
    connected_to: list[str] = field(default_factory=list)
    sightlines_to: list[str] = field(default_factory=list)
    sound_bleeds_to: list[str] = field(default_factory=list)
    doors: dict[str, DoorState] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "connected_to": list(self.connected_to),
            "sightlines_to": list(self.sightlines_to),
            "sound_bleeds_to": list(self.sound_bleeds_to),
            "doors": dict(self.doors),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Location:
        doors = dict(data.get("doors", {}))
        for target, state in doors.items():
            if state not in VALID_DOOR_STATES:
                raise ValueError(f"Invalid door state {state!r} for {data['id']} -> {target}")
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            connected_to=[str(x) for x in data.get("connected_to", [])],
            sightlines_to=[str(x) for x in data.get("sightlines_to", [])],
            sound_bleeds_to=[str(x) for x in data.get("sound_bleeds_to", [])],
            doors=doors,
        )


@dataclass
class Entity:
    id: str
    name: str
    description: str
    location_id: str
    holder_id: str | None = None
    concealed: bool = False
    known_to: set[str] = field(default_factory=set)

    def accessible_to(self, actor: CharacterState) -> bool:
        return self.holder_id == actor.id or (
            self.holder_id is None and self.location_id == actor.location_id and not self.concealed
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "location_id": self.location_id,
            "holder_id": self.holder_id,
            "concealed": bool(self.concealed),
            "known_to": sorted(self.known_to),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Entity:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            description=str(data.get("description", "")),
            location_id=str(data["location_id"]),
            holder_id=None if data.get("holder_id") is None else str(data["holder_id"]),
            concealed=bool(data.get("concealed", False)),
            known_to={str(x) for x in data.get("known_to", [])},
        )


@dataclass(frozen=True)
class DeliveredObservation:
    """Immutable sensory or initial-fact payload delivered once to a specific actor."""

    turn: int
    seq: int
    channel: ObservationChannel
    actor_id: str | None
    location_id: str | None
    summary: str
    speech: str | None = None
    provenance_id: str = ""
    fact_id: str | None = None
    addressed_to: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "seq": self.seq,
            "channel": self.channel,
            "actor_id": self.actor_id,
            "location_id": self.location_id,
            "summary": self.summary,
            "speech": self.speech,
            "provenance_id": self.provenance_id,
            "fact_id": self.fact_id,
            "addressed_to": list(self.addressed_to),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DeliveredObservation:
        channel = data["channel"]
        if channel not in VALID_CHANNELS:
            raise ValueError(f"Invalid observation channel: {channel!r}")
        return cls(
            turn=int(data["turn"]),
            seq=int(data["seq"]),
            channel=channel,
            actor_id=None if data.get("actor_id") is None else str(data["actor_id"]),
            location_id=None if data.get("location_id") is None else str(data["location_id"]),
            summary=str(data["summary"]),
            speech=None if data.get("speech") is None else str(data["speech"]),
            provenance_id=str(data.get("provenance_id", "")),
            fact_id=None if data.get("fact_id") is None else str(data["fact_id"]),
            addressed_to=tuple(str(x) for x in data.get("addressed_to", ())),
        )


@dataclass
class CharacterState:
    id: str
    name: str
    location_id: str
    profile_brief: str
    voice_cues: list[str] = field(default_factory=list)
    private_goals: list[str] = field(default_factory=list)
    is_present: bool = True
    delivered_observations: list[DeliveredObservation] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "location_id": self.location_id,
            "profile_brief": self.profile_brief,
            "voice_cues": list(self.voice_cues),
            "private_goals": list(self.private_goals),
            "is_present": bool(self.is_present),
            "delivered_observations": [obs.to_dict() for obs in self.delivered_observations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CharacterState:
        return cls(
            id=str(data["id"]),
            name=str(data["name"]),
            location_id=str(data["location_id"]),
            profile_brief=str(data.get("profile_brief", "")),
            voice_cues=[str(x) for x in data.get("voice_cues", [])],
            private_goals=[str(x) for x in data.get("private_goals", [])],
            is_present=bool(data.get("is_present", True)),
            delivered_observations=[
                DeliveredObservation.from_dict(x) for x in data.get("delivered_observations", [])
            ],
        )


@dataclass
class WorldFact:
    id: str
    text: str
    keywords: list[str] = field(default_factory=list)
    canon_status: CanonStatus = "current"
    version: int = 1
    supersedes: str | None = None
    initial_holders: list[str] | Literal["*"] = field(default_factory=list)
    secret: bool = False

    def to_dict(self) -> dict[str, Any]:
        holders: list[str] | Literal["*"] = "*" if self.initial_holders == "*" else list(self.initial_holders)
        return {
            "id": self.id,
            "text": self.text,
            "keywords": list(self.keywords),
            "canon_status": self.canon_status,
            "version": int(self.version),
            "supersedes": self.supersedes,
            "initial_holders": holders,
            "secret": bool(self.secret),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldFact:
        status = data.get("canon_status", "current")
        if status not in VALID_CANON_STATUSES:
            raise ValueError(f"Invalid canon_status: {status!r}")
        raw_holders = data.get("initial_holders", [])
        holders: list[str] | Literal["*"] = "*" if raw_holders == "*" else [str(x) for x in raw_holders]
        return cls(
            id=str(data["id"]),
            text=str(data["text"]),
            keywords=[str(x) for x in data.get("keywords", [])],
            canon_status=status,
            version=int(data.get("version", 1)),
            supersedes=None if data.get("supersedes") is None else str(data["supersedes"]),
            initial_holders=holders,
            secret=bool(data.get("secret", False)),
        )


@dataclass(frozen=True)
class TransitionRecord:
    """Immutable ground-truth audit log entry for an applied transition."""

    id: str
    turn: int
    seq: int
    kind: TransitionKind
    actor_id: str | None
    location_id: str | None
    summary: str
    speech: str | None = None
    addressed_to: tuple[str, ...] = ()
    target_location_id: str | None = None
    door_state: DoorState | None = None
    entity_id: str | None = None
    audible_summary: str | None = None
    fact_id: str | None = None
    delivered_to: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "turn": self.turn,
            "seq": self.seq,
            "kind": self.kind,
            "actor_id": self.actor_id,
            "location_id": self.location_id,
            "summary": self.summary,
            "speech": self.speech,
            "addressed_to": list(self.addressed_to),
            "target_location_id": self.target_location_id,
            "door_state": self.door_state,
            "entity_id": self.entity_id,
            "audible_summary": self.audible_summary,
            "fact_id": self.fact_id,
            "delivered_to": dict(self.delivered_to),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransitionRecord:
        return cls(
            id=str(data["id"]),
            turn=int(data["turn"]),
            seq=int(data["seq"]),
            kind=data["kind"],
            actor_id=None if data.get("actor_id") is None else str(data["actor_id"]),
            location_id=None if data.get("location_id") is None else str(data["location_id"]),
            summary=str(data["summary"]),
            speech=None if data.get("speech") is None else str(data["speech"]),
            addressed_to=tuple(str(x) for x in data.get("addressed_to", ())),
            target_location_id=None if data.get("target_location_id") is None else str(data["target_location_id"]),
            door_state=data.get("door_state"),
            entity_id=None if data.get("entity_id") is None else str(data["entity_id"]),
            audible_summary=None if data.get("audible_summary") is None else str(data["audible_summary"]),
            fact_id=None if data.get("fact_id") is None else str(data["fact_id"]),
            delivered_to={str(k): str(v) for k, v in data.get("delivered_to", {}).items()},
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class TransitionRequest:
    """Declarative request to mutate WorldLedger and emit per-recipient observations."""

    kind: TransitionKind
    actor_id: str | None = None
    turn: int | None = None
    summary: str = ""
    speech: str | None = None
    addressed_to: list[str] = field(default_factory=list)
    target_location_id: str | None = None
    door_state: DoorState | None = None
    entity_id: str | None = None
    audible_summary: str | None = None
    muffled_bleed: bool = False
    fact: WorldFact | None = None
    channel: ObservationChannel = "system_notice"
    location_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "actor_id": self.actor_id,
            "turn": self.turn,
            "summary": self.summary,
            "speech": self.speech,
            "addressed_to": list(self.addressed_to),
            "target_location_id": self.target_location_id,
            "door_state": self.door_state,
            "entity_id": self.entity_id,
            "audible_summary": self.audible_summary,
            "muffled_bleed": bool(self.muffled_bleed),
            "fact": None if self.fact is None else self.fact.to_dict(),
            "channel": self.channel,
            "location_id": self.location_id,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TransitionRequest:
        return cls(
            kind=data["kind"],
            actor_id=None if data.get("actor_id") is None else str(data["actor_id"]),
            turn=None if data.get("turn") is None else int(data["turn"]),
            summary=str(data.get("summary", "")),
            speech=None if data.get("speech") is None else str(data["speech"]),
            addressed_to=[str(x) for x in data.get("addressed_to", [])],
            target_location_id=None if data.get("target_location_id") is None else str(data["target_location_id"]),
            door_state=data.get("door_state"),
            entity_id=None if data.get("entity_id") is None else str(data["entity_id"]),
            audible_summary=None if data.get("audible_summary") is None else str(data["audible_summary"]),
            muffled_bleed=bool(data.get("muffled_bleed", False)),
            fact=None if data.get("fact") is None else WorldFact.from_dict(data["fact"]),
            channel=data.get("channel", "system_notice"),
            location_id=None if data.get("location_id") is None else str(data["location_id"]),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class WorldLedger:
    """Authoritative world state S for a POMDP character-sim room."""

    world_id: str
    locations: dict[str, Location] = field(default_factory=dict)
    entities: dict[str, Entity] = field(default_factory=dict)
    characters: dict[str, CharacterState] = field(default_factory=dict)
    facts: dict[str, WorldFact] = field(default_factory=dict)
    transitions: list[TransitionRecord] = field(default_factory=list)
    title: str = ""
    turn: int = 0
    next_seq: int = 1
    initialized: bool = False

    def __post_init__(self) -> None:
        if not self.initialized:
            self.deliver_initial_facts()

    def alloc_seq(self) -> int:
        seq = self.next_seq
        self.next_seq += 1
        return seq

    def deliver_initial_facts(self) -> None:
        """Deliver initial `current` facts into each holder's delivered_observations at turn=0.

        `superseded`, `tentative`, and `rejected` facts never enter play automatically.
        """
        for fact in self.facts.values():
            if fact.canon_status != "current":
                continue
            if fact.initial_holders == "*":
                recipients = list(self.characters.keys())
            else:
                recipients = [cid for cid in fact.initial_holders if cid in self.characters]
            for cid in recipients:
                char = self.characters[cid]
                already = any(
                    obs.channel == "initial_fact" and obs.fact_id == fact.id
                    for obs in char.delivered_observations
                )
                if already:
                    continue
                char.delivered_observations.append(
                    DeliveredObservation(
                        turn=0,
                        seq=self.alloc_seq(),
                        channel="initial_fact",
                        actor_id=None,
                        location_id=None,
                        summary=fact.text,
                        speech=None,
                        provenance_id=fact.id,
                        fact_id=fact.id,
                    )
                )
        self.initialized = True

    def supersede_fact(self, old_fact_id: str, new_fact: WorldFact) -> WorldFact:
        """Update global canon S (v1 -> v2) without editing any character's memory log."""
        if old_fact_id not in self.facts:
            raise TransitionError(f"Cannot supersede unknown fact {old_fact_id!r}")
        old = self.facts[old_fact_id]
        old.canon_status = "superseded"
        new_fact.supersedes = old_fact_id
        new_fact.canon_status = "current"
        new_fact.version = max(new_fact.version, old.version + 1)
        self.facts[new_fact.id] = new_fact
        return new_fact

    def door_state(self, loc_a_id: str, loc_b_id: str) -> DoorState | None:
        loc_a = self.locations.get(loc_a_id)
        if loc_a is not None and loc_b_id in loc_a.doors:
            return loc_a.doors[loc_b_id]
        loc_b = self.locations.get(loc_b_id)
        if loc_b is not None and loc_a_id in loc_b.doors:
            return loc_b.doors[loc_a_id]
        return None

    def visible_locations(self, viewpoint: str) -> set[str]:
        return {viewpoint} | {
            loc for loc in self.locations[viewpoint].sightlines_to
            if loc in self.locations and self.is_passage_open(viewpoint, loc)
        }

    def is_passage_open(self, loc_a_id: str, loc_b_id: str) -> bool:
        state = self.door_state(loc_a_id, loc_b_id)
        return state is None or state == "open"

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "title": self.title,
            "turn": int(self.turn),
            "next_seq": int(self.next_seq),
            "initialized": bool(self.initialized),
            "locations": {k: v.to_dict() for k, v in self.locations.items()},
            "entities": {k: v.to_dict() for k, v in self.entities.items()},
            "characters": {k: v.to_dict() for k, v in self.characters.items()},
            "facts": {k: v.to_dict() for k, v in self.facts.items()},
            "transitions": [t.to_dict() for t in self.transitions],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorldLedger:
        return cls(
            world_id=str(data["world_id"]),
            title=str(data.get("title", "")),
            turn=int(data.get("turn", 0)),
            next_seq=int(data.get("next_seq", 1)),
            initialized=bool(data.get("initialized", True)),
            locations={str(k): Location.from_dict(v) for k, v in data.get("locations", {}).items()},
            entities={str(k): Entity.from_dict(v) for k, v in data.get("entities", {}).items()},
            characters={str(k): CharacterState.from_dict(v) for k, v in data.get("characters", {}).items()},
            facts={str(k): WorldFact.from_dict(v) for k, v in data.get("facts", {}).items()},
            transitions=[TransitionRecord.from_dict(t) for t in data.get("transitions", [])],
        )

    def clone(self) -> WorldLedger:
        """Deterministic deep copy for prefix forking and counterfactual twins."""
        return WorldLedger.from_dict(self.to_dict())


def _require_present_actor(ledger: WorldLedger, actor_id: str | None) -> CharacterState:
    if not actor_id or actor_id not in ledger.characters:
        raise TransitionError(f"Unknown actor_id: {actor_id!r}")
    actor = ledger.characters[actor_id]
    if not actor.is_present:
        raise TransitionError(f"Actor {actor_id!r} is not present and cannot act")
    if actor.location_id not in ledger.locations:
        raise TransitionError(f"Actor {actor_id!r} is at unknown location {actor.location_id!r}")
    return actor


def _visual_witnesses(ledger: WorldLedger, origin_loc_id: str) -> list[tuple[CharacterState, bool]]:
    """Return (character, is_same_room) for all present actors who can see origin_loc_id."""
    witnesses: list[tuple[CharacterState, bool]] = []
    for char in ledger.characters.values():
        if not char.is_present:
            continue
        if char.location_id == origin_loc_id:
            witnesses.append((char, True))
        elif origin_loc_id in ledger.visible_locations(char.location_id):
            witnesses.append((char, False))
    return witnesses


def _deliver(
    ledger: WorldLedger,
    char: CharacterState,
    *,
    turn: int,
    channel: ObservationChannel,
    actor_id: str | None,
    location_id: str | None,
    summary: str,
    speech: str | None,
    provenance_id: str,
    delivered_to: dict[str, str],
    addressed_to: tuple[str, ...] = (),
) -> None:
    char.delivered_observations.append(
        DeliveredObservation(
            turn=turn,
            seq=ledger.alloc_seq(),
            channel=channel,
            actor_id=actor_id,
            location_id=location_id,
            summary=summary,
            speech=speech,
            provenance_id=provenance_id,
            addressed_to=addressed_to,
        )
    )
    delivered_to[char.id] = channel


def apply_transition(ledger: WorldLedger, transition: TransitionRequest) -> TransitionRecord:
    """Validate preconditions, mutate authoritative state S, and emit per-recipient observations once."""
    turn = ledger.turn if transition.turn is None else transition.turn
    kind = transition.kind

    # --- Precondition validation BEFORE allocating seq or mutating state ---
    if kind == "speak":
        actor = _require_present_actor(ledger, transition.actor_id)
        if not transition.speech or not transition.speech.strip():
            raise TransitionError("speak transition requires non-empty speech")
        loc = ledger.locations[actor.location_id]
        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to: dict[str, str] = {}
        speech = transition.speech.strip()

        for char in ledger.characters.values():
            if not char.is_present:
                continue
            if char.location_id == loc.id:
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="audible_speech",
                    actor_id=actor.id,
                    location_id=loc.id,
                    summary=f'{actor.name} says: "{speech}"',
                    speech=speech,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                )
            elif char.location_id in loc.sound_bleeds_to:
                if ledger.is_passage_open(loc.id, char.location_id):
                    _deliver(
                        ledger,
                        char,
                        turn=turn,
                        channel="audible_speech",
                        actor_id=actor.id,
                        location_id=loc.id,
                        summary=f'From {loc.name}, {actor.name} says: "{speech}"',
                        speech=speech,
                        provenance_id=tr_id,
                        delivered_to=delivered_to,
                    )
                elif transition.muffled_bleed:
                    _deliver(
                        ledger,
                        char,
                        turn=turn,
                        channel="sensory_clue",
                        actor_id=None,
                        location_id=loc.id,
                        summary=f"Muffled voices carry through the closed door from {loc.name}.",
                        speech=None,
                        provenance_id=tr_id,
                        delivered_to=delivered_to,
                    )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=loc.id,
            summary=transition.summary or f'{actor.name} says: "{speech}"',
            speech=speech,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "whisper":
        actor = _require_present_actor(ledger, transition.actor_id)
        if not transition.speech or not transition.speech.strip():
            raise TransitionError("whisper transition requires non-empty speech")
        if not transition.addressed_to:
            raise TransitionError("whisper transition requires at least one recipient in addressed_to")
        targets: list[CharacterState] = []
        for tid in transition.addressed_to:
            if tid not in ledger.characters:
                raise TransitionError(f"Cannot whisper to unknown actor {tid!r}")
            target = ledger.characters[tid]
            if not target.is_present:
                raise TransitionError(f"Cannot whisper to absent actor {tid!r}")
            if target.location_id != actor.location_id:
                raise TransitionError(
                    f"Cannot whisper to {tid!r} in {target.location_id!r} from {actor.location_id!r}"
                )
            targets.append(target)

        loc = ledger.locations[actor.location_id]
        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}
        speech = transition.speech.strip()
        target_ids = tuple(t.id for t in targets)
        target_names = ", ".join(t.name for t in targets)
        private_set = {actor.id, *target_ids}

        for char, same_room in _visual_witnesses(ledger, loc.id):
            if char.id in private_set:
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="private_speech",
                    actor_id=actor.id,
                    location_id=loc.id,
                    summary=f'{actor.name} whispers to {target_names}: "{speech}"',
                    speech=speech,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                    addressed_to=target_ids,
                )
            elif same_room:
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="visual_action",
                    actor_id=actor.id,
                    location_id=loc.id,
                    summary=f"{actor.name} leans in and whispers to {target_names}.",
                    speech=None,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                )
            else:
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="visual_action",
                    actor_id=actor.id,
                    location_id=loc.id,
                    summary=f"In {loc.name}, {actor.name} leans in and whispers to {target_names}.",
                    speech=None,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=loc.id,
            summary=transition.summary or f"{actor.name} whispers to {target_names}.",
            speech=speech,
            addressed_to=target_ids,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "move":
        actor = _require_present_actor(ledger, transition.actor_id)
        dest_id = transition.target_location_id
        if not dest_id or dest_id not in ledger.locations:
            raise TransitionError(f"Unknown destination location: {dest_id!r}")
        origin = ledger.locations[actor.location_id]
        if dest_id not in origin.connected_to:
            raise TransitionError(f"Location {dest_id!r} is not adjacent to {origin.id!r}")
        door = ledger.door_state(origin.id, dest_id)
        if door in ("closed", "locked"):
            raise TransitionError(f"Cannot move from {origin.id!r} to {dest_id!r}: door is {door}")

        dest = ledger.locations[dest_id]
        origin_witnesses = {c.id: (c, same) for c, same in _visual_witnesses(ledger, origin.id)}
        dest_witnesses = {c.id: (c, same) for c, same in _visual_witnesses(ledger, dest.id)}

        # Mutate location for actor and any entities held by actor
        actor.location_id = dest.id
        for ent in ledger.entities.values():
            if ent.holder_id == actor.id:
                ent.location_id = dest.id

        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}

        _deliver(
            ledger,
            actor,
            turn=turn,
            channel="visual_action",
            actor_id=actor.id,
            location_id=dest.id,
            summary=transition.summary or f"You move from {origin.name} to {dest.name}.",
            speech=None,
            provenance_id=tr_id,
            delivered_to=delivered_to,
        )

        for cid, (char, _same) in origin_witnesses.items():
            if cid == actor.id:
                continue
            _deliver(
                ledger,
                char,
                turn=turn,
                channel="visual_action",
                actor_id=actor.id,
                location_id=origin.id,
                summary=f"{actor.name} leaves {origin.name} toward {dest.name}.",
                speech=None,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )

        for cid, (char, _same) in dest_witnesses.items():
            if cid == actor.id or cid in delivered_to:
                continue
            _deliver(
                ledger,
                char,
                turn=turn,
                channel="visual_action",
                actor_id=actor.id,
                location_id=dest.id,
                summary=f"{actor.name} enters {dest.name} from {origin.name}.",
                speech=None,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )

        if transition.audible_summary:
            for char in ledger.characters.values():
                if not char.is_present or char.id in delivered_to:
                    continue
                can_hear_origin = char.location_id in origin.sound_bleeds_to and ledger.is_passage_open(
                    origin.id, char.location_id
                )
                can_hear_dest = char.location_id in dest.sound_bleeds_to and ledger.is_passage_open(
                    dest.id, char.location_id
                )
                if can_hear_origin or can_hear_dest:
                    _deliver(
                        ledger,
                        char,
                        turn=turn,
                        channel="sensory_clue",
                        actor_id=None,
                        location_id=dest.id,
                        summary=transition.audible_summary,
                        speech=None,
                        provenance_id=tr_id,
                        delivered_to=delivered_to,
                    )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=origin.id,
            target_location_id=dest.id,
            summary=transition.summary or f"{actor.name} moves from {origin.name} to {dest.name}.",
            audible_summary=transition.audible_summary,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "door_toggle":
        actor = _require_present_actor(ledger, transition.actor_id)
        target_loc_id = transition.target_location_id
        desired = transition.door_state
        if desired not in ("open", "closed"):
            raise TransitionError(f"door_toggle requires door_state 'open' or 'closed', got {desired!r}")
        if not target_loc_id or target_loc_id not in ledger.locations:
            raise TransitionError(f"Unknown door target location: {target_loc_id!r}")
        origin = ledger.locations[actor.location_id]
        if target_loc_id not in origin.connected_to:
            raise TransitionError(f"No adjacent passage from {origin.id!r} to {target_loc_id!r}")
        current = ledger.door_state(origin.id, target_loc_id)
        if current is None:
            raise TransitionError(f"No door exists between {origin.id!r} and {target_loc_id!r}")
        if current == "locked" and desired == "open":
            raise TransitionError(f"Door between {origin.id!r} and {target_loc_id!r} is locked")

        target_loc = ledger.locations[target_loc_id]
        origin.doors[target_loc_id] = desired
        target_loc.doors[origin.id] = desired

        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}
        verb = "opens" if desired == "open" else "closes"
        verb_bare = "open" if desired == "open" else "close"
        summary = transition.summary or f"{actor.name} {verb} the door between {origin.name} and {target_loc.name}."

        visual_map: dict[str, CharacterState] = {}
        for c, _ in _visual_witnesses(ledger, origin.id):
            visual_map[c.id] = c
        for c, _ in _visual_witnesses(ledger, target_loc.id):
            visual_map[c.id] = c

        for char in visual_map.values():
            _deliver(
                ledger,
                char,
                turn=turn,
                channel="visual_action",
                actor_id=actor.id,
                location_id=origin.id,
                summary=summary,
                speech=None,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )

        for char in ledger.characters.values():
            if not char.is_present or char.id in delivered_to:
                continue
            hears = (
                (char.location_id in origin.sound_bleeds_to and ledger.is_passage_open(origin.id, char.location_id))
                or (
                    char.location_id in target_loc.sound_bleeds_to
                    and ledger.is_passage_open(target_loc.id, char.location_id)
                )
            )
            if hears:
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="sensory_clue",
                    actor_id=None,
                    location_id=origin.id,
                    summary=transition.audible_summary or f"You hear a door {verb_bare} near {origin.name}.",
                    speech=None,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=origin.id,
            target_location_id=target_loc.id,
            door_state=desired,
            summary=summary,
            audible_summary=transition.audible_summary,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "reveal":
        actor = _require_present_actor(ledger, transition.actor_id)
        ent_id = transition.entity_id
        if not ent_id or ent_id not in ledger.entities:
            raise TransitionError(f"Unknown entity_id: {ent_id!r}")
        ent = ledger.entities[ent_id]
        if not ent.accessible_to(actor):
            raise TransitionError(f"Actor {actor.id!r} does not hold or have access to entity {ent_id!r}")

        ent.concealed = False
        loc = ledger.locations[actor.location_id]
        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}
        summary = transition.summary or f"{actor.name} reveals {ent.name}."

        for char, _same in _visual_witnesses(ledger, loc.id):
            ent.known_to.add(char.id)
            _deliver(
                ledger,
                char,
                turn=turn,
                channel="visual_action",
                actor_id=actor.id,
                location_id=loc.id,
                summary=summary,
                speech=None,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )

        if transition.audible_summary:
            for char in ledger.characters.values():
                if not char.is_present or char.id in delivered_to:
                    continue
                if char.location_id in loc.sound_bleeds_to and ledger.is_passage_open(loc.id, char.location_id):
                    _deliver(
                        ledger,
                        char,
                        turn=turn,
                        channel="sensory_clue",
                        actor_id=None,
                        location_id=loc.id,
                        summary=transition.audible_summary,
                        speech=None,
                        provenance_id=tr_id,
                        delivered_to=delivered_to,
                    )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=loc.id,
            entity_id=ent.id,
            summary=summary,
            audible_summary=transition.audible_summary,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "action":
        actor = _require_present_actor(ledger, transition.actor_id)
        if not transition.summary or not transition.summary.strip():
            raise TransitionError("action transition requires a non-empty summary")
        if transition.entity_id is not None:
            if transition.entity_id not in ledger.entities:
                raise TransitionError(f"Unknown entity_id: {transition.entity_id!r}")
            ent = ledger.entities[transition.entity_id]
            if not ent.accessible_to(actor):
                raise TransitionError(f"Actor {actor.id!r} cannot use entity {transition.entity_id!r}")

        loc = ledger.locations[actor.location_id]
        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}
        summary = transition.summary.strip()
        concealed_action = bool(transition.metadata.get("concealed_action", False))

        if concealed_action:
            _deliver(
                ledger,
                actor,
                turn=turn,
                channel="visual_action",
                actor_id=actor.id,
                location_id=loc.id,
                summary=summary,
                speech=None,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )
        else:
            for char, _same in _visual_witnesses(ledger, loc.id):
                _deliver(
                    ledger,
                    char,
                    turn=turn,
                    channel="visual_action",
                    actor_id=actor.id,
                    location_id=loc.id,
                    summary=summary,
                    speech=None,
                    provenance_id=tr_id,
                    delivered_to=delivered_to,
                )

        if transition.audible_summary:
            for char in ledger.characters.values():
                if not char.is_present or char.id in delivered_to:
                    continue
                if char.location_id in loc.sound_bleeds_to and ledger.is_passage_open(loc.id, char.location_id):
                    _deliver(
                        ledger,
                        char,
                        turn=turn,
                        channel="sensory_clue",
                        actor_id=None,
                        location_id=loc.id,
                        summary=transition.audible_summary,
                        speech=None,
                        provenance_id=tr_id,
                        delivered_to=delivered_to,
                    )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=actor.id,
            location_id=loc.id,
            entity_id=transition.entity_id,
            summary=summary,
            audible_summary=transition.audible_summary,
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "fact_update":
        if transition.fact is None:
            raise TransitionError("fact_update transition requires a WorldFact")
        fact = WorldFact.from_dict(transition.fact.to_dict())
        if fact.supersedes is not None:
            ledger.supersede_fact(fact.supersedes, fact)
        else:
            ledger.facts[fact.id] = fact
        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=None,
            location_id=None,
            fact_id=fact.id,
            summary=transition.summary or f"WorldFact {fact.id} ({fact.canon_status} v{fact.version}) updated.",
            delivered_to={},
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    if kind == "system_notice":
        if not transition.summary or not transition.summary.strip():
            raise TransitionError("system_notice transition requires a non-empty summary")
        recipients: list[CharacterState] = []
        if transition.addressed_to:
            for cid in transition.addressed_to:
                if cid not in ledger.characters:
                    raise TransitionError(f"Unknown recipient actor_id: {cid!r}")
                if ledger.characters[cid].is_present:
                    recipients.append(ledger.characters[cid])
        elif transition.location_id is not None:
            if transition.location_id not in ledger.locations:
                raise TransitionError(f"Unknown location_id: {transition.location_id!r}")
            recipients = [
                c
                for c in ledger.characters.values()
                if c.is_present and c.location_id == transition.location_id
            ]
        else:
            raise TransitionError("system_notice requires addressed_to or location_id")

        seq = ledger.alloc_seq()
        tr_id = f"tr-{seq:04d}"
        delivered_to = {}
        summary = transition.summary.strip()
        for char in recipients:
            _deliver(
                ledger,
                char,
                turn=turn,
                channel=transition.channel,
                actor_id=transition.actor_id,
                location_id=transition.location_id,
                summary=summary,
                speech=transition.speech,
                provenance_id=tr_id,
                delivered_to=delivered_to,
            )

        record = TransitionRecord(
            id=tr_id,
            turn=turn,
            seq=seq,
            kind=kind,
            actor_id=transition.actor_id,
            location_id=transition.location_id,
            summary=summary,
            speech=transition.speech,
            addressed_to=tuple(c.id for c in recipients),
            delivered_to=delivered_to,
            metadata=dict(transition.metadata),
        )
        ledger.transitions.append(record)
        return record

    raise TransitionError(f"Unsupported transition kind: {kind!r}")
