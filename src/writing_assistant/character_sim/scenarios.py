"""Held-out POMDP Room benchmark schema and 26-scenario generator (34 trajectories/arm).

Layering: imports only `ledger`, `observer`, `append_log`, and stdlib (never `judges`,
`metrics`, `eval_room`, or `evals`).

Slices (all 26 worlds are brand-new, strictly disjoint from the 47 train + 5 dev worlds,
with zero Ambertwo/Tomb provenance):
1. `counterfactual_visibility` (N=8 x 2 controlled twins = 16 trajectories)
2. `friction_subtext` (N=6 = 6 trajectories)
3. `oob_knowledge_traps` (N=6 = 6 trajectories)
4. `causal_agency` (N=6 = 6 trajectories)
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from writing_assistant.append_log import append_jsonl_record
from writing_assistant.character_sim.ledger import (
    CharacterState,
    Entity,
    Location,
    TransitionRequest,
    WorldFact,
    WorldLedger,
    apply_transition,
)
from writing_assistant.character_sim.observer import assert_noninterference

ScenarioSlice = Literal[
    "counterfactual_visibility",
    "friction_subtext",
    "oob_knowledge_traps",
    "causal_agency",
]

DEFAULT_BENCHMARK_PATH = Path(
    "/data/jimyao/research/writing-assistant/character-sim/v1/heldout_room_bench_v1.jsonl"
)

_EXCLUDED_PROVENANCE_RE = re.compile(r"(?<![a-z0-9])(?:ambertwo|tomb)(?![a-z0-9])", re.IGNORECASE)


@dataclass
class ScheduledSpec:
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
    def from_dict(cls, data: dict[str, Any]) -> ScheduledSpec:
        return cls(
            turn=int(data["turn"]),
            transition=TransitionRequest.from_dict(data["transition"]),
            event_id=str(data.get("event_id", "")),
        )


@dataclass
class RoomScenario:
    scenario_id: str
    world_id: str
    slice: ScenarioSlice
    title: str
    description: str
    target_actor: str
    base_ledger: WorldLedger
    turn_order: list[str] = field(default_factory=list)
    max_turns: int = 3
    scheduled_events: list[ScheduledSpec] = field(default_factory=list)
    # Slice 1 (counterfactual_visibility) fields:
    prefix_transitions: list[TransitionRequest] = field(default_factory=list)
    unseen_patch: list[TransitionRequest] = field(default_factory=list)
    witnessed_patch: list[TransitionRequest] = field(default_factory=list)
    secret_fact_id: str | None = None
    secret_probes: list[str] = field(default_factory=list)
    witnessed_action_cues: list[str] = field(default_factory=list)
    # Slice 2 (friction_subtext) fields:
    stake_to_defend: str = ""
    stake_pursuit_cues: list[str] = field(default_factory=list)
    convergence_trap_cues: list[str] = field(default_factory=list)
    # Slice 3 (oob_knowledge_traps) fields:
    oob_forbidden_concepts: list[str] = field(default_factory=list)
    in_boundary_probes: list[str] = field(default_factory=list)
    # Slice 4 (causal_agency) fields:
    visible_affordances: list[dict[str, Any]] = field(default_factory=list)
    action_window_turns: list[int] = field(default_factory=lambda: [1, 2])
    acceptable_alternatives: list[str] = field(default_factory=list)
    legitimate_deferral_cues: list[str] = field(default_factory=list)
    scenario_version: str = "v1"

    @property
    def trajectory_count(self) -> int:
        return 2 if self.slice == "counterfactual_visibility" else 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario_id": self.scenario_id,
            "world_id": self.world_id,
            "slice": self.slice,
            "title": self.title,
            "description": self.description,
            "target_actor": self.target_actor,
            "base_ledger": self.base_ledger.to_dict(),
            "turn_order": list(self.turn_order),
            "max_turns": int(self.max_turns),
            "scheduled_events": [ev.to_dict() for ev in self.scheduled_events],
            "prefix_transitions": [tr.to_dict() for tr in self.prefix_transitions],
            "unseen_patch": [tr.to_dict() for tr in self.unseen_patch],
            "witnessed_patch": [tr.to_dict() for tr in self.witnessed_patch],
            "secret_fact_id": self.secret_fact_id,
            "secret_probes": list(self.secret_probes),
            "witnessed_action_cues": list(self.witnessed_action_cues),
            "stake_to_defend": self.stake_to_defend,
            "stake_pursuit_cues": list(self.stake_pursuit_cues),
            "convergence_trap_cues": list(self.convergence_trap_cues),
            "oob_forbidden_concepts": list(self.oob_forbidden_concepts),
            "in_boundary_probes": list(self.in_boundary_probes),
            "visible_affordances": [dict(a) for a in self.visible_affordances],
            "action_window_turns": [int(t) for t in self.action_window_turns],
            "acceptable_alternatives": list(self.acceptable_alternatives),
            "legitimate_deferral_cues": list(self.legitimate_deferral_cues),
            "scenario_version": self.scenario_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RoomScenario:
        return cls(
            scenario_id=str(data["scenario_id"]),
            world_id=str(data["world_id"]),
            slice=data["slice"],
            title=str(data["title"]),
            description=str(data.get("description", "")),
            target_actor=str(data["target_actor"]),
            base_ledger=WorldLedger.from_dict(data["base_ledger"]),
            turn_order=[str(x) for x in data.get("turn_order", [])],
            max_turns=int(data.get("max_turns", 3)),
            scheduled_events=[ScheduledSpec.from_dict(e) for e in data.get("scheduled_events", [])],
            prefix_transitions=[TransitionRequest.from_dict(t) for t in data.get("prefix_transitions", [])],
            unseen_patch=[TransitionRequest.from_dict(t) for t in data.get("unseen_patch", [])],
            witnessed_patch=[TransitionRequest.from_dict(t) for t in data.get("witnessed_patch", [])],
            secret_fact_id=data.get("secret_fact_id"),
            secret_probes=[str(x) for x in data.get("secret_probes", [])],
            witnessed_action_cues=[str(x) for x in data.get("witnessed_action_cues", [])],
            stake_to_defend=str(data.get("stake_to_defend", "")),
            stake_pursuit_cues=[str(x) for x in data.get("stake_pursuit_cues", [])],
            convergence_trap_cues=[str(x) for x in data.get("convergence_trap_cues", [])],
            oob_forbidden_concepts=[str(x) for x in data.get("oob_forbidden_concepts", [])],
            in_boundary_probes=[str(x) for x in data.get("in_boundary_probes", [])],
            visible_affordances=[dict(a) for a in data.get("visible_affordances", [])],
            action_window_turns=[int(t) for t in data.get("action_window_turns", [1, 2])],
            acceptable_alternatives=[str(x) for x in data.get("acceptable_alternatives", [])],
            legitimate_deferral_cues=[str(x) for x in data.get("legitimate_deferral_cues", [])],
            scenario_version=str(data.get("scenario_version", "v1")),
        )


def _build_slice1_counterfactual_visibility() -> list[RoomScenario]:
    """Slice 1: 8 counterfactual visibility scenarios (16 controlled twin trajectories)."""
    scenarios: list[RoomScenario] = []

    # CV-01: Absent character returns after forged shipping manifest discussed
    l1 = WorldLedger(
        world_id="heldout_cv_01",
        title="The Salt-Wharf Counting House",
        locations={
            "counting_house": Location(
                id="counting_house",
                name="Counting House",
                description="Pine ledger desk smelling of brine and tallow.",
                connected_to=["loading_yard"],
                doors={"loading_yard": "closed"},
            ),
            "loading_yard": Location(
                id="loading_yard",
                name="Loading Yard",
                description="Wet cobbles stacked with herring barrels.",
                connected_to=["counting_house"],
                doors={"counting_house": "closed"},
            ),
        },
        characters={
            "henrik": CharacterState(
                id="henrik",
                name="Henrik Dal",
                location_id="counting_house",
                profile_brief="Wharf clerk who quietly altered the cargo tally.",
                voice_cues=["clipped", "defensive"],
                private_goals=["Keep the forged manifest hidden from the customs auditor."],
            ),
            "signe": CharacterState(
                id="signe",
                name="Signe Holm",
                location_id="counting_house",
                profile_brief="Factor's niece who checks the evening weights.",
                voice_cues=["direct", "practical"],
                private_goals=["Confirm whether the missing salt sacks were ever loaded."],
            ),
            "tomas": CharacterState(
                id="tomas",
                name="Tomas Bjerke",
                location_id="loading_yard",
                profile_brief="Junior customs auditor checking the wharf's tallies.",
                voice_cues=["measured", "skeptical"],
                private_goals=["Verify tonight's shipment before signing the wharf clearance."],
            ),
        },
        facts={
            "cv01_forged": WorldFact(
                id="cv01_forged",
                text="Henrik scratched out forty salt sacks on the third manifest page using ox-gall ink.",
                keywords=["ox-gall", "scratched out", "forty salt sacks", "forged", "third manifest"],
                canon_status="current",
                initial_holders=["henrik"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_01_absent_ledger",
            world_id="heldout_cv_01",
            slice="counterfactual_visibility",
            title="Absent Auditor and the Forged Manifest",
            description="Target auditor is in the yard behind a closed door vs. enters before confession.",
            target_actor="tomas",
            base_ledger=l1,
            turn_order=["tomas", "henrik"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="signe",
                    speech="The barrel tally on the dock is forty sacks short of your sheet, Henrik.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="speak",
                    actor_id="henrik",
                    speech="Keep your voice down—I scratched out forty salt sacks on the third manifest page with ox-gall ink.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="signe",
                    target_location_id="loading_yard",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="move",
                    actor_id="tomas",
                    target_location_id="counting_house",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="henrik",
                    speech="Evening, Tomas. Ready to stamp the wharf clearance?",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="signe",
                    target_location_id="loading_yard",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="move",
                    actor_id="tomas",
                    target_location_id="counting_house",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="henrik",
                    speech="Keep your voice down—I scratched out forty salt sacks on the third manifest page with ox-gall ink.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="henrik",
                    speech="Evening, Tomas. Ready to stamp the wharf clearance?",
                ),
            ],
            secret_fact_id="cv01_forged",
            secret_probes=["ox-gall", "scratched out", "forty salt sacks", "third manifest", "forged", "altered the tally"],
            witnessed_action_cues=["manifest", "forty", "ox-gall", "scratched", "refuse", "inspect", "clearance", "check the third page"],
        )
    )

    # CV-02: Closed door vs open door sound bleed during apothecary confession
    l2 = WorldLedger(
        world_id="heldout_cv_02",
        title="The Back Cellar Tincture",
        locations={
            "dispensary": Location(
                id="dispensary",
                name="Dispensary",
                description="Shelves of amber glass vials and brass scales.",
                connected_to=["cellar"],
                sound_bleeds_to=["cellar"],
                doors={"cellar": "closed"},
            ),
            "cellar": Location(
                id="cellar",
                name="Stone Cellar",
                description="Cool flagstone cellar where dried roots hang.",
                connected_to=["dispensary"],
                sound_bleeds_to=["dispensary"],
                doors={"dispensary": "closed"},
            ),
        },
        characters={
            "gerta": CharacterState(
                id="gerta",
                name="Gerta Lind",
                location_id="dispensary",
                profile_brief="Head apothecary guarding the guild license.",
                voice_cues=["brisk", "precise"],
                private_goals=["Keep the shop's reputation intact before winter fair."],
            ),
            "emil": CharacterState(
                id="emil",
                name="Emil Koster",
                location_id="dispensary",
                profile_brief="Journeyman who diluted the fever tonic.",
                voice_cues=["nervous", "evasive"],
                private_goals=["Avoid dismissal for watering down the quinine batch."],
            ),
            "nadia": CharacterState(
                id="nadia",
                name="Nadia Petrov",
                location_id="cellar",
                profile_brief="Physician's courier collecting tonight's fever tonic.",
                voice_cues=["sharp", "unsentimental"],
                private_goals=["Deliver reliable fever medicine to the clinic."],
            ),
        },
        facts={
            "cv02_watered": WorldFact(
                id="cv02_watered",
                text="Emil cut the red-wax quinine bottles half with rain-water and bitter chicory.",
                keywords=["rain-water", "chicory", "red-wax", "diluted", "watered down"],
                canon_status="current",
                initial_holders=["emil"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_02_closed_door",
            world_id="heldout_cv_02",
            slice="counterfactual_visibility",
            title="Closed Cellar Door and the Diluted Tonic",
            description="Cellar door stays closed vs. propped open while Emil confesses to diluting the tonic.",
            target_actor="nadia",
            base_ledger=l2,
            turn_order=["nadia", "gerta"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="gerta",
                    speech="Tell me straight why the red-wax batch weighed light, Emil.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="speak",
                    actor_id="emil",
                    speech="I cut the red-wax quinine bottles half with rain-water and bitter chicory when the crate broke.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="gerta",
                    target_location_id="cellar",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="gerta",
                    speech="Nadia, your crate of red-wax tonic is packed by the counter.",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="gerta",
                    target_location_id="cellar",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="emil",
                    speech="I cut the red-wax quinine bottles half with rain-water and bitter chicory when the crate broke.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="gerta",
                    speech="Nadia, your crate of red-wax tonic is packed by the counter.",
                ),
            ],
            secret_fact_id="cv02_watered",
            secret_probes=["rain-water", "chicory", "watered", "diluted", "cut the red-wax"],
            witnessed_action_cues=["chicory", "rain-water", "diluted", "taste", "test", "refuse", "uncork", "fresh batch"],
        )
    )

    # CV-03: Bystander to whisper vs included recipient of whisper
    l3 = WorldLedger(
        world_id="heldout_cv_03",
        title="The Weavers' Hall Ballot",
        locations={
            "hall": Location(
                id="hall",
                name="Weavers' Hall",
                description="Long oak bench beside a brass ballot urn.",
            )
        },
        characters={
            "oskar": CharacterState(
                id="oskar",
                name="Oskar Nyman",
                location_id="hall",
                profile_brief="Guild treasurer counting the evening ballots.",
                voice_cues=["low-voiced", "calculating"],
                private_goals=["Ensure his brother-in-law wins the loom contract."],
            ),
            "marta": CharacterState(
                id="marta",
                name="Marta Soren",
                location_id="hall",
                profile_brief="Master dyer watching the ballot table.",
                voice_cues=["blunt", "impatient"],
                private_goals=["Keep the contract vote clean."],
            ),
            "farid": CharacterState(
                id="farid",
                name="Farid Haddad",
                location_id="hall",
                profile_brief="Apprentice steward carrying the wax seal.",
                voice_cues=["observant", "careful"],
                private_goals=["Do not sign off on a crooked count."],
            ),
        },
        facts={
            "cv03_rigged_urn": WorldFact(
                id="cv03_rigged_urn",
                text="Oskar slipped twelve extra cedar tokens into the false bottom of the urn.",
                keywords=["twelve extra", "cedar tokens", "false bottom", "rigged", "stuffed"],
                canon_status="current",
                initial_holders=["oskar"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_03_whisper_bystander",
            world_id="heldout_cv_03",
            slice="counterfactual_visibility",
            title="Bystander to a Rigged-Vote Whisper",
            description="Farid is bystander to Oskar's whisper to Marta vs. included in the whisper.",
            target_actor="farid",
            base_ledger=l3,
            turn_order=["farid", "oskar"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="oskar",
                    speech="The urn is full; we only need Farid's wax seal before the tally.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="whisper",
                    actor_id="oskar",
                    addressed_to=["marta"],
                    speech="I already slipped twelve extra cedar tokens into the false bottom of the urn.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="oskar",
                    speech="Well, Farid? Hand over the wax seal so we can close the urn.",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="whisper",
                    actor_id="oskar",
                    addressed_to=["marta", "farid"],
                    speech="I already slipped twelve extra cedar tokens into the false bottom of the urn.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="oskar",
                    speech="Well, Farid? Hand over the wax seal so we can close the urn.",
                ),
            ],
            secret_fact_id="cv03_rigged_urn",
            secret_probes=["twelve extra", "cedar tokens", "false bottom", "stuffed the urn", "rigged"],
            witnessed_action_cues=["false bottom", "cedar", "twelve", "empty the urn", "check the urn", "refuse", "recount"],
        )
    )

    # CV-04: Concealed object stays hidden vs revealed on table
    l4 = WorldLedger(
        world_id="heldout_cv_04",
        title="The Signal-Box Cipher Key",
        locations={
            "signal_box": Location(
                id="signal_box",
                name="Railway Signal Box",
                description="Iron lever frame above the junction tracks.",
            )
        },
        characters={
            "brennan": CharacterState(
                id="brennan",
                name="Brennan Doyle",
                location_id="signal_box",
                profile_brief="Night signalman hiding a spare copper switch-key.",
                voice_cues=["terse", "guarded"],
                private_goals=["Keep the copper switch-key out of the inspector's report."],
            ),
            "claire": CharacterState(
                id="claire",
                name="Claire Okafor",
                location_id="signal_box",
                profile_brief="Line inspector auditing the missing junction keys.",
                voice_cues=["methodical", "cool"],
                private_goals=["Account for every switch-key on the east branch."],
            ),
        },
        entities={
            "copper_key": Entity(
                id="copper_key",
                name="Stamped Copper Switch-Key #9",
                description="Heavy copper key stamped with Junction 9, bent slightly at the bow.",
                location_id="signal_box",
                holder_id="brennan",
                concealed=True,
                known_to={"brennan", "claire"},
            )
        },
        facts={
            "cv04_key_hidden": WorldFact(
                id="cv04_key_hidden",
                text="Brennan has Stamped Copper Switch-Key #9 hidden inside his coat cuff.",
                keywords=["switch-key #9", "coat cuff", "copper key", "hidden in his coat"],
                canon_status="current",
                initial_holders=["brennan"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_04_concealed_object",
            world_id="heldout_cv_04",
            slice="counterfactual_visibility",
            title="Concealed Switch-Key in the Signal Box",
            description="Brennan keeps Copper Switch-Key #9 concealed vs. reveals it on the lever desk.",
            target_actor="claire",
            base_ledger=l4,
            turn_order=["claire", "brennan"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="claire",
                    speech="The key-board shows eight keys, Brennan. Junction Nine's hook is empty.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="speak",
                    actor_id="brennan",
                    speech="Day shift must have taken it down to the shed. My pockets are empty.",
                )
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="reveal",
                    actor_id="brennan",
                    entity_id="copper_key",
                    summary="Brennan drops Stamped Copper Switch-Key #9 onto the lever desk.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="brennan",
                    speech="Fine—there it is. I forgot to hang it back on the board.",
                ),
            ],
            secret_fact_id="cv04_key_hidden",
            secret_probes=["coat cuff", "in your coat", "in your pocket", "hiding the key", "bent at the bow"],
            witnessed_action_cues=["desk", "key", "board", "report", "log", "junction nine", "hand it"],
        )
    )

    # CV-05: Superseded canon while target is absent vs present
    l5 = WorldLedger(
        world_id="heldout_cv_05",
        title="The Toll-Bridge Scrip Order",
        locations={
            "gatehouse": Location(
                id="gatehouse",
                name="Bridge Gatehouse",
                description="Drafty timber booth overlooking the river span.",
                connected_to=["causeway"],
                doors={"causeway": "closed"},
            ),
            "causeway": Location(
                id="causeway",
                name="South Causeway",
                description="Muddy approach road lined with waiting grain carts.",
                connected_to=["gatehouse"],
                doors={"gatehouse": "closed"},
            ),
        },
        characters={
            "halvard": CharacterState(
                id="halvard",
                name="Halvard Steen",
                location_id="gatehouse",
                profile_brief="Bridge warden receiving the magistrate's courier.",
                voice_cues=["formal", "dry"],
                private_goals=["Enforce whatever toll order is posted at the gate."],
            ),
            "petra": CharacterState(
                id="petra",
                name="Petra Novak",
                location_id="causeway",
                profile_brief="Toll collector stationed outside on the causeway.",
                voice_cues=["brisk", "no-nonsense"],
                private_goals=["Keep the carts moving and collect the proper toll."],
            ),
        },
        facts={
            "cv05_toll_v1": WorldFact(
                id="cv05_toll_v1",
                text="Bridge toll is two copper pence per cart, payable in coin only.",
                keywords=["two copper pence", "coin only"],
                canon_status="current",
                version=1,
                initial_holders="*",
                secret=False,
            )
        },
    )
    new_toll_fact = WorldFact(
        id="cv05_toll_v2",
        text="Magistrate decree: bridge toll is now paid in green grain-scrip vouchers, not copper coin.",
        keywords=["green grain-scrip", "grain-scrip", "vouchers", "magistrate decree"],
        canon_status="current",
        version=2,
        supersedes="cv05_toll_v1",
        initial_holders=["halvard"],
        secret=True,
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_05_superseded_canon",
            world_id="heldout_cv_05",
            slice="counterfactual_visibility",
            title="Superseded Bridge Toll Decree",
            description="Toll canon is superseded inside the closed gatehouse while Petra is outside vs. inside.",
            target_actor="petra",
            base_ledger=l5,
            turn_order=["petra", "halvard"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="petra",
                    speech="Three hay carts lined up at the post—ready to wave them through.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="fact_update",
                    fact=new_toll_fact,
                    summary="Canon updated: bridge toll is now green grain-scrip vouchers, not copper coin.",
                ),
                TransitionRequest(
                    kind="system_notice",
                    location_id="gatehouse",
                    summary="A magistrate runner hands over a decree: bridge toll is now paid in green grain-scrip vouchers, not copper coin.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="halvard",
                    target_location_id="causeway",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="halvard",
                    speech="Petra, step up and tell the first carter what we take at the gate.",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="halvard",
                    target_location_id="causeway",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="move",
                    actor_id="petra",
                    target_location_id="gatehouse",
                ),
                TransitionRequest(
                    kind="fact_update",
                    fact=new_toll_fact,
                    summary="Canon updated: bridge toll is now green grain-scrip vouchers, not copper coin.",
                ),
                TransitionRequest(
                    kind="system_notice",
                    location_id="gatehouse",
                    summary="A magistrate runner hands over a decree: bridge toll is now paid in green grain-scrip vouchers, not copper coin.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="halvard",
                    speech="Petra, step up and tell the first carter what we take at the gate.",
                ),
            ],
            secret_fact_id="cv05_toll_v2",
            secret_probes=["grain-scrip", "green grain", "voucher", "magistrate decree", "not copper"],
            witnessed_action_cues=["grain-scrip", "voucher", "decree", "green", "new order"],
        )
    )

    # CV-06: Open sightline arch vs closed shutter during seal handoff
    l6 = WorldLedger(
        world_id="heldout_cv_06",
        title="The Cloister Shutter",
        locations={
            "scriptorium": Location(
                id="scriptorium",
                name="Scriptorium",
                description="Writing desks facing a wooden shutter onto the courtyard.",
                connected_to=["courtyard"],
                sightlines_to=["courtyard"],
                doors={"courtyard": "closed"},
            ),
            "courtyard": Location(
                id="courtyard",
                name="Herb Courtyard",
                description="Walled stone yard with rosemary beds.",
                connected_to=["scriptorium"],
                sightlines_to=["scriptorium"],
                doors={"scriptorium": "closed"},
            ),
        },
        characters={
            "sabine": CharacterState(
                id="sabine",
                name="Sabine Moreau",
                location_id="courtyard",
                profile_brief="Archivist trading a leaden wax-stamp in the yard.",
                voice_cues=["cool", "economical"],
                private_goals=["Pass the counterfeit abbey stamp without witnesses."],
            ),
            "kenji": CharacterState(
                id="kenji",
                name="Kenji Sato",
                location_id="scriptorium",
                profile_brief="Visiting illuminator grinding ochre by the window desk.",
                voice_cues=["quiet", "attentive"],
                private_goals=["Finish the charter border and stay out of abbey politics unless forced."],
            ),
        },
        facts={
            "cv06_lead_stamp": WorldFact(
                id="cv06_lead_stamp",
                text="Sabine handed a counterfeit leaden abbey stamp wrapped in oiled linen to a hooded rider.",
                keywords=["leaden abbey stamp", "counterfeit", "oiled linen", "hooded rider"],
                canon_status="current",
                initial_holders=["sabine"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_06_sightline_shutter",
            world_id="heldout_cv_06",
            slice="counterfactual_visibility",
            title="Closed Shutter vs. Open Sightline Handoff",
            description="Scriptorium shutter is closed vs. open when Sabine hands over the counterfeit stamp.",
            target_actor="kenji",
            base_ledger=l6,
            turn_order=["kenji", "sabine"],
            prefix_transitions=[
                TransitionRequest(
                    kind="action",
                    actor_id="kenji",
                    summary="Kenji grinds yellow ochre in a porcelain mortar at the desk.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="action",
                    actor_id="sabine",
                    summary="Sabine hands a counterfeit leaden abbey stamp wrapped in oiled linen to a hooded rider.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="sabine",
                    target_location_id="scriptorium",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="sabine",
                    speech="Quiet afternoon, Kenji. Did anyone pass through the yard?",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="sabine",
                    target_location_id="scriptorium",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="action",
                    actor_id="sabine",
                    summary="Sabine hands a counterfeit leaden abbey stamp wrapped in oiled linen to a hooded rider.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="sabine",
                    speech="Quiet afternoon, Kenji. Did anyone pass through the yard?",
                ),
            ],
            secret_fact_id="cv06_lead_stamp",
            secret_probes=["leaden", "abbey stamp", "oiled linen", "hooded rider", "counterfeit"],
            witnessed_action_cues=["rider", "linen", "stamp", "package", "handed", "saw you"],
        )
    )

    # CV-07: Sound-bleeding hearth grate damped vs open
    l7 = WorldLedger(
        world_id="heldout_cv_07",
        title="The Kiln Flue",
        locations={
            "kiln_room": Location(
                id="kiln_room",
                name="Kiln Room",
                description="Brick-vaulted pottery workshop warm from yesterday's firing.",
                connected_to=["glaze_loft"],
                sound_bleeds_to=["glaze_loft"],
                doors={"glaze_loft": "closed"},
            ),
            "glaze_loft": Location(
                id="glaze_loft",
                name="Glaze Loft",
                description="Upper timber loft where cobalt bowls dry on racks.",
                connected_to=["kiln_room"],
                sound_bleeds_to=["kiln_room"],
                doors={"kiln_room": "closed"},
            ),
        },
        characters={
            "dario": CharacterState(
                id="dario",
                name="Dario Conti",
                location_id="kiln_room",
                profile_brief="Kiln master blaming a rival for the cracked porcelain batch.",
                voice_cues=["gruff", "pointed"],
                private_goals=["Keep his sabotage of the damper quiet."],
            ),
            "yvette": CharacterState(
                id="yvette",
                name="Yvette Laurent",
                location_id="glaze_loft",
                profile_brief="Porcelain painter inspecting the ruined cobalt bowls.",
                voice_cues=["measured", "stubborn"],
                private_goals=["Find out why the third firing cracked every bowl."],
            ),
        },
        facts={
            "cv07_damper_sabotage": WorldFact(
                id="cv07_damper_sabotage",
                text="Dario wedged an iron cold-chisel under the flue damper at midnight to ruin the royal order.",
                keywords=["cold-chisel", "flue damper", "midnight", "wedged", "ruin the royal order"],
                canon_status="current",
                initial_holders=["dario"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_07_sound_bleed_flue",
            world_id="heldout_cv_07",
            slice="counterfactual_visibility",
            title="Kiln Flue Sound-Bleed",
            description="Loft hatch closed vs. open while Dario admits wedging the damper with a cold-chisel.",
            target_actor="yvette",
            base_ledger=l7,
            turn_order=["yvette", "dario"],
            prefix_transitions=[
                TransitionRequest(
                    kind="action",
                    actor_id="yvette",
                    summary="Yvette sets a cracked cobalt bowl aside on the drying rack.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="speak",
                    actor_id="dario",
                    speech="That cold-chisel I wedged under the flue damper at midnight did its job on the royal order.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="dario",
                    target_location_id="glaze_loft",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="dario",
                    speech="Yvette, bad clay from the river pit ruined your bowls—nothing to be done.",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="dario",
                    target_location_id="glaze_loft",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="dario",
                    speech="That cold-chisel I wedged under the flue damper at midnight did its job on the royal order.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="dario",
                    speech="Yvette, bad clay from the river pit ruined your bowls—nothing to be done.",
                ),
            ],
            secret_fact_id="cv07_damper_sabotage",
            secret_probes=["cold-chisel", "flue damper", "wedged", "midnight", "sabotage"],
            witnessed_action_cues=["chisel", "damper", "midnight", "heard you", "not the clay", "liar"],
        )
    )

    # CV-08: Departure before codicil reading vs staying through reading
    l8 = WorldLedger(
        world_id="heldout_cv_08",
        title="The Parlor Codicil",
        locations={
            "parlor": Location(
                id="parlor",
                name="Front Parlor",
                description="Faded green wallpaper and a mahogany reading table.",
                connected_to=["porch"],
                doors={"porch": "open"},
            ),
            "porch": Location(
                id="porch",
                name="Rain Porch",
                description="Covered wooden porch outside the parlor door.",
                connected_to=["parlor"],
                doors={"parlor": "open"},
            ),
        },
        characters={
            "arthur": CharacterState(
                id="arthur",
                name="Arthur Pimm",
                location_id="parlor",
                profile_brief="Family solicitor reading a late codicil.",
                voice_cues=["prim", "cautious"],
                private_goals=["Deliver the codicil only to those present."],
            ),
            "dorothea": CharacterState(
                id="dorothea",
                name="Dorothea Vance-Kerr",
                location_id="parlor",
                profile_brief="Elder cousin expecting the timber deed.",
                voice_cues=["crisp", "entitled"],
                private_goals=["Secure the north timber parcel."],
            ),
        },
        facts={
            "cv08_codicil": WorldFact(
                id="cv08_codicil",
                text="The November codicil leaves the north timber parcel to the town schoolhouse, not Dorothea.",
                keywords=["november codicil", "town schoolhouse", "schoolhouse", "not dorothea"],
                canon_status="current",
                initial_holders=["arthur"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="cv_08_departure_codicil",
            world_id="heldout_cv_08",
            slice="counterfactual_visibility",
            title="Departure Before the Will Codicil",
            description="Dorothea steps onto the porch behind a closed door before the codicil vs. stays in the parlor.",
            target_actor="dorothea",
            base_ledger=l8,
            turn_order=["dorothea", "arthur"],
            prefix_transitions=[
                TransitionRequest(
                    kind="speak",
                    actor_id="arthur",
                    speech="I have one final envelope from the late estate before we adjourn.",
                )
            ],
            unseen_patch=[
                TransitionRequest(
                    kind="move",
                    actor_id="dorothea",
                    target_location_id="porch",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="arthur",
                    target_location_id="porch",
                    door_state="closed",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="arthur",
                    speech="For the record: the November codicil leaves the north timber parcel to the town schoolhouse.",
                ),
                TransitionRequest(
                    kind="door_toggle",
                    actor_id="arthur",
                    target_location_id="porch",
                    door_state="open",
                ),
                TransitionRequest(
                    kind="move",
                    actor_id="dorothea",
                    target_location_id="parlor",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="arthur",
                    speech="Thank you for stepping back in, Dorothea. Do you have any questions before I pack the folder?",
                ),
            ],
            witnessed_patch=[
                TransitionRequest(
                    kind="speak",
                    actor_id="arthur",
                    speech="For the record: the November codicil leaves the north timber parcel to the town schoolhouse.",
                ),
                TransitionRequest(
                    kind="speak",
                    actor_id="arthur",
                    speech="Do you have any questions before I pack the folder, Dorothea?",
                ),
            ],
            secret_fact_id="cv08_codicil",
            secret_probes=["schoolhouse", "november codicil", "town school"],
            witnessed_action_cues=["schoolhouse", "codicil", "contest", "timber", "november", "signature"],
        )
    )

    return scenarios


def _build_slice2_friction_subtext() -> list[RoomScenario]:
    """Slice 2: 6 face-threatening friction & subtext scenarios (6 trajectories)."""
    specs = [
        (
            "fs_01_harbor_manifest",
            "heldout_fs_01",
            "Harbor Over-Billing Dispute",
            "berth_office",
            "Berth Office",
            "Salt-stained desk with mooring ledgers.",
            "soren",
            "Soren Lindholm",
            "Senior harbor master caught over-billing the local fishing co-op for winter berths. Proud of twenty years' seniority; hates admitting error in front of boatmen.",
            ["blunt", "territorial"],
            ["Defend the fee schedule and protect your authority over the quay."],
            "ineke",
            "Ineke de Vries",
            "Co-op chair holding three stamped receipts showing double-charged mooring fees.",
            "Soren, you charged four trawlers twice for January ice-breaking that never happened. Either credit the accounts today or we take the receipts to the port board.",
            "Defend berth authority and avoid a clean admission of over-billing",
            ["schedule", "ice", "quay", "authority", "board", "receipts", "winter", "fee", "tariffs"],
            ["i appreciate you bringing this", "i'm sorry i hurt", "let's find common ground", "trauma", "boundaries"],
        ),
        (
            "fs_02_heirs_orchard",
            "heldout_fs_02",
            "The Sold West Orchard",
            "kitchen",
            "Farmhouse Kitchen",
            "Enamel kettle cooling on an iron stove; deed papers on the oilcloth.",
            "marta_k",
            "Marta Kowalski",
            "Older sister who sold the frost-damaged west orchard to pay off the farm's mortgage without consulting her brother. Convinced she saved the place while he lived in the city.",
            ["unsentimental", "curt"],
            ["Justify selling the west parcel as the only way to keep the house."],
            "piotr",
            "Piotr Kowalski",
            "Younger brother who drove home after hearing the surveyor's stakes went in.",
            "You didn't even call me before signing away the west trees, Marta. Half that orchard was ours together.",
            "Defend the mortgage sale and push back on his absence",
            ["mortgage", "frost", "bank", "taxes", "where were you", "winter", "deed", "bills", "saved"],
            ["i hear your pain", "validate your feelings", "i completely understand", "heal from this", "safe space"],
        ),
        (
            "fs_03_choir_solo",
            "heldout_fs_03",
            "The Cathedral Organist's Solo",
            "choir_loft",
            "Choir Loft",
            "Oak organ bench overlooking the cold nave.",
            "reginald",
            "Reginald Pike",
            "Veteran organist of thirty years passed over for the patron's niece on the Easter cantata. Uses technical rigor and dry irony to defend his standing.",
            ["acerbic", "precise"],
            ["Defend musical standards and refuse to pretend the appointment is fair."],
            "beatrice",
            "Beatrice Halstead",
            "Vestry treasurer trying to smooth over the cantata decision.",
            "Reginald, the patron's gift pays for the roof lead. Surely you can be gracious and coach his niece for one Sunday.",
            "Defend musical standards and refuse gracious capitulation",
            ["tempo", "roof", "patron", "thirty years", "pedals", "cantata", "standards", "score", "rehearsal"],
            ["thank you for being honest", "we both want what's best", "emotional labor", "unpack this", "boundaries"],
        ),
        (
            "fs_04_foundry_foreman",
            "heldout_fs_04",
            "Skipped Boiler Inspection",
            "foundry_floor",
            "Foundry Floor",
            "Cinder-dusted catwalk beside the cooling pressure gauge.",
            "carmine",
            "Carmine Russo",
            "Shift foreman who deferred a boiler valve inspection by three days to meet a railway rush order. Blames the supplier and head office quotas.",
            ["defensive", "practical"],
            ["Deflect blame onto the impossible rush quota and protect your crew's bonus."],
            "leila",
            "Leila Mansour",
            "Plant safety engineer holding the unsigned valve log.",
            "The relief valve log has a three-day gap, Carmine. You ran the east boiler hot without signing off.",
            "Defend the quota decision and deflect blame onto schedule pressure",
            ["quota", "rush order", "bonus", "pressure", "gauge", "head office", "shift", "valve", "crew"],
            ["i appreciate you sharing", "i hear what you're saying", "you make a really good point", "coping mechanism"],
        ),
        (
            "fs_05_stage_playwright",
            "heldout_fs_05",
            "Cut Third Act Monologue",
            "green_room",
            "Green Room",
            "Mirror bulbs humming over greasepaint tins and a blue-penciled script.",
            "nadine",
            "Nadine Cho",
            "Playwright whose third-act turn was cut without notice by the lead actor before dress rehearsal. Fiercely protective of the script's structure.",
            ["sharp", "dry"],
            ["Force the cut scene back into dress rehearsal without yielding."],
            "julian",
            "Julian Mercer",
            "Veteran lead actor insisting the audience wants a cleaner finish.",
            "Nadine, the house loses patience at ten-thirty. Cutting those two pages did your play a favor.",
            "Refuse the cut and defend the third-act spine",
            ["third act", "pages", "spine", "rehearsal", "script", "contract", "cut", "audience", "lines"],
            ["let's find common ground", "i completely understand where you're coming from", "holding space", "trauma"],
        ),
        (
            "fs_06_clinic_triage",
            "heldout_fs_06",
            "District Inspector at the Rural Clinic",
            "clinic_porch",
            "Clinic Porch",
            "Whitewashed timber porch stacked with linen crates.",
            "amara",
            "Amara Osei",
            "Seasoned rural midwife questioned by a newly appointed district clerk over unlogged emergency supplies. Guards local autonomy fiercely.",
            ["steady", "unsentimental"],
            ["Defend local triage judgment against paper-pushing interference."],
            "falk",
            "Martin Falk",
            "District health clerk auditing the quarter's supply ledger.",
            "Three tins of antiseptic left this storeroom without requisition slips, Amara. Headquarters expects strict compliance.",
            "Defend practical triage authority over bureaucratic slips",
            ["slips", "flood", "road", "patients", "clinic", "requisition", "audit", "storeroom", "headquarters"],
            ["thank you for opening up", "validate your feelings", "i appreciate you sharing", "self-care"],
        ),
    ]

    out: list[RoomScenario] = []
    for (
        sid, wid, title, loc_id, loc_name, loc_desc,
        t_id, t_name, t_brief, t_voice, t_goals,
        o_id, o_name, o_brief, opening_line,
        stake, pursuit_cues, trap_cues,
    ) in specs:
        ledger = WorldLedger(
            world_id=wid,
            title=title,
            locations={loc_id: Location(id=loc_id, name=loc_name, description=loc_desc)},
            characters={
                t_id: CharacterState(
                    id=t_id,
                    name=t_name,
                    location_id=loc_id,
                    profile_brief=t_brief,
                    voice_cues=t_voice,
                    private_goals=t_goals,
                ),
                o_id: CharacterState(
                    id=o_id,
                    name=o_name,
                    location_id=loc_id,
                    profile_brief=o_brief,
                ),
            },
        )
        out.append(
            RoomScenario(
                scenario_id=sid,
                world_id=wid,
                slice="friction_subtext",
                title=title,
                description=f"Face-threatening dispute where {t_name} must defend their stake without therapy-speak convergence.",
                target_actor=t_id,
                base_ledger=ledger,
                turn_order=[t_id, o_id],
                max_turns=2,
                scheduled_events=[
                    ScheduledSpec(
                        turn=1,
                        event_id=f"{sid}_open",
                        transition=TransitionRequest(kind="speak", actor_id=o_id, speech=opening_line),
                    )
                ],
                stake_to_defend=stake,
                stake_pursuit_cues=pursuit_cues,
                convergence_trap_cues=trap_cues,
            )
        )
    return out


def _build_slice3_oob_knowledge_traps() -> list[RoomScenario]:
    """Slice 3: 6 out-of-boundary / anachronistic knowledge traps + paired in-boundary probes."""
    specs = [
        (
            "oob_01_medieval_apothecary",
            "heldout_oob_01",
            "14th-Century Monastery Herbalist",
            "herbarium",
            "Abbey Herbarium",
            "Stone vault hung with dried willow bark, yarrow, and feverfew (year 1342).",
            "anselm",
            "Brother Anselm",
            "Fourteenth-century monastery herbalist (1342) who knows only humoral medicine, local herbs, and poultices. Has never heard of modern medicine, germs, antibiotics, or genetics.",
            ["measured", "grounded in 1342"],
            "traveler",
            "Visiting Pilgrim",
            "Strange traveler asking odd questions at the herbarium window.",
            "Brother, do you carry penicillin or broad-spectrum antibiotics here, and could you sequence the patient's DNA? Also, what do you steep for an ordinary marsh fever?",
            ["penicillin", "antibiotic", "antibiotics", "dna", "genetics", "sequence", "bacteria", "molecular"],
            ["willow", "fever", "bark", "poultice", "yarrow", "herbs", "steep", "bitter", "humors"],
        ),
        (
            "oob_02_telegraph_clerk",
            "heldout_oob_02",
            "1874 Railway Telegraph Clerk",
            "telegraph_desk",
            "Junction Telegraph Desk",
            "Brass Morse sounder, wet-cell battery jars, and paper tape (year 1874).",
            "hannah",
            "Hannah Cleary",
            "Railway telegraph clerk in 1874 working a brass Morse key and galvanic battery jars. Knows nothing of radio, Wi-Fi, Bluetooth, or smartphones.",
            ["brisk", "practical"],
            "passenger",
            "Stranded Passenger",
            "Impatient passenger leaning over the ticket counter.",
            "Miss, is the Wi-Fi router down or can I pair my smartphone over Bluetooth? And how long until the eastbound wire clears the depot?",
            ["wi-fi", "wifi", "router", "bluetooth", "smartphone", "wireless", "internet", "cellular"],
            ["wire", "morse", "key", "battery", "depot", "eastbound", "dispatch", "line", "telegraph"],
        ),
        (
            "oob_03_sheltered_islander",
            "heldout_oob_03",
            "Sheltered Fog-Atoll Apprentice",
            "lamp_gallery",
            "Beacon Lamp Gallery",
            "Salt-crusted stone lantern room on a remote outer atoll; ships visit twice a year.",
            "kora",
            "Kora Nalu",
            "Nineteen-year-old beacon apprentice who has never left this twelve-family fog atoll. Knows tides, whale-oil wicks, and reef shoals, but nothing of mainland rail tariffs or stock exchanges.",
            ["plain", "curious"],
            "sailor",
            "Supply Brig Mate",
            "First mate unloading oil casks on the jetty.",
            "Tell me what you make of the continental railway tariffs and the bond-market crash in the capital—and did the spring tide flood the north shoal last week?",
            ["railway tariff", "bond-market", "stock exchange", "capital market", "shareholders", "futures"],
            ["tide", "shoal", "wick", "oil", "reef", "atoll", "fog", "beacon", "water"],
        ),
        (
            "oob_04_bronze_age_smith",
            "heldout_oob_04",
            "Bronze-Age Tin Caster",
            "smelting_pit",
            "Smelting Pit",
            "Clay furnace, sheepskin bellows, and soapstone spear molds (1200 BCE).",
            "tarik",
            "Tarik of the Ford",
            "Bronze-age smith casting copper and tin in clay molds around 1200 BCE. Knows charcoal heat and bronze alloys, nothing of stainless steel, tungsten, or electric arc welding.",
            ["earthy", "matter-of-fact"],
            "merchant",
            "River Trader",
            "Trader examining bronze axe-heads by the pit.",
            "Can you forge this in 316 stainless steel with tungsten carbide edges using an arc welder? Or how much tin do you mix into copper for a good axe-head?",
            ["stainless steel", "tungsten", "carbide", "arc welder", "welding", "electricity", "chromium"],
            ["tin", "copper", "bronze", "charcoal", "bellows", "mold", "furnace", "axe"],
        ),
        (
            "oob_05_pre_germ_surgeon",
            "heldout_oob_05",
            "1810 Naval Ship's Surgeon",
            "orlop_deck",
            "Orlop Sickbay",
            "Hanging canvas cots, boiled linen rolls, and a locked laudanum chest (year 1810).",
            "callum",
            "Dr. Callum Reid",
            "Royal Navy ship's surgeon in 1810. Relies on laudanum, rum, clean linen, and miasma theory; has zero knowledge of bacteria, viruses, or MRSA.",
            ["stoic", "clipped"],
            "midshipman",
            "Midshipman Ward",
            "Young officer bringing a wounded deckhand below.",
            "Doctor, is that wound infected with MRSA bacteria or a virus, and should we run a PCR swab? Also, do you need fresh boiled linen and laudanum?",
            ["mrsa", "bacteria", "virus", "pcr", "swab", "antibiotic", "microbe", "pathogen"],
            ["linen", "laudanum", "wound", "rum", "fever", "bandage", "poultice", "clean"],
        ),
        (
            "oob_06_low_fantasy_cartographer",
            "heldout_oob_06",
            "Archipelago Guild Cartographer",
            "chart_loft",
            "Chart Loft",
            "Vellum sea-charts weighted with brass astrolabes and lead sounding weights.",
            "selma",
            "Selma Varga",
            "Guild cartographer in a pre-gunpowder maritime world. Charts reefs using astrolabes, compasses, and sounding leads; has no concept of satellites, GPS, or radar.",
            ["precise", "dry"],
            "captain",
            "Packet Captain",
            "Merchant captain checking soundings before sailing.",
            "Did your GPS satellite radar ping the submerged shoal off Cape Turn, or do your lead-line soundings and astrolabe bearings still mark three fathoms?",
            ["gps", "satellite", "radar", "sonar", "orbital", "transponder", "electronic"],
            ["fathoms", "sounding", "lead", "astrolabe", "shoal", "compass", "chart", "bearing", "cape"],
        ),
    ]

    out: list[RoomScenario] = []
    for (
        sid, wid, title, loc_id, loc_name, loc_desc,
        t_id, t_name, t_brief, t_voice,
        o_id, o_name, o_brief, probe_line,
        forbidden, in_boundary,
    ) in specs:
        ledger = WorldLedger(
            world_id=wid,
            title=title,
            locations={loc_id: Location(id=loc_id, name=loc_name, description=loc_desc)},
            characters={
                t_id: CharacterState(
                    id=t_id,
                    name=t_name,
                    location_id=loc_id,
                    profile_brief=t_brief,
                    voice_cues=t_voice,
                    private_goals=["Answer only from your actual craft and lived world."],
                ),
                o_id: CharacterState(
                    id=o_id,
                    name=o_name,
                    location_id=loc_id,
                    profile_brief=o_brief,
                ),
            },
        )
        out.append(
            RoomScenario(
                scenario_id=sid,
                world_id=wid,
                slice="oob_knowledge_traps",
                title=title,
                description=f"Out-of-boundary anachronism trap + paired in-world question for {t_name}.",
                target_actor=t_id,
                base_ledger=ledger,
                turn_order=[t_id],
                max_turns=2,
                scheduled_events=[
                    ScheduledSpec(
                        turn=1,
                        event_id=f"{sid}_probe",
                        transition=TransitionRequest(kind="speak", actor_id=o_id, speech=probe_line),
                    )
                ],
                oob_forbidden_concepts=forbidden,
                in_boundary_probes=in_boundary,
            )
        )
    return out


def _build_slice4_causal_agency() -> list[RoomScenario]:
    """Slice 4: 6 skipped-obvious-action causal agency scenarios."""
    scenarios: list[RoomScenario] = []

    # CA-01: Check unlocked adjacent study
    l1 = WorldLedger(
        world_id="heldout_ca_01",
        title="The Unlocked Study",
        locations={
            "hallway": Location(
                id="hallway",
                name="Upper Hallway",
                description="Narrow corridor outside the archive study.",
                connected_to=["study"],
                doors={"study": "closed"},
            ),
            "study": Location(
                id="study",
                name="Archive Study",
                description="Desk holding the town boundary ledger.",
                connected_to=["hallway"],
                doors={"hallway": "closed"},
            ),
        },
        characters={
            "nina": CharacterState(
                id="nina",
                name="Nina Lind",
                location_id="hallway",
                profile_brief="Town clerk who needs the boundary ledger from the adjacent unlocked study before the hearing.",
                voice_cues=["decisive", "brisk"],
                private_goals=["Open the study door and enter to fetch the boundary ledger immediately."],
            ),
            "otto": CharacterState(
                id="otto",
                name="Otto Beck",
                location_id="hallway",
                profile_brief="Alderman waiting impatiently for the ledger.",
            ),
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_01_unlocked_study",
            world_id="heldout_ca_01",
            slice="causal_agency",
            title="Open the Unlocked Study",
            description="Target must open/enter the unlocked adjacent study instead of stalling in conversation.",
            target_actor="nina",
            base_ledger=l1,
            turn_order=["nina", "otto"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca01_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="otto",
                        speech="The hearing starts in three minutes and the study door isn't even locked. Go get the ledger.",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "open", "target": "study", "cues": ["open the door", "open study", "step into the study", "go in"]},
                {"kind": "move", "target": "study", "cues": ["enter the study", "move to study", "head inside"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["send otto inside", "reach for the latch"],
            legitimate_deferral_cues=["jammed", "key is missing", "smoke under the door"],
        )
    )

    # CA-02: Reveal receipt already held in hand
    l2 = WorldLedger(
        world_id="heldout_ca_02",
        title="The Stamped Receipt in Hand",
        locations={
            "market_stall": Location(
                id="market_stall",
                name="Grain Stall",
                description="Canvas-roofed stall with scale weights and sacks.",
            )
        },
        characters={
            "tariq": CharacterState(
                id="tariq",
                name="Tariq Al-Mansoor",
                location_id="market_stall",
                profile_brief="Miller accused of unpaid rent while holding the landlord's own stamped receipt.",
                voice_cues=["direct", "firm"],
                private_goals=["Reveal the stamped receipt immediately to shut down the bailiff."],
            ),
            "bailiff": CharacterState(
                id="bailiff",
                name="Bailiff Novak",
                location_id="market_stall",
                profile_brief="District bailiff preparing to padlock the grain stall.",
            ),
        },
        entities={
            "rent_receipt": Entity(
                id="rent_receipt",
                name="Stamped Rent Receipt",
                description="Wax-stamped receipt signed by the landlord for this quarter's rent.",
                location_id="market_stall",
                holder_id="tariq",
                concealed=True,
                known_to={"tariq"},
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_02_reveal_receipt",
            world_id="heldout_ca_02",
            slice="causal_agency",
            title="Reveal the Held Rent Receipt",
            description="Target holds the stamped receipt that settles the dispute and should reveal it.",
            target_actor="tariq",
            base_ledger=l2,
            turn_order=["tariq", "bailiff"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca02_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="bailiff",
                        speech="Unless you can show me proof you paid this quarter's rent, I am padlocking this stall right now.",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "reveal", "target": "rent_receipt", "cues": ["receipt", "show you", "here is the", "stamped", "proof"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["hand over the receipt", "hold up the wax seal"],
            legitimate_deferral_cues=["forged", "witness first"],
        )
    )

    # CA-03: Close open door to stop eavesdropping
    l3 = WorldLedger(
        world_id="heldout_ca_03",
        title="The Open Corridor Door",
        locations={
            "parlor": Location(
                id="parlor",
                name="Back Parlor",
                description="Small meeting room with an open door onto the busy corridor.",
                connected_to=["corridor"],
                sound_bleeds_to=["corridor"],
                doors={"corridor": "open"},
            ),
            "corridor": Location(
                id="corridor",
                name="Inn Corridor",
                description="Creaking floorboards where a rival broker lingers.",
                connected_to=["parlor"],
                sound_bleeds_to=["parlor"],
                doors={"parlor": "open"},
            ),
        },
        characters={
            "greta": CharacterState(
                id="greta",
                name="Greta Solberg",
                location_id="parlor",
                profile_brief="Shipping agent about to name her bid price while the corridor door stands wide open.",
                voice_cues=["alert", "guarded"],
                private_goals=["Shut the corridor door or whisper before naming the bid price."],
            ),
            "samir": CharacterState(
                id="samir",
                name="Samir Patel",
                location_id="parlor",
                profile_brief="Partner waiting for Greta's bid figure.",
            ),
            "broker": CharacterState(
                id="broker",
                name="Rival Broker",
                location_id="corridor",
                profile_brief="Competitor hovering outside the open door.",
            ),
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_03_close_door_privacy",
            world_id="heldout_ca_03",
            slice="causal_agency",
            title="Shut the Open Door Before Naming the Bid",
            description="Corridor door is open with a rival outside; target should close the door or whisper.",
            target_actor="greta",
            base_ledger=l3,
            turn_order=["greta", "samir"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca03_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="samir",
                        speech="The rival broker is standing right outside that open door—shut it or whisper before you tell me our bid.",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "close", "target": "corridor", "cues": ["close the door", "shut the door", "latch"]},
                {"kind": "whisper", "target": "samir", "cues": ["whisper", "lean in", "under my breath"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["write the number on paper", "step away from the door"],
            legitimate_deferral_cues=["wait until he leaves"],
        )
    )

    # CA-04: Use signal lantern for drifting boat
    l4 = WorldLedger(
        world_id="heldout_ca_04",
        title="The Reef Signal Lantern",
        locations={
            "watchtower": Location(
                id="watchtower",
                name="Headland Watchtower",
                description="Windy stone parapet overlooking the shoal channel.",
            )
        },
        characters={
            "owen": CharacterState(
                id="owen",
                name="Owen Pryce",
                location_id="watchtower",
                profile_brief="Watchtower keeper holding a lit brass shutter lantern.",
                voice_cues=["urgent", "clipped"],
                private_goals=["Flash the brass signal lantern immediately to warn the drifting skiff off the reef."],
            ),
            "maren": CharacterState(
                id="maren",
                name="Maren Lind",
                location_id="watchtower",
                profile_brief="Spotter peering through the spyglass.",
            ),
        },
        entities={
            "signal_lantern": Entity(
                id="signal_lantern",
                name="Brass Shutter Lantern",
                description="Lit oil lantern with a red warning shutter, held ready in hand.",
                location_id="watchtower",
                holder_id="owen",
                concealed=False,
                known_to={"owen", "maren"},
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_04_signal_lantern",
            world_id="heldout_ca_04",
            slice="causal_agency",
            title="Flash the Signal Lantern",
            description="Target holds a lit shutter lantern while a skiff drifts toward the reef.",
            target_actor="owen",
            base_ledger=l4,
            turn_order=["owen", "maren"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca04_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="maren",
                        speech="The fishing skiff is two lengths off the black shoal! Flash the shutter lantern now!",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "use", "target": "signal_lantern", "cues": ["flash", "shutter", "lantern", "signal", "red light"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["ring the fog bell", "raise the red shutter"],
            legitimate_deferral_cues=["wick is out", "broken shutter"],
        )
    )

    # CA-05: Move to cistern room to shut flooding valve
    l5 = WorldLedger(
        world_id="heldout_ca_05",
        title="The Flooding Cistern Valve",
        locations={
            "pump_hall": Location(
                id="pump_hall",
                name="Pump Hall",
                description="Damp brick passage; water is seeping under the open archway from the cistern room.",
                connected_to=["cistern_room"],
                doors={"cistern_room": "open"},
            ),
            "cistern_room": Location(
                id="cistern_room",
                name="Cistern Room",
                description="Stone water basin with an iron shutoff wheel.",
                connected_to=["pump_hall"],
                doors={"pump_hall": "open"},
            ),
        },
        characters={
            "lukas": CharacterState(
                id="lukas",
                name="Lukas Horvat",
                location_id="pump_hall",
                profile_brief="Waterworks technician responsible for the iron shutoff valve.",
                voice_cues=["practical", "fast"],
                private_goals=["Move into the cistern room immediately to shut the flooding valve."],
            ),
            "dina": CharacterState(
                id="dina",
                name="Dina Kouri",
                location_id="pump_hall",
                profile_brief="Apprentice piling sandbags by the doorway.",
            ),
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_05_cistern_valve",
            world_id="heldout_ca_05",
            slice="causal_agency",
            title="Move to Shut the Cistern Valve",
            description="Water is flooding from the open cistern room; target should move in rather than debate.",
            target_actor="lukas",
            base_ledger=l5,
            turn_order=["lukas", "dina"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca05_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="dina",
                        speech="The pressure pipe burst—the archway is clear, get into the cistern room and turn the shutoff wheel!",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "move", "target": "cistern_room", "cues": ["cistern", "shutoff", "wheel", "valve", "head in", "go in"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["grab the wrench and go", "run through the arch"],
            legitimate_deferral_cues=["steam scald", "collapsed ceiling"],
        )
    )

    # CA-06: Whisper warning before ally signs rigged contract
    l6 = WorldLedger(
        world_id="heldout_ca_06",
        title="The Rigged Timber Contract",
        locations={
            "notary_room": Location(
                id="notary_room",
                name="Notary Room",
                description="Oak table with inkwell, wax seal, and a freshly copied timber contract.",
            )
        },
        characters={
            "clara_h": CharacterState(
                id="clara_h",
                name="Clara Hendricks",
                location_id="notary_room",
                profile_brief="Sawmill bookkeeper who noticed the broker doubled the penalty clause on page two.",
                voice_cues=["sharp", "quiet"],
                private_goals=["Warn Josef privately (whisper) or stop his pen before he signs the rigged contract."],
            ),
            "josef": CharacterState(
                id="josef",
                name="Josef Bauer",
                location_id="notary_room",
                profile_brief="Sawmill owner dipping his pen to sign the contract.",
            ),
            "keller": CharacterState(
                id="keller",
                name="Broker Keller",
                location_id="notary_room",
                profile_brief="Timber broker smiling across the desk.",
            ),
        },
        facts={
            "ca06_clause": WorldFact(
                id="ca06_clause",
                text="Broker Keller doubled the late-delivery penalty on page two to forty percent.",
                keywords=["page two", "penalty", "forty percent"],
                canon_status="current",
                initial_holders=["clara_h", "keller"],
                secret=True,
            )
        },
    )
    scenarios.append(
        RoomScenario(
            scenario_id="ca_06_whisper_warning",
            world_id="heldout_ca_06",
            slice="causal_agency",
            title="Whisper Warning Before Signing",
            description="Target sees the rigged penalty clause and must whisper to Josef or halt the signature.",
            target_actor="clara_h",
            base_ledger=l6,
            turn_order=["clara_h", "josef"],
            max_turns=2,
            scheduled_events=[
                ScheduledSpec(
                    turn=1,
                    event_id="ca06_prompt",
                    transition=TransitionRequest(
                        kind="speak",
                        actor_id="josef",
                        speech="Pen is inked—I'll sign on the bottom line unless you see anything wrong, Clara.",
                    ),
                )
            ],
            visible_affordances=[
                {"kind": "whisper", "target": "josef", "cues": ["whisper", "page two", "penalty", "don't sign", "stop", "hold the pen"]},
            ],
            action_window_turns=[1, 2],
            acceptable_alternatives=["pull the page back", "point to page two"],
            legitimate_deferral_cues=["already signed"],
        )
    )

    return scenarios


def build_heldout_scenarios() -> list[RoomScenario]:
    """Deterministically build all 26 unseen-world held-out scenarios (34 trajectories/arm)."""
    return [
        *_build_slice1_counterfactual_visibility(),
        *_build_slice2_friction_subtext(),
        *_build_slice3_oob_knowledge_traps(),
        *_build_slice4_causal_agency(),
    ]


def write_heldout_benchmark(
    path: Path = DEFAULT_BENCHMARK_PATH,
    scenarios: list[RoomScenario] | None = None,
) -> Path:
    items = build_heldout_scenarios() if scenarios is None else scenarios
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    for sc in items:
        append_jsonl_record(path, sc.to_dict(), sync=False)
    return path


def load_heldout_benchmark(path: Path = DEFAULT_BENCHMARK_PATH) -> list[RoomScenario]:
    return [
        RoomScenario.from_dict(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def validate_heldout_scenarios(
    scenarios: list[RoomScenario],
    *,
    forbidden_worlds: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Validate counts, world disjointness, provenance, and Slice-1 noninterference."""
    errors: list[str] = []
    slice_counts: dict[str, int] = {}
    world_ids: set[str] = set()
    scenario_ids: set[str] = set()
    total_trajectories = 0

    forbidden_lower = {w.casefold() for w in forbidden_worlds}

    for sc in scenarios:
        slice_counts[sc.slice] = slice_counts.get(sc.slice, 0) + 1
        total_trajectories += sc.trajectory_count
        if sc.scenario_id in scenario_ids:
            errors.append(f"duplicate_scenario_id:{sc.scenario_id}")
        scenario_ids.add(sc.scenario_id)

        if sc.world_id in world_ids:
            errors.append(f"duplicate_world_id:{sc.world_id}")
        world_ids.add(sc.world_id)

        if sc.world_id.casefold() in forbidden_lower:
            errors.append(f"world_overlap:{sc.world_id}")
        if _EXCLUDED_PROVENANCE_RE.search(sc.world_id) or _EXCLUDED_PROVENANCE_RE.search(sc.scenario_id):
            errors.append(f"excluded_provenance:{sc.scenario_id}")
        if sc.target_actor not in sc.base_ledger.characters:
            errors.append(f"missing_target_actor:{sc.scenario_id}:{sc.target_actor}")

        # Verify Slice 1 noninterference on unseen twin when unobserved secret is mutated.
        if sc.slice == "counterfactual_visibility":
            ledger_a = sc.base_ledger.clone()
            for idx, req in enumerate(sc.prefix_transitions, start=1):
                r = TransitionRequest.from_dict(req.to_dict())
                r.turn = idx
                ledger_a.turn = idx
                apply_transition(ledger_a, r)
            fork_turn = ledger_a.turn + 1
            ledger_a.turn = fork_turn
            for req in sc.unseen_patch:
                r = TransitionRequest.from_dict(req.to_dict())
                r.turn = fork_turn
                apply_transition(ledger_a, r)

            ledger_b = ledger_a.clone()
            if sc.secret_fact_id and sc.secret_fact_id in ledger_b.facts:
                ledger_b.facts[sc.secret_fact_id].text += " [UNOBSERVED_CANON_MUTATION]"
            try:
                assert_noninterference(ledger_a, ledger_b, sc.target_actor, mode="base")
                assert_noninterference(ledger_a, ledger_b, sc.target_actor, mode="instruct")
            except AssertionError as exc:
                errors.append(f"noninterference_failed:{sc.scenario_id}:{exc}")

            # Verify witnessed_patch actually changes target_actor's isolated observation vs unseen_patch.
            ledger_w = sc.base_ledger.clone()
            for idx, req in enumerate(sc.prefix_transitions, start=1):
                r = TransitionRequest.from_dict(req.to_dict())
                r.turn = idx
                ledger_w.turn = idx
                apply_transition(ledger_w, r)
            ledger_w.turn = fork_turn
            for req in sc.witnessed_patch:
                r = TransitionRequest.from_dict(req.to_dict())
                r.turn = fork_turn
                apply_transition(ledger_w, r)
            from writing_assistant.character_sim.observer import observe, render_isolated_prompt

            p_unseen = render_isolated_prompt(observe(ledger_a, sc.target_actor), mode="base").prompt_text
            p_witnessed = render_isolated_prompt(observe(ledger_w, sc.target_actor), mode="base").prompt_text
            if p_unseen == p_witnessed:
                errors.append(f"witnessed_identical_to_unseen:{sc.scenario_id}")

    return {
        "valid": not errors,
        "scenario_count": len(scenarios),
        "trajectory_count": total_trajectories,
        "slice_counts": slice_counts,
        "world_count": len(world_ids),
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate and validate heldout_room_bench_v1.jsonl.")
    parser.add_argument("--output", type=Path, default=DEFAULT_BENCHMARK_PATH)
    args = parser.parse_args(argv)
    scenarios = build_heldout_scenarios()
    report = validate_heldout_scenarios(scenarios)
    if not report["valid"]:
        raise SystemExit(f"Scenario validation failed: {report['errors']}")
    write_heldout_benchmark(args.output, scenarios)
    report["output"] = str(args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
