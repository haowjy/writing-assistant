import re
from dataclasses import asdict, dataclass
from typing import Literal, get_args

CoreSlotName = Literal[
    "psychology", "decision_policy", "voice", "socioeconomic_background", "theme", "setting_genre",
]
ExtendedSlotName = Literal[
    "cultural_tradition_era",
    "relationships_bonds",
    "capabilities_leverage",
    "tone_register",
    "narrative_role_arc_stage",
]
SlotName = Literal[
    "psychology", "decision_policy", "voice", "socioeconomic_background", "theme", "setting_genre",
    "cultural_tradition_era", "relationships_bonds", "capabilities_leverage", "tone_register",
    "narrative_role_arc_stage",
]
CORE_SLOT_NAMES: tuple[CoreSlotName, ...] = get_args(CoreSlotName)
EXTENDED_SLOT_NAMES: tuple[ExtendedSlotName, ...] = get_args(ExtendedSlotName)
ALL_SLOT_NAMES: tuple[SlotName, ...] = CORE_SLOT_NAMES + EXTENDED_SLOT_NAMES
SLOT_NAMES: tuple[CoreSlotName, ...] = CORE_SLOT_NAMES
SheetTier = Literal["A_permissive", "A_sharealike", "B_noncommercial"]


@dataclass(frozen=True)
class ConflictingWant:
    pole_a: str
    pole_b: str
    tension_note: str = ""
    offscreen_preoccupation: str | None = None


@dataclass(frozen=True)
class AxisPayload:
    slot: SlotName
    status: Literal["observed", "inferred", "unavailable"]
    concept_ids: tuple[str, ...]
    summary_text: str
    evidence_spans: tuple[tuple[int, int], ...]
    source_id: str
    license_tier: SheetTier
    conflicting_wants: tuple[ConflictingWant, ...] = ()
    offscreen_preoccupation: str | None = None

    def __post_init__(self):
        if self.slot not in ALL_SLOT_NAMES:
            raise ValueError("Invalid axis slot")
        if self.license_tier not in get_args(SheetTier):
            raise ValueError("Invalid axis license tier")
        if self.status not in ("observed", "inferred", "unavailable"):
            raise ValueError("Invalid axis status")
        if self.status == "unavailable" and (
            self.summary_text
            or self.concept_ids
            or self.evidence_spans
            or self.conflicting_wants
            or self.offscreen_preoccupation
        ):
            raise ValueError("Unavailable axis cannot contain evidence")


@dataclass(frozen=True)
class CharacterSheetV5:
    """Ingest supplies pre-cutoff evidence only; the cutoff is a source-specific label."""

    source_record_id: str
    character_entity_id: str
    work_id: str
    franchise_component_id: str
    phase_cutoff: str | None
    display_name: str
    language: Literal["en", "ko", "zh", "ja"]
    origin_culture: Literal["en", "ko", "zh", "ja", "other"]
    license_tier: SheetTier
    axes: dict[SlotName, AxisPayload]

    def __post_init__(self):
        if self.license_tier not in get_args(SheetTier):
            raise ValueError("Invalid sheet license tier")
        keys = set(self.axes.keys())
        if (
            not set(CORE_SLOT_NAMES).issubset(keys)
            or not keys.issubset(ALL_SLOT_NAMES)
            or any(k != v.slot for k, v in self.axes.items())
        ):
            raise ValueError("Expected core axes (plus optional extended axes) keyed by slot")
        normalized = {
            slot: self.axes.get(slot)
            or AxisPayload(slot, "unavailable", (), "", (), "", self.license_tier)
            for slot in ALL_SLOT_NAMES
        }
        object.__setattr__(self, "axes", normalized)


@dataclass(frozen=True)
class SupervisionTarget:
    masked_axes: tuple[AxisPayload, ...] = ()
    canonical_phase_delta: str | None = None
    masked_concept_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvalReference:
    lifechoice_choice: str | None = None
    lifechoice_motivations: str | None = None
    lifechoice_answer: str | None = None
    arcane_gt_action: str | None = None
    arcane_gt_speech: str | None = None
    arcane_gt_thought: str | None = None
    arcane_gt_typicality: float | None = None
    arcane_is_counterfactual: bool = False
    charactereval_gold_response: str | None = None


@dataclass(frozen=True)
class CharacterRecordBundle:
    sheet: CharacterSheetV5
    target: SupervisionTarget | None = None
    eval_ref: EvalReference | None = None


def alias_replacer(aliases: dict[str, str]):
    keys = sorted(filter(None, aliases), key=len, reverse=True)
    pattern = re.compile("|".join(f"({re.escape(key)})" for key in keys), re.I)

    def replace(text: str) -> str:
        if not keys:
            return text
        return pattern.sub(lambda m: aliases[keys[m.lastindex - 1]], text)

    return replace


def serialize_model_input(
    bundle: CharacterRecordBundle, *, anonymize: bool = False, alias_map: dict[str, str] | None = None
) -> dict:
    sheet = bundle.sheet
    data = asdict(sheet)
    if not anonymize:
        return data

    redact = alias_replacer({
        sheet.display_name: "Person A", sheet.work_id: "Work A",
        sheet.character_entity_id: "Person A", sheet.franchise_component_id: "Series A",
        **(alias_map or {}),
    })
    for key in ("display_name", "source_record_id", "character_entity_id", "work_id",
                "franchise_component_id", "phase_cutoff"):
        del data[key]
    for axis in data["axes"].values():
        del axis["source_id"]
        axis["concept_ids"] = tuple(map(redact, axis["concept_ids"]))
        axis["summary_text"] = redact(axis["summary_text"])
        for payload in (axis, *axis["conflicting_wants"]):
            for key in ("pole_a", "pole_b", "tension_note", "offscreen_preoccupation"):
                if payload.get(key):
                    payload[key] = redact(payload[key])
    return data


def stage0_texts(
    model_input: dict, slot_names: tuple[SlotName, ...] | None = None
) -> dict[SlotName, str]:
    slots = (
        slot_names
        if slot_names is not None
        else tuple(s for s in ALL_SLOT_NAMES if s in model_input["axes"])
    )
    texts = {}
    for slot in slots:
        axis = model_input["axes"][slot]
        parts = [axis["summary_text"], *axis["concept_ids"]]
        for want in axis["conflicting_wants"]:
            parts.extend([want["pole_a"], want["pole_b"], want["tension_note"]])
        texts[slot] = "\n".join(filter(None, parts))
    return texts
