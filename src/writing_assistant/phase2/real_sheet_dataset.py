"""Wave 3 Lane 2: Real character-sheet + trajectory dataset builder for 4-way JEPA scale-up.

Joins real character records on disk (``en/tvtropes-june2012``, ``en/lifechoice``,
``en/arcane``, ``zh/charactereval``) against a frozen ``phase2_manifest_v1.parquet``
with strict lineage, split, and ``EvalReference`` isolation, populates
``CharacterSheetV5``'s 11 slots (``ALL_SLOT_NAMES``) via disjoint single-best-slot
observed-text routing, anonymizes character/work identifiers, and embeds with either
the zero-download CPU ``hash_ngram_embed`` or a batched HuggingFace / SentenceTransformer
GPU embedder.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from .character_sheet import (
    ALL_SLOT_NAMES,
    AxisPayload,
    CharacterRecordBundle,
    CharacterSheetV5,
    EvalReference,
    SheetTier,
    SlotName,
    serialize_model_input,
    stage0_texts,
)
from .identity_graph import (
    read_arcane,
    read_charactereval,
    read_lifechoice,
    read_tvtropes_2012,
    source_record_id,
)
from .jepa_ablations import (
    NON_WORLD_CORE_SLOTS,
    SETTINGS,
    AblationDataset,
    compute_slot_provenance,
    hash_ngram_embed,
    load_ablation_trajectories,
)
from .lineage import (
    DATASET_LINEAGE_REGISTRY,
    ArtifactLineage,
    BuildTrack,
    LineageViolationError,
    check_transitive_eligibility,
    file_sha256,
    receipt,
)

LOGGER = logging.getLogger(__name__)

REAL_CHARACTER_SOURCES: tuple[str, ...] = (
    "en/tvtropes-june2012",
    "en/lifechoice",
    "en/arcane",
    "zh/charactereval",
)

_CHARACTER_READERS: dict[str, Callable[[Path], Any]] = {
    "en/tvtropes-june2012": read_tvtropes_2012,
    "en/lifechoice": read_lifechoice,
    "en/arcane": read_arcane,
    "zh/charactereval": read_charactereval,
}

_MANIFEST_SPLIT_MAP: dict[str, Literal["train", "dev", "eval"]] = {
    "train": "train",
    "loop-dev": "dev",
    "audit-dev": "eval",
}

_REQUIRED_MANIFEST_COLS: tuple[str, ...] = (
    "source_id",
    "source_record_id",
    "franchise_component_id",
    "split",
)
_OPTIONAL_MANIFEST_COLS: tuple[str, ...] = (
    "license_tier",
    "extractor_provenance",
    "excluded_from_clean_eval",
    "character_entity_id",
    "work_id",
    "title",
    "character",
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])\s*|\n+")

SLOT_ROUTING_VERSION = "v2_all11_disjoint"

# Keyword cues for disjoint single-best-slot routing of observed text across all 11 CharacterSheetV5 slots.
_SLOT_PATTERNS: dict[SlotName, re.Pattern[str]] = {
    "voice": re.compile(
        r"(?i)\b(?:speak|speaks|spoke|voice|accent|catchphrase|dialogue|speech|"
        r"sarcas\w+|quietly|shout\w*|whisper\w*|polite\w*|blunt\w*|eloquent\w*|curse\w*|"
        r"slang|verbal|mannerism)\b|说话|语气|口头禅|声音|台词|口吻|言语|毒舌|温和"
    ),
    "decision_policy": re.compile(
        r"(?i)\b(?:choos\w+|decid\w+|tactic\w*|strateg\w*|refus\w+|plan\w*|act\w*|"
        r"habit\w*|always|never|betray\w*|protect\w*|fight\w*|escap\w*|confront\w*|"
        r"risk\w*|sacrific\w*|method\w*|approach\w*)\b|决定|选择|行动|策略|做事|习惯|保护|对抗|果断|谨慎"
    ),
    "socioeconomic_background": re.compile(
        r"(?i)\b(?:born|raised|orphan|noble|aristocrat|peasant|merchant|soldier|"
        r"knight|detective|doctor|student|professor|captain|officer|king|queen|prince|"
        r"princess|servant|slave|heir|guild|clan|sect|faction|poor|rank|class|"
        r"occupation|job|work\w*|status|member|leader)\b|出身|身份|职业|背景|门派|贵族|平民|地位|成长|经历"
    ),
    "setting_genre": re.compile(
        r"(?i)\b(?:world|kingdom|empire|city|village|planet|galaxy|spaceship|steampunk|"
        r"wizard|dragon|demon|cyber\w*|future|war|school|"
        r"academy|realm|universe|sci-fi|fantasy|mystery|horror|thriller|romance|"
        r"post-apocalyptic|dungeon|court|palace|colony|ship)\b|"
        r"世界|江湖|王朝|帝国|城市|修仙|仙侠|武侠|科幻|未来|校园|宫廷"
    ),
    "theme": re.compile(
        r"(?i)\b(?:theme|motif|symbol\w*|redemption|vengeance|revenge|justice|freedom|"
        r"duty|honor|honour|loyalty|sacrifice|corruption|identity|truth|"
        r"fate|destiny|forgiveness|loss|mortality|ambition|hope|despair)\b|"
        r"主题|命运|复仇|救赎|正义|自由|责任|忠诚|牺牲|宿命|信念|执念"
    ),
    "psychology": re.compile(
        r"(?i)\b(?:fear\w*|desire\w*|want\w*|hate\w*|guilt\w*|pride|proud|"
        r"cynical|idealistic|anxious|calm|angry|rage|kind|cruel|ruthless|"
        r"compassion\w*|jealous\w*|lonely|obsess\w*|trauma|personality|temperament|"
        r"emotion\w*|motiv\w*|secretly|deeply|inwardly)\b|"
        r"性格|心理|内心|渴望|害怕|恐惧|善良|冷酷|傲娇|温柔|执着|骄傲|孤独|敏感|感情|情绪"
    ),
    "cultural_tradition_era": re.compile(
        r"(?i)\b(?:era|epoch|period|century|dynasty|tradition\w*|cultur\w*|folklore|"
        r"religion|religious|ritual\w*|mytholog\w*|victorian|medieval|feudal|ancient|"
        r"classical|modern|renaissance|historical|custom\w*|heritage)\b|"
        r"时代|年代|朝代|传统|文化|习俗|礼仪|宗教|神话|时期|古风|民国|古代|近代"
    ),
    "relationships_bonds": re.compile(
        r"(?i)\b(?:friend\w*|ally|allies|rival\w*|enemy|enemies|sibling\w*|brother|"
        r"sister|family|parent\w*|father|mother|son|daughter|lover|spouse|partner|"
        r"husband|wife|comrade\w*|companion\w*|bond\w*|apprentice|disciple|devot\w*)\b|"
        r"关系|朋友|伙伴|挚友|师父|徒弟|恋人|爱人|宿敌|敌人|兄弟|姐妹|父母|家人|家族|羁绊|同伴"
    ),
    "capabilities_leverage": re.compile(
        r"(?i)\b(?:skill\w*|abilit\w*|power\w*|magic\w*|spell\w*|weapon\w*|sword|"
        r"martial|combat|strength|talent\w*|mastery|alchemy|hacking|leverage|asset\w*|"
        r"resource\w*|wealth\w*|influence|dossier|intel|blackmail|prowess|expert\w*)\b|"
        r"能力|技能|武功|实力|武器|兵器|剑法|魔法|法术|天赋|擅长|精通|筹码|手段|资源|权力"
    ),
    "tone_register": re.compile(
        r"(?i)\b(?:tone|comedic|comic|tragic|somber|dark|lighthearted|whimsical|"
        r"grim|gritty|noir|melodramatic|deadpan|ironic|earnest|bittersweet|tense|"
        r"eerie|ominous|playful|satiric\w*|register|atmosphere)\b|"
        r"风格|基调|氛围|幽默|搞笑|悲剧|沉重|轻松|阴郁|暗黑|严肃|讽刺|温情"
    ),
    "narrative_role_arc_stage": re.compile(
        r"(?i)\b(?:protagonist|antagonist|hero\w*|villain\w*|mentor|foil|sidekick|"
        r"deuteragonist|antihero|catalyst|arc|turning point|climax|origin|backstory|"
        r"downfall|epilogue|debut|role)\b|"
        r"主角|反派|配角|导师|宿命对手|成长线|剧情|定位|角色定位|结局|开篇|转折"
    ),
}

_ELIGIBLE_TIERS: frozenset[str] = frozenset(
    {"A_permissive", "A_sharealike", "B_noncommercial"}
)


# ---------------------------------------------------------------------------
# Pluggable text embedders (CPU deterministic hash OR batched HF/ST GPU)
# ---------------------------------------------------------------------------


class TextEmbedder:
    """Batch text embedder returning L2-normalized float32 vectors [N, d_0]."""

    spec: str
    dim: int

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class HashNgramEmbedder(TextEmbedder):
    """Deterministic zero-download CPU embedder backed by ``hash_ngram_embed``."""

    def __init__(self, d_0: int = 64) -> None:
        self.spec = f"hash:{d_0}"
        self.dim = int(d_0)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack(
            [hash_ngram_embed(t, self.dim) for t in texts], axis=0
        ).astype(np.float32)


class HuggingFaceBatchedEmbedder(TextEmbedder):
    """Batched GPU/CPU HuggingFace or SentenceTransformer embedder (e.g. ``hf:BAAI/bge-m3``)."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "cuda",
        batch_size: int = 256,
        max_length: int = 512,
    ) -> None:
        import torch

        self.model_id = model_id
        self.spec = f"hf:{model_id}"
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = int(max_length)
        self._st_model: Any = None
        self._tokenizer: Any = None
        self._hf_model: Any = None

        try:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(model_id, device=device)
            self._st_model.max_seq_length = self.max_length
            if device.startswith("cuda") and torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                self._st_model = self._st_model.to(dtype=dtype)
            self.dim = int(self._st_model.get_sentence_embedding_dimension())
        except ImportError:
            from transformers import AutoModel, AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(model_id)
            kwargs: dict[str, Any] = {}
            if device.startswith("cuda") and torch.cuda.is_available():
                kwargs["torch_dtype"] = (
                    torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                )
            self._hf_model = AutoModel.from_pretrained(model_id, **kwargs).to(device)
            self._hf_model.eval()
            self.dim = int(self._hf_model.config.hidden_size)

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        # Deduplicate non-empty texts to maximize throughput on large corpora.
        unique_nonempty: list[str] = []
        index_map: dict[str, int] = {}
        row_to_uid: list[int] = []
        for t in texts:
            cleaned = t.strip()
            if not cleaned:
                row_to_uid.append(-1)
                continue
            uid = index_map.get(cleaned)
            if uid is None:
                uid = len(unique_nonempty)
                index_map[cleaned] = uid
                unique_nonempty.append(cleaned)
            row_to_uid.append(uid)

        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        if not unique_nonempty:
            return out

        if self._st_model is not None:
            embs = self._st_model.encode(
                unique_nonempty,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            ).astype(np.float32)
        else:
            import torch
            import torch.nn.functional as F

            chunks: list[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(unique_nonempty), self.batch_size):
                    batch_texts = unique_nonempty[start : start + self.batch_size]
                    enc = self._tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        max_length=self.max_length,
                        return_tensors="pt",
                    ).to(self.device)
                    model_out = self._hf_model(**enc)
                    mask = enc["attention_mask"].unsqueeze(-1).float()
                    pooled = (model_out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(
                        dim=1
                    ).clamp_min(1.0)
                    pooled = F.normalize(pooled, dim=-1)
                    chunks.append(pooled.cpu().numpy().astype(np.float32))
            embs = np.concatenate(chunks, axis=0)

        for row_idx, uid in enumerate(row_to_uid):
            if uid >= 0:
                out[row_idx] = embs[uid]
        return out


def build_text_embedder(
    embedder: str | TextEmbedder = "hash",
    *,
    d_0: int = 64,
    device: str = "cpu",
    batch_size: int = 256,
) -> TextEmbedder:
    """Resolve ``"hash"``, ``"hf:<model_id>"``, or a ``TextEmbedder`` instance."""
    if isinstance(embedder, TextEmbedder):
        return embedder
    spec = embedder.strip()
    if spec == "hash" or spec.startswith("hash:"):
        dim = int(spec.split(":", 1)[1]) if ":" in spec else d_0
        return HashNgramEmbedder(d_0=dim)
    if spec.startswith("hf:"):
        model_id = spec.split(":", 1)[1].strip()
        if not model_id:
            raise ValueError("hf:<model_id> embedder requires a non-empty model ID")
        return HuggingFaceBatchedEmbedder(
            model_id, device=device, batch_size=batch_size
        )
    raise ValueError(
        f"Unsupported embedder spec {embedder!r}; expected 'hash' or 'hf:<model_id>'"
    )


# ---------------------------------------------------------------------------
# Lineage enforcement, anonymization, and disjoint 11-slot observed extraction
# ---------------------------------------------------------------------------


def _enforce_source_lineage(
    source_id: str,
    build_track: BuildTrack,
    *,
    declared_tier: str | None = None,
    extractor_provenance: str | None = None,
) -> ArtifactLineage:
    """Fail-closed ArtifactLineage check against DATASET_LINEAGE_REGISTRY."""
    if "tvtropes-2023" in source_id.casefold():
        raise LineageViolationError(f"{source_id} prohibited in {build_track}")
    canonical = DATASET_LINEAGE_REGISTRY.get(source_id)
    if canonical is None:
        raise LineageViolationError(f"Unregistered source_id: {source_id!r}")
    if declared_tier is not None and declared_tier not in _ELIGIBLE_TIERS:
        raise LineageViolationError(
            f"{source_id} has disallowed license_tier={declared_tier!r}"
        )
    if declared_tier is not None or extractor_provenance is not None:
        effective_tier = (
            max(declared_tier, canonical.license_tier)
            if declared_tier is not None
            else canonical.license_tier
        )
        effective_prov = extractor_provenance or canonical.extractor_provenance
        node = canonical.model_copy(
            update={
                "license_tier": effective_tier,
                "extractor_provenance": effective_prov,
            }
        )
    else:
        node = canonical
    check_transitive_eligibility(node, {}, build_track)
    return node


def anonymize_character_sheet(
    bundle: CharacterRecordBundle,
    *,
    alias_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Anonymize a ``CharacterRecordBundle`` before Stage-0 embedding.

    Delegates to ``character_sheet.serialize_model_input(..., anonymize=True)`` so
    character names, work IDs, franchise IDs, and any extra title/alias strings are
    stripped consistently before text enters any embedder.
    """
    return serialize_model_input(bundle, anonymize=True, alias_map=alias_map)


def _strip_spoiler_spans(text: str, spoiler_spans: Sequence[dict[str, Any]]) -> str:
    if not spoiler_spans:
        return text
    ordered = sorted(
        (
            (int(s["start"]), int(s["end"]))
            for s in spoiler_spans
            if s.get("is_spoiler", True)
        ),
        key=lambda pair: pair[0],
    )
    parts: list[str] = []
    cursor = 0
    for start, end in ordered:
        if start > cursor:
            parts.append(text[cursor:start])
        cursor = max(cursor, end)
    if cursor < len(text):
        parts.append(text[cursor:])
    return " ".join(" ".join(parts).split())


def _clean_text(text: str, max_chars: int = 1600) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rsplit(" ", 1)[0] or cleaned[:max_chars]
    return cleaned


def _split_segments(text: str) -> list[str]:
    return [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]


def _norm_dedup_key(text: str) -> str:
    return " ".join(text.casefold().split())


def _route_observed_text_to_all_slots(
    text: str,
    *,
    source_id: str,
    license_tier: SheetTier,
    extra_slots: dict[SlotName, list[str]] | None = None,
) -> dict[SlotName, AxisPayload]:
    """Populate CharacterSheetV5's 11 slots strictly from observed text with disjoint routing.

    Every observed sentence/segment is assigned to at most ONE slot (the highest-scoring
    pattern match across all 11 slots, with deterministic tie-breaking). Identical strings
    are deduplicated across slots so no sentence is copied into multiple slots on the same
    character. Slots with no observed evidence receive ``status="unavailable"``.
    """
    buckets: dict[SlotName, list[str]] = {slot: [] for slot in ALL_SLOT_NAMES}
    seen_segments: set[str] = set()

    if extra_slots:
        for slot in ALL_SLOT_NAMES:
            for item in extra_slots.get(slot, ()):
                for raw_seg in _split_segments(item):
                    c = _clean_text(raw_seg, max_chars=800)
                    if not c:
                        continue
                    key = _norm_dedup_key(c)
                    if key in seen_segments:
                        continue
                    seen_segments.add(key)
                    buckets[slot].append(c)

    segments = _split_segments(text)
    unmatched: list[str] = []
    for raw_seg in segments:
        seg = _clean_text(raw_seg, max_chars=800)
        if not seg:
            continue
        key = _norm_dedup_key(seg)
        if key in seen_segments:
            continue

        best_slot: SlotName | None = None
        best_score = 0
        for slot in ALL_SLOT_NAMES:
            score = len(_SLOT_PATTERNS[slot].findall(seg))
            if score > best_score:
                best_score = score
                best_slot = slot
            elif score > 0 and score == best_score and best_slot is not None:
                if len(buckets[slot]) < len(buckets[best_slot]):
                    best_slot = slot

        if best_slot is not None:
            seen_segments.add(key)
            buckets[best_slot].append(seg)
        else:
            unmatched.append(seg)

    # Preserve observed general character narrative in a single fallback slot when no cue matched.
    if unmatched:
        target_fallback: SlotName | None = None
        cap = 0
        if not buckets["psychology"]:
            target_fallback = "psychology"
            cap = 4
        elif not buckets["socioeconomic_background"]:
            target_fallback = "socioeconomic_background"
            cap = 2
        if target_fallback is not None:
            added = 0
            for seg in unmatched:
                if added >= cap:
                    break
                key = _norm_dedup_key(seg)
                if key in seen_segments:
                    continue
                seen_segments.add(key)
                buckets[target_fallback].append(seg)
                added += 1

    axes: dict[SlotName, AxisPayload] = {}
    for slot in ALL_SLOT_NAMES:
        joined = _clean_text(" ".join(dict.fromkeys(buckets[slot])), max_chars=1200)
        if joined:
            axes[slot] = AxisPayload(
                slot=slot,
                status="observed",
                concept_ids=(),
                summary_text=joined,
                evidence_spans=((0, len(joined)),),
                source_id=source_id,
                license_tier=license_tier,
            )
        else:
            axes[slot] = AxisPayload(
                slot=slot,
                status="unavailable",
                concept_ids=(),
                summary_text="",
                evidence_spans=(),
                source_id=source_id,
                license_tier=license_tier,
            )
    return axes


_CHARACTEREVAL_KEY_ROUTES: tuple[tuple[SlotName, tuple[str, ...]], ...] = (
    ("psychology", ("性格", "personality", "心理", "特点")),
    ("socioeconomic_background", ("身份", "背景", "background", "职业", "经历")),
    ("voice", ("说话", "语气", "voice", "口头禅", "对话")),
    ("relationships_bonds", ("关系", "relationship", "人际", "家人", "朋友", "羁绊")),
    ("capabilities_leverage", ("能力", "skill", "weapon", "武器", "特长", "武功", "实力", "技能")),
    ("cultural_tradition_era", ("时代", "era", "朝代", "文化", "传统", "年代")),
    ("narrative_role_arc_stage", ("定位", "role", "角色定位", "剧情", "arc")),
    ("tone_register", ("风格", "基调", "tone", "氛围")),
    ("setting_genre", ("世界", "设定", "setting", "genre", "题材")),
    ("theme", ("主题", "theme", "信念", "理念")),
    ("decision_policy", ("策略", "行事", "行为", "decision", "policy", "习惯")),
)


@dataclass
class _ObservedCharacterPayload:
    observed_text: str
    extra_slots: dict[SlotName, list[str]]
    eval_ref: EvalReference | None
    phase_cutoff: str | None
    lang: Literal["en", "ko", "zh", "ja"]
    culture: Literal["en", "ko", "zh", "ja", "other"]
    raw_title: str
    raw_character: str


def _extract_observed_payload(
    source_id: str,
    raw_row: dict[str, Any],
) -> _ObservedCharacterPayload | None:
    """Extract observed text & isolated EvalReference; return None if no observed evidence exists."""
    eval_ref: EvalReference | None = None
    phase_cutoff: str | None = None
    extra_slots: dict[SlotName, list[str]] = defaultdict(list)
    observed_text = ""

    if source_id == "en/tvtropes-june2012":
        raw_text = str(raw_row.get("text") or "")
        observed_text = _strip_spoiler_spans(
            raw_text, raw_row.get("spoiler_spans") or ()
        )
        phase_cutoff = "pre_spoiler"
        lang: Literal["en", "ko", "zh", "ja"] = "en"
        culture: Literal["en", "ko", "zh", "ja", "other"] = "en"
    elif source_id == "en/lifechoice":
        # EvalReference isolation: ONLY evidence["input_text"] may enter AxisPayload.
        evidence = raw_row.get("evidence") or {}
        observed_text = str(evidence.get("input_text") or "")
        held_out = raw_row.get("held_out") or {}
        eval_ref = EvalReference(
            lifechoice_choice=str(held_out["Character's Choice"])
            if held_out.get("Character's Choice") is not None
            else None,
            lifechoice_motivations=str(held_out["Motivations"])
            if held_out.get("Motivations") is not None
            else None,
            lifechoice_answer=str(held_out["Correct Answer"])
            if held_out.get("Correct Answer") is not None
            else None,
        )
        phase_cutoff = "pre_decision"
        lang = "en"
        culture = "en"
    elif source_id == "en/arcane":
        # EvalReference isolation: ONLY evidence["scenario"] and evidence["question"] enter AxisPayload.
        evidence = raw_row.get("evidence") or {}
        scenario = str(evidence.get("scenario") or "").strip()
        question = str(evidence.get("question") or "").strip()
        if scenario:
            extra_slots["setting_genre"].append(scenario)
        if question:
            extra_slots["decision_policy"].append(question)
        # Keep observed_text empty so scenario/question are not duplicated into other slots.
        observed_text = ""
        eval_ref = EvalReference(
            arcane_gt_action=raw_row.get("gt_action"),
            arcane_gt_speech=raw_row.get("gt_speech"),
            arcane_gt_thought=raw_row.get("gt_thought"),
            arcane_gt_typicality=raw_row.get("gt_typicality"),
            arcane_is_counterfactual=(raw_row.get("event_type") == "counterfactual"),
        )
        phase_idx = raw_row.get("phase_idx")
        phase_cutoff = f"phase_{phase_idx}" if phase_idx is not None else "pre_target"
        lang = "en"
        culture = "en"
    elif source_id == "zh/charactereval":
        profile = raw_row.get("profile")
        profile_parts: list[str] = []
        if isinstance(profile, dict):
            for k, v in profile.items():
                if v is None:
                    continue
                v_str = str(v).strip()
                if not v_str:
                    continue
                k_low = str(k).lower()
                matched_slot: SlotName | None = None
                for slot_name, tokens in _CHARACTEREVAL_KEY_ROUTES:
                    if any(tok in k_low for tok in tokens):
                        matched_slot = slot_name
                        break
                if matched_slot is not None:
                    extra_slots[matched_slot].append(v_str)
                else:
                    profile_parts.append(f"{k}: {v_str}")
        elif isinstance(profile, str) and profile.strip():
            profile_parts.append(profile.strip())

        context = raw_row.get("context")
        context_lines: list[str] = []
        if isinstance(context, list):
            for turn in context:
                if isinstance(turn, str) and turn.strip():
                    context_lines.append(turn.strip())
                elif isinstance(turn, dict):
                    utt = str(turn.get("utterance") or turn.get("text") or "").strip()
                    if utt:
                        context_lines.append(utt)
        elif isinstance(context, str) and context.strip():
            context_lines.append(context.strip())

        if context_lines:
            extra_slots["voice"].extend(context_lines[:4])

        observed_text = "\n".join([*profile_parts, *context_lines[4:6]])
        gold = raw_row.get("gold_response")
        if gold is not None:
            eval_ref = EvalReference(charactereval_gold_response=str(gold))
        phase_cutoff = "pre_response"
        lang = "zh"
        culture = "zh"
    else:
        raise ValueError(f"Unsupported character source: {source_id!r}")

    if not observed_text.strip() and not any(extra_slots.values()):
        return None

    return _ObservedCharacterPayload(
        observed_text=observed_text,
        extra_slots=dict(extra_slots),
        eval_ref=eval_ref,
        phase_cutoff=phase_cutoff,
        lang=lang,
        culture=culture,
        raw_title=str(raw_row.get("title") or "").strip(),
        raw_character=str(raw_row.get("character") or "").strip(),
    )


def _build_bundle_from_payload(
    source_id: str,
    payload: _ObservedCharacterPayload,
    manifest_row: dict[str, Any],
    license_tier: SheetTier,
) -> tuple[CharacterRecordBundle, dict[str, str]]:
    """Build a ``CharacterRecordBundle`` from a verified non-empty observed payload."""
    title = str(manifest_row.get("title") or payload.raw_title or "").strip()
    display_name = (
        str(manifest_row.get("character") or payload.raw_character or "").strip()
        or "Character"
    )
    work_id = str(manifest_row.get("work_id") or f"{source_id}:{title}")
    franchise_id = str(manifest_row["franchise_component_id"])
    rec_id = str(manifest_row["source_record_id"])
    char_entity_id = str(
        manifest_row.get("character_entity_id") or f"character:{rec_id}"
    )

    axes = _route_observed_text_to_all_slots(
        payload.observed_text,
        source_id=source_id,
        license_tier=license_tier,
        extra_slots=payload.extra_slots,
    )

    sheet = CharacterSheetV5(
        source_record_id=rec_id,
        character_entity_id=char_entity_id,
        work_id=work_id,
        franchise_component_id=franchise_id,
        phase_cutoff=payload.phase_cutoff,
        display_name=display_name,
        language=payload.lang,
        origin_culture=payload.culture,
        license_tier=license_tier,
        axes=axes,
    )
    bundle = CharacterRecordBundle(sheet=sheet, target=None, eval_ref=payload.eval_ref)

    alias_map: dict[str, str] = {}
    if title:
        alias_map[title] = "Work A"
    if display_name and display_name != "Character":
        alias_map[display_name] = "Person A"
    return bundle, alias_map


def _validate_observed_embeddings(e0: np.ndarray, valid_mask: np.ndarray) -> None:
    """Validate that e0 contains no non-finite values and all observed slots have nonzero norm."""
    if e0.ndim != 3 or valid_mask.shape != e0.shape[:2]:
        raise ValueError(
            f"Embedding/mask shape mismatch: e0={tuple(e0.shape)}, valid_mask={tuple(valid_mask.shape)}"
        )
    if not np.all(np.isfinite(e0)):
        n_bad = int((~np.isfinite(e0)).sum())
        raise ValueError(f"Observed embeddings contain {n_bad} non-finite (NaN/Inf) entries")
    obs_vecs = e0[valid_mask]
    if len(obs_vecs) > 0:
        norms = np.linalg.norm(obs_vecs, axis=-1)
        n_zero = int((norms <= 1e-8).sum())
        if n_zero > 0:
            raise ValueError(
                f"Observed embeddings contain {n_zero} zero/near-zero vectors (norm <= 1e-8)"
            )


# ---------------------------------------------------------------------------
# Leak-free setting clustering (fitted strictly on train, NEVER touching eval)
# ---------------------------------------------------------------------------


def _fit_train_setting_clusters(
    e0: np.ndarray,
    valid_mask: np.ndarray,
    splits: Sequence[Literal["train", "dev", "eval"]],
    *,
    num_clusters: int = len(SETTINGS),
    seed: int = 42,
    n_iters: int = 15,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit K=4 spherical k-means setting centroids strictly on train ONLY (NEVER dev or eval)."""
    setting_idx = ALL_SLOT_NAMES.index("setting_genre")
    bg_idx = ALL_SLOT_NAMES.index("socioeconomic_background")
    d_0 = e0.shape[2]

    # Pick each character's best observed world vector (setting_genre -> socioeconomic_background -> mean valid).
    world_vecs = np.zeros((len(e0), d_0), dtype=np.float32)
    for i in range(len(e0)):
        if valid_mask[i, setting_idx]:
            v = e0[i, setting_idx]
        elif valid_mask[i, bg_idx]:
            v = e0[i, bg_idx]
        else:
            valid_slots = e0[i, valid_mask[i]]
            v = valid_slots.mean(axis=0) if len(valid_slots) else np.zeros(d_0, dtype=np.float32)
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            world_vecs[i] = v / norm

    fit_idx = [i for i, sp in enumerate(splits) if sp == "train"]
    if not fit_idx:
        raise ValueError("Cannot fit setting clusters with zero train examples")

    fit_vecs = world_vecs[fit_idx]
    rng = np.random.default_rng(seed)

    # Deterministic k-means++ initialization strictly on train fit_vecs only.
    # If len(fit_vecs) < num_clusters, repeat train centroids without ever touching dev/eval.
    centroids = np.zeros((num_clusters, d_0), dtype=np.float32)
    first = int(rng.integers(0, len(fit_vecs)))
    centroids[0] = fit_vecs[first]
    for k in range(1, num_clusters):
        sims = fit_vecs @ centroids[:k].T
        max_sim = sims.max(axis=1)
        dists = np.clip(1.0 - max_sim, 0.0, None)
        total = float(dists.sum())
        if total > 1e-8:
            probs = dists / total
            pick = int(rng.choice(len(fit_vecs), p=probs))
        else:
            pick = k % len(fit_vecs)
        centroids[k] = fit_vecs[pick]

    for _ in range(n_iters):
        assign = np.argmax(fit_vecs @ centroids.T, axis=1)
        new_centroids = centroids.copy()
        for k in range(num_clusters):
            members = fit_vecs[assign == k]
            if len(members) > 0:
                mean_v = members.mean(axis=0)
                norm = float(np.linalg.norm(mean_v))
                if norm > 1e-8:
                    new_centroids[k] = mean_v / norm
        if np.allclose(new_centroids, centroids, atol=1e-5):
            centroids = new_centroids
            break
        centroids = new_centroids

    # Ensure every centroid is unit-normalized (deterministic fallback if zero).
    for k in range(num_clusters):
        norm = float(np.linalg.norm(centroids[k]))
        if norm > 1e-8:
            centroids[k] = centroids[k] / norm
        else:
            centroids[k, k % d_0] = 1.0

    labels = np.argmax(world_vecs @ centroids.T, axis=1).astype(np.int64)
    return labels, centroids.astype(np.float32)


# ---------------------------------------------------------------------------
# Manifest join + round-robin franchise-preserving subsampling + dataset build
# ---------------------------------------------------------------------------


def _select_record_ids_for_source(
    rows: list[dict[str, Any]],
    max_chars: int | None,
    *,
    per_franchise_pass: int = 2,
) -> set[str]:
    """Select up to ``max_chars`` record IDs via round-robin per-franchise sampling.

    Preserves split balance across ``train``/``dev``/``eval``, prevents any single
    mega-franchise from swallowing ``train``, and prefers multi-character franchises
    on ``eval`` so 1-NN franchise leakage queries remain eligible.
    """
    if max_chars is None or len(rows) <= max_chars:
        return {str(r["source_record_id"]) for r in rows}

    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_split[r["_mapped_split"]].append(r)

    non_empty = [sp for sp in ("train", "dev", "eval") if by_split[sp]]
    total = len(rows)
    budgets: dict[str, int] = {}
    if max_chars <= len(non_empty):
        for idx, sp in enumerate(non_empty):
            budgets[sp] = 1 if idx < max_chars else 0
    else:
        remaining = max_chars
        for sp in non_empty:
            budgets[sp] = 1
            remaining -= 1
        for sp in non_empty:
            extra = min(
                len(by_split[sp]) - budgets[sp],
                int(round(remaining * (len(by_split[sp]) / total))),
            )
            budgets[sp] += max(0, extra)
        # Distribute any leftover slots deterministically.
        leftover = max_chars - sum(budgets.values())
        for sp in non_empty:
            if leftover <= 0:
                break
            cap = len(by_split[sp]) - budgets[sp]
            add = min(cap, leftover)
            budgets[sp] += add
            leftover -= add

    chunk = max(1, int(per_franchise_pass))
    selected: set[str] = set()
    for sp in non_empty:
        sp_rows = by_split[sp]
        budget = budgets[sp]
        if budget <= 0:
            continue
        by_fr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sp_rows:
            by_fr[str(r["franchise_component_id"])].append(r)

        if sp == "eval":
            # Prefer multi-character franchises first so 1-NN queries remain eligible,
            # while still round-robining across franchises so no mega-franchise dominates.
            multi = sorted(
                (fid for fid, f_rows in by_fr.items() if len(f_rows) >= 2)
            )
            single = sorted(
                (fid for fid, f_rows in by_fr.items() if len(f_rows) < 2)
            )
            ordered_fids = [*multi, *single]
        else:
            ordered_fids = sorted(by_fr.keys())

        queues: list[list[str]] = [
            [str(r["source_record_id"]) for r in sorted(by_fr[fid], key=lambda x: str(x["source_record_id"]))]
            for fid in ordered_fids
        ]
        offsets = [0] * len(queues)
        taken = 0
        while taken < budget:
            progressed = False
            for q_idx, q in enumerate(queues):
                pos = offsets[q_idx]
                if pos >= len(q):
                    continue
                take = min(chunk, len(q) - pos, budget - taken)
                for rec_id in q[pos : pos + take]:
                    selected.add(rec_id)
                offsets[q_idx] = pos + take
                taken += take
                progressed = True
                if taken >= budget:
                    break
            if not progressed:
                break
    return selected


@dataclass
class RealSheetDatasetBundle:
    """Real ``AblationDataset`` plus provenance metadata and character bundles."""

    dataset: AblationDataset
    bundles: list[CharacterRecordBundle]
    counts_by_source_split: dict[str, dict[str, int]]
    franchises_by_split: dict[str, int]
    slot_coverage: dict[str, float]
    manifest_sha256: str
    input_content_sha256: str
    embedder_spec: str
    lineage_receipt: dict[str, Any]


def build_real_sheet_dataset(
    *,
    manifest_path: Path,
    data_root: Path,
    build_track: BuildTrack = "v5-research",
    embedder: str | TextEmbedder = "hash",
    d_0: int = 64,
    device: str = "cpu",
    embed_batch_size: int = 256,
    max_chars_per_source: int | None = None,
    sources: Sequence[str] = REAL_CHARACTER_SOURCES,
    trajectories_paths: Sequence[Path] | None = None,
    cache_path: Path | None = None,
    seed: int = 42,
) -> RealSheetDatasetBundle:
    """Build an ``AblationDataset`` from real character sheets + manifest + trajectories.

    Enforces:
    - ``ArtifactLineage`` fail-closed (``C_quarantine`` always rejected; ``v5-open``
      rejects ``B_noncommercial`` and Doubao provenance).
    - Strict split isolation: ``train -> train``, ``loop-dev -> dev``,
      ``audit-dev -> eval`` (excluding ``excluded_from_clean_eval=True`` from BOTH
      ``dev`` and ``eval``), and **never** reads ``test``.
    - Manifest-backed trajectory reconciliation (missing/test/conflicting trajectories
      rejected fail-closed before embedding; excluded ``loop-dev``/``audit-dev`` filtered).
    - ``EvalReference`` isolation for ``en/lifechoice`` and ``en/arcane``.
    - Anonymization via ``anonymize_character_sheet()`` prior to embedding.
    """
    text_embedder = build_text_embedder(
        embedder, d_0=d_0, device=device, batch_size=embed_batch_size
    )
    allowed_char_sources = set(sources)
    for src in allowed_char_sources:
        if src not in _CHARACTER_READERS:
            raise ValueError(
                f"Unsupported character source {src!r}; expected subset of {REAL_CHARACTER_SOURCES}"
            )
        _enforce_source_lineage(src, build_track)

    manifest_sha = file_sha256(manifest_path)
    pf = pq.ParquetFile(manifest_path)
    schema_meta = pf.schema_arrow.metadata or {}
    if b"build_track" in schema_meta:
        manifest_track = schema_meta[b"build_track"].decode("utf-8")
        if build_track == "v5-open" and manifest_track != "v5-open":
            raise LineageViolationError(
                f"Manifest build_track={manifest_track!r} is incompatible with {build_track!r}"
            )

    available_cols = set(pf.schema_arrow.names)
    missing_req = [c for c in _REQUIRED_MANIFEST_COLS if c not in available_cols]
    if missing_req:
        raise ValueError(f"Manifest {manifest_path} missing required columns: {missing_req}")
    projected_cols = [
        *_REQUIRED_MANIFEST_COLS,
        *(c for c in _OPTIONAL_MANIFEST_COLS if c in available_cols),
    ]

    manifest_by_source: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    manifest_traj_lookup: dict[str, tuple[str, str, bool]] | None = (
        {} if trajectories_paths else None
    )
    lineage_cache: dict[tuple[str, str | None, str | None], ArtifactLineage] = {}

    for batch in pf.iter_batches(batch_size=8192, columns=projected_cols, use_threads=False):
        for row in batch.to_pylist():
            src = str(row["source_id"])
            declared_tier = row.get("license_tier")
            ext_prov = row.get("extractor_provenance")
            lkey = (src, declared_tier, ext_prov)
            if lkey not in lineage_cache:
                # Fail-closed lineage validation memoized per unique (source, tier, provenance).
                lineage_cache[lkey] = _enforce_source_lineage(
                    src,
                    build_track,
                    declared_tier=declared_tier,
                    extractor_provenance=ext_prov,
                )

            rec_id = str(row["source_record_id"])
            raw_split = row.get("split")
            excluded_clean = bool(row.get("excluded_from_clean_eval"))

            if manifest_traj_lookup is not None:
                manifest_traj_lookup[rec_id] = (
                    str(row["franchise_component_id"]),
                    str(raw_split) if raw_split is not None else "",
                    excluded_clean,
                )

            if src not in allowed_char_sources:
                continue
            if raw_split == "test" or raw_split is None:
                # NEVER read test split.
                continue
            mapped_split = _MANIFEST_SPLIT_MAP.get(str(raw_split))
            if mapped_split is None:
                continue
            if mapped_split in ("dev", "eval") and excluded_clean:
                continue
            row["_mapped_split"] = mapped_split
            manifest_by_source[src][rec_id] = row

    # Join manifest rows with real character data on disk, skipping empty-evidence records
    # BEFORE applying --max-chars-per-source so sources with empty rows (e.g. en/arcane dpo)
    # are never silently drained to zero.
    bundles: list[CharacterRecordBundle] = []
    anon_texts_per_row: list[dict[SlotName, str]] = []
    valid_rows: list[list[bool]] = []
    row_sources: list[str] = []
    row_franchises: list[str] = []
    row_splits: list[Literal["train", "dev", "eval"]] = []
    tiers_seen: set[str] = set()
    used_char_sources: set[str] = set()

    for src in REAL_CHARACTER_SOURCES:
        wanted = manifest_by_source.get(src)
        if not wanted:
            continue
        src_dir = data_root / src
        if not src_dir.exists():
            LOGGER.warning("Character source directory missing on disk: %s", src_dir)
            continue
        canonical_tier: SheetTier = DATASET_LINEAGE_REGISTRY[src].license_tier  # type: ignore[assignment]
        reader = _CHARACTER_READERS[src]

        non_empty_candidates: list[tuple[dict[str, Any], _ObservedCharacterPayload]] = []
        seen_rec_ids: set[str] = set()
        for raw_row in reader(src_dir):
            rec_id = source_record_id(src, raw_row)
            manifest_row = wanted.get(rec_id)
            if manifest_row is None or rec_id in seen_rec_ids:
                continue
            payload = _extract_observed_payload(src, raw_row)
            if payload is None:
                continue
            seen_rec_ids.add(rec_id)
            non_empty_candidates.append((manifest_row, payload))

        if not non_empty_candidates:
            continue

        keep_ids = _select_record_ids_for_source(
            [m for m, _ in non_empty_candidates],
            max_chars_per_source,
        )

        non_world_core_indices = [ALL_SLOT_NAMES.index(s) for s in NON_WORLD_CORE_SLOTS]
        for manifest_row, payload in non_empty_candidates:
            if str(manifest_row["source_record_id"]) not in keep_ids:
                continue
            bundle, alias_map = _build_bundle_from_payload(
                src, payload, manifest_row, canonical_tier
            )
            model_in = anonymize_character_sheet(bundle, alias_map=alias_map)
            texts = stage0_texts(model_in, slot_names=ALL_SLOT_NAMES)
            row_valid = [
                bundle.sheet.axes[s].status != "unavailable" for s in ALL_SLOT_NAMES
            ]
            # Require at least one observed non-world core slot so all 4 variants
            # (including v5_slots_6) evaluate on the exact same set of scorable characters
            # with non-empty non-world representations.
            if not any(row_valid[idx] for idx in non_world_core_indices):
                continue

            bundles.append(bundle)
            anon_texts_per_row.append(texts)
            valid_rows.append(row_valid)
            row_sources.append(src)
            row_franchises.append(bundle.sheet.franchise_component_id)
            row_splits.append(manifest_row["_mapped_split"])
            tiers_seen.add(canonical_tier)
            used_char_sources.add(src)

    if not bundles:
        raise ValueError(
            f"Zero real character sheets joined from manifest={manifest_path} and data_root={data_root}"
        )

    # Verify strict franchise disjointness across train / dev / eval.
    split_fr: dict[str, set[str]] = {"train": set(), "dev": set(), "eval": set()}
    for fid, sp in zip(row_franchises, row_splits, strict=True):
        split_fr[sp].add(fid)
    for a, b in (("train", "dev"), ("train", "eval"), ("dev", "eval")):
        overlap = split_fr[a] & split_fr[b]
        if overlap:
            raise ValueError(
                f"Cross-split franchise_component_id overlap between {a} and {b}: "
                f"{sorted(overlap)[:5]}"
            )
    if not split_fr["train"] or not split_fr["dev"] or not split_fr["eval"]:
        raise ValueError(
            f"Dataset requires non-empty train ({len(split_fr['train'])}), "
            f"dev ({len(split_fr['dev'])}), and eval ({len(split_fr['eval'])}) splits"
        )

    # Bind cache & checkpoint signatures to SHA-256 of effective anonymized inputs, masks,
    # splits/franchises, and embedder identity (not just record IDs).
    content_hasher = hashlib.sha256()
    for bundle, texts, row_valid, src, fid, sp in zip(
        bundles,
        anon_texts_per_row,
        valid_rows,
        row_sources,
        row_franchises,
        row_splits,
        strict=True,
    ):
        row_payload = json.dumps(
            {
                "id": bundle.sheet.source_record_id,
                "src": src,
                "fid": fid,
                "sp": sp,
                "valid": row_valid,
                "texts": [
                    texts[slot] if ok else ""
                    for slot, ok in zip(ALL_SLOT_NAMES, row_valid, strict=True)
                ],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        content_hasher.update(row_payload.encode("utf-8"))
        content_hasher.update(b"\n")
    input_content_sha256 = content_hasher.hexdigest()

    cache_key = hashlib.sha256(
        json.dumps(
            {
                "slot_routing_version": SLOT_ROUTING_VERSION,
                "manifest_sha256": manifest_sha,
                "input_content_sha256": input_content_sha256,
                "embedder_spec": text_embedder.spec,
                "embedder_dim": text_embedder.dim,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()

    valid_arr = np.asarray(valid_rows, dtype=bool)
    e0_arr: np.ndarray | None = None
    if cache_path is not None and cache_path.is_file():
        try:
            with np.load(cache_path, allow_pickle=False) as cached:
                if (
                    "cache_key" in cached
                    and "e0" in cached
                    and str(cached["cache_key"].item()) == cache_key
                    and cached["e0"].shape
                    == (len(bundles), len(ALL_SLOT_NAMES), text_embedder.dim)
                ):
                    candidate_e0 = cached["e0"].astype(np.float32)
                    _validate_observed_embeddings(candidate_e0, valid_arr)
                    LOGGER.info("Loaded cached character-sheet embeddings from %s", cache_path)
                    e0_arr = candidate_e0
        except Exception as exc:
            LOGGER.warning(
                "Corrupt or invalid embeddings cache at %s (%s); rebuilding",
                cache_path,
                exc,
            )
            e0_arr = None

    if e0_arr is None:
        flat_texts: list[str] = []
        for texts, row_valid in zip(anon_texts_per_row, valid_rows, strict=True):
            for slot, ok in zip(ALL_SLOT_NAMES, row_valid, strict=True):
                flat_texts.append(texts[slot] if ok else "")
        flat_vecs = text_embedder.embed_batch(flat_texts)
        e0_arr = flat_vecs.reshape(len(bundles), len(ALL_SLOT_NAMES), text_embedder.dim)
        e0_arr[~valid_arr] = 0.0
        _validate_observed_embeddings(e0_arr, valid_arr)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.parent / f".{cache_path.name}.tmp.npz"
            np.savez_compressed(
                tmp_cache,
                e0=e0_arr,
                cache_key=np.asarray(cache_key),
            )
            os.replace(tmp_cache, cache_path)

    setting_labels, setting_query_e0 = _fit_train_setting_clusters(
        e0_arr, valid_arr, row_splits, num_clusters=len(SETTINGS), seed=seed
    )
    archetype_labels = np.zeros(len(bundles), dtype=np.int64)

    # Load trajectories via shared loader with manifest-backed C1/H3 reconciliation.
    if trajectories_paths:
        trajectories, traj_meta = load_ablation_trajectories(
            trajectories_paths,
            d_0=text_embedder.dim,
            embedder=text_embedder,
            build_track=build_track,
            manifest_lookup=manifest_traj_lookup,
        )
        tiers_seen.update(traj_meta["license_tiers"])
        traj_sources: tuple[str, ...] = traj_meta["trajectory_sources"]
        traj_sha: str | None = traj_meta["trajectory_sha256"]
    else:
        trajectories = []
        traj_sources = ()
        traj_sha = None

    all_sources_for_receipt = used_char_sources | set(traj_sources)
    lineage_rec = receipt(
        "phase2_wave3_real_scaleup",
        manifest_sha[:16],
        all_sources_for_receipt,
        build_track,
    )

    train_fids = [f for f, sp in zip(row_franchises, row_splits, strict=True) if sp == "train"]
    dev_fids = [f for f, sp in zip(row_franchises, row_splits, strict=True) if sp == "dev"]
    eval_fids = [f for f, sp in zip(row_franchises, row_splits, strict=True) if sp == "eval"]

    slot_prov = compute_slot_provenance(
        e0_arr.astype(np.float32),
        valid_arr,
        slot_texts=anon_texts_per_row,
    )

    dataset = AblationDataset(
        e0=e0_arr.astype(np.float32),
        valid_mask=valid_arr,
        sources=row_sources,
        franchise_ids=row_franchises,
        train_franchise_ids=train_fids,
        dev_franchise_ids=dev_fids,
        eval_franchise_ids=eval_fids,
        setting_labels=setting_labels,
        archetype_labels=archetype_labels,
        splits=row_splits,
        setting_query_e0=setting_query_e0,
        trajectories=trajectories,
        license_tiers=tuple(sorted(tiers_seen)),
        build_track=build_track,
        trajectory_sources=traj_sources,
        trajectory_sha256=traj_sha,
        character_data_kind="real",
        embedder_spec=text_embedder.spec,
        slot_provenance=slot_prov,
    )

    counts_by_source_split: dict[str, dict[str, int]] = {}
    for src in sorted(used_char_sources):
        c = Counter(
            sp for s, sp in zip(row_sources, row_splits, strict=True) if s == src
        )
        counts_by_source_split[src] = {
            "train": c["train"],
            "dev": c["dev"],
            "eval": c["eval"],
            "total": c["train"] + c["dev"] + c["eval"],
        }

    slot_coverage = {
        slot: float(valid_arr[:, idx].mean())
        for idx, slot in enumerate(ALL_SLOT_NAMES)
    }

    return RealSheetDatasetBundle(
        dataset=dataset,
        bundles=bundles,
        counts_by_source_split=counts_by_source_split,
        franchises_by_split={sp: len(fids) for sp, fids in split_fr.items()},
        slot_coverage=slot_coverage,
        manifest_sha256=manifest_sha,
        input_content_sha256=input_content_sha256,
        embedder_spec=text_embedder.spec,
        lineage_receipt=lineage_rec,
    )
