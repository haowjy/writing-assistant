"""Wave 3 Lane 2: Real character-sheet + trajectory dataset builder for 3-way JEPA scale-up.

Joins real character records on disk (``en/tvtropes-june2012``, ``en/lifechoice``,
``en/arcane``, ``zh/charactereval``) against a frozen ``phase2_manifest_v1.parquet``
with strict lineage, split, and ``EvalReference`` isolation, populates
``CharacterSheetV5``'s 6 core slots (``CORE_SLOT_NAMES``) strictly from observed
text, anonymizes character/work identifiers, and embeds with either the zero-download
CPU ``hash_ngram_embed`` or a batched HuggingFace / SentenceTransformer GPU embedder.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Literal

import numpy as np
import pyarrow.parquet as pq

from .character_sheet import (
    ALL_SLOT_NAMES,
    CORE_SLOT_NAMES,
    AxisPayload,
    CharacterRecordBundle,
    CharacterSheetV5,
    CoreSlotName,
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
    SETTINGS,
    AblationDataset,
    AblationTrajectory,
    canonicalize_source_id,
    hash_ngram_embed,
    infer_build_track,
)
from .lineage import (
    DATASET_LINEAGE_REGISTRY,
    DOUBAO,
    ArtifactLineage,
    BuildTrack,
    EligibleLicenseTier,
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

_TRAJECTORY_SPLIT_MAP: dict[str, Literal["dev", "eval"]] = {
    "train": "dev",
    "loop-dev": "dev",
    "pilot-dev": "dev",
    "dev": "dev",
    "audit-dev": "eval",
    "pilot-eval": "eval",
    "eval": "eval",
}

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？\n])\s+|\n+")

# Keyword cues for routing observed text snippets into CharacterSheetV5's 6 core slots.
_SLOT_PATTERNS: dict[CoreSlotName, re.Pattern[str]] = {
    "voice": re.compile(
        r"(?i)\b(?:speak|speaks|spoke|voice|tone|accent|catchphrase|dialogue|speech|"
        r"sarcas\w+|quietly|shout\w*|whisper\w*|polite\w*|blunt\w*|eloquent\w*|curse\w*|"
        r"slang|verbal|mannerism)\b|说话|语气|口头禅|声音|台词|口吻|言语|毒舌|温和"
    ),
    "decision_policy": re.compile(
        r"(?i)\b(?:choos\w+|decid\w+|tactic\w*|strateg\w*|refus\w+|plan\w*|act\w*|"
        r"habit\w*|always|never|betray\w*|protect\w*|fight\w*|escap\w*|confront\w*|"
        r"risk\w*|sacrific\w*|method\w*|approach\w*)\b|决定|选择|行动|策略|做事|习惯|保护|对抗|果断|谨慎"
    ),
    "socioeconomic_background": re.compile(
        r"(?i)\b(?:born|raised|family|orphan|noble|aristocrat|peasant|merchant|soldier|"
        r"knight|detective|doctor|student|professor|captain|officer|king|queen|prince|"
        r"princess|servant|slave|heir|guild|clan|sect|faction|wealth\w*|poor|rank|class|"
        r"occupation|job|work\w*|status|member|leader)\b|出身|家族|身份|职业|背景|门派|贵族|平民|地位|成长|经历"
    ),
    "setting_genre": re.compile(
        r"(?i)\b(?:world|kingdom|empire|city|village|planet|galaxy|spaceship|magic|"
        r"wizard|dragon|demon|cyber\w*|future|medieval|victorian|war|era|century|school|"
        r"academy|realm|universe|sci-fi|fantasy|mystery|horror|noir|thriller|romance|"
        r"historical|post-apocalyptic|dungeon|court|palace|colony|ship)\b|"
        r"世界|江湖|王朝|帝国|城市|魔法|修仙|仙侠|武侠|科幻|未来|古代|现代|校园|宫廷|年代|时代"
    ),
    "theme": re.compile(
        r"(?i)\b(?:theme|motif|symbol\w*|redemption|vengeance|revenge|justice|freedom|"
        r"duty|honor|honour|betrayal|loyalty|sacrifice|corruption|power|identity|truth|"
        r"fate|destiny|guilt|forgiveness|love|loss|mortality|ambition|hope|despair)\b|"
        r"主题|命运|复仇|救赎|正义|自由|责任|背叛|忠诚|牺牲|权力|宿命|信念|执念"
    ),
    "psychology": re.compile(
        r"(?i)\b(?:fear\w*|desire\w*|want\w*|hate\w*|love\w*|guilt\w*|pride|proud|"
        r"loyal\w*|cynical|idealistic|anxious|calm|angry|rage|kind|cruel|ruthless|"
        r"compassion\w*|jealous\w*|lonely|obsess\w*|trauma|personality|temperament|"
        r"emotion\w*|motiv\w*|secretly|deeply|inwardly)\b|"
        r"性格|心理|内心|渴望|害怕|恐惧|善良|冷酷|傲娇|温柔|执着|骄傲|孤独|敏感|感情|情绪"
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
# Lineage enforcement, anonymization, and observed-only 6-core slot extraction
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


def _route_observed_text_to_core_slots(
    text: str,
    *,
    source_id: str,
    license_tier: SheetTier,
    extra_slots: dict[CoreSlotName, list[str]] | None = None,
) -> dict[SlotName, AxisPayload]:
    """Populate CharacterSheetV5's 6 core slots strictly from observed text.

    Slots with matched observed text receive ``status="observed"``; slots with no
    observed evidence receive ``status="unavailable"`` with empty payload.
    """
    buckets: dict[CoreSlotName, list[str]] = {slot: [] for slot in CORE_SLOT_NAMES}
    if extra_slots:
        for slot, items in extra_slots.items():
            for item in items:
                c = _clean_text(item, max_chars=800)
                if c:
                    buckets[slot].append(c)

    segments = _split_segments(text)
    unmatched: list[str] = []
    for seg in segments:
        matched_any = False
        for slot in CORE_SLOT_NAMES:
            if _SLOT_PATTERNS[slot].search(seg):
                buckets[slot].append(seg)
                matched_any = True
        if not matched_any:
            unmatched.append(seg)

    # Preserve observed general character narrative in psychology when no explicit cue matched.
    if unmatched:
        if not buckets["psychology"]:
            buckets["psychology"].extend(unmatched[:4])
        elif not buckets["socioeconomic_background"]:
            buckets["socioeconomic_background"].extend(unmatched[:2])

    axes: dict[SlotName, AxisPayload] = {}
    for slot in CORE_SLOT_NAMES:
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


def _extract_bundle_for_source(
    source_id: str,
    raw_row: dict[str, Any],
    manifest_row: dict[str, Any],
    license_tier: SheetTier,
) -> tuple[CharacterRecordBundle, dict[str, str]] | None:
    """Build a ``CharacterRecordBundle`` with strict ``EvalReference`` isolation."""
    title = str(manifest_row.get("title") or raw_row.get("title") or "").strip()
    display_name = str(
        manifest_row.get("character") or raw_row.get("character") or ""
    ).strip() or "Character"
    work_id = str(manifest_row["work_id"])
    franchise_id = str(manifest_row["franchise_component_id"])
    rec_id = str(manifest_row["source_record_id"])
    char_entity_id = str(
        manifest_row.get("character_entity_id") or f"character:{rec_id}"
    )

    eval_ref: EvalReference | None = None
    phase_cutoff: str | None = None
    extra_slots: dict[CoreSlotName, list[str]] = defaultdict(list)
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
        observed_text = "\n".join(part for part in (scenario, question) if part)
        if scenario:
            extra_slots["setting_genre"].append(scenario)
        if question:
            extra_slots["decision_policy"].append(question)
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
                profile_parts.append(f"{k}: {v_str}")
                k_low = str(k).lower()
                if any(tok in k_low for tok in ("性格", "personality", "心理", "特点")):
                    extra_slots["psychology"].append(v_str)
                elif any(tok in k_low for tok in ("身份", "背景", "background", "职业", "经历")):
                    extra_slots["socioeconomic_background"].append(v_str)
                elif any(tok in k_low for tok in ("说话", "语气", "voice", "口头禅", "对话")):
                    extra_slots["voice"].append(v_str)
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
            extra_slots["voice"].append(" ".join(context_lines[:4]))

        observed_text = "\n".join([*profile_parts, *context_lines[:6]])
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

    axes = _route_observed_text_to_core_slots(
        observed_text,
        source_id=source_id,
        license_tier=license_tier,
        extra_slots=extra_slots,
    )

    sheet = CharacterSheetV5(
        source_record_id=rec_id,
        character_entity_id=char_entity_id,
        work_id=work_id,
        franchise_component_id=franchise_id,
        phase_cutoff=phase_cutoff,
        display_name=display_name,
        language=lang,
        origin_culture=culture,
        license_tier=license_tier,
        axes=axes,
    )
    bundle = CharacterRecordBundle(sheet=sheet, target=None, eval_ref=eval_ref)

    alias_map: dict[str, str] = {}
    if title:
        alias_map[title] = "Work A"
    if display_name and display_name != "Character":
        alias_map[display_name] = "Person A"
    return bundle, alias_map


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
    """Fit K=4 spherical k-means setting centroids strictly on train (fallback dev, NEVER eval)."""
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
    if len(fit_idx) < num_clusters:
        fit_idx = [i for i, sp in enumerate(splits) if sp in ("train", "dev")]
    if not fit_idx:
        raise ValueError("Cannot fit setting clusters with zero train/dev examples")

    fit_vecs = world_vecs[fit_idx]
    rng = np.random.default_rng(seed)

    # Deterministic k-means++ initialization on fit_vecs only.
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
# Multi-shard trajectory loader with pluggable embedder & canonical lineage
# ---------------------------------------------------------------------------


def _beat_content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


def load_multi_shard_trajectories(
    paths: Sequence[Path],
    *,
    embedder: TextEmbedder,
    build_track: BuildTrack,
) -> tuple[list[AblationTrajectory], dict[str, Any]]:
    """Load one or more trajectory JSONL shards with fail-closed lineage & batched embedding."""
    if not paths:
        raise ValueError("At least one trajectory shard path is required")

    raw_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    tiers_seen: list[str] = []
    provenances_seen: list[str | None] = []
    sources_seen: set[str] = set()
    sha_hasher = hashlib.sha256()

    for path in sorted(paths, key=lambda p: str(p)):
        content = path.read_bytes()
        sha_hasher.update(str(path.name).encode("utf-8"))
        sha_hasher.update(content)
        for idx, line in enumerate(content.decode("utf-8").splitlines()):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            has_nested = isinstance(row.get("trajectory"), dict)
            traj_obj = row["trajectory"] if has_nested else row

            def _resolve(name: str, *, required: bool = True) -> str | None:
                env_val = row.get(name)
                nest_val = traj_obj.get(name) if has_nested else None
                if (
                    has_nested
                    and env_val is not None
                    and nest_val is not None
                    and env_val != nest_val
                ):
                    raise ValueError(
                        f"Envelope vs nested trajectory {name} mismatch in {path}:{idx}"
                    )
                val = env_val if env_val is not None else nest_val
                if val is None:
                    if required:
                        raise ValueError(
                            f"Trajectory row {path}:{idx} missing required field {name!r}"
                        )
                    return None
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(
                        f"Trajectory row {path}:{idx} has invalid {name!r}: {val!r}"
                    )
                return val

            story_id = _resolve("story_id", required=True)
            assert story_id is not None
            raw_source = _resolve("source_id", required=False)
            if raw_source is None:
                raise LineageViolationError(
                    f"Trajectory {story_id!r} missing required source_id"
                )
            canonical_source = canonicalize_source_id(raw_source)
            declared_tier = _resolve("license_tier", required=True)
            row_prov = _resolve("extractor_provenance", required=False)

            # Fail-closed lineage enforcement on EVERY row BEFORE filtering or embedding.
            lineage_node = _enforce_source_lineage(
                canonical_source,
                build_track,
                declared_tier=declared_tier,
                extractor_provenance=row_prov,
            )

            raw_split = _resolve("split", required=True)
            assert raw_split is not None
            if raw_split == "test":
                # NEVER read test split.
                continue
            if raw_split not in _TRAJECTORY_SPLIT_MAP:
                raise ValueError(
                    f"Unsupported trajectory split {raw_split!r} in {path}:{idx}"
                )
            split = _TRAJECTORY_SPLIT_MAP[raw_split]

            beats = traj_obj.get("beats", [])
            if len(beats) < 3:
                continue

            if story_id in seen_ids:
                raise ValueError(f"Duplicate story_id across shards: {story_id!r}")
            seen_ids.add(story_id)

            franchise_id = _resolve("franchise_component_id", required=True)
            assert franchise_id is not None
            beat_texts = [str(b["summary_only"]) for b in beats]

            effective_tier: EligibleLicenseTier = lineage_node.license_tier  # type: ignore[assignment]
            raw_records.append(
                {
                    "story_id": story_id,
                    "franchise_component_id": franchise_id,
                    "split": split,
                    "source_id": canonical_source,
                    "license_tier": effective_tier,
                    "beat_texts": beat_texts,
                    "extractor_provenance": lineage_node.extractor_provenance,
                }
            )
            tiers_seen.append(effective_tier)
            provenances_seen.append(lineage_node.extractor_provenance)
            sources_seen.add(canonical_source)

    if not raw_records:
        raise ValueError(f"No valid non-test trajectories with >=3 beats found in {paths}")

    dev_fr = {r["franchise_component_id"] for r in raw_records if r["split"] == "dev"}
    eval_fr = {r["franchise_component_id"] for r in raw_records if r["split"] == "eval"}
    overlap = dev_fr & eval_fr
    if overlap:
        raise ValueError(
            f"Cross-split trajectory franchise_component_id overlap: {sorted(overlap)[:5]}"
        )
    if not dev_fr or not eval_fr:
        raise ValueError(
            f"Trajectories must contain both dev ({len(dev_fr)}) and eval ({len(eval_fr)}) splits"
        )

    # Embed all beats in a single batched pass through the pluggable embedder.
    flat_beats: list[str] = []
    offsets: list[tuple[int, int]] = []
    for rec in raw_records:
        start = len(flat_beats)
        flat_beats.extend(rec["beat_texts"])
        offsets.append((start, len(flat_beats)))
    all_vecs = embedder.embed_batch(flat_beats)

    trajectories: list[AblationTrajectory] = []
    for rec, (start, end) in zip(raw_records, offsets, strict=True):
        trajectories.append(
            AblationTrajectory(
                story_id=rec["story_id"],
                franchise_component_id=rec["franchise_component_id"],
                beat_e0=all_vecs[start:end].astype(np.float32),
                split=rec["split"],
                source_id=rec["source_id"],
                license_tier=rec["license_tier"],
                beat_hashes=tuple(_beat_content_hash(bt) for bt in rec["beat_texts"]),
                extractor_provenance=rec["extractor_provenance"],
            )
        )

    inferred_track = infer_build_track(tiers_seen, provenances_seen)
    if build_track == "v5-open" and inferred_track != "v5-open":
        raise LineageViolationError(
            f"Trajectory sources require v5-research, incompatible with {build_track}"
        )

    lineage_meta = {
        "build_track": build_track,
        "license_tiers": tuple(sorted(set(tiers_seen))),
        "trajectory_sources": tuple(sorted(sources_seen)),
        "trajectory_sha256": sha_hasher.hexdigest(),
        "num_shards": len(paths),
        "quarantine_checked": True,
    }
    return trajectories, lineage_meta


# ---------------------------------------------------------------------------
# Manifest join + stratified franchise-preserving subsampling + dataset build
# ---------------------------------------------------------------------------


def _select_record_ids_for_source(
    rows: list[dict[str, Any]],
    max_chars: int | None,
) -> set[str]:
    """Select up to ``max_chars`` record IDs while preserving split balance & multi-char franchises."""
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

    selected: set[str] = set()
    for sp in non_empty:
        sp_rows = by_split[sp]
        # Group by franchise_component_id and order larger franchises first so eval 1-NN has pairs.
        by_fr: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in sp_rows:
            by_fr[str(r["franchise_component_id"])].append(r)
        ordered_frs = sorted(
            by_fr.items(), key=lambda kv: (-len(kv[1]), kv[0])
        )
        taken = 0
        budget = budgets[sp]
        for _fid, f_rows in ordered_frs:
            for r in sorted(f_rows, key=lambda x: str(x["source_record_id"])):
                if taken >= budget:
                    break
                selected.add(str(r["source_record_id"]))
                taken += 1
            if taken >= budget:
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
      ``audit-dev -> eval`` (excluding ``excluded_from_clean_eval=True``), and
      **never** reads ``test``.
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

    eligible_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    manifest_sources_seen: set[str] = set()
    for batch in pf.iter_batches(batch_size=8192, use_threads=False):
        for row in batch.to_pylist():
            src = str(row["source_id"])
            manifest_sources_seen.add(src)
            # Fail-closed lineage validation on EVERY manifest row.
            _enforce_source_lineage(
                src,
                build_track,
                declared_tier=row.get("license_tier"),
                extractor_provenance=row.get("extractor_provenance"),
            )
            if src not in allowed_char_sources:
                continue
            raw_split = row.get("split")
            if raw_split == "test" or raw_split is None:
                # NEVER read test split.
                continue
            mapped_split = _MANIFEST_SPLIT_MAP.get(str(raw_split))
            if mapped_split is None:
                continue
            if mapped_split == "eval" and bool(row.get("excluded_from_clean_eval")):
                continue
            row["_mapped_split"] = mapped_split
            eligible_by_source[src].append(row)

    selected_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    for src, rows in eligible_by_source.items():
        keep_ids = _select_record_ids_for_source(rows, max_chars_per_source)
        selected_by_source[src] = {
            str(r["source_record_id"]): r
            for r in rows
            if str(r["source_record_id"]) in keep_ids
        }

    # Join selected manifest rows with real character data on disk.
    bundles: list[CharacterRecordBundle] = []
    anon_texts_per_row: list[dict[SlotName, str]] = []
    valid_rows: list[list[bool]] = []
    row_sources: list[str] = []
    row_franchises: list[str] = []
    row_splits: list[Literal["train", "dev", "eval"]] = []
    tiers_seen: set[str] = set()
    used_char_sources: set[str] = set()

    for src in REAL_CHARACTER_SOURCES:
        if src not in selected_by_source or not selected_by_source[src]:
            continue
        src_dir = data_root / src
        if not src_dir.exists():
            LOGGER.warning("Character source directory missing on disk: %s", src_dir)
            continue
        wanted = selected_by_source[src]
        canonical_tier: SheetTier = DATASET_LINEAGE_REGISTRY[src].license_tier  # type: ignore[assignment]
        reader = _CHARACTER_READERS[src]
        matched_count = 0
        for raw_row in reader(src_dir):
            rec_id = source_record_id(src, raw_row)
            manifest_row = wanted.get(rec_id)
            if manifest_row is None:
                continue
            extracted = _extract_bundle_for_source(
                src, raw_row, manifest_row, canonical_tier
            )
            if extracted is None:
                continue
            bundle, alias_map = extracted
            model_in = anonymize_character_sheet(bundle, alias_map=alias_map)
            texts = stage0_texts(model_in, slot_names=ALL_SLOT_NAMES)
            row_valid = [
                bundle.sheet.axes[s].status != "unavailable" for s in ALL_SLOT_NAMES
            ]
            if not any(row_valid):
                continue

            bundles.append(bundle)
            anon_texts_per_row.append(texts)
            valid_rows.append(row_valid)
            row_sources.append(src)
            row_franchises.append(bundle.sheet.franchise_component_id)
            row_splits.append(manifest_row["_mapped_split"])
            tiers_seen.add(canonical_tier)
            used_char_sources.add(src)
            matched_count += 1
            if matched_count >= len(wanted):
                break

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

    # Embed all slots (with optional NPZ cache for Drive-resumable Colab runs).
    record_ids_sig = hashlib.sha256(
        "\n".join(b.sheet.source_record_id for b in bundles).encode("utf-8")
    ).hexdigest()
    cache_key = f"{manifest_sha}:{record_ids_sig}:{text_embedder.spec}"

    e0_arr: np.ndarray | None = None
    if cache_path is not None and cache_path.is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if (
            "cache_key" in cached
            and str(cached["cache_key"].item()) == cache_key
            and cached["e0"].shape == (len(bundles), len(ALL_SLOT_NAMES), text_embedder.dim)
        ):
            LOGGER.info("Loaded cached character-sheet embeddings from %s", cache_path)
            e0_arr = cached["e0"].astype(np.float32)

    if e0_arr is None:
        flat_texts: list[str] = []
        for texts, row_valid in zip(anon_texts_per_row, valid_rows, strict=True):
            for slot, ok in zip(ALL_SLOT_NAMES, row_valid, strict=True):
                flat_texts.append(texts[slot] if ok else "")
        flat_vecs = text_embedder.embed_batch(flat_texts)
        e0_arr = flat_vecs.reshape(len(bundles), len(ALL_SLOT_NAMES), text_embedder.dim)
        valid_arr_tmp = np.asarray(valid_rows, dtype=bool)
        e0_arr[~valid_arr_tmp] = 0.0
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_cache = cache_path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp_cache,
                e0=e0_arr,
                cache_key=np.asarray(cache_key),
            )
            tmp_cache.replace(cache_path)

    valid_arr = np.asarray(valid_rows, dtype=bool)
    setting_labels, setting_query_e0 = _fit_train_setting_clusters(
        e0_arr, valid_arr, row_splits, num_clusters=len(SETTINGS), seed=seed
    )
    archetype_labels = np.zeros(len(bundles), dtype=np.int64)

    # Load trajectories if provided.
    if trajectories_paths:
        trajectories, traj_meta = load_multi_shard_trajectories(
            trajectories_paths, embedder=text_embedder, build_track=build_track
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
        for idx, slot in enumerate(CORE_SLOT_NAMES)
    }

    return RealSheetDatasetBundle(
        dataset=dataset,
        bundles=bundles,
        counts_by_source_split=counts_by_source_split,
        franchises_by_split={sp: len(fids) for sp, fids in split_fr.items()},
        slot_coverage=slot_coverage,
        manifest_sha256=manifest_sha,
        embedder_spec=text_embedder.spec,
        lineage_receipt=lineage_rec,
    )
