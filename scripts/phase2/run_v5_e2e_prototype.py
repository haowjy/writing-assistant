#!/usr/bin/env python3
"""End-to-end Phase 2 v5 Slot-JEPA synthetic plumbing check, diagnostic probe, and G4 dynamics smoke evaluator.

Exercises the Phase 2 v5 contract on CPU (or optional CUDA) before full-scale training:
1. Synthetic multi-source CharacterSheetV5 dataset (mode="synthetic_plumbing_check") with deterministic Stage-0 vectors.
2. CharacterSheetJEPAV5 training with PolarReg (on raw projections before L2 norm), conditional P_slot
   InfoNCE loss, Ablation A orthogonality penalty (lambda=0.05), EMA target updates (0.996), and
   macro / source-stratified early stopping.
3. Unmatched pooled Flat 512d baseline trained on the same synthetic data for an asymmetric leakage diagnostic
   (not a parameter-matched proof).
4. Four checks written to prototype_summary.json + README.md:
   - Asymmetric franchise/setting leakage linear probe diagnostic (v5 core vs. pooled Flat 512d baseline).
   - Counterfactual slot-swap intervention consistency (core preservation + R^128 CSLS acceptance).
   - MultimodalBeatPredictor (f_Delta_forecast + K-MDN Energy Score + TC-SIGReg on raw beat residuals) G4 smoke check
     with paired franchise-level bootstrap 95% CI vs. static z_t NN and shuffled-order controls.
   - Checkpoint schema_version=2 round-trip saved after G4 dynamics training, reloaded into a fresh
     CharacterSheetJEPAV5 with validate_jepa_v2_metadata() and stage0_vectors.npy SHA-256 verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from writing_assistant.phase2.character_sheet import (
    SLOT_NAMES,
    AxisPayload,
    CharacterRecordBundle,
    CharacterSheetV5,
    ConflictingWant,
    SheetTier,
    SlotName,
    serialize_model_input,
    stage0_texts,
)
from writing_assistant.phase2.slot_jepa_v5 import (
    CharacterSheetJEPAV5,
    csls_retrieve,
    energy_score_loss,
    orthogonality_penalty,
    polar_reg_loss,
    setting_leakage_probe,
    slot_infonce_loss,
    tc_sigreg_loss,
)
from writing_assistant.priming.tags.jepa_metadata import (
    V2_TIERS,
    inference_metadata_v2,
    validate_jepa_v2_metadata,
)

# ---------------------------------------------------------------------------
# Deterministic Stage-0 hash/n-gram embedder (zero external model weights)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def hash_ngram_embed(text: str, d_0: int) -> np.ndarray:
    """Deterministically embed text into L2-normalized R^{d_0} via word & char-3gram signed hashing."""
    vec = np.zeros(d_0, dtype=np.float32)
    lowered = text.lower().strip()
    if not lowered:
        return vec

    tokens = _TOKEN_RE.findall(lowered)
    features: list[tuple[str, float]] = []
    for tok in tokens:
        features.append((f"w:{tok}", 1.5))
        if len(tok) >= 3:
            padded = f"<{tok}>"
            for i in range(len(padded) - 2):
                features.append((f"c:{padded[i:i + 3]}", 0.5))
    for i in range(len(tokens) - 1):
        features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) else -1.0
        idx = val % d_0
        vec[idx] += sign * weight
        idx2 = int.from_bytes(digest[4:8], "little") % d_0
        sign2 = 1.0 if (digest[4] & 2) else -1.0
        vec[idx2] += 0.5 * sign2 * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


# ---------------------------------------------------------------------------
# Synthetic multi-source CharacterSheetV5 dataset
# ---------------------------------------------------------------------------

SETTINGS: tuple[str, ...] = (
    "xianxia_cultivation",
    "cyberpunk_megacity",
    "victorian_gothic",
    "space_opera_fleet",
)

ARCHETYPES: tuple[str, ...] = (
    "vengeful_idealist",
    "reluctant_caretaker",
    "cynical_strategist",
    "curious_outcast",
)

SOURCES: tuple[tuple[str, str, str, SheetTier], ...] = (
    ("en/wikiplots", "en", "en", "A_sharealike"),
    ("ja/jawiki", "ja", "ja", "A_sharealike"),
    ("en/tvtropes", "en", "en", "A_sharealike"),
    ("en/lifechoice", "en", "en", "A_permissive"),
)

_SETTING_PROFILES: dict[str, dict[str, Any]] = {
    "xianxia_cultivation": {
        "concepts": ("xianxia:qi_meridians", "xianxia:immortal_sect", "xianxia:heavenly_tribulation"),
        "summary": (
            "Martial cultivation realms governed by spiritual qi meridians, jade talismans, "
            "alchemy pavilions, and mountain sect hierarchies under heavenly tribulation."
        ),
        "bg_bank": [
            ("xianxia:outer_sect_disciple", "disgraced outer-sect disciple guarding a shattered jade clan seal"),
            ("xianxia:alchemy_herbalist", "wandering spirit-herb apothecary tending injured mountain disciples"),
            ("xianxia:elder_tactician", "calculating peak-elder scheming across rival cultivation sects"),
            ("xianxia:forbidden_scripture_monk", "exiled scripture-pavilion scholar studying forbidden qi arrays"),
            ("xianxia:sword_pavilion_guard", "oath-bound sword pavilion sentinel defending spirit veins"),
            ("xianxia:rogue_cultivator", "rootless rogue cultivator bartering spirit stones at sect auctions"),
        ],
    },
    "cyberpunk_megacity": {
        "concepts": ("cyberpunk:neural_jack", "cyberpunk:megacorp_arcology", "cyberpunk:neon_sprawl"),
        "summary": (
            "Rain-slicked neon megacity ruled by megacorp arcologies, chrome cyberware clinics, "
            "black-ice subnets, and corporate security drones."
        ),
        "bg_bank": [
            ("cyberpunk:blacklisted_netrunner", "blacklisted street netrunner hunting a megacorp board director"),
            ("cyberpunk:back_alley_ripperdoc", "exhausted back-alley ripperdoc patching up uninsured chrome runners"),
            ("cyberpunk:syndicate_fixer", "cold corporate fixer brokering zero-day exploits across neon wards"),
            ("cyberpunk:rogue_drone_tinker", "underground hardware tinker reverse-engineering illegal neural decks"),
            ("cyberpunk:arcology_auditor", "defected arcology security auditor leaking encrypted patrol keys"),
            ("cyberpunk:sprawl_courier", "augmented sprawl data-courier dodging orbital surveillance grids"),
        ],
    },
    "victorian_gothic": {
        "concepts": ("gothic:gaslamp_manor", "gothic:occult_parlor", "gothic:foggy_moor"),
        "summary": (
            "Gaslamp cobblestone estates shrouded in moor fog, hereditary curses, seance parlors, "
            "wax-sealed letters, and aristocratic scandals."
        ),
        "bg_bank": [
            ("gothic:disinherited_heir", "disinherited estate heir swearing reckoning over a cursed manor deed"),
            ("gothic:parish_governess", "devoted parish governess shielding orphans inside a haunted boardinghouse"),
            ("gothic:barrister_schemer", "calculating London barrister trading blackmail letters in gaslamp clubs"),
            ("gothic:clockwork_anatomist", "ostracized cellar anatomist cataloging forbidden alchemical manuscripts"),
            ("gothic:cathedral_archivist", "sleepless cathedral archivist guarding sealed parish obituaries"),
            ("gothic:carriage_apothecary", "fog-bound carriage apothecary mixing laudanum tinctures for nobles"),
        ],
    },
    "space_opera_fleet": {
        "concepts": ("space:ftl_jumpgate", "space:starship_armada", "space:orbital_citadel"),
        "summary": (
            "Interstellar jumpgate lanes patrolled by starship armadas, orbital citadels, "
            "fusion reactors, and diplomatic stellar federations."
        ),
        "bg_bank": [
            ("space:mutinous_ensign", "court-martialed fleet ensign hunting the admiral who glassed a colony"),
            ("space:medbay_quartermaster", "weary orbital medbay quartermaster rationing oxygen for refugee decks"),
            ("space:admiral_diplomat", "ruthless fleet attaché leveraging jumpgate tariffs between star systems"),
            ("space:xenotech_salvager", "exiled deep-space salvager decoding derelict alien nav-beacons"),
            ("space:reactor_chief", "scarred dreadnought reactor chief holding bulkhead seals under plasma fire"),
            ("space:beacon_cartographer", "lone frontier cartographer charting unmapped hyperspace anomalies"),
        ],
    },
}

_ARCHETYPE_PROFILES: dict[str, dict[str, Any]] = {
    "vengeful_idealist": {
        "psych_concepts": ("psych:righteous_wrath", "psych:unyielding_oath"),
        "psych_summary": "Driven by burning moral outrage, an unyielding vow of justice, and fear of forgiving betrayal.",
        "wants": ("avenge fallen kin", "spare innocent bystanders", "refuses to become the tyrant they hunt"),
        "policy_concepts": ("policy:escalate_confrontation", "policy:never_surrender"),
        "policy_summary": "When cornered, escalates directly against authority; refuses quiet bargains or compromise.",
        "voice_summary": "Clipped, intense declarations delivered with urgent conviction and bitter irony.",
        "theme_summary": "Whether righteous vengeance corrupts the very justice it seeks to restore.",
        "bg_idx": 0,
    },
    "reluctant_caretaker": {
        "psych_concepts": ("psych:protective_guilt", "psych:quiet_endurance"),
        "psych_summary": "Anchored by protective guilt, deep empathy for the vulnerable, and dread of abandoning dependents.",
        "wants": ("protect the fragile group", "escape endless obligation", "hides personal exhaustion"),
        "policy_concepts": ("policy:deescalate_first", "policy:self_sacrifice"),
        "policy_summary": "When crisis hits, absorbs the blow personally, buys time for others, and avoids reckless gambles.",
        "voice_summary": "Measured, dryly warm tone softened by practical warnings and understated care.",
        "theme_summary": "The cost of carrying everyone else's survival until nothing remains of oneself.",
        "bg_idx": 1,
    },
    "cynical_strategist": {
        "psych_concepts": ("psych:distrust_institutions", "psych:control_hunger"),
        "psych_summary": "Motivated by hyper-vigilant distrust, contempt for naive idealism, and compulsion to hold leverage.",
        "wants": ("control every contingency", "trust one equal partner", "expects every ally to defect"),
        "policy_concepts": ("policy:asymmetric_leverage", "policy:contingent_alliance"),
        "policy_summary": "When threatened, engineers indirect traps, trades information selectively, and keeps an exit.",
        "voice_summary": "Cool, economical phrasing laced with barbed pragmatism and rhetorical questions.",
        "theme_summary": "How total preparation isolates a mind from the human bonds it tries to protect.",
        "bg_idx": 2,
    },
    "curious_outcast": {
        "psych_concepts": ("psych:obsessive_wonder", "psych:belonging_ache"),
        "psych_summary": "Pulled by relentless intellectual curiosity, fascination with anomalies, and quiet fear of rejection.",
        "wants": ("uncover hidden truth", "earn community acceptance", "breaks taboos to test hypotheses"),
        "policy_concepts": ("policy:improvise_experiment", "policy:question_dogma"),
        "policy_summary": "When blocked, improvises unorthodox tests, dissects rules, and follows evidence past warnings.",
        "voice_summary": "Quick, associative cadence jumping from precise observations to tangential questions.",
        "theme_summary": "The price of seeing clearly in a world built on comfortable illusions.",
        "bg_idx": 3,
    },
}

_MODIFIERS = (
    "under quiet pressure",
    "despite recurring doubts",
    "with stubborn discipline",
    "after years of silence",
    "at personal expense",
    "without seeking praise",
    "through bitter winter",
    "behind closed doors",
    "against older rivals",
    "with measured patience",
    "under heavy scrutiny",
    "beyond usual limits",
)

_SUB_DETAILS = (
    "keeping careful notes",
    "watching every doorway",
    "remembering an old promise",
    "testing each ally slowly",
    "guarding a worn token",
    "counting every remaining resource",
    "refusing easy shortcuts",
    "weighing hidden consequences",
    "avoiding unnecessary spectacle",
    "holding onto a private standard",
    "checking old records nightly",
    "listening before speaking",
    "preparing a quiet fallback",
)


@dataclass
class SheetDataset:
    records: list[CharacterRecordBundle]
    sources: list[str]
    setting_labels: np.ndarray  # [N] int
    archetype_labels: np.ndarray  # [N] int
    e0: np.ndarray  # [N, 6, d_0] float32
    valid_mask: np.ndarray  # [N, 6] bool
    is_val: np.ndarray  # [N] bool
    concept_bank_e0: np.ndarray  # [M, d_0] float32
    concept_bank_setting: np.ndarray  # [M] int
    concept_bank_ids: list[str]
    setting_query_e0: np.ndarray  # [num_settings, d_0] float32
    manifest_sha256: str


def build_synthetic_sheet_dataset(
    num_characters: int,
    d_0: int,
    seed: int,
) -> SheetDataset:
    """Build a multi-source synthetic CharacterSheetV5 dataset with franchise-disjoint train/val splits."""
    rng = random.Random(seed)
    records: list[CharacterRecordBundle] = []
    sources: list[str] = []
    setting_labels: list[int] = []
    archetype_labels: list[int] = []
    valid_rows: list[list[bool]] = []
    e0_rows: list[np.ndarray] = []
    is_val_flags: list[bool] = []

    num_franchises = max(16, num_characters // 4)
    # Assign each franchise a primary setting so val/train are franchise-disjoint AND setting-stratified
    franchises_by_setting: dict[int, list[str]] = defaultdict(list)
    for f_i in range(num_franchises):
        franchises_by_setting[f_i % len(SETTINGS)].append(f"franchise_{f_i:03d}")
    val_franchises: set[str] = set()
    for s_i in range(len(SETTINGS)):
        f_list = franchises_by_setting[s_i]
        rng.shuffle(f_list)
        n_val_f = max(1, int(round(len(f_list) * 0.3)))
        val_franchises.update(f_list[:n_val_f])

    for idx in range(num_characters):
        src_id, lang, culture, tier = SOURCES[idx % len(SOURCES)]
        s_idx = (idx // len(SOURCES)) % len(SETTINGS)
        a_idx = (idx // (len(SOURCES) * len(SETTINGS)) + idx % len(ARCHETYPES)) % len(ARCHETYPES)
        setting_name = SETTINGS[s_idx]
        arch_name = ARCHETYPES[a_idx]
        s_prof = _SETTING_PROFILES[setting_name]
        a_prof = _ARCHETYPE_PROFILES[arch_name]

        f_pool = franchises_by_setting[s_idx]
        franchise_id = f_pool[(idx // (len(SOURCES) * len(SETTINGS))) % len(f_pool)]
        work_id = f"{franchise_id}_work_{idx % 2}"
        mod_p = _MODIFIERS[(idx + 0) % len(_MODIFIERS)]
        mod_d = _MODIFIERS[(idx + 3) % len(_MODIFIERS)]
        mod_b = _MODIFIERS[(idx + 5) % len(_MODIFIERS)]
        sub_p = _SUB_DETAILS[(idx * 3 + 1) % len(_SUB_DETAILS)]
        sub_d = _SUB_DETAILS[(idx * 5 + 2) % len(_SUB_DETAILS)]
        sub_b = _SUB_DETAILS[(idx * 7 + 3) % len(_SUB_DETAILS)]

        bg_concept, bg_desc = s_prof["bg_bank"][a_prof["bg_idx"]]
        alt_bg_concept, alt_bg_desc = s_prof["bg_bank"][4 + (idx % 2)]
        bg_summary = f"{bg_desc} ({mod_b}, {sub_b}); connected to {alt_bg_desc}."

        # Exercise missing/unavailable axes realistically (e.g. ja/jawiki often lacks voice)
        voice_unavailable = (src_id == "ja/jawiki") and (idx % 3 == 0)
        voice_axis = (
            AxisPayload("voice", "unavailable", (), "", (), src_id, tier)
            if voice_unavailable
            else AxisPayload("voice", "observed", (f"voice:{arch_name}",), a_prof["voice_summary"], ((0, 20),), src_id, tier)
        )

        pole_a, pole_b, tension = a_prof["wants"]
        axes: dict[SlotName, AxisPayload] = {
            "psychology": AxisPayload(
                "psychology", "observed", a_prof["psych_concepts"],
                f"{a_prof['psych_summary']} Acts {mod_p}, {sub_p}.", ((0, 32),), src_id, tier,
                conflicting_wants=(ConflictingWant(pole_a, pole_b, tension),),
            ),
            "decision_policy": AxisPayload(
                "decision_policy", "observed", a_prof["policy_concepts"],
                f"{a_prof['policy_summary']} Operates {mod_d}, {sub_d}.", ((0, 28),), src_id, tier,
            ),
            "voice": voice_axis,
            "socioeconomic_background": AxisPayload(
                "socioeconomic_background", "observed", (bg_concept, alt_bg_concept),
                bg_summary, ((0, 24),), src_id, tier,
            ),
            "theme": AxisPayload(
                "theme", "inferred", (f"theme:{arch_name}",),
                a_prof["theme_summary"], ((0, 24),), src_id, tier,
            ),
            "setting_genre": AxisPayload(
                "setting_genre", "observed", s_prof["concepts"],
                s_prof["summary"], ((0, 30),), src_id, tier,
            ),
        }

        sheet = CharacterSheetV5(
            source_record_id=f"{src_id}:char_{idx:04d}",
            character_entity_id=f"ent_{idx:04d}",
            work_id=work_id,
            franchise_component_id=franchise_id,
            phase_cutoff="pre_spoiler",
            display_name=f"Character_{idx:04d}",
            language=lang,  # type: ignore[arg-type]
            origin_culture=culture,  # type: ignore[arg-type]
            license_tier=tier,
            axes=axes,
        )
        bundle = CharacterRecordBundle(sheet=sheet)
        model_in = serialize_model_input(bundle, anonymize=True)
        texts = stage0_texts(model_in)

        row_vecs = np.stack([hash_ngram_embed(texts[slot], d_0) for slot in SLOT_NAMES], axis=0)
        row_valid = [sheet.axes[slot].status != "unavailable" for slot in SLOT_NAMES]
        for j, ok in enumerate(row_valid):
            if not ok:
                row_vecs[j] = 0.0

        records.append(bundle)
        sources.append(src_id)
        setting_labels.append(s_idx)
        archetype_labels.append(a_idx)
        valid_rows.append(row_valid)
        e0_rows.append(row_vecs)
        is_val_flags.append(franchise_id in val_franchises)

    e0_arr = np.stack(e0_rows, axis=0).astype(np.float32)

    # Build socioeconomic_background concept bank across all settings (24 concepts >= k_nbr=10)
    bank_vecs: list[np.ndarray] = []
    bank_settings: list[int] = []
    bank_ids: list[str] = []
    for s_idx, s_name in enumerate(SETTINGS):
        for cid, desc in _SETTING_PROFILES[s_name]["bg_bank"]:
            bank_vecs.append(hash_ngram_embed(f"{desc}\n{cid}", d_0))
            bank_settings.append(s_idx)
            bank_ids.append(cid)

    setting_queries = np.stack([
        hash_ngram_embed(
            f"{_SETTING_PROFILES[s]['summary']}\n" + "\n".join(_SETTING_PROFILES[s]["concepts"]),
            d_0,
        )
        for s in SETTINGS
    ], axis=0).astype(np.float32)

    manifest_hash = hashlib.sha256(
        json.dumps([r.sheet.source_record_id for r in records]).encode("utf-8")
    ).hexdigest()

    return SheetDataset(
        records=records,
        sources=sources,
        setting_labels=np.asarray(setting_labels, dtype=np.int64),
        archetype_labels=np.asarray(archetype_labels, dtype=np.int64),
        e0=e0_arr,
        valid_mask=np.asarray(valid_rows, dtype=bool),
        is_val=np.asarray(is_val_flags, dtype=bool),
        concept_bank_e0=np.stack(bank_vecs, axis=0).astype(np.float32),
        concept_bank_setting=np.asarray(bank_settings, dtype=np.int64),
        concept_bank_ids=bank_ids,
        setting_query_e0=setting_queries,
        manifest_sha256=manifest_hash,
    )


# ---------------------------------------------------------------------------
# Pooled Flat 512d diagnostic baseline (asymmetric, not parameter-matched)
# ---------------------------------------------------------------------------

class Flat512Baseline(nn.Module):
    """Flat 512d character encoder pooling all valid axes into a single vector (v4-style baseline)."""

    def __init__(self, d_0: int, hidden: int = 512, d_out: int = 512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(d_0, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
        )
        self.ema_encoder = deepcopy(self.encoder).requires_grad_(False)
        self.predictor = nn.Sequential(
            nn.Linear(d_out, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_out),
        )

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        for t, o in zip(self.ema_encoder.parameters(), self.encoder.parameters(), strict=True):
            t.lerp_(o, 1.0 - decay)

    @staticmethod
    def _pool(e0: Tensor, mask: Tensor) -> Tensor:
        weights = mask.float().unsqueeze(-1)
        return (e0 * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)

    def encode_raw(self, e0: Tensor, valid_mask: Tensor) -> Tensor:
        return self.encoder(self._pool(e0, valid_mask))

    def encode(self, e0: Tensor, valid_mask: Tensor) -> Tensor:
        return F.normalize(self.encode_raw(e0, valid_mask), dim=-1)

    def forward_loss(self, e0: Tensor, masked: Tensor, valid_mask: Tensor, temperature: float = 0.1) -> Tensor:
        visible = valid_mask & (~masked)
        # Fallback to valid_mask if a row had all valid slots masked
        empty_rows = visible.sum(dim=1) == 0
        if empty_rows.any():
            visible = torch.where(empty_rows.unsqueeze(-1), valid_mask, visible)
        raw_ctx = self.encode_raw(e0, visible)
        pred = F.normalize(self.predictor(F.normalize(raw_ctx, dim=-1)), dim=-1)
        with torch.no_grad():
            target = F.normalize(self.ema_encoder(self._pool(e0, valid_mask)), dim=-1)
        logits = pred @ target.T / temperature
        labels = torch.arange(len(e0), device=e0.device)
        cos_loss = (1.0 - (pred * target).sum(dim=-1)).mean()
        return 0.5 * F.cross_entropy(logits, labels) + cos_loss + 0.005 * polar_reg_loss(raw_ctx)


# ---------------------------------------------------------------------------
# Training loops with macro / source-stratified early stopping
# ---------------------------------------------------------------------------

def _sample_slot_mask(valid_mask: Tensor, generator: torch.Generator) -> Tensor:
    """Mask 1-2 valid slots per character, always including background half the time for swap training."""
    bsz, n_slots = valid_mask.shape
    bg_idx = SLOT_NAMES.index("socioeconomic_background")
    masked = torch.zeros_like(valid_mask)
    probs = torch.rand((bsz, n_slots), generator=generator, device=valid_mask.device)
    for b in range(bsz):
        valid_indices = torch.nonzero(valid_mask[b], as_tuple=False).flatten()
        if len(valid_indices) < 2:
            continue
        if probs[b, bg_idx] < 0.6 and valid_mask[b, bg_idx]:
            masked[b, bg_idx] = True
        else:
            pick = valid_indices[int((probs[b, 0] * len(valid_indices)).item()) % len(valid_indices)]
            masked[b, pick] = True
        if len(valid_indices) >= 4 and probs[b, 1] < 0.35:
            others = [int(i.item()) for i in valid_indices if not masked[b, i]]
            if others:
                pick2 = others[int((probs[b, 2] * len(others)).item()) % len(others)]
                masked[b, pick2] = True
    return masked


def _deterministic_val_mask(valid_mask: Tensor) -> Tensor:
    """Deterministic validation mask targeting socioeconomic_background (and policy on alternating rows)."""
    masked = torch.zeros_like(valid_mask)
    bg_idx = SLOT_NAMES.index("socioeconomic_background")
    pol_idx = SLOT_NAMES.index("decision_policy")
    masked[:, bg_idx] = valid_mask[:, bg_idx]
    alt = torch.arange(len(valid_mask), device=valid_mask.device) % 2 == 1
    masked[alt, pol_idx] = valid_mask[alt, pol_idx]
    return masked


@torch.no_grad()
def _eval_v5_per_source(
    model: CharacterSheetJEPAV5,
    e0_val: Tensor,
    valid_val: Tensor,
    sources_val: list[str],
) -> tuple[float, dict[str, float]]:
    model.eval()
    masked_val = _deterministic_val_mask(valid_val)
    per_source: dict[str, float] = {}
    unique_sources = sorted(set(sources_val))
    for src in unique_sources:
        idxs = [i for i, s in enumerate(sources_val) if s == src]
        if not idxs:
            continue
        idx_t = torch.tensor(idxs, dtype=torch.long, device=e0_val.device)
        loss = model.slot_loss(e0_val[idx_t], masked_val[idx_t], valid_val[idx_t], temperature=0.1)
        per_source[src] = float(loss.item())
    macro = float(np.mean(list(per_source.values()))) if per_source else float("inf")
    return macro, per_source


def _count_v5_params(model: CharacterSheetJEPAV5) -> dict[str, int]:
    dynamics_ids = {
        id(p) for p in (*model.f_beat.parameters(), *model.dynamics.parameters()) if p.requires_grad
    }
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    dynamics = sum(
        p.numel() for p in (*model.f_beat.parameters(), *model.dynamics.parameters()) if p.requires_grad
    )
    slot_only = sum(p.numel() for p in model.parameters() if p.requires_grad and id(p) not in dynamics_ids)
    return {
        "trainable_params_slot_only": slot_only,
        "trainable_params_dynamics": dynamics,
        "trainable_params_total": total,
    }


def train_v5_slot_jepa(
    ds: SheetDataset,
    *,
    d_0: int,
    epochs: int,
    batch_size: int,
    lr: float,
    ortho_weight: float,
    polar_weight: float,
    ema_decay: float,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[CharacterSheetJEPAV5, dict[str, Any]]:
    torch.manual_seed(seed)
    model = CharacterSheetJEPAV5(d_0=d_0).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )

    train_idx = np.where(~ds.is_val)[0]
    val_idx = np.where(ds.is_val)[0]
    e0_train = torch.as_tensor(ds.e0[train_idx], device=device)
    valid_train = torch.as_tensor(ds.valid_mask[train_idx], device=device)
    e0_val = torch.as_tensor(ds.e0[val_idx], device=device)
    valid_val = torch.as_tensor(ds.valid_mask[val_idx], device=device)
    sources_val = [ds.sources[i] for i in val_idx]

    gen = torch.Generator(device=device).manual_seed(seed + 17)
    best_macro = float("inf")
    best_per_source: dict[str, float] = {}
    best_epoch = 0
    best_state: dict[str, Tensor] | None = None
    stale_epochs = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(e0_train), generator=gen, device=device)
        epoch_losses: list[float] = []
        for start in range(0, len(e0_train), batch_size):
            batch_ids = perm[start:start + batch_size]
            if len(batch_ids) < 4:
                continue
            bx = e0_train[batch_ids]
            bv = valid_train[batch_ids]
            bm = _sample_slot_mask(bv, gen)

            optimizer.zero_grad(set_to_none=True)
            raw_all = model.encode_axes_raw(bx, bv)
            u_all = F.normalize(raw_all, dim=-1)
            preds = model.predict_slots(u_all, bm, bv)
            ema_targets = model.encode_axes(bx, bv, ema=True)
            sel = bm & bv
            s_loss = slot_infonce_loss(preds, ema_targets, bm, bv, temperature=0.1)
            cos_loss = (
                (1.0 - (preds[sel] * ema_targets[sel]).sum(dim=-1)).mean()
                if sel.any()
                else s_loss.new_tensor(0.0)
            )

            # PolarReg applied to RAW projections before L2 norm!
            p_terms: list[Tensor] = []
            for slot_i in range(len(model.slot_names)):
                rows = bv[:, slot_i]
                if int(rows.sum().item()) >= 2:
                    p_terms.append(polar_reg_loss(raw_all[rows, slot_i]))
            p_loss = torch.stack(p_terms).mean() if p_terms else s_loss.new_tensor(0.0)

            # Ablation A orthogonality penalty between (u_psych, u_policy) and u_setting_genre
            core_idx = [model.slot_names.index("psychology"), model.slot_names.index("decision_policy")]
            setting_idx = model.slot_names.index("setting_genre")
            o_loss = orthogonality_penalty(u_all[:, core_idx], u_all[:, setting_idx])
            ema_align = (1.0 - (u_all[bv] * ema_targets[bv]).sum(dim=-1)).mean()

            total_loss = (
                0.5 * s_loss
                + 2.0 * cos_loss
                + 0.25 * ema_align
                + polar_weight * p_loss
                + ortho_weight * o_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.update_ema(decay=ema_decay)
            epoch_losses.append(float(total_loss.item()))

        macro_val, per_source = _eval_v5_per_source(model, e0_val, valid_val, sources_val)
        history.append({
            "epoch": epoch,
            "train_loss": float(np.mean(epoch_losses)) if epoch_losses else 0.0,
            "macro_val_loss": macro_val,
            "val_loss_by_source": per_source,
        })
        if macro_val < best_macro - 1e-4:
            best_macro = macro_val
            best_per_source = per_source
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    param_counts = _count_v5_params(model)
    return model, {
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "best_macro_val_loss": best_macro,
        "best_val_loss_by_source": best_per_source,
        "early_stopping_criterion": "macro_unweighted_mean_across_sources",
        "ortho_weight": ortho_weight,
        "polar_weight": polar_weight,
        "ema_decay": ema_decay,
        "trainable_params": param_counts["trainable_params_total"],
        **param_counts,
        "history": history,
    }


def train_flat_baseline(
    ds: SheetDataset,
    *,
    d_0: int,
    epochs: int,
    batch_size: int,
    lr: float,
    ema_decay: float,
    seed: int,
    device: torch.device,
) -> tuple[Flat512Baseline, dict[str, Any]]:
    torch.manual_seed(seed + 101)
    model = Flat512Baseline(d_0=d_0).to(device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=1e-4,
    )
    train_idx = np.where(~ds.is_val)[0]
    e0_train = torch.as_tensor(ds.e0[train_idx], device=device)
    valid_train = torch.as_tensor(ds.valid_mask[train_idx], device=device)
    gen = torch.Generator(device=device).manual_seed(seed + 117)

    final_loss = 0.0
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(e0_train), generator=gen, device=device)
        losses: list[float] = []
        for start in range(0, len(e0_train), batch_size):
            batch_ids = perm[start:start + batch_size]
            if len(batch_ids) < 4:
                continue
            bx = e0_train[batch_ids]
            bv = valid_train[batch_ids]
            bm = _sample_slot_mask(bv, gen)
            optimizer.zero_grad(set_to_none=True)
            loss = model.forward_loss(bx, bm, bv, temperature=0.1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.update_ema(decay=ema_decay)
            losses.append(float(loss.item()))
        final_loss = float(np.mean(losses)) if losses else 0.0

    model.eval()
    return model, {
        "final_train_loss": final_loss,
        "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }


# ---------------------------------------------------------------------------
# Evaluations 1 & 2: Disentanglement probe + Counterfactual Slot-Swap
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_disentanglement_and_swap(
    v5_model: CharacterSheetJEPAV5,
    flat_model: Flat512Baseline,
    ds: SheetDataset,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    v5_model.eval()
    flat_model.eval()

    train_idx = np.where(~ds.is_val)[0]
    val_idx = np.where(ds.is_val)[0]

    e0_tr = torch.as_tensor(ds.e0[train_idx], device=device)
    v_tr = torch.as_tensor(ds.valid_mask[train_idx], device=device)
    y_tr = torch.as_tensor(ds.setting_labels[train_idx], device=device)

    e0_va = torch.as_tensor(ds.e0[val_idx], device=device)
    v_va = torch.as_tensor(ds.valid_mask[val_idx], device=device)
    y_va = torch.as_tensor(ds.setting_labels[val_idx], device=device)

    # 1. Franchise/Setting Leakage Linear Probe Diagnostic (asymmetric, not parameter-matched)
    psych_idx = v5_model.slot_names.index("psychology")
    policy_idx = v5_model.slot_names.index("decision_policy")
    core_idx = [psych_idx, policy_idx]
    u_tr = v5_model.encode_axes(e0_tr, v_tr)
    u_va = v5_model.encode_axes(e0_va, v_va)
    v5_leakage_acc = setting_leakage_probe(u_tr[:, core_idx], y_tr, u_va[:, core_idx], y_va)

    flat_tr = flat_model.encode(e0_tr, v_tr)
    flat_va = flat_model.encode(e0_va, v_va)
    flat_leakage_acc = setting_leakage_probe(flat_tr, y_tr, flat_va, y_va)

    v5_params = _count_v5_params(v5_model)
    flat_params = sum(p.numel() for p in flat_model.parameters() if p.requires_grad)
    leakage_metrics = {
        "probe_type": "asymmetric_diagnostic_not_parameter_matched",
        "probe_note": (
            "Diagnostic comparison only (not a parameter-matched proof): v5 probes factorized "
            "(u_psych, u_policy) in R^256 excluding setting_genre, whereas Flat512Baseline pools "
            "all valid axes including setting_genre into R^512 with a different parameter count."
        ),
        "v5_core_setting_probe_acc": v5_leakage_acc,
        "flat512_setting_probe_acc": flat_leakage_acc,
        "leakage_reduction_vs_flat": flat_leakage_acc - v5_leakage_acc,
        "chance_accuracy": 1.0 / len(SETTINGS),
        "v5_slot_trainable_params": v5_params["trainable_params_slot_only"],
        "v5_total_trainable_params": v5_params["trainable_params_total"],
        "flat512_trainable_params": flat_params,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
    }

    # 2. Counterfactual Slot-Swap Intervention Consistency in R^128 CSLS
    bank_e0 = torch.as_tensor(ds.concept_bank_e0, device=device)
    bank_128 = v5_model.encode_concept_bank("socioeconomic_background", bank_e0)
    setting_queries = torch.as_tensor(ds.setting_query_e0, device=device)
    bank_settings = ds.concept_bank_setting

    # Shift every validation character to the next setting cyclically (s_tgt != s_src)
    src_settings = ds.setting_labels[val_idx]
    tgt_settings = (src_settings + 1) % len(SETTINGS)
    tgt_query_e0 = setting_queries[torch.as_tensor(tgt_settings, device=device)]

    swapped = v5_model.swap_setting(e0_va, tgt_query_e0, valid_mask=v_va, adapt_voice=False)
    psych_cos = F.cosine_similarity(swapped["psychology"], u_va[:, psych_idx], dim=-1).mean().item()
    policy_cos = F.cosine_similarity(swapped["decision_policy"], u_va[:, policy_idx], dim=-1).mean().item()

    k_nbr = min(10, len(bank_128) - 1)
    _, post_indices = csls_retrieve(swapped["socioeconomic_background"], bank_128, top_k=5, k_nbr=k_nbr)
    _, pre_indices = csls_retrieve(u_va[:, SLOT_NAMES.index("socioeconomic_background")], bank_128, top_k=5, k_nbr=k_nbr)

    post_top1_hits = 0
    post_top5_frac = 0.0
    pre_top1_hits = 0
    for i, tgt_s in enumerate(tgt_settings):
        post_s = [int(bank_settings[int(idx)]) for idx in post_indices[i].cpu().tolist()]
        pre_s = [int(bank_settings[int(idx)]) for idx in pre_indices[i].cpu().tolist()]
        if post_s[0] == int(tgt_s):
            post_top1_hits += 1
        post_top5_frac += sum(1 for s in post_s if s == int(tgt_s)) / len(post_s)
        if pre_s[0] == int(tgt_s):
            pre_top1_hits += 1

    n_val = max(1, len(val_idx))
    swap_metrics = {
        "core_preservation": float(psych_cos),
        "policy_preservation": float(policy_cos),
        "target_setting_acceptance": float(post_top1_hits / n_val),
        "target_setting_top5_purity": float(post_top5_frac / n_val),
        "pre_swap_target_setting_rate": float(pre_top1_hits / n_val),
        "concept_bank_size": int(len(bank_128)),
        "n_swaps": int(len(val_idx)),
    }
    return leakage_metrics, swap_metrics


# ---------------------------------------------------------------------------
# Evaluation 4: Multimodal Beat Dynamics G4 Smoke Check
# ---------------------------------------------------------------------------

# Disjoint story-template families for pilot-dev vs. pilot-eval so zero beat vectors are
# byte-identical between train and eval, while preserving order-sensitive branch pairs.
_DEV_STORY_ARCS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "dev_political_coup",
        (
            "An envoy discovers forged succession seals hidden inside the council archive.",
            "Secret allies meet at midnight to audit the regent garrison payrolls.",
            "A trusted lieutenant leaks the dossier and triggers a palace lockdown.",
            "Rebel banners seize the outer bridge while the chancellor burns the ledgers.",
            "The hero confronts the regent before the assembled senate chamber.",
            "An uneasy coalition signs a provisional charter over the smoking courtyard.",
        ),
    ),
    (
        "dev_counter_intelligence",
        (
            "Secret allies meet at midnight to audit the regent garrison payrolls.",
            "An envoy discovers forged succession seals hidden inside the council archive.",
            "A key witness vanishes after warning about a second scheduled assassination.",
            "Armed smugglers ambush the detective inside a fog-bound warehouse.",
            "The culprit is cornered on the clocktower catwalk with the stolen ledger.",
            "The morning gazette publishes the indictments as the detective closes the case.",
        ),
    ),
    (
        "dev_expedition_ruins",
        (
            "Cartographers unearth a humming obsidian gate beneath a dried salt lake.",
            "The survey team decodes warning glyphs as their compasses spin erratically.",
            "A sudden cave-in traps the vanguard inside a flooded subterranean sanctum.",
            "An awakened stone sentinel forces the crew to abandon their supply sleds.",
            "The lead scholar overloads the relic core to shatter the guardian shield.",
            "Survivors climb into dawn light carrying a single intact navigation shard.",
        ),
    ),
    (
        "dev_siege_breakout",
        (
            "The survey team decodes warning glyphs as their compasses spin erratically.",
            "Cartographers unearth a humming obsidian gate beneath a dried salt lake.",
            "Sappers breach the east cistern wall during a blinding sleet storm.",
            "Defenders retreat to the inner keep while medic teams triage the wounded.",
            "A cavalry sortie breaks the siege battery and captures the enemy standard.",
            "Bells ring across the valley as grain wagons roll through the repaired gate.",
        ),
    ),
)

_EVAL_STORY_ARCS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "eval_fleet_mutiny",
        (
            "A quartermaster uncovers forged admiralty seals buried inside the frigate vault.",
            "Covert officers gather at midnight to audit the orbital fleet payrolls.",
            "A nervous ensign leaks the dossier and triggers a starship lockdown.",
            "Mutinous squads seize the docking bridge while the commodore burns the ledgers.",
            "The captain confronts the admiral before the assembled fleet chamber.",
            "A fragile coalition signs a provisional charter over the battered flightdeck.",
        ),
    ),
    (
        "eval_fleet_sting",
        (
            "Covert officers gather at midnight to audit the orbital fleet payrolls.",
            "A quartermaster uncovers forged admiralty seals buried inside the frigate vault.",
            "A deck witness vanishes after warning about a second scheduled assassination.",
            "Masked corsairs ambush the investigator inside a flooded cargo warehouse.",
            "The traitor is cornered on the gantry catwalk with the stolen ledger.",
            "The harbor bulletin publishes the indictments as the investigator closes the file.",
        ),
    ),
    (
        "eval_glacier_delve",
        (
            "Geologists unearth a humming basalt gate beneath a frozen glacier cavern.",
            "The drilling team decodes warning glyphs as their gauges spin erratically.",
            "A sudden rockslide traps the climbers inside a flooded underground sanctum.",
            "An awakened bronze sentinel forces the expedition to abandon their cargo sleds.",
            "The chief engineer overloads the relic core to shatter the guardian shield.",
            "Explorers climb into morning light carrying a single intact calibration shard.",
        ),
    ),
    (
        "eval_glacier_siege",
        (
            "The drilling team decodes warning glyphs as their gauges spin erratically.",
            "Geologists unearth a humming basalt gate beneath a frozen glacier cavern.",
            "Miners breach the north bastion wall during a blinding blizzard storm.",
            "Garrison troops retreat to the inner citadel while field medics triage the wounded.",
            "An armored sortie breaks the siege battery and captures the rival standard.",
            "Sirens ring across the ridge as supply convoys roll through the repaired gate.",
        ),
    ),
)

_DEV_BEAT_TEXTURES = (
    "in tense silence",
    "as rain hammers the roof",
    "before dawn breaks",
    "while alarms echo nearby",
    "under flickering lanterns",
    "as crowds scatter outside",
)

_EVAL_BEAT_TEXTURES = (
    "beneath grey clouds",
    "as footsteps fade downhill",
    "while bells toll afar",
    "across slick flagstones",
    "behind shuttered glass",
    "before the watch changes",
)

_VALID_PILOT_SPLITS = frozenset({"pilot-dev", "pilot-eval"})


def _beat_content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


@dataclass
class TrajectoryRecord:
    story_id: str
    franchise_component_id: str
    beat_e0: np.ndarray  # [T, d_0] float32
    split: str | None = None
    source_id: str = "synthetic"
    license_tier: str = "A_permissive"
    beat_hashes: tuple[str, ...] = ()


def build_synthetic_trajectories(num_stories: int, d_0: int, seed: int) -> list[TrajectoryRecord]:
    rng = random.Random(seed + 303)
    trajectories: list[TrajectoryRecord] = []
    n_eval = max(2, int(round(num_stories * 0.4)))
    n_dev = max(2, num_stories - n_eval)
    n_dev_franchises = max(8, n_dev // 2)
    n_eval_franchises = max(4, n_eval // 2)

    for i in range(n_dev):
        _, phases = _DEV_STORY_ARCS[i % len(_DEV_STORY_ARCS)]
        franchise_id = f"dev_traj_franchise_{i % n_dev_franchises:03d}"
        beat_texts = [
            f"{phase} {_DEV_BEAT_TEXTURES[(i // len(_DEV_STORY_ARCS) + p_idx) % len(_DEV_BEAT_TEXTURES)]}"
            for p_idx, phase in enumerate(phases)
        ]
        vecs = np.stack([hash_ngram_embed(bt, d_0) for bt in beat_texts], axis=0).astype(np.float32)
        trajectories.append(TrajectoryRecord(
            f"dev_story_{i:04d}",
            franchise_id,
            vecs,
            split="pilot-dev",
            source_id="synthetic",
            license_tier="A_permissive",
            beat_hashes=tuple(_beat_content_hash(bt) for bt in beat_texts),
        ))

    for i in range(n_eval):
        _, phases = _EVAL_STORY_ARCS[i % len(_EVAL_STORY_ARCS)]
        franchise_id = f"eval_traj_franchise_{i % n_eval_franchises:03d}"
        beat_texts = [
            f"{phase} {_EVAL_BEAT_TEXTURES[(i // len(_EVAL_STORY_ARCS) + p_idx) % len(_EVAL_BEAT_TEXTURES)]}"
            for p_idx, phase in enumerate(phases)
        ]
        vecs = np.stack([hash_ngram_embed(bt, d_0) for bt in beat_texts], axis=0).astype(np.float32)
        trajectories.append(TrajectoryRecord(
            f"eval_story_{i:04d}",
            franchise_id,
            vecs,
            split="pilot-eval",
            source_id="synthetic",
            license_tier="A_permissive",
            beat_hashes=tuple(_beat_content_hash(bt) for bt in beat_texts),
        ))

    _ = rng  # keep deterministic signature compatibility
    return trajectories


def _validate_explicit_splits(trajectories: list[TrajectoryRecord]) -> tuple[list[TrajectoryRecord], list[TrajectoryRecord]]:
    dev: list[TrajectoryRecord] = []
    ev: list[TrajectoryRecord] = []
    for t in trajectories:
        if t.split not in _VALID_PILOT_SPLITS:
            raise ValueError(
                f"Trajectory {t.story_id!r} has invalid frozen split {t.split!r}; "
                f"expected one of {sorted(_VALID_PILOT_SPLITS)}"
            )
        if t.split == "pilot-dev":
            dev.append(t)
        else:
            ev.append(t)
    overlap = {t.franchise_component_id for t in dev} & {t.franchise_component_id for t in ev}
    if overlap:
        raise ValueError(f"Cross-split franchise_component_id overlap: {sorted(overlap)}")
    return dev, ev


def load_accepted_trajectories(path: Path, d_0: int) -> list[TrajectoryRecord]:
    """Load extracted StoryTrajectoryV1 rows from accepted.jsonl preserving frozen splits (zero leakage)."""
    trajectories: list[TrajectoryRecord] = []
    seen_story_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            has_nested = isinstance(row.get("trajectory"), dict)
            traj_obj = row["trajectory"] if has_nested else row
            beats = traj_obj.get("beats", [])
            if len(beats) < 3:
                continue

            def _resolve_field(name: str, *, required: bool = True) -> str | None:
                env_val = row.get(name)
                nest_val = traj_obj.get(name) if has_nested else None
                if has_nested and env_val is not None and nest_val is not None and env_val != nest_val:
                    raise ValueError(
                        f"Envelope vs nested trajectory {name} mismatch on row {idx}: "
                        f"{env_val!r} != {nest_val!r}"
                    )
                val = env_val if env_val is not None else nest_val
                if val is None:
                    if required:
                        raise ValueError(f"Trajectory row {idx} missing non-empty {name}")
                    return None
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Trajectory row {idx} has empty or invalid {name}: {val!r}")
                return val

            story_id = _resolve_field("story_id", required=True)
            assert story_id is not None
            if story_id in seen_story_ids:
                raise ValueError(f"Duplicate story_id in accepted trajectories: {story_id!r}")
            seen_story_ids.add(story_id)

            franchise_component_id = _resolve_field("franchise_component_id", required=True)
            assert franchise_component_id is not None

            split = _resolve_field("split", required=True)
            if split not in _VALID_PILOT_SPLITS:
                raise ValueError(
                    f"Trajectory {story_id!r} missing or invalid frozen split {split!r}; "
                    f"expected one of {sorted(_VALID_PILOT_SPLITS)}"
                )

            license_tier = _resolve_field("license_tier", required=True)
            if license_tier == "C_quarantine" or license_tier not in V2_TIERS:
                raise ValueError(
                    f"Trajectory {story_id!r} has disallowed license_tier {license_tier!r}; "
                    f"expected one of {list(V2_TIERS)}"
                )

            source_id = _resolve_field("source_id", required=False) or "unknown"
            beat_texts = [b["summary_only"] for b in beats]
            vecs = np.stack([hash_ngram_embed(bt, d_0) for bt in beat_texts], axis=0).astype(np.float32)
            trajectories.append(TrajectoryRecord(
                story_id=story_id,
                franchise_component_id=franchise_component_id,
                beat_e0=vecs,
                split=split,
                source_id=source_id,
                license_tier=license_tier,
                beat_hashes=tuple(_beat_content_hash(bt) for bt in beat_texts),
            ))
    if not trajectories:
        raise ValueError(f"No valid trajectories with >=3 beats found in {path}")
    _validate_explicit_splits(trajectories)
    return trajectories


def _partition_pilot_franchises(
    trajectories: list[TrajectoryRecord],
    seed: int,
) -> tuple[list[TrajectoryRecord], list[TrajectoryRecord]]:
    explicit_flags = [t.split is not None for t in trajectories]
    if any(explicit_flags):
        if not all(explicit_flags):
            raise ValueError("Cannot mix trajectories with and without frozen split labels")
        dev, ev = _validate_explicit_splits(trajectories)
        if not dev or not ev:
            raise ValueError(f"Frozen splits must contain both pilot-dev ({len(dev)}) and pilot-eval ({len(ev)})")
        return dev, ev

    # Random franchise partitioning is strictly reserved for unlabelled synthetic fixtures.
    franchises = sorted({t.franchise_component_id for t in trajectories})
    rng = random.Random(seed + 404)
    rng.shuffle(franchises)
    n_eval = max(4, int(round(len(franchises) * 0.4)))
    eval_set = set(franchises[:n_eval])
    dev = [t for t in trajectories if t.franchise_component_id not in eval_set]
    ev = [t for t in trajectories if t.franchise_component_id in eval_set]
    return dev, ev


def _score_kmdn_against_pool(atoms: Tensor, weights: Tensor, pool: Tensor) -> Tensor:
    """Router-weighted cosine similarity between K-MDN atoms [K, D] and candidate pool [N, D]."""
    # atoms: [K, D], weights: [K], pool: [N, D]
    sims = atoms @ pool.T  # [K, N]
    return (weights.unsqueeze(-1) * sims).sum(dim=0)  # [N]


def _paired_franchise_bootstrap_ci(
    deltas_by_franchise: dict[str, list[float]],
    *,
    num_resamples: int,
    seed: int,
) -> dict[str, float]:
    franchises = sorted(deltas_by_franchise.keys())
    franchise_means = np.asarray([float(np.mean(deltas_by_franchise[f])) for f in franchises], dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(franchise_means)
    samples = np.empty(num_resamples, dtype=np.float64)
    for b in range(num_resamples):
        pick = rng.integers(0, n, size=n)
        samples[b] = float(franchise_means[pick].mean())
    return {
        "mean": float(franchise_means.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
    }


def run_g4_dynamics_smoke(
    model: CharacterSheetJEPAV5,
    trajectories: list[TrajectoryRecord],
    *,
    epochs: int,
    lr: float,
    bootstrap_resamples: int,
    seed: int,
    device: torch.device,
    min_eligible_negatives: int = 50,
) -> dict[str, Any]:
    """Train f_beat + MultimodalBeatPredictor on pilot-dev and run G4 bootstrap eval on untouched pilot-eval."""
    torch.manual_seed(seed + 505)
    dev_trajs, eval_trajs = _partition_pilot_franchises(trajectories, seed)

    dyn_params = list(model.f_beat.parameters()) + list(model.dynamics.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.f_beat.parameters()), "lr": lr * 0.2},
            {"params": list(model.dynamics.parameters()), "lr": lr},
        ],
        weight_decay=1e-4,
    )

    # Group training examples by sequence length for fast batched training
    dev_tensors = [torch.as_tensor(t.beat_e0, device=device) for t in dev_trajs]
    rng = random.Random(seed + 606)

    for _ in range(epochs):
        model.f_beat.train()
        model.dynamics.train()
        order = list(range(len(dev_tensors)))
        rng.shuffle(order)
        # Process mini-batches of same-length stories (fast and exact)
        by_len: dict[int, list[Tensor]] = defaultdict(list)
        for idx in order:
            seq = dev_tensors[idx]
            by_len[len(seq)].append(seq)
        for seq_list in by_len.values():
            for start in range(0, len(seq_list), 16):
                batch = torch.stack(seq_list[start:start + 16], dim=0)  # [B, T, d_0]
                if len(batch) < 2 or batch.size(1) < 3:
                    continue
                optimizer.zero_grad(set_to_none=True)
                raw_beats_seq = model.encode_beat_raw(batch)  # [B, T, 512]
                raw_beats = raw_beats_seq.reshape(-1, raw_beats_seq.size(-1))
                beats = F.normalize(raw_beats_seq, dim=-1)

                e_losses: list[Tensor] = []
                nce_losses: list[Tensor] = []
                all_cands = beats.reshape(-1, beats.size(-1)).detach()
                flat_e0 = batch.reshape(-1, batch.size(-1))
                # Train across all prefix cutoffs t >= 1 -> t+1
                for t in range(1, batch.size(1) - 1):
                    prefix = beats[:, :t + 1]
                    target = beats[:, t + 1]
                    atoms, weights = model.dynamics(prefix)
                    e_losses.append(energy_score_loss(atoms, weights, target.detach()))
                    # Cross-story + within-story InfoNCE, masking only near-identical duplicate targets
                    pred_dir = F.normalize((atoms * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
                    logits = pred_dir @ all_cands.T / 0.1
                    target_cols = torch.arange(batch.size(0), device=device) * batch.size(1) + (t + 1)
                    dup_mask = (batch[:, t + 1] @ flat_e0.T) > 0.85
                    dup_mask[torch.arange(batch.size(0), device=device), target_cols] = False
                    logits = logits.masked_fill(dup_mask, -1e4)
                    nce_losses.append(F.cross_entropy(logits, target_cols))

                # TC-SIGReg applied to raw pre-norm beat residuals matching unit Gaussian target.
                tc_loss = tc_sigreg_loss(raw_beats_seq, window_size=min(4, batch.size(1)))
                pr_loss = polar_reg_loss(raw_beats)
                loss = (
                    torch.stack(e_losses).mean()
                    + 0.5 * torch.stack(nce_losses).mean()
                    + 0.01 * tc_loss
                    + 0.0005 * pr_loss
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dyn_params, 2.0)
                optimizer.step()

    # Evaluate on untouched pilot-eval with per-query same-source deduplicated candidate pools
    model.f_beat.eval()
    model.dynamics.eval()
    with torch.no_grad():
        eval_encoded: list[tuple[TrajectoryRecord, Tensor, tuple[str, ...]]] = []
        by_source: dict[str, list[tuple[int, int, str, Tensor]]] = defaultdict(list)
        total_eval_beats = 0
        for s_idx, traj in enumerate(eval_trajs):
            z = model.encode_beat(torch.as_tensor(traj.beat_e0, device=device))
            hashes = (
                traj.beat_hashes
                if len(traj.beat_hashes) == len(z)
                else tuple(hashlib.sha256(row.tobytes()).hexdigest() for row in traj.beat_e0)
            )
            eval_encoded.append((traj, z, hashes))
            for b_idx in range(len(z)):
                by_source[traj.source_id].append((s_idx, b_idx, hashes[b_idx], z[b_idx]))
            total_eval_beats += len(z)

        shuf_rng = random.Random(seed + 707)
        r10_model_list: list[float] = []
        r10_static_list: list[float] = []
        r10_shuf_list: list[float] = []
        delta_static_by_fr: dict[str, list[float]] = defaultdict(list)
        delta_shuf_by_fr: dict[str, list[float]] = defaultdict(list)
        skipped_queries = 0
        min_observed_negatives: int | None = None

        for s_idx, (traj, z, hashes) in enumerate(eval_encoded):
            seq_len = len(z)
            source_candidates = by_source[traj.source_id]
            for t in range(1, seq_len - 1):
                target_vec = z[t + 1]
                target_hash = hashes[t + 1]
                excluded_hashes = set(hashes[:t + 1]) | {target_hash}

                seen_neg_hashes: set[str] = set()
                neg_vecs: list[Tensor] = []
                for cand_s, cand_b, cand_hash, cand_vec in source_candidates:
                    if cand_s == s_idx and cand_b <= t + 1:
                        continue
                    if cand_hash in excluded_hashes or cand_hash in seen_neg_hashes:
                        continue
                    seen_neg_hashes.add(cand_hash)
                    neg_vecs.append(cand_vec)

                n_eligible_negatives = len(neg_vecs)
                min_observed_negatives = (
                    n_eligible_negatives
                    if min_observed_negatives is None
                    else min(min_observed_negatives, n_eligible_negatives)
                )
                if n_eligible_negatives < min_eligible_negatives:
                    skipped_queries += 1
                    continue

                query_pool = torch.stack([target_vec, *neg_vecs], dim=0)
                prefix = z[:t + 1].unsqueeze(0)
                atoms, weights = model.dynamics(prefix)
                scores_model = _score_kmdn_against_pool(atoms[0], weights[0], query_pool)
                scores_static = z[t] @ query_pool.T

                # Shuffled-order control: deterministic non-identity permutation of prefix
                perm = list(range(t + 1))
                shuf_rng.shuffle(perm)
                if perm == list(range(t + 1)):
                    perm = list(reversed(perm))
                shuf_prefix = z[perm].unsqueeze(0)
                s_atoms, s_weights = model.dynamics(shuf_prefix)
                scores_shuf = _score_kmdn_against_pool(s_atoms[0], s_weights[0], query_pool)

                def _recall_at_10(scores: Tensor) -> float:
                    topk = scores.topk(min(10, len(scores))).indices.cpu().tolist()
                    return 1.0 if 0 in topk else 0.0

                r_mod = _recall_at_10(scores_model)
                r_sta = _recall_at_10(scores_static)
                r_shu = _recall_at_10(scores_shuf)
                r10_model_list.append(r_mod)
                r10_static_list.append(r_sta)
                r10_shuf_list.append(r_shu)
                delta_static_by_fr[traj.franchise_component_id].append(r_mod - r_sta)
                delta_shuf_by_fr[traj.franchise_component_id].append(r_mod - r_shu)

    if r10_model_list:
        ci_static = _paired_franchise_bootstrap_ci(
            delta_static_by_fr, num_resamples=bootstrap_resamples, seed=seed + 808
        )
        ci_shuf = _paired_franchise_bootstrap_ci(
            delta_shuf_by_fr, num_resamples=bootstrap_resamples, seed=seed + 909
        )
        r10_forecast = float(np.mean(r10_model_list))
        r10_static = float(np.mean(r10_static_list))
        r10_shuf = float(np.mean(r10_shuf_list))
    else:
        ci_static = {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        ci_shuf = {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
        r10_forecast = 0.0
        r10_static = 0.0
        r10_shuf = 0.0

    sufficient_negatives = (skipped_queries == 0) and (len(r10_model_list) > 0)
    beats_static = sufficient_negatives and (ci_static["ci95_low"] > 0.0)
    beats_shuffled = sufficient_negatives and (ci_shuf["ci95_low"] > 0.0)
    smoke_passed = sufficient_negatives and beats_static and beats_shuffled
    return {
        "pilot_dev_stories": len(dev_trajs),
        "pilot_eval_stories": len(eval_trajs),
        "pilot_eval_franchises": len(delta_static_by_fr),
        "pilot_eval_queries": len(r10_model_list),
        "skipped_queries": skipped_queries,
        "min_eligible_negatives": min_eligible_negatives,
        "min_observed_eligible_negatives": min_observed_negatives or 0,
        "candidate_pool_size": int(total_eval_beats),
        "pool_scope": "same_source_deduplicated",
        "r_at_10_forecast": r10_forecast,
        "r_at_10_static_zt_nn": r10_static,
        "r_at_10_shuffled_order": r10_shuf,
        "delta_vs_static_zt_nn": ci_static,
        "delta_vs_shuffled_order": ci_shuf,
        "beats_static_ci_gt_0": beats_static,
        "beats_shuffled_ci_gt_0": beats_shuffled,
        "g4_smoke_diagnostic": {
            "passed": smoke_passed,
            "is_promotion_gate": False,
            "note": "Smoke diagnostic only on same-source deduplicated negatives; not a formal G4 promotion gate.",
        },
    }


# ---------------------------------------------------------------------------
# Report writer (plain-English README.md)
# ---------------------------------------------------------------------------

def write_readme(summary: dict[str, Any], out_dir: Path) -> None:
    leak = summary["setting_leakage_probe"]
    swap = summary["counterfactual_slot_swap"]
    ckpt = summary["checkpoint_v2_roundtrip"]
    g4 = summary["g4_dynamics_smoke"]
    v5_tr = summary["v5_training"]
    flat_tr = summary["flat512_training"]

    per_src_lines = "\n".join(
        f"  - `{src}`: `{val:.4f}`"
        for src, val in sorted(v5_tr["best_val_loss_by_source"].items())
    )
    text = f"""# Phase 2 `v5` Slot-JEPA End-to-End Prototype Report

- **Mode:** `{summary['mode']}` (synthetic character-sheet fixtures; not a real manifest benchmark).

This report summarizes a deterministic end-to-end plumbing check exercising the Phase 2 `v5`
factorized 6-axis character architecture, asymmetric diagnostic probes, G4 prefix-only beat
dynamics evaluator, and `schema_version=2` checkpoint round-trip.

## 1. Training, Parameter Counts & Macro Source-Stratified Early Stopping

- **Active trainable parameters:**
  - `CharacterSheetJEPAV5` (slot-only: `f_axis` + `W_in` + `W_out` + `slot_emb` + `mask_tokens` + `predictor`): `{v5_tr['trainable_params_slot_only']:,}`
  - `CharacterSheetJEPAV5` (dynamics: `f_beat` + `dynamics`): `{v5_tr['trainable_params_dynamics']:,}`
  - `CharacterSheetJEPAV5` (total trainable): `{v5_tr['trainable_params_total']:,}`
  - `Flat512Baseline` (total trainable): `{flat_tr['trainable_params']:,}`
- **Early-stopping rule:** Unweighted macro mean of held-out `P_slot` validation loss across all
  sources (never sample-count-weighted aggregate loss, preventing large sources from masking
  regressions on smaller sources).
- **Best epoch:** `{v5_tr['best_epoch']}` / `{v5_tr['epochs_run']}` (macro val loss: `{v5_tr['best_macro_val_loss']:.4f}`).
- **Per-source validation loss at best epoch:**
{per_src_lines}

## 2. Franchise / Setting Leakage Linear Probe (Asymmetric Diagnostic)

**Diagnostic note (`{leak['probe_type']}`):** {leak['probe_note']}

Measures how easily a frozen-feature linear classifier can guess a character's `setting_genre`
from their core psychology and decision-policy representation alone. **Lower is better** (closer
to chance = `{leak['chance_accuracy']:.2%}` means setting identity is not leaking into core
personality).

- **`v5` `(u_psych, u_policy)` probe accuracy:** `{leak['v5_core_setting_probe_acc']:.2%}`
- **Pooled `Flat512Baseline` probe accuracy:** `{leak['flat512_setting_probe_acc']:.2%}`
- **Leakage delta vs. pooled `Flat512Baseline`:** `{leak['leakage_reduction_vs_flat']:+.2%}`

## 3. Counterfactual Slot-Swap Intervention Consistency

Swaps each held-out character into a different `setting_genre`, predicts a new
`socioeconomic_background` vector `u_hat_bg` in `R^128`, and retrieves concepts from the
`socioeconomic_background` bank using exact CSLS.

- **Core preservation (`cos(u_psych_after, u_psych_before)`):** `{swap['core_preservation']:.6f}`
  (exact `1.0` confirms independent Stage-1 encoders prevent setting edits from perturbing core psychology).
- **Decision-policy preservation:** `{swap['policy_preservation']:.6f}`
- **Target-setting acceptance (CSLS top-1 in target setting):** `{swap['target_setting_acceptance']:.2%}`
  (up from `{swap['pre_swap_target_setting_rate']:.2%}` before the swap; top-5 purity: `{swap['target_setting_top5_purity']:.2%}`).

## 4. Multimodal Beat Dynamics (`f_Delta_forecast`) G4 Smoke Check

Trains `f_beat` + `MultimodalBeatPredictor` (K-MDN Energy Score + TC-SIGReg on raw pre-norm beat
residuals) on `pilot-dev` stories and evaluates prefix-only next-beat retrieval (`R@10`) on
untouched `pilot-eval` franchises (candidate pool size `{g4['candidate_pool_size']}`,
`{g4['pilot_eval_queries']}` evaluated queries, `{g4['skipped_queries']}` skipped for
`< {g4['min_eligible_negatives']}` eligible negatives, across `{g4['pilot_eval_franchises']}` franchises).

- **`f_Delta_forecast` R@10:** `{g4['r_at_10_forecast']:.2%}`
- **Static `z_t` NN control R@10:** `{g4['r_at_10_static_zt_nn']:.2%}`
  — paired franchise-bootstrap 95% CI of delta:
  `{g4['delta_vs_static_zt_nn']['mean']:+.4f}` (`[{g4['delta_vs_static_zt_nn']['ci95_low']:+.4f}, {g4['delta_vs_static_zt_nn']['ci95_high']:+.4f}]`)
- **Shuffled-order control R@10:** `{g4['r_at_10_shuffled_order']:.2%}`
  — paired franchise-bootstrap 95% CI of delta:
  `{g4['delta_vs_shuffled_order']['mean']:+.4f}` (`[{g4['delta_vs_shuffled_order']['ci95_low']:+.4f}, {g4['delta_vs_shuffled_order']['ci95_high']:+.4f}]`)
- **G4 smoke diagnostic passed (not a formal promotion gate; sufficient deduplicated same-source negatives + both 95% CI lower bounds > 0):** `{g4['g4_smoke_diagnostic']['passed']}`

## 5. Checkpoint `schema_version=2` Round-Trip (Post-G4)

Persists `stage0_vectors.npy` and saves `best_v5.pt` **after** G4 dynamics training finishes so
the checkpoint contains the exact evaluated `f_beat` and `dynamics` weights, then reloads
`best_v5.pt` into a fresh `CharacterSheetJEPAV5`, validates metadata + tensor shapes with
`validate_jepa_v2_metadata(...)`, and verifies the on-disk `stage0_vectors.npy` SHA-256 identity.

- **Checkpoint path:** `{ckpt['checkpoint_path']}`
- **Stage-0 vectors path:** `{ckpt['stage0_vectors_path']}` (`sha256={ckpt['stage0_vectors_sha256'][:16]}...`)
- **Schema version:** `{ckpt['schema_version']}`
- **Saved after G4 dynamics:** `{ckpt['saved_after_g4_dynamics']}`
- **Metadata & fresh-model reload passed:** `{ckpt['metadata_validation_passed'] and ckpt['fresh_model_reload_passed']}`
- **Stage-0 SHA-256 verified:** `{ckpt['stage0_vectors_identity_verified']}`
"""
    (out_dir / "README.md").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Main orchestrator & CLI
# ---------------------------------------------------------------------------

def run_prototype(
    *,
    out_dir: Path,
    d_0: int = 64,
    num_characters: int = 160,
    num_trajectories: int = 48,
    epochs: int = 10,
    dynamics_epochs: int = 20,
    batch_size: int = 16,
    lr: float = 5e-4,
    dynamics_lr: float = 3e-3,
    ortho_weight: float = 0.05,
    polar_weight: float = 0.005,
    ema_decay: float = 0.996,
    patience: int = 6,
    bootstrap_resamples: int = 500,
    min_eligible_negatives: int = 50,
    seed: int = 42,
    device_name: str = "cpu",
    trajectories_path: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)

    ds = build_synthetic_sheet_dataset(num_characters, d_0, seed)

    v5_model, v5_train_info = train_v5_slot_jepa(
        ds,
        d_0=d_0,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        ortho_weight=ortho_weight,
        polar_weight=polar_weight,
        ema_decay=ema_decay,
        patience=patience,
        seed=seed,
        device=device,
    )
    flat_model, flat_train_info = train_flat_baseline(
        ds,
        d_0=d_0,
        epochs=v5_train_info["epochs_run"],
        batch_size=batch_size,
        lr=lr,
        ema_decay=ema_decay,
        seed=seed,
        device=device,
    )

    leakage_metrics, swap_metrics = evaluate_disentanglement_and_swap(v5_model, flat_model, ds, device)

    # 3. G4 Multimodal Beat Dynamics smoke check (before final checkpoint save so f_beat & dynamics are captured)
    if trajectories_path is not None:
        mode = "mixed_real_trajectories"
        trajs = load_accepted_trajectories(trajectories_path, d_0)
        trajectory_sha256: str | None = hashlib.sha256(trajectories_path.read_bytes()).hexdigest()
        trajectory_sources = sorted({t.source_id for t in trajs})
        tiers = sorted({r.sheet.license_tier for r in ds.records} | {t.license_tier for t in trajs})
    else:
        mode = "synthetic_plumbing_check"
        trajs = build_synthetic_trajectories(num_trajectories, d_0, seed)
        trajectory_sha256 = None
        trajectory_sources = ["synthetic"]
        tiers = sorted({r.sheet.license_tier for r in ds.records})

    g4_metrics = run_g4_dynamics_smoke(
        v5_model,
        trajs,
        epochs=dynamics_epochs,
        lr=dynamics_lr,
        bootstrap_resamples=bootstrap_resamples,
        seed=seed,
        device=device,
        min_eligible_negatives=min_eligible_negatives,
    )

    # 4. Checkpoint schema_version=2 round-trip (persists stage0_vectors.npy + post-G4 best_v5.pt)
    flat_stage0 = ds.e0.reshape(-1, d_0).astype(np.float16)
    cache_path = out_dir / "stage0_vectors.npy"
    np.save(cache_path, flat_stage0)
    concept_banks_meta = {
        "socioeconomic_background": {
            "count": len(ds.concept_bank_ids),
            "sample_ids": ds.concept_bank_ids[:4],
        }
    }
    metadata_v2 = inference_metadata_v2(
        v5_model,
        SLOT_NAMES,
        concept_banks_meta,
        flat_stage0,
        cache_path,
        license_tiers=tiers,
        manifest_sha256=ds.manifest_sha256,
        modality_schema=("text",),
    )
    if trajectories_path is not None:
        metadata_v2["trajectory_sources"] = trajectory_sources
        metadata_v2["trajectory_sha256"] = trajectory_sha256
    ckpt_path = out_dir / "best_v5.pt"
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in v5_model.state_dict().items()},
            "inference_metadata": metadata_v2,
            "macro_val_loss": v5_train_info["best_macro_val_loss"],
        },
        ckpt_path,
    )
    reloaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    reloaded_meta = reloaded["inference_metadata"]
    validate_jepa_v2_metadata(reloaded_meta, reloaded["state_dict"])
    reloaded_model = CharacterSheetJEPAV5(
        d_0=reloaded_meta["vector_identity"]["shape"][1],
        slot_names=tuple(reloaded_meta["slot_names"]),
    )
    reloaded_model.load_state_dict(reloaded["state_dict"])

    reloaded_stage0 = np.load(cache_path)
    reloaded_sha256 = hashlib.sha256(np.ascontiguousarray(reloaded_stage0)).hexdigest()
    expected_identity = reloaded_meta["vector_identity"]
    if (
        list(reloaded_stage0.shape) != expected_identity["shape"]
        or str(reloaded_stage0.dtype) != expected_identity["dtype"]
        or reloaded_sha256 != expected_identity["sha256"]
    ):
        raise ValueError("Reloaded stage0_vectors.npy identity mismatch")

    ckpt_metrics = {
        "checkpoint_path": str(ckpt_path),
        "stage0_vectors_path": str(cache_path),
        "stage0_vectors_sha256": reloaded_sha256,
        "stage0_vectors_identity_verified": True,
        "schema_version": reloaded_meta["schema_version"],
        "metadata_validation_passed": True,
        "fresh_model_reload_passed": True,
        "saved_after_g4_dynamics": True,
        "vector_identity_shape": expected_identity["shape"],
        "license_tiers": reloaded_meta["license_tiers"],
    }

    summary: dict[str, Any] = {
        "mode": mode,
        "trajectory_sources": trajectory_sources,
        "trajectory_sha256": trajectory_sha256,
        "config": {
            "mode": mode,
            "d_0": d_0,
            "num_characters": len(ds.records),
            "num_trajectories": len(trajs),
            "epochs": epochs,
            "dynamics_epochs": dynamics_epochs,
            "min_eligible_negatives": min_eligible_negatives,
            "seed": seed,
            "device": str(device),
            "sources": sorted(set(ds.sources)),
            "trajectory_sources": trajectory_sources,
            "trajectory_sha256": trajectory_sha256,
        },
        "v5_training": v5_train_info,
        "flat512_training": flat_train_info,
        "setting_leakage_probe": leakage_metrics,
        "counterfactual_slot_swap": swap_metrics,
        "checkpoint_v2_roundtrip": ckpt_metrics,
        "g4_dynamics_smoke": g4_metrics,
    }
    (out_dir / "prototype_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_readme(summary, out_dir)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 2 v5 Slot-JEPA synthetic plumbing check and G4 smoke evaluator."
    )
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoint and reports.")
    parser.add_argument("--d0", type=int, default=64, help="Stage-0 embedding dimension (64 for fast CPU, 2560 for Qwen3).")
    parser.add_argument("--num-characters", type=int, default=160, help="Number of synthetic characters.")
    parser.add_argument("--num-trajectories", type=int, default=48, help="Number of synthetic trajectories for G4.")
    parser.add_argument("--epochs", type=int, default=10, help="Max epochs for v5 and Flat 512d training.")
    parser.add_argument("--dynamics-epochs", type=int, default=20, help="Epochs for G4 beat dynamics training.")
    parser.add_argument("--batch-size", type=int, default=16, help="Training batch size.")
    parser.add_argument("--lr", type=float, default=5e-4, help="Learning rate for v5 and Flat 512d.")
    parser.add_argument("--dynamics-lr", type=float, default=3e-3, help="Learning rate for G4 beat dynamics.")
    parser.add_argument("--ortho-weight", type=float, default=0.05, help="Ablation A orthogonality penalty weight.")
    parser.add_argument("--polar-weight", type=float, default=0.005, help="PolarReg weight on raw projections.")
    parser.add_argument("--ema-decay", type=float, default=0.996, help="EMA target decay.")
    parser.add_argument("--patience", type=int, default=6, help="Macro early-stopping patience.")
    parser.add_argument("--bootstrap-resamples", type=int, default=500, help="Franchise bootstrap resamples for G4.")
    parser.add_argument("--min-eligible-negatives", type=int, default=50, help="Min eligible negatives per G4 query.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--device", type=str, default="cpu", help="Torch device (cpu or cuda).")
    parser.add_argument("--trajectories", type=Path, default=None, help="Optional extracted accepted.jsonl trajectories.")
    args = parser.parse_args(argv)

    summary = run_prototype(
        out_dir=args.out_dir,
        d_0=args.d0,
        num_characters=args.num_characters,
        num_trajectories=args.num_trajectories,
        epochs=args.epochs,
        dynamics_epochs=args.dynamics_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dynamics_lr=args.dynamics_lr,
        ortho_weight=args.ortho_weight,
        polar_weight=args.polar_weight,
        ema_decay=args.ema_decay,
        patience=args.patience,
        bootstrap_resamples=args.bootstrap_resamples,
        min_eligible_negatives=args.min_eligible_negatives,
        seed=args.seed,
        device_name=args.device,
        trajectories_path=args.trajectories,
    )
    print(json.dumps({
        "mode": summary["mode"],
        "v5_leakage_acc": round(summary["setting_leakage_probe"]["v5_core_setting_probe_acc"], 4),
        "flat_leakage_acc": round(summary["setting_leakage_probe"]["flat512_setting_probe_acc"], 4),
        "core_preservation": round(summary["counterfactual_slot_swap"]["core_preservation"], 6),
        "target_setting_acceptance": round(summary["counterfactual_slot_swap"]["target_setting_acceptance"], 4),
        "ckpt_v2_valid": summary["checkpoint_v2_roundtrip"]["metadata_validation_passed"],
        "g4_r10_forecast": round(summary["g4_dynamics_smoke"]["r_at_10_forecast"], 4),
        "g4_r10_static": round(summary["g4_dynamics_smoke"]["r_at_10_static_zt_nn"], 4),
        "g4_r10_shuffled": round(summary["g4_dynamics_smoke"]["r_at_10_shuffled_order"], 4),
        "g4_gate_passed": summary["g4_dynamics_smoke"]["g4_gate_passed"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
