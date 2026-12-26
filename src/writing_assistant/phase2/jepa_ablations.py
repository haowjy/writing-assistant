"""Wave 2 Lane 2: Head-to-head JEPA ablation harness.

Compares four parameter-matched / compute-matched architectures under Core 1's v4
audit guardrails (macro / source-stratified early stopping + zero unconstrained
per-ID residual tables):

1. ``v5_slots_11``: Full 11-slot CharacterSheetV5 (6 core + 5 extended slots).
2. ``v5_slots_6``: 6 core slots only (CORE_SLOT_NAMES).
3. ``lrc_2stream``: Minimal 2-stream functional split (LRC-JEPA style,
   arXiv:2609.34375): ``character_core`` (R^256) + ``world_context`` (R^256) +
   unlabeled ``free_residual`` (R^128).
4. ``flat_512_tclewm``: Unstructured flat R^512 JEPA + TC-LeWM temporal residual
   with post-hoc linear steering directions fitted strictly on ``dev``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Literal, get_args

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .character_sheet import (
    ALL_SLOT_NAMES,
    CORE_SLOT_NAMES,
    EXTENDED_SLOT_NAMES,
    AxisPayload,
    CharacterRecordBundle,
    CharacterSheetV5,
    ConflictingWant,
    SheetTier,
    SlotName,
    serialize_model_input,
    stage0_texts,
)
from .lineage import (
    DATASET_LINEAGE_REGISTRY,
    BuildTrack,
    DOUBAO,
    EligibleLicenseTier,
    LineageViolationError,
)
from .slot_jepa_v5 import (
    CharacterSheetJEPAV5,
    MultimodalBeatPredictor,
    _Projector,
    energy_score_loss,
    orthogonality_penalty,
    polar_reg_loss,
    setting_leakage_probe,
    slot_infonce_loss,
    tc_sigreg_loss,
)

VariantName = Literal["v5_slots_11", "v5_slots_6", "lrc_2stream", "flat_512_tclewm"]
VARIANT_NAMES: tuple[VariantName, ...] = get_args(VariantName)

WORLD_SLOT_NAMES: tuple[SlotName, ...] = (
    "setting_genre",
    "socioeconomic_background",
    "cultural_tradition_era",
)
NON_WORLD_CORE_SLOTS: tuple[SlotName, ...] = tuple(
    s for s in CORE_SLOT_NAMES if s not in WORLD_SLOT_NAMES
)
_WORLD_CORE_SLOTS: tuple[SlotName, ...] = tuple(
    s for s in CORE_SLOT_NAMES if s in WORLD_SLOT_NAMES
)
_ELIGIBLE_TIERS: frozenset[str] = frozenset(get_args(EligibleLicenseTier))
_TRAJECTORY_SPLIT_MAP: dict[str, Literal["dev", "eval"]] = {
    "train": "dev",
    "pilot-dev": "dev",
    "dev": "dev",
    "loop-dev": "eval",
    "audit-dev": "eval",
    "pilot-eval": "eval",
    "eval": "eval",
}
_PILOT_SPLITS: frozenset[str] = frozenset({"pilot-dev", "pilot-eval"})
_MANIFEST_CANONICAL_SPLITS: frozenset[str] = frozenset({"train", "loop-dev", "audit-dev", "test"})
_VALID_SPLITS: frozenset[str] = frozenset(_TRAJECTORY_SPLIT_MAP.keys())
_TOKEN_RE = re.compile(r"[a-z0-9]+|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
LOGGER = logging.getLogger(__name__)
CHECKPOINT_SCHEMA_VERSION = "v3.2"


def is_real_semantic_embedder(embedder_spec: str) -> bool:
    """Return True ONLY for explicit HuggingFace/SentenceTransformer embedder specs ('hf:<model_id>')."""
    spec = embedder_spec.strip()
    return spec.startswith("hf:") and bool(spec[3:].strip())

_SOURCE_ID_ALIASES: dict[str, str] = {
    "wikiplots": "en/wikiplots",
    "moviesum": "en/moviesum",
    "jawiki": "ja/jawiki-fiction-2025-06",
    "ja/jawiki": "ja/jawiki-fiction-2025-06",
    "namuwiki": "ko/namuwiki-20210301",
    "webnovelbench": "zh/webnovelbench",
    "tvtropes": "en/tvtropes-june2012",
    "en/tvtropes": "en/tvtropes-june2012",
    "lifechoice": "en/lifechoice",
    "arcane": "en/arcane",
    "charactereval": "zh/charactereval",
    "moegirlpedia": "zh/moegirlpedia-raw-2026-12",
    "pixiv": "ja/pixiv-dic-202506",
    "pixiv-dic": "ja/pixiv-dic-202506",
    "pixiv-dic-202506": "ja/pixiv-dic-202506",
    "50-chinese-novel-characters": "zh/50-chinese-novel-characters",
}


def canonicalize_source_id(raw_source: str) -> str:
    """Canonicalize extractor short aliases to DATASET_LINEAGE_REGISTRY keys."""
    cleaned = raw_source.strip()
    return _SOURCE_ID_ALIASES.get(cleaned, cleaned)


# ---------------------------------------------------------------------------
# Deterministic Stage-0 hash/n-gram embedder (zero external weights)
# ---------------------------------------------------------------------------


def hash_ngram_embed(text: str, d_0: int) -> np.ndarray:
    """Deterministically embed text into L2-normalized R^{d_0} via signed n-gram hashing."""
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
        idx = int.from_bytes(digest[:4], "little") % d_0
        sign = 1.0 if (digest[4] & 1) else -1.0
        vec[idx] += sign * weight
        idx2 = int.from_bytes(digest[4:8], "little") % d_0
        sign2 = 1.0 if (digest[4] & 2) else -1.0
        vec[idx2] += 0.5 * sign2 * weight

    norm = float(np.linalg.norm(vec))
    if norm > 1e-8:
        vec /= norm
    return vec


def _beat_content_hash(text: str) -> str:
    return hashlib.sha256(" ".join(text.lower().split()).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Guardrail helpers: zero per-ID residual tables + macro early stopping
# ---------------------------------------------------------------------------


def has_per_id_residual_table(model: nn.Module) -> bool:
    """Return True if the model contains any unconstrained nn.Embedding lookup table."""
    return any(isinstance(module, nn.Embedding) for module in model.modules())


def compute_macro_source_metric(
    per_example_scores: Sequence[float] | np.ndarray,
    sources: Sequence[str],
) -> tuple[float, dict[str, float]]:
    """Unweighted macro mean across sources so dominant sources cannot dominate selection."""
    if len(per_example_scores) != len(sources):
        raise ValueError(
            f"Length mismatch: {len(per_example_scores)} scores vs {len(sources)} sources"
        )
    grouped: dict[str, list[float]] = defaultdict(list)
    for score, src in zip(per_example_scores, sources, strict=True):
        grouped[src].append(float(score))
    per_source = {src: float(np.mean(vals)) for src, vals in sorted(grouped.items())}
    macro = float(np.mean(list(per_source.values()))) if per_source else float("inf")
    return macro, per_source


class MacroEarlyStopper:
    """Source-stratified macro early stopping (minimizing unweighted mean loss across sources)."""

    def __init__(self, patience: int = 4, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_macro: float = float("inf")
        self.best_epoch: int = 0
        self.best_per_source: dict[str, float] = {}
        self.best_state: dict[str, Tensor] | None = None
        self.stale_epochs: int = 0
        self.history: list[dict[str, Any]] = []

    def step(
        self,
        epoch: int,
        per_source_scores: dict[str, float],
        model: nn.Module,
        *,
        train_loss: float = 0.0,
    ) -> tuple[bool, bool]:
        """Record one epoch's per-source validation scores; returns (improved, should_stop)."""
        if not per_source_scores:
            raise ValueError("per_source_scores must be non-empty")
        macro = float(np.mean(list(per_source_scores.values())))
        self.history.append({
            "epoch": epoch,
            "train_loss": float(train_loss),
            "macro_val_loss": macro,
            "val_loss_by_source": dict(sorted(per_source_scores.items())),
        })
        if macro < self.best_macro - self.min_delta:
            self.best_macro = macro
            self.best_epoch = epoch
            self.best_per_source = dict(sorted(per_source_scores.items()))
            self.best_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }
            self.stale_epochs = 0
            return True, False
        self.stale_epochs += 1
        return False, self.stale_epochs >= self.patience


# ---------------------------------------------------------------------------
# Shared ablation model interface and 4 parameter-matched variants
# ---------------------------------------------------------------------------


def _pool_masked(x: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return x.mean(dim=1)
    weights = mask.float().unsqueeze(-1)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _split_world_non_world_indices(slot_names: tuple[SlotName, ...]) -> tuple[list[int], list[int]]:
    world_idx = [i for i, s in enumerate(slot_names) if s in WORLD_SLOT_NAMES]
    non_world_idx = [i for i, s in enumerate(slot_names) if s not in WORLD_SLOT_NAMES]
    return world_idx, non_world_idx


class JEPAAblationModel(nn.Module):
    """Common interface for all 4 Wave 2 JEPA ablation variants."""

    variant_name: VariantName

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def parameter_breakdown(self) -> dict[str, int]:
        dyn_modules = self._dynamics_modules()
        dyn_ids = {id(p) for m in dyn_modules for p in m.parameters() if p.requires_grad}
        total = self.parameter_count()
        dynamics = sum(
            p.numel() for m in dyn_modules for p in m.parameters() if p.requires_grad
        )
        encoder = sum(
            p.numel() for p in self.parameters() if p.requires_grad and id(p) not in dyn_ids
        )
        return {
            "parameter_count": total,
            "slot_or_encoder_params": encoder,
            "dynamics_params": dynamics,
        }

    def _dynamics_modules(self) -> tuple[nn.Module, ...]:
        raise NotImplementedError

    def encode(self, e0: Tensor, valid_mask: Tensor | None = None) -> dict[str, Tensor]:
        raise NotImplementedError

    def encode_beat_raw(self, beat_e0: Tensor) -> Tensor:
        raise NotImplementedError

    def encode_beat(self, beat_e0: Tensor) -> Tensor:
        return F.normalize(self.encode_beat_raw(beat_e0), dim=-1)

    def predict_next_beat(
        self, prefix_e0: Tensor, control: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        beats = self.encode_beat(prefix_e0)
        return self.predict_next_beat_from_latents(beats, control=control)

    def predict_next_beat_from_latents(
        self, prefix_z: Tensor, control: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        raise NotImplementedError

    def swap_axis(
        self,
        e0: Tensor,
        target_axis_e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        axis: str = "setting_genre",
        steering_direction: Tensor | None = None,
    ) -> dict[str, Tensor]:
        raise NotImplementedError

    def representation_step_loss(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        polar_weight: float = 0.005,
        ortho_weight: float = 0.05,
        temperature: float = 0.1,
    ) -> Tensor:
        raise NotImplementedError

    def eval_representation_loss_per_example(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        temperature: float = 0.1,
    ) -> Tensor:
        raise NotImplementedError

    def eval_representation_loss(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        temperature: float = 0.1,
    ) -> Tensor:
        return self.eval_representation_loss_per_example(
            e0, masked, valid_mask, temperature=temperature
        ).mean()

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        raise NotImplementedError


class _SlotJEPAVariantBase(JEPAAblationModel):
    """Wraps production CharacterSheetJEPAV5 for 11-slot or 6-slot ablations."""

    def __init__(
        self,
        d_0: int,
        slot_names: tuple[SlotName, ...],
        *,
        axis_hidden: int = 512,
    ) -> None:
        super().__init__()
        self.slot_names = slot_names
        self.model = CharacterSheetJEPAV5(
            d_0=d_0, slot_names=slot_names, axis_hidden=axis_hidden
        )
        self._slot_indices_in_all = [ALL_SLOT_NAMES.index(s) for s in slot_names]
        self._world_idx, self._non_world_idx = _split_world_non_world_indices(slot_names)
        self._core_idx = [slot_names.index("psychology"), slot_names.index("decision_policy")]
        self._setting_idx = slot_names.index("setting_genre")
        self._bg_idx = slot_names.index("socioeconomic_background")

    def _slice_inputs(
        self, e0: Tensor, valid_mask: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        if e0.size(1) == len(ALL_SLOT_NAMES) and len(self.slot_names) != len(ALL_SLOT_NAMES):
            e0 = e0[:, self._slot_indices_in_all]
            if valid_mask is not None and valid_mask.size(1) == len(ALL_SLOT_NAMES):
                valid_mask = valid_mask[:, self._slot_indices_in_all]
        if valid_mask is None:
            valid_mask = torch.ones(e0.shape[:2], device=e0.device, dtype=torch.bool)
        return e0, valid_mask

    def _dynamics_modules(self) -> tuple[nn.Module, ...]:
        return (self.model.f_beat, self.model.dynamics)

    def encode(self, e0: Tensor, valid_mask: Tensor | None = None) -> dict[str, Tensor]:
        x, v = self._slice_inputs(e0, valid_mask)
        u = self.model.encode_axes(x, v).masked_fill(~v.unsqueeze(-1), 0)
        world = F.normalize(u[:, self._world_idx].flatten(1), dim=-1)
        non_world = F.normalize(u[:, self._non_world_idx].flatten(1), dim=-1)
        full = F.normalize(u.flatten(1), dim=-1)
        return {
            "full": full,
            "world": world,
            "non_world": non_world,
            "core": u[:, self._core_idx].flatten(1),
            "slots": u,
        }

    def encode_beat_raw(self, beat_e0: Tensor) -> Tensor:
        return self.model.encode_beat_raw(beat_e0)

    def predict_next_beat_from_latents(
        self, prefix_z: Tensor, control: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        return self.model.dynamics(prefix_z, control=control)

    def swap_axis(
        self,
        e0: Tensor,
        target_axis_e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        axis: str = "setting_genre",
        steering_direction: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _ = steering_direction
        x, v = self._slice_inputs(e0, valid_mask)
        pre_u = self.model.encode_axes(x, v).masked_fill(~v.unsqueeze(-1), 0)
        if axis == "setting_genre":
            swapped_dict = self.model.swap_setting(
                x, target_axis_e0, valid_mask=v, adapt_voice=False
            )
            post_u = torch.stack([swapped_dict[s] for s in self.slot_names], dim=1)
        else:
            if axis not in self.slot_names:
                raise ValueError(f"Axis {axis!r} not in {self.slot_names}")
            ax_idx = self.slot_names.index(axis)
            src = x.clone()
            src[:, ax_idx] = target_axis_e0
            v_new = v.clone()
            v_new[:, ax_idx] = True
            post_u = self.model.encode_axes(src, v_new).masked_fill(~v_new.unsqueeze(-1), 0)

        return {
            "pre_world": F.normalize(pre_u[:, self._world_idx].flatten(1), dim=-1),
            "post_world": F.normalize(post_u[:, self._world_idx].flatten(1), dim=-1),
            "pre_non_world": F.normalize(pre_u[:, self._non_world_idx].flatten(1), dim=-1),
            "post_non_world": F.normalize(post_u[:, self._non_world_idx].flatten(1), dim=-1),
            "swapped_full": F.normalize(post_u.flatten(1), dim=-1),
        }

    def representation_step_loss(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        polar_weight: float = 0.005,
        ortho_weight: float = 0.05,
        temperature: float = 0.1,
    ) -> Tensor:
        x, v = self._slice_inputs(e0, valid_mask)
        m = masked[:, self._slot_indices_in_all] if masked.size(1) != len(self.slot_names) else masked
        raw_all = self.model.encode_axes_raw(x, v)
        u_all = F.normalize(raw_all, dim=-1)
        preds = self.model.predict_slots(u_all, m, v)
        ema_targets = self.model.encode_axes(x, v, ema=True)
        sel = m & v
        s_loss = slot_infonce_loss(preds, ema_targets, m, v, temperature=temperature)
        cos_loss = (
            (1.0 - (preds[sel] * ema_targets[sel]).sum(dim=-1)).mean()
            if sel.any()
            else s_loss.new_tensor(0.0)
        )
        p_terms = [
            polar_reg_loss(raw_all[v[:, i], i])
            for i in range(len(self.slot_names))
            if int(v[:, i].sum().item()) >= 2
        ]
        p_loss = torch.stack(p_terms).mean() if p_terms else s_loss.new_tensor(0.0)
        o_loss = (
            orthogonality_penalty(u_all[:, self._core_idx], u_all[:, self._setting_idx])
            if v.any() and len(u_all) >= 2
            else s_loss.new_tensor(0.0)
        )
        ema_align = (
            (1.0 - (u_all[v] * ema_targets[v]).sum(dim=-1)).mean()
            if v.any()
            else s_loss.new_tensor(0.0)
        )
        return 0.5 * s_loss + 2.0 * cos_loss + 0.25 * ema_align + polar_weight * p_loss + ortho_weight * o_loss

    @torch.no_grad()
    def eval_representation_loss_per_example(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        temperature: float = 0.1,
    ) -> Tensor:
        x, v = self._slice_inputs(e0, valid_mask)
        m = masked[:, self._slot_indices_in_all] if masked.size(1) != len(self.slot_names) else masked
        preds = self.model(x, m, v)
        targets = self.model.encode_axes(x, v, ema=True)
        selected = m & v
        per_row = torch.zeros(x.size(0), device=x.device, dtype=preds.dtype)
        counts = torch.zeros(x.size(0), device=x.device, dtype=preds.dtype)
        for i in range(preds.size(1)):
            rows = selected[:, i]
            if rows.any():
                logits = preds[rows, i] @ targets[v[:, i], i].T / temperature
                labels = v[:, i].long().cumsum(0)[rows] - 1
                per_row[rows] += F.cross_entropy(logits, labels, reduction="none")
                counts[rows] += 1.0
        return per_row / counts.clamp_min(1.0)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        self.model.update_ema(decay=decay)


class V5Slots11Variant(_SlotJEPAVariantBase):
    """Full 11-slot CharacterSheetV5 (6 core + 5 Jimmy dimensions)."""

    variant_name: VariantName = "v5_slots_11"

    def __init__(self, d_0: int = 64) -> None:
        # Compact per-slot projection hidden width (256) keeps total parameter budget
        # within 1.25x of flat_512_tclewm at both d_0=64 and d_0=1024 while keeping
        # dynamics_params identical across all 4 variants.
        super().__init__(d_0=d_0, slot_names=ALL_SLOT_NAMES, axis_hidden=256)


class V5Slots6Variant(_SlotJEPAVariantBase):
    """6 core slots only (CORE_SLOT_NAMES)."""

    variant_name: VariantName = "v5_slots_6"

    def __init__(self, d_0: int = 64) -> None:
        super().__init__(d_0=d_0, slot_names=CORE_SLOT_NAMES)


class LRC2StreamVariant(JEPAAblationModel):
    """Minimal 2-stream functional split (LRC-JEPA style, arXiv:2609.34375).

    Streams:
    - ``character_core`` (R^256): compact character identity stream.
    - ``world_context`` (R^256): persistent world/setting stream.
    - ``free_residual`` (R^128): unlabeled free residual latent.

    Uses the same 4-layer d=512 Transformer predictor and MultimodalBeatPredictor
    so total trainable parameters match the slot models.
    """

    variant_name: VariantName = "lrc_2stream"

    def __init__(self, d_0: int = 64) -> None:
        super().__init__()
        self._world_idx, self._non_world_idx = _split_world_non_world_indices(ALL_SLOT_NAMES)
        self.f_core = _Projector(d_0, 256)
        self.f_world = _Projector(d_0, 256)
        self.f_residual = _Projector(d_0, 128)
        self.f_core_ema = deepcopy(self.f_core).requires_grad_(False)
        self.f_world_ema = deepcopy(self.f_world).requires_grad_(False)
        self.f_residual_ema = deepcopy(self.f_residual).requires_grad_(False)

        self.w_in_core = nn.Linear(256, 512)
        self.w_in_world = nn.Linear(256, 512)
        self.w_in_res = nn.Linear(128, 512)
        self.w_out_core = nn.Linear(512, 256)
        self.w_out_world = nn.Linear(512, 256)
        self.w_out_res = nn.Linear(512, 128)

        self.stream_emb = nn.Parameter(torch.randn(3, 512) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn(3, 512) * 0.02)
        layer = nn.TransformerEncoderLayer(512, 8, dropout=0.0, batch_first=True)
        self.predictor = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)

        self.f_beat = _Projector(d_0, 512)
        self.dynamics = MultimodalBeatPredictor(d_beat=512, num_components=6)

    def _dynamics_modules(self) -> tuple[nn.Module, ...]:
        return (self.f_beat, self.dynamics)

    def _stream_inputs(
        self,
        e0: Tensor,
        valid_mask: Tensor | None,
        *,
        mask_world: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if valid_mask is None:
            valid_mask = torch.ones(e0.shape[:2], device=e0.device, dtype=torch.bool)
        if e0.size(1) == len(ALL_SLOT_NAMES):
            w_idx, nw_idx = self._world_idx, self._non_world_idx
        else:
            w_idx, nw_idx = _split_world_non_world_indices(CORE_SLOT_NAMES)
        eff_valid = valid_mask.clone()
        if mask_world:
            # Mask world slots BEFORE pooling ALL dependent streams (including free_residual)
            # so masked world inputs have exact 0.0 influence on character_core and free_residual.
            eff_valid[:, w_idx] = False
        clean = e0.masked_fill(~eff_valid.unsqueeze(-1), 0.0)
        x_core = _pool_masked(clean[:, nw_idx], eff_valid[:, nw_idx])
        x_world = _pool_masked(clean[:, w_idx], eff_valid[:, w_idx])
        x_full = _pool_masked(clean, eff_valid)
        return x_core, x_world, x_full

    def _encode_streams_raw(
        self,
        e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        ema: bool = False,
        mask_world: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor]:
        x_core, x_world, x_full = self._stream_inputs(e0, valid_mask, mask_world=mask_world)
        if ema:
            x_core, x_world, x_full = x_core.detach(), x_world.detach(), x_full.detach()
            return (
                self.f_core_ema.raw(x_core),
                self.f_world_ema.raw(x_world),
                self.f_residual_ema.raw(x_full),
            )
        return self.f_core.raw(x_core), self.f_world.raw(x_world), self.f_residual.raw(x_full)

    def _predict_streams(
        self,
        u_core: Tensor,
        u_world: Tensor,
        u_res: Tensor,
        stream_mask: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        tokens = torch.stack(
            [self.w_in_core(u_core), self.w_in_world(u_world), self.w_in_res(u_res)], dim=1
        )
        tokens = torch.where(stream_mask.unsqueeze(-1), self.mask_tokens, tokens) + self.stream_emb
        hidden = self.predictor(tokens)
        p_core = F.normalize(self.w_out_core(hidden[:, 0]), dim=-1)
        p_world = F.normalize(self.w_out_world(hidden[:, 1]), dim=-1)
        p_res = F.normalize(self.w_out_res(hidden[:, 2]), dim=-1)
        return p_core, p_world, p_res

    def encode(
        self,
        e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        mask_world: bool = False,
    ) -> dict[str, Tensor]:
        r_core, r_world, r_res = self._encode_streams_raw(
            e0, valid_mask, mask_world=mask_world
        )
        u_core = F.normalize(r_core, dim=-1)
        u_world = F.normalize(r_world, dim=-1)
        u_res = F.normalize(r_res, dim=-1)
        return {
            "full": F.normalize(torch.cat([u_core, u_world, u_res], dim=-1), dim=-1),
            "world": u_world,
            "non_world": u_core,
            "character_core": u_core,
            "world_context": u_world,
            "free_residual": u_res,
        }

    def encode_beat_raw(self, beat_e0: Tensor) -> Tensor:
        return self.f_beat.raw(beat_e0)

    def predict_next_beat_from_latents(
        self, prefix_z: Tensor, control: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        return self.dynamics(prefix_z, control=control)

    def swap_axis(
        self,
        e0: Tensor,
        target_axis_e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        axis: str = "setting_genre",
        steering_direction: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _ = (axis, steering_direction)
        pre = self.encode(e0, valid_mask)
        u_core = pre["character_core"]
        u_world_tgt = F.normalize(self.f_world.raw(target_axis_e0), dim=-1)
        # Mask free_residual and predict it conditioned on (character_core, target_world)
        bsz = e0.size(0)
        mask = torch.zeros((bsz, 3), device=e0.device, dtype=torch.bool)
        mask[:, 2] = True
        _, _, post_res = self._predict_streams(u_core, u_world_tgt, pre["free_residual"], mask)
        return {
            "pre_world": pre["world_context"],
            "post_world": u_world_tgt,
            "pre_non_world": u_core,
            "post_non_world": u_core,
            "swapped_full": F.normalize(torch.cat([u_core, u_world_tgt, post_res], dim=-1), dim=-1),
        }

    def representation_step_loss(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        polar_weight: float = 0.005,
        ortho_weight: float = 0.05,
        temperature: float = 0.1,
    ) -> Tensor:
        _ = masked
        r_core, r_world, r_res = self._encode_streams_raw(e0, valid_mask)
        u_core = F.normalize(r_core, dim=-1)
        u_world = F.normalize(r_world, dim=-1)
        u_res = F.normalize(r_res, dim=-1)
        with torch.no_grad():
            t_core, t_world, t_res = (
                F.normalize(t, dim=-1) for t in self._encode_streams_raw(e0, valid_mask, ema=True)
            )
        bsz = e0.size(0)
        # Predict masked world_context and masked free_residual across alternating rows;
        # compute loss strictly on masked rows (never on unmasked identity-copy rows).
        # For world-masked rows, mask world inputs BEFORE pooling ALL streams (including
        # free_residual) so masked world cannot leak through free_residual.
        r_core_mw, r_world_mw, r_res_mw = self._encode_streams_raw(
            e0, valid_mask, mask_world=True
        )
        u_core_mw = F.normalize(r_core_mw, dim=-1)
        u_world_mw = F.normalize(r_world_mw, dim=-1)
        u_res_mw = F.normalize(r_res_mw, dim=-1)

        world_rows = torch.zeros(bsz, device=e0.device, dtype=torch.bool)
        world_rows[0::2] = True
        res_rows = torch.zeros(bsz, device=e0.device, dtype=torch.bool)
        res_rows[1::2] = True

        nce_terms: list[Tensor] = []
        cos_terms: list[Tensor] = []
        if world_rows.any():
            w_mask = torch.zeros((int(world_rows.sum().item()), 3), device=e0.device, dtype=torch.bool)
            w_mask[:, 1] = True
            _, p_world, _ = self._predict_streams(
                u_core_mw[world_rows], u_world_mw[world_rows], u_res_mw[world_rows], w_mask
            )
            w_logits = p_world @ t_world.T / temperature
            w_labels = torch.nonzero(world_rows, as_tuple=False).flatten()
            nce_terms.append(F.cross_entropy(w_logits, w_labels))
            cos_terms.append((1.0 - (p_world * t_world[world_rows]).sum(dim=-1)).mean())
        if res_rows.any():
            r_mask = torch.zeros((int(res_rows.sum().item()), 3), device=e0.device, dtype=torch.bool)
            r_mask[:, 2] = True
            _, _, p_res = self._predict_streams(
                u_core[res_rows], u_world[res_rows], u_res[res_rows], r_mask
            )
            r_logits = p_res @ t_res.T / temperature
            r_labels = torch.nonzero(res_rows, as_tuple=False).flatten()
            nce_terms.append(F.cross_entropy(r_logits, r_labels))
            cos_terms.append((1.0 - (p_res * t_res[res_rows]).sum(dim=-1)).mean())
        nce = torch.stack(nce_terms).mean()
        cos = torch.stack(cos_terms).mean()
        ema_align = (
            (1.0 - (u_core * t_core).sum(dim=-1)).mean()
            + (1.0 - (u_world * t_world).sum(dim=-1)).mean()
            + (1.0 - (u_res * t_res).sum(dim=-1)).mean()
        ) / 3.0
        p_loss = (polar_reg_loss(r_core) + polar_reg_loss(r_world) + polar_reg_loss(r_res)) / 3.0
        o_loss = orthogonality_penalty(u_core, u_world)
        return 0.5 * nce + 2.0 * cos + 0.25 * ema_align + polar_weight * p_loss + ortho_weight * o_loss

    @torch.no_grad()
    def eval_representation_loss_per_example(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        temperature: float = 0.1,
    ) -> Tensor:
        _ = masked
        r_core, r_world, r_res = self._encode_streams_raw(e0, valid_mask)
        u_core, u_world, u_res = (
            F.normalize(r_core, dim=-1),
            F.normalize(r_world, dim=-1),
            F.normalize(r_res, dim=-1),
        )
        t_core, t_world, t_res = (
            F.normalize(t, dim=-1) for t in self._encode_streams_raw(e0, valid_mask, ema=True)
        )
        _ = t_core
        r_core_mw, r_world_mw, r_res_mw = self._encode_streams_raw(
            e0, valid_mask, mask_world=True
        )
        u_core_mw, u_world_mw, u_res_mw = (
            F.normalize(r_core_mw, dim=-1),
            F.normalize(r_world_mw, dim=-1),
            F.normalize(r_res_mw, dim=-1),
        )
        bsz = e0.size(0)
        labels = torch.arange(bsz, device=e0.device)
        stream_mask = torch.zeros((bsz, 3), device=e0.device, dtype=torch.bool)
        stream_mask[:, 1] = True
        _, p_world, _ = self._predict_streams(u_core_mw, u_world_mw, u_res_mw, stream_mask)
        stream_mask2 = torch.zeros((bsz, 3), device=e0.device, dtype=torch.bool)
        stream_mask2[:, 2] = True
        _, _, p_res = self._predict_streams(u_core, u_world, u_res, stream_mask2)
        w_loss = F.cross_entropy(p_world @ t_world.T / temperature, labels, reduction="none")
        r_loss = F.cross_entropy(p_res @ t_res.T / temperature, labels, reduction="none")
        return 0.5 * (w_loss + r_loss)

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        for ema_m, on_m in (
            (self.f_core_ema, self.f_core),
            (self.f_world_ema, self.f_world),
            (self.f_residual_ema, self.f_residual),
        ):
            for t, o in zip(ema_m.parameters(), on_m.parameters(), strict=True):
                t.lerp_(o, 1.0 - decay)


class Flat512TCLeWMVariant(JEPAAblationModel):
    """Unstructured flat R^512 JEPA + TC-LeWM temporal residual + dev-fitted linear steering."""

    variant_name: VariantName = "flat_512_tclewm"

    def __init__(self, d_0: int = 64) -> None:
        super().__init__()
        self.encoder = _Projector(d_0, 512)
        self.encoder_ema = deepcopy(self.encoder).requires_grad_(False)
        self.mask_token = nn.Parameter(torch.randn(1, 1, 512) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(1, 2, 512) * 0.02)
        layer = nn.TransformerEncoderLayer(512, 8, dropout=0.0, batch_first=True)
        self.predictor = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.pred_head = nn.Linear(512, 512)

        self.f_beat = _Projector(d_0, 512)
        self.dynamics = MultimodalBeatPredictor(d_beat=512, num_components=6)

        # Post-hoc linear steering state (fitted strictly on dev, never eval)
        self._steering_centroids: dict[int, Tensor] = {}
        self._world_basis: Tensor | None = None  # [512, r] orthonormal basis of dev setting span
        self.steering_fitted_split: str | None = None
        self.steering_n_dev_samples: int = 0

    def _dynamics_modules(self) -> tuple[nn.Module, ...]:
        return (self.f_beat, self.dynamics)

    def encode_raw(self, e0: Tensor, valid_mask: Tensor | None = None, *, ema: bool = False) -> Tensor:
        clean = e0.masked_fill(~valid_mask.unsqueeze(-1), 0.0) if valid_mask is not None else e0
        pooled = _pool_masked(clean, valid_mask)
        if ema:
            return self.encoder_ema.raw(pooled.detach())
        return self.encoder.raw(pooled)

    def _project_world_and_non_world(self, z: Tensor) -> tuple[Tensor, Tensor]:
        if self._world_basis is None:
            return z, z
        basis = self._world_basis.to(z.device)
        z_world = (z @ basis) @ basis.T
        z_non_world = z - z_world
        return F.normalize(z_world, dim=-1), F.normalize(z_non_world, dim=-1)

    @torch.no_grad()
    def fit_steering_directions(
        self,
        dev_e0: Tensor,
        dev_valid: Tensor,
        dev_labels: Tensor,
        *,
        split_name: str = "dev",
    ) -> dict[str, Any]:
        """Fit post-hoc linear steering centroids strictly on dev (never eval)."""
        if split_name != "dev":
            raise ValueError(
                f"Post-hoc steering directions must be fitted strictly on 'dev', got {split_name!r}"
            )
        z = F.normalize(self.encode_raw(dev_e0, dev_valid), dim=-1).detach().cpu()
        labels = dev_labels.detach().cpu()
        classes = sorted(int(c.item()) for c in labels.unique())
        centroids: dict[int, Tensor] = {}
        for c in classes:
            centroids[c] = F.normalize(z[labels == c].mean(dim=0), dim=-1)
        self._steering_centroids = centroids
        if len(classes) >= 2:
            mat = torch.stack([centroids[c] for c in classes], dim=0)
            centered = mat - mat.mean(dim=0, keepdim=True)
            _, s, vh = torch.linalg.svd(centered, full_matrices=False)
            rank = int((s > 1e-5).sum().item())
            self._world_basis = vh[:max(1, rank)].T.contiguous()
        else:
            self._world_basis = None
        self.steering_fitted_split = split_name
        self.steering_n_dev_samples = int(len(z))
        return {
            "fitted_split": self.steering_fitted_split,
            "n_dev_samples": self.steering_n_dev_samples,
            "n_classes": len(classes),
            "subspace_rank": int(self._world_basis.size(1)) if self._world_basis is not None else 0,
        }

    def encode(self, e0: Tensor, valid_mask: Tensor | None = None) -> dict[str, Tensor]:
        z = F.normalize(self.encode_raw(e0, valid_mask), dim=-1)
        z_world, _ = self._project_world_and_non_world(z)
        return {
            "full": z,
            "world": z_world,
            # Flat 512d baseline has no separate non-world slot: expose the unprojected flat vector
            # so the leakage probe measures genuine representation entanglement rather than dev-label nullspace.
            "non_world": z,
        }

    def encode_beat_raw(self, beat_e0: Tensor) -> Tensor:
        return self.f_beat.raw(beat_e0)

    def predict_next_beat_from_latents(
        self, prefix_z: Tensor, control: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        persistent = prefix_z.mean(dim=1)
        merged_ctrl = persistent if control is None else persistent + control
        return self.dynamics(prefix_z, control=merged_ctrl)

    def swap_axis(
        self,
        e0: Tensor,
        target_axis_e0: Tensor,
        valid_mask: Tensor | None = None,
        *,
        axis: str = "setting_genre",
        steering_direction: Tensor | None = None,
    ) -> dict[str, Tensor]:
        _ = axis
        z_pre = F.normalize(self.encode_raw(e0, valid_mask), dim=-1)
        pre_world, _ = self._project_world_and_non_world(z_pre)
        if steering_direction is not None:
            delta = steering_direction.to(z_pre.device)
        else:
            # Fallback when no dev steering vector is passed: shift toward encoded target axis
            z_tgt = F.normalize(self.encoder.raw(target_axis_e0), dim=-1)
            delta = z_tgt - z_pre
        z_post = F.normalize(z_pre + delta, dim=-1)
        post_world, _ = self._project_world_and_non_world(z_post)
        return {
            "pre_world": pre_world,
            "post_world": post_world,
            "pre_non_world": z_pre,
            "post_non_world": z_post,
            "swapped_full": z_post,
        }

    def _predict_from_context(self, ctx: Tensor) -> Tensor:
        bsz = ctx.size(0)
        tokens = torch.cat([ctx.unsqueeze(1), self.mask_token.expand(bsz, 1, -1)], dim=1)
        hidden = self.predictor(tokens + self.pos_emb)
        return F.normalize(self.pred_head(hidden[:, 1]), dim=-1)

    def representation_step_loss(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        polar_weight: float = 0.005,
        ortho_weight: float = 0.05,
        temperature: float = 0.1,
    ) -> Tensor:
        _ = ortho_weight
        visible = valid_mask & (~masked)
        empty = visible.sum(dim=1) == 0
        if empty.any():
            visible = torch.where(empty.unsqueeze(-1), valid_mask, visible)
        raw_ctx = self.encode_raw(e0, visible)
        pred = self._predict_from_context(F.normalize(raw_ctx, dim=-1))
        with torch.no_grad():
            target = F.normalize(self.encode_raw(e0, valid_mask, ema=True), dim=-1)
        logits = pred @ target.T / temperature
        labels = torch.arange(len(e0), device=e0.device)
        nce = F.cross_entropy(logits, labels)
        cos = (1.0 - (pred * target).sum(dim=-1)).mean()
        return 0.5 * nce + 2.0 * cos + polar_weight * polar_reg_loss(raw_ctx)

    @torch.no_grad()
    def eval_representation_loss_per_example(
        self,
        e0: Tensor,
        masked: Tensor,
        valid_mask: Tensor,
        *,
        temperature: float = 0.1,
    ) -> Tensor:
        visible = valid_mask & (~masked)
        empty = visible.sum(dim=1) == 0
        if empty.any():
            visible = torch.where(empty.unsqueeze(-1), valid_mask, visible)
        pred = self._predict_from_context(F.normalize(self.encode_raw(e0, visible), dim=-1))
        target = F.normalize(self.encode_raw(e0, valid_mask, ema=True), dim=-1)
        logits = pred @ target.T / temperature
        labels = torch.arange(len(e0), device=e0.device)
        return F.cross_entropy(logits, labels, reduction="none")

    @torch.no_grad()
    def update_ema(self, decay: float = 0.996) -> None:
        for t, o in zip(self.encoder_ema.parameters(), self.encoder.parameters(), strict=True):
            t.lerp_(o, 1.0 - decay)


def build_ablation_model(variant: VariantName, d_0: int = 64) -> JEPAAblationModel:
    """Instantiate one of the 4 Wave 2 JEPA ablation variants."""
    if variant == "v5_slots_11":
        return V5Slots11Variant(d_0=d_0)
    if variant == "v5_slots_6":
        return V5Slots6Variant(d_0=d_0)
    if variant == "lrc_2stream":
        return LRC2StreamVariant(d_0=d_0)
    if variant == "flat_512_tclewm":
        return Flat512TCLeWMVariant(d_0=d_0)
    raise ValueError(f"Unknown ablation variant: {variant!r}; expected one of {VARIANT_NAMES}")


# ---------------------------------------------------------------------------
# Datasets: synthetic 11-slot characters + trajectories, and real accepted.jsonl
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

_SETTING_DATA: dict[str, dict[str, Any]] = {
    "xianxia_cultivation": {
        "concepts": ("xianxia:qi_meridians", "xianxia:immortal_sect"),
        "summary": "Martial cultivation realms with qi meridians, jade talismans, and mountain sects.",
        "era": "Classical xianxia dynastic era rooted in Daoist alchemy traditions.",
        "bg": (
            "disgraced outer-sect disciple guarding a shattered jade seal",
            "wandering spirit-herb apothecary tending injured mountain disciples",
            "calculating peak-elder scheming across rival cultivation sects",
            "exiled scripture-pavilion scholar studying forbidden qi arrays",
        ),
    },
    "cyberpunk_megacity": {
        "concepts": ("cyberpunk:neural_jack", "cyberpunk:megacorp_arcology"),
        "summary": "Rain-slicked neon megacity ruled by megacorp arcologies and chrome clinics.",
        "era": "Near-future late-capitalist cyberpunk urban sprawl.",
        "bg": (
            "blacklisted street netrunner hunting a megacorp board director",
            "exhausted back-alley ripperdoc patching uninsured chrome runners",
            "cold corporate fixer brokering zero-day exploits across neon wards",
            "underground hardware tinker reverse-engineering illegal neural decks",
        ),
    },
    "victorian_gothic": {
        "concepts": ("gothic:gaslamp_manor", "gothic:occult_parlor"),
        "summary": "Gaslamp cobblestone estates shrouded in moor fog and aristocratic scandals.",
        "era": "Nineteenth-century Victorian gaslamp gothic tradition.",
        "bg": (
            "disinherited estate heir swearing reckoning over a cursed manor deed",
            "devoted parish governess shielding orphans inside a haunted house",
            "calculating London barrister trading blackmail letters in gaslamp clubs",
            "ostracized cellar anatomist cataloging forbidden alchemical manuscripts",
        ),
    },
    "space_opera_fleet": {
        "concepts": ("space:ftl_jumpgate", "space:starship_armada"),
        "summary": "Interstellar jumpgate lanes patrolled by starship armadas and orbital citadels.",
        "era": "Far-future interstellar fleet space-opera epoch.",
        "bg": (
            "court-martialed fleet ensign hunting the admiral who glassed a colony",
            "weary orbital medbay quartermaster rationing oxygen for refugee decks",
            "ruthless fleet attache leveraging jumpgate tariffs between star systems",
            "exiled deep-space salvager decoding derelict alien nav-beacons",
        ),
    },
}

_ARCHETYPE_DATA: dict[str, dict[str, str]] = {
    "vengeful_idealist": {
        "psych": "Burning moral outrage, unyielding vow of justice, fear of forgiving betrayal.",
        "policy": "Escalates directly against authority when cornered; refuses quiet bargains.",
        "voice": "Clipped, intense declarations delivered with bitter irony.",
        "theme": "Whether righteous vengeance corrupts the justice it seeks to restore.",
        "bonds": "Fiercely loyal to fallen comrades; suspicious of comfortable allies.",
        "leverage": "Relentless combat resolve and incriminating records.",
        "tone": "High-stakes tragic earnestness.",
        "role": "Catalyst protagonist entering the reckoning arc.",
    },
    "reluctant_caretaker": {
        "psych": "Protective guilt, deep empathy for the vulnerable, dread of abandoning dependents.",
        "policy": "Absorbs blows personally, buys time for others, avoids reckless gambles.",
        "voice": "Measured, dryly warm tone softened by practical warnings.",
        "theme": "The cost of carrying everyone else's survival until nothing remains.",
        "bonds": "Bound by quiet obligation to younger dependents and survivors.",
        "leverage": "Triage skill, safe-house access, and calm crisis logistics.",
        "tone": "Grounded bittersweet resilience.",
        "role": "Anchor mentor holding the group together at mid-arc.",
    },
    "cynical_strategist": {
        "psych": "Hyper-vigilant distrust, contempt for naive idealism, compulsion to hold leverage.",
        "policy": "Engineers indirect traps, trades information selectively, keeps an exit.",
        "voice": "Cool, economical phrasing laced with barbed pragmatism.",
        "theme": "How total preparation isolates a mind from human bonds.",
        "bonds": "Transactional network of informants and one uneasy rival.",
        "leverage": "Blackmail dossiers, contingency funds, and political foresight.",
        "tone": "Dry noir intrigue.",
        "role": "Foil tactician pivoting between ally and antagonist.",
    },
    "curious_outcast": {
        "psych": "Relentless intellectual curiosity, fascination with anomalies, fear of rejection.",
        "policy": "Improvises unorthodox tests, dissects rules, follows evidence past warnings.",
        "voice": "Quick, associative cadence jumping to tangential questions.",
        "theme": "The price of seeing clearly in a world built on illusions.",
        "bonds": "Distant from peers yet devoted to a single eccentric mentor.",
        "leverage": "Rare diagnostic intuition and forbidden technical lore.",
        "tone": "Wry uncanny wonder.",
        "role": "Wildcard investigator triggering the revelation beat.",
    },
}

_DEV_ARCS: tuple[tuple[str, ...], ...] = (
    (
        "An envoy discovers forged succession seals hidden inside the council archive.",
        "Secret allies meet at midnight to audit the regent garrison payrolls.",
        "A trusted lieutenant leaks the dossier and triggers a palace lockdown.",
        "Rebel banners seize the outer bridge while the chancellor burns ledgers.",
        "The hero confronts the regent before the assembled senate chamber.",
        "An uneasy coalition signs a provisional charter over the smoking courtyard.",
    ),
    (
        "Secret allies meet at midnight to audit the regent garrison payrolls.",
        "An envoy discovers forged succession seals hidden inside the council archive.",
        "A key witness vanishes after warning about a second assassination.",
        "Armed smugglers ambush the detective inside a fog-bound warehouse.",
        "The culprit is cornered on the clocktower catwalk with the stolen ledger.",
        "The morning gazette publishes indictments as the detective closes the case.",
    ),
    (
        "Cartographers unearth a humming obsidian gate beneath a dried salt lake.",
        "The survey team decodes warning glyphs as compasses spin erratically.",
        "A sudden cave-in traps the vanguard inside a flooded subterranean sanctum.",
        "An awakened stone sentinel forces the crew to abandon supply sleds.",
        "The lead scholar overloads the relic core to shatter the guardian shield.",
        "Survivors climb into dawn light carrying a single intact navigation shard.",
    ),
    (
        "The survey team decodes warning glyphs as compasses spin erratically.",
        "Cartographers unearth a humming obsidian gate beneath a dried salt lake.",
        "Sappers breach the east cistern wall during a blinding sleet storm.",
        "Defenders retreat to the inner keep while medic teams triage the wounded.",
        "A cavalry sortie breaks the siege battery and captures the enemy standard.",
        "Bells ring across the valley as grain wagons roll through the repaired gate.",
    ),
)

_EVAL_ARCS: tuple[tuple[str, ...], ...] = (
    (
        "A quartermaster uncovers forged admiralty seals buried inside the frigate vault.",
        "Covert officers gather at midnight to audit orbital fleet payrolls.",
        "A nervous ensign leaks the dossier and triggers a starship lockdown.",
        "Mutinous squads seize the docking bridge while the commodore burns ledgers.",
        "The captain confronts the admiral before the assembled fleet chamber.",
        "A fragile coalition signs a provisional charter over the battered flightdeck.",
    ),
    (
        "Covert officers gather at midnight to audit orbital fleet payrolls.",
        "A quartermaster uncovers forged admiralty seals buried inside the frigate vault.",
        "A deck witness vanishes after warning about a second assassination.",
        "Masked corsairs ambush the investigator inside a flooded cargo warehouse.",
        "The traitor is cornered on the gantry catwalk with the stolen ledger.",
        "The harbor bulletin publishes indictments as the investigator closes the file.",
    ),
    (
        "Geologists unearth a humming basalt gate beneath a frozen glacier cavern.",
        "The drilling team decodes warning glyphs as gauges spin erratically.",
        "A sudden rockslide traps climbers inside a flooded underground sanctum.",
        "An awakened bronze sentinel forces the expedition to abandon cargo sleds.",
        "The chief engineer overloads the relic core to shatter the guardian shield.",
        "Explorers climb into morning light carrying a single calibration shard.",
    ),
    (
        "The drilling team decodes warning glyphs as gauges spin erratically.",
        "Geologists unearth a humming basalt gate beneath a frozen glacier cavern.",
        "Miners breach the north bastion wall during a blinding blizzard storm.",
        "Garrison troops retreat to the inner citadel while medics triage the wounded.",
        "An armored sortie breaks the siege battery and captures the rival standard.",
        "Sirens ring across the ridge as supply convoys roll through the repaired gate.",
    ),
)


@dataclass
class AblationTrajectory:
    story_id: str
    franchise_component_id: str
    beat_e0: np.ndarray  # [T, d_0] float32
    split: Literal["dev", "eval"]
    source_id: str
    license_tier: EligibleLicenseTier
    beat_hashes: tuple[str, ...]
    extractor_provenance: str | None = None


@dataclass
class AblationDataset:
    """Split-isolated dataset (train / dev / eval) for head-to-head JEPA ablations."""

    e0: np.ndarray  # [N, 11, d_0] float32
    valid_mask: np.ndarray  # [N, 11] bool
    sources: list[str]
    franchise_ids: list[str]
    train_franchise_ids: list[str]
    dev_franchise_ids: list[str]
    eval_franchise_ids: list[str]
    setting_labels: np.ndarray  # [N] int64
    archetype_labels: np.ndarray  # [N] int64
    splits: list[Literal["train", "dev", "eval"]]
    setting_query_e0: np.ndarray  # [num_settings, d_0] float32
    trajectories: list[AblationTrajectory]
    license_tiers: tuple[str, ...]
    build_track: BuildTrack
    trajectory_sources: tuple[str, ...]
    trajectory_sha256: str | None = None
    character_data_kind: Literal["real", "synthetic"] = "synthetic"
    embedder_spec: str = "hash"
    slot_provenance: dict[str, Any] | None = None


def compute_slot_provenance(
    e0: np.ndarray,
    valid_mask: np.ndarray,
    slot_texts: Sequence[Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute per-slot observed coverage, uniqueness, and cross-slot non-duplicate stats across all 11 slots."""
    if e0.ndim != 3 or e0.shape[1] != len(ALL_SLOT_NAMES):
        raise ValueError(
            f"Expected e0 shape [N, {len(ALL_SLOT_NAMES)}, d_0], got {tuple(e0.shape)}"
        )
    if valid_mask.shape != e0.shape[:2]:
        raise ValueError(
            f"Expected valid_mask shape {e0.shape[:2]}, got {tuple(valid_mask.shape)}"
        )
    if slot_texts is not None and len(slot_texts) != e0.shape[0]:
        raise ValueError(
            f"Expected slot_texts length {e0.shape[0]}, got {len(slot_texts)}"
        )

    n_chars = int(e0.shape[0])
    n_slots = len(ALL_SLOT_NAMES)
    valid = np.asarray(valid_mask, dtype=bool)
    vecs = np.asarray(e0, dtype=np.float32)

    off_diag = ~np.eye(n_slots, dtype=bool)[None, :, :]
    dup_pair = np.zeros((n_chars, n_slots, n_slots), dtype=bool)
    invalid_observed = np.zeros((n_chars, n_slots), dtype=bool)
    # Chunked BLAS matmul avoids O(N * 11 * d_0) temporary float32 allocations on large corpora.
    chunk_size = 2048
    for start in range(0, n_chars, chunk_size):
        end = min(n_chars, start + chunk_size)
        cv = vecs[start:end]
        cv_valid = valid[start:end]
        finite_vec = np.all(np.isfinite(cv), axis=-1)
        safe_cv = np.where(finite_vec[..., None], cv, 0.0)
        norms = np.linalg.norm(safe_cv, axis=-1, keepdims=True)
        vec_ok = finite_vec & (norms[..., 0] > 1e-8)
        invalid_observed[start:end] = cv_valid & (~vec_ok)
        unit = np.divide(safe_cv, np.where(norms > 1e-8, norms, 1.0))
        unit[~vec_ok] = 0.0
        sim = unit @ unit.swapaxes(1, 2)
        both_valid = cv_valid[:, :, None] & cv_valid[:, None, :] & off_diag
        both_ok = vec_ok[:, :, None] & vec_ok[:, None, :]
        dup_pair[start:end] = both_valid & both_ok & (sim >= 0.999)

    invalid_observed_vector_count = int(invalid_observed.sum())
    empty_observed_text = np.zeros((n_chars, n_slots), dtype=bool)
    empty_observed_text_count = 0

    norm_texts: list[list[str]] | None = None
    if slot_texts is not None:
        norm_texts = []
        for i in range(n_chars):
            row_map = slot_texts[i]
            row_list = [
                " ".join(str(row_map.get(slot, "")).strip().split())
                for slot in ALL_SLOT_NAMES
            ]
            norm_texts.append(row_list)
            for j in range(n_slots):
                if not valid[i, j]:
                    continue
                if not row_list[j]:
                    empty_observed_text[i, j] = True
                    empty_observed_text_count += 1
                    continue
                for k in range(j + 1, n_slots):
                    if valid[i, k] and row_list[k] and row_list[j] == row_list[k]:
                        dup_pair[i, j, k] = True
                        dup_pair[i, k, j] = True

    is_dup = dup_pair.any(axis=2)
    is_non_dup = valid & (~is_dup) & (~invalid_observed) & (~empty_observed_text)

    core_set = set(CORE_SLOT_NAMES)
    per_slot: dict[str, dict[str, Any]] = {}
    for j, slot_name in enumerate(ALL_SLOT_NAMES):
        obs_idx = np.flatnonzero(valid[:, j])
        obs_count = int(len(obs_idx))
        obs_pct = float(100.0 * obs_count / max(1, n_chars))
        if obs_count == 0:
            unique_count = 0
            unique_pct = 0.0
            non_dup_pct: float | None = None
        else:
            if norm_texts is not None:
                unique_vals = {
                    norm_texts[int(i)][j]
                    for i in obs_idx
                    if norm_texts[int(i)][j]
                }
                unique_count = len(unique_vals)
            else:
                unique_hashes = {
                    hashlib.blake2b(
                        np.round(vecs[int(i), j], 4).tobytes(), digest_size=8
                    ).digest()
                    for i in obs_idx
                    if not invalid_observed[int(i), j]
                }
                unique_count = len(unique_hashes)
            unique_pct = float(100.0 * unique_count / obs_count)
            non_dup_count_j = int(is_non_dup[:, j].sum())
            non_dup_pct = float(100.0 * non_dup_count_j / obs_count)

        per_slot[slot_name] = {
            "group": "core" if slot_name in core_set else "extended",
            "observed_count": obs_count,
            "total_chars": n_chars,
            "observed_pct": obs_pct,
            "unique_text_count": unique_count,
            "unique_text_pct": unique_pct,
            "cross_slot_non_duplicate_pct": non_dup_pct,
        }

    total_observed = int(valid.sum())
    total_non_dup = int(is_non_dup.sum())
    overall_non_dup_pct = (
        float(100.0 * total_non_dup / total_observed) if total_observed > 0 else 0.0
    )
    populated_core = sum(1 for s in CORE_SLOT_NAMES if per_slot[s]["observed_count"] > 0)
    populated_ext = sum(1 for s in EXTENDED_SLOT_NAMES if per_slot[s]["observed_count"] > 0)
    sparse_ext = [s for s in EXTENDED_SLOT_NAMES if per_slot[s]["observed_pct"] < 10.0]

    return {
        "total_chars": n_chars,
        "overall_cross_slot_non_duplicate_pct": overall_non_dup_pct,
        "invalid_observed_vector_count": invalid_observed_vector_count,
        "empty_observed_text_count": empty_observed_text_count,
        "populated_core_slots": populated_core,
        "populated_extended_slots": populated_ext,
        "sparse_extended_slots": sparse_ext,
        "per_slot": per_slot,
    }


def _merge_slot_provenance(
    live_vec_prov: dict[str, Any],
    cached_prov: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Conservatively merge live vector-level provenance with optional cached text provenance."""
    merged = deepcopy(live_vec_prov)
    if not isinstance(cached_prov, Mapping):
        return merged

    live_overall = float(merged["overall_cross_slot_non_duplicate_pct"])
    cached_overall_raw = cached_prov.get("overall_cross_slot_non_duplicate_pct")
    if cached_overall_raw is not None:
        cached_overall = float(cached_overall_raw)
        if not math.isfinite(live_overall) or not math.isfinite(cached_overall):
            merged["overall_cross_slot_non_duplicate_pct"] = float("nan")
        else:
            merged["overall_cross_slot_non_duplicate_pct"] = min(live_overall, cached_overall)

    cached_invalid = cached_prov.get("invalid_observed_vector_count")
    if isinstance(cached_invalid, int) and not isinstance(cached_invalid, bool):
        merged["invalid_observed_vector_count"] = max(
            int(merged["invalid_observed_vector_count"]), cached_invalid
        )

    cached_empty = cached_prov.get("empty_observed_text_count")
    if isinstance(cached_empty, int) and not isinstance(cached_empty, bool):
        merged["empty_observed_text_count"] = max(
            int(merged["empty_observed_text_count"]), cached_empty
        )

    cached_per_slot = cached_prov.get("per_slot")
    if isinstance(cached_per_slot, Mapping):
        for slot_name in ALL_SLOT_NAMES:
            live_entry = merged["per_slot"][slot_name]
            cached_entry = cached_per_slot.get(slot_name)
            if not isinstance(cached_entry, Mapping):
                continue
            if cached_entry.get("observed_count") == live_entry["observed_count"]:
                if "unique_text_count" in cached_entry and "unique_text_pct" in cached_entry:
                    live_entry["unique_text_count"] = int(cached_entry["unique_text_count"])
                    live_entry["unique_text_pct"] = float(cached_entry["unique_text_pct"])
            live_nd = live_entry["cross_slot_non_duplicate_pct"]
            cached_nd = cached_entry.get("cross_slot_non_duplicate_pct")
            if live_nd is not None and cached_nd is not None:
                live_nd_f, cached_nd_f = float(live_nd), float(cached_nd)
                if not math.isfinite(live_nd_f) or not math.isfinite(cached_nd_f):
                    live_entry["cross_slot_non_duplicate_pct"] = float("nan")
                else:
                    live_entry["cross_slot_non_duplicate_pct"] = min(live_nd_f, cached_nd_f)
    return merged


def _normalize_split_name(raw_split: str) -> Literal["dev", "eval"]:
    mapped = _TRAJECTORY_SPLIT_MAP.get(raw_split)
    if mapped is None:
        raise ValueError(
            f"Unsupported split {raw_split!r}; expected one of {sorted(_VALID_SPLITS)}"
        )
    return mapped


def infer_build_track(
    license_tiers: Sequence[str],
    extractor_provenances: Sequence[str | None] = (),
) -> BuildTrack:
    """Propagate v5-open vs v5-research build track; fail-closed on C_quarantine."""
    for tier in license_tiers:
        if tier == "C_quarantine" or tier not in _ELIGIBLE_TIERS:
            raise LineageViolationError(
                f"Disallowed license_tier {tier!r}: C_quarantine and unknown tiers are rejected fail-closed"
            )
    if "B_noncommercial" in license_tiers or any(p == DOUBAO for p in extractor_provenances):
        return "v5-research"
    return "v5-open"


def _validate_trajectory_embeddings(trajectories: Sequence[AblationTrajectory]) -> None:
    """Validate that every trajectory's beat_e0 is finite and every beat row has nonzero norm."""
    for t in trajectories:
        arr = np.asarray(t.beat_e0, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(
                f"Trajectory {t.story_id!r} has invalid beat_e0 shape {tuple(arr.shape)}"
            )
        if not np.all(np.isfinite(arr)):
            n_bad = int((~np.isfinite(arr)).sum())
            raise ValueError(
                f"Trajectory {t.story_id!r} beat_e0 contains {n_bad} non-finite (NaN/Inf) entries"
            )
        norms = np.linalg.norm(arr, axis=-1)
        n_zero = int((norms <= 1e-8).sum())
        if n_zero > 0:
            raise ValueError(
                f"Trajectory {t.story_id!r} beat_e0 contains {n_zero} zero/near-zero beat vectors (norm <= 1e-8)"
            )


def load_ablation_trajectories(
    paths: Path | Sequence[Path],
    d_0: int = 64,
    *,
    embedder: Any | None = None,
    build_track: BuildTrack | None = None,
    manifest_lookup: Mapping[str, tuple[str, str, bool]] | None = None,
) -> tuple[list[AblationTrajectory], dict[str, Any]]:
    """Load extracted trajectories from one or more JSONL shards with strict lineage & manifest checks.

    When ``manifest_lookup`` is provided (mapping ``source_record_id`` to
    ``(franchise_component_id, manifest_split, excluded_from_clean_eval)``), every row is
    reconciled against the frozen manifest BEFORE embedding:
    - Missing ``story_id`` -> ``ValueError`` (stale/incompatible shard).
    - Manifest ``split == "test"`` -> ``ValueError`` (test leakage).
    - Conflicting ``franchise_component_id`` or ``split`` -> ``ValueError``.
    - Pilot shards (``pilot-dev`` / ``pilot-eval``) are accepted when manifest split is in
      ``{"train", "loop-dev"}`` (mapping ``pilot-dev -> "dev"``, ``pilot-eval -> "eval"``).
    - Bulk shards require ``shard_split == manifest_split`` (mapping ``"train" -> "dev"`` and
      ``"loop-dev"`` / ``"audit-dev"`` -> ``"eval"``).
    - ``excluded_from_clean_eval=True`` rows mapped to ``"eval"`` are excluded before embedding
      (while ``"train"`` excluded rows remain in ``"dev"``).
    """
    path_list = [Path(paths)] if isinstance(paths, (str, Path)) else [Path(p) for p in paths]
    if not path_list:
        raise ValueError("At least one trajectory shard path is required")
    sorted_paths = sorted(path_list, key=lambda p: str(p))

    raw_records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    tiers_seen: list[str] = []
    provenances_seen: list[str | None] = []
    sources_seen: set[str] = set()
    sha_hasher = hashlib.sha256()

    for path in sorted_paths:
        content = path.read_bytes()
        if len(sorted_paths) == 1:
            sha_hasher.update(content)
        else:
            sha_hasher.update(path.name.encode("utf-8"))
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
                if has_nested and env_val is not None and nest_val is not None and env_val != nest_val:
                    raise ValueError(
                        f"Envelope vs nested trajectory {name} mismatch in {path}:{idx}: "
                        f"{env_val!r} != {nest_val!r}"
                    )
                val = env_val if env_val is not None else nest_val
                if val is None:
                    if required:
                        raise ValueError(f"Trajectory row {path}:{idx} missing required field {name!r}")
                    return None
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"Trajectory row {path}:{idx} has invalid {name!r}: {val!r}")
                return val

            # Validate canonical lineage on EVERY row (including < 3 beats) BEFORE filtering or embedding.
            story_id = _resolve("story_id", required=True)
            assert story_id is not None

            raw_source = _resolve("source_id", required=False)
            if raw_source is None:
                raise LineageViolationError(
                    f"Trajectory {story_id!r} missing required source_id; unknown sources are rejected fail-closed"
                )
            canonical_source = canonicalize_source_id(raw_source)
            if "tvtropes-2023" in raw_source.casefold() or "tvtropes-2023" in canonical_source.casefold():
                raise LineageViolationError(
                    f"Trajectory {story_id!r} references prohibited tvtropes-2023 source {raw_source!r}"
                )
            canonical_entry = DATASET_LINEAGE_REGISTRY.get(canonical_source)
            if canonical_entry is None:
                raise LineageViolationError(
                    f"Trajectory {story_id!r} has unregistered source_id {raw_source!r} "
                    f"(canonical {canonical_source!r}); cannot validate lineage or assign v5-open"
                )

            declared_tier = _resolve("license_tier", required=True)
            assert declared_tier is not None
            canonical_tier = canonical_entry.license_tier
            if (
                declared_tier == "C_quarantine"
                or canonical_tier == "C_quarantine"
                or declared_tier not in _ELIGIBLE_TIERS
                or canonical_tier not in _ELIGIBLE_TIERS
            ):
                raise LineageViolationError(
                    f"Trajectory {story_id!r} ({canonical_source}) has disallowed license_tier: "
                    f"declared={declared_tier!r}, canonical={canonical_tier!r} (C_quarantine / ineligible)"
                )

            # Enforce the stricter of declared tier and canonical registry tier.
            effective_tier: EligibleLicenseTier = max(declared_tier, canonical_tier)  # type: ignore[assignment]
            row_provenance = _resolve("extractor_provenance", required=False)
            effective_provenance = row_provenance or canonical_entry.extractor_provenance
            if build_track == "v5-open" and (
                effective_tier == "B_noncommercial" or effective_provenance == DOUBAO
            ):
                raise LineageViolationError(
                    f"Trajectory {story_id!r} ({canonical_source}) requires v5-research "
                    f"(tier={effective_tier!r}, provenance={effective_provenance!r}), "
                    f"incompatible with {build_track!r}"
                )

            franchise_id = _resolve("franchise_component_id", required=True)
            assert franchise_id is not None
            raw_split = _resolve("split", required=True)
            assert raw_split is not None

            # Reconcile against frozen manifest before filtering or embedding.
            if manifest_lookup is not None:
                manifest_entry = manifest_lookup.get(story_id)
                if manifest_entry is None:
                    raise ValueError(
                        f"Trajectory story_id={story_id!r} in {path}:{idx} not found in frozen manifest "
                        f"(stale or incompatible shard)"
                    )
                manifest_fid, manifest_split, manifest_excluded = manifest_entry
                if manifest_split == "test":
                    raise ValueError(
                        f"Trajectory story_id={story_id!r} in {path}:{idx} maps to held-out 'test' split "
                        f"in frozen manifest"
                    )
                if raw_split == "test":
                    raise ValueError(
                        f"Trajectory story_id={story_id!r} in {path}:{idx} has disallowed 'test' split"
                    )
                split = _normalize_split_name(raw_split)
                if franchise_id != manifest_fid:
                    raise ValueError(
                        f"Trajectory story_id={story_id!r} franchise_component_id conflict: "
                        f"shard={franchise_id!r} vs manifest={manifest_fid!r}"
                    )
                manifest_mapped = _TRAJECTORY_SPLIT_MAP.get(manifest_split)
                if raw_split in _PILOT_SPLITS:
                    if manifest_split not in ("train", "loop-dev"):
                        raise ValueError(
                            f"Trajectory story_id={story_id!r} pilot split conflict: "
                            f"shard={raw_split!r} requires manifest split in ('train', 'loop-dev'), "
                            f"got {manifest_split!r}"
                        )
                elif raw_split in _MANIFEST_CANONICAL_SPLITS:
                    if raw_split != manifest_split:
                        raise ValueError(
                            f"Trajectory story_id={story_id!r} split conflict: "
                            f"shard={raw_split!r} vs manifest={manifest_split!r}"
                        )
                elif manifest_mapped != split:
                    raise ValueError(
                        f"Trajectory story_id={story_id!r} split conflict: "
                        f"shard={raw_split!r} ({split!r}) vs manifest={manifest_split!r} ({manifest_mapped!r})"
                    )
                if manifest_excluded and split == "eval":
                    continue
            else:
                split = _normalize_split_name(raw_split)

            beats = traj_obj.get("beats", [])
            if len(beats) < 3:
                continue

            if story_id in seen_ids:
                raise ValueError(f"Duplicate story_id in trajectories: {story_id!r}")
            seen_ids.add(story_id)

            beat_texts = [str(b["summary_only"]) for b in beats]
            raw_records.append(
                {
                    "story_id": story_id,
                    "franchise_component_id": franchise_id,
                    "split": split,
                    "source_id": canonical_source,
                    "license_tier": effective_tier,
                    "beat_texts": beat_texts,
                    "extractor_provenance": effective_provenance,
                }
            )
            tiers_seen.append(effective_tier)
            provenances_seen.append(effective_provenance)
            sources_seen.add(canonical_source)

    if not raw_records:
        raise ValueError(f"No valid trajectories with >=3 beats found in {sorted_paths}")

    dev_fr = {r["franchise_component_id"] for r in raw_records if r["split"] == "dev"}
    eval_fr = {r["franchise_component_id"] for r in raw_records if r["split"] == "eval"}
    overlap = dev_fr & eval_fr
    if overlap:
        raise ValueError(f"Cross-split franchise_component_id overlap: {sorted(overlap)}")
    if not dev_fr or not eval_fr:
        raise ValueError(
            f"Trajectories must contain both dev ({len(dev_fr)}) and eval ({len(eval_fr)}) splits"
        )

    flat_beats: list[str] = []
    offsets: list[tuple[int, int]] = []
    for rec in raw_records:
        start = len(flat_beats)
        flat_beats.extend(rec["beat_texts"])
        offsets.append((start, len(flat_beats)))

    if embedder is not None:
        all_vecs = embedder.embed_batch(flat_beats)
    else:
        all_vecs = np.stack([hash_ngram_embed(bt, d_0) for bt in flat_beats], axis=0).astype(
            np.float32
        )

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

    _validate_trajectory_embeddings(trajectories)

    inferred_track = infer_build_track(tiers_seen, provenances_seen)
    if build_track is not None:
        if build_track == "v5-open" and inferred_track != "v5-open":
            raise LineageViolationError(
                f"Trajectory sources require v5-research, incompatible with {build_track!r}"
            )
        effective_track: BuildTrack = build_track
    else:
        effective_track = inferred_track

    lineage_meta = {
        "build_track": effective_track,
        "license_tiers": tuple(sorted(set(tiers_seen))),
        "trajectory_sources": tuple(sorted(sources_seen)),
        "trajectory_sha256": sha_hasher.hexdigest(),
        "num_shards": len(sorted_paths),
        "quarantine_checked": True,
    }
    return trajectories, lineage_meta


def build_synthetic_ablation_dataset(
    *,
    num_characters: int = 96,
    num_trajectories: int = 40,
    d_0: int = 64,
    seed: int = 42,
    trajectories_override: tuple[list[AblationTrajectory], dict[str, Any]] | None = None,
) -> AblationDataset:
    """Build a franchise-disjoint train/dev/eval 11-slot dataset + trajectories for ablations."""
    rng = random.Random(seed)
    chars_per_setting = max(3, num_characters // len(SETTINGS))
    franchises_per_setting = max(3, chars_per_setting // 2)
    franchises_by_setting: dict[int, list[str]] = defaultdict(list)
    for si in range(len(SETTINGS)):
        for fi in range(franchises_per_setting):
            franchises_by_setting[si].append(f"franchise_s{si}_{fi:03d}")

    split_by_franchise: dict[str, Literal["train", "dev", "eval"]] = {}
    for si in range(len(SETTINGS)):
        f_list = list(franchises_by_setting[si])
        rng.shuffle(f_list)
        n_eval = max(1, int(round(len(f_list) * 0.25)))
        n_dev = max(1, int(round(len(f_list) * 0.25)))
        if n_eval + n_dev >= len(f_list):
            n_eval, n_dev = 1, 1
        for f in f_list[:n_eval]:
            split_by_franchise[f] = "eval"
        for f in f_list[n_eval:n_eval + n_dev]:
            split_by_franchise[f] = "dev"
        for f in f_list[n_eval + n_dev:]:
            split_by_franchise[f] = "train"

    setting_counts = [0] * len(SETTINGS)

    e0_rows: list[np.ndarray] = []
    valid_rows: list[list[bool]] = []
    slot_texts_rows: list[dict[str, str]] = []
    sources: list[str] = []
    franchise_ids: list[str] = []
    setting_labels: list[int] = []
    archetype_labels: list[int] = []
    splits: list[Literal["train", "dev", "eval"]] = []
    sheet_tiers: set[str] = set()

    for idx in range(num_characters):
        src_id, lang, culture, tier = SOURCES[idx % len(SOURCES)]
        sheet_tiers.add(tier)
        s_idx = (idx // len(SOURCES)) % len(SETTINGS)
        a_idx = (idx // (len(SOURCES) * len(SETTINGS)) + idx % len(ARCHETYPES)) % len(ARCHETYPES)
        s_name = SETTINGS[s_idx]
        a_name = ARCHETYPES[a_idx]
        s_data = _SETTING_DATA[s_name]
        a_data = _ARCHETYPE_DATA[a_name]

        f_pool = franchises_by_setting[s_idx]
        franchise_id = f_pool[setting_counts[s_idx] % len(f_pool)]
        setting_counts[s_idx] += 1
        bg_desc = s_data["bg"][a_idx]

        # Exercise unavailable slots realistically (no hallucinated text on unavailable)
        voice_missing = (src_id == "ja/jawiki") and (idx % 3 == 0)
        tone_missing = (src_id == "en/wikiplots") and (idx % 4 == 0)

        axes: dict[SlotName, AxisPayload] = {
            "psychology": AxisPayload(
                "psychology", "observed", (f"psych:{a_name}",),
                f"{a_data['psych']} Variant {idx % 7}.", ((0, 16),), src_id, tier,
                conflicting_wants=(ConflictingWant("duty", "desire", f"tension_{a_name}"),),
            ),
            "decision_policy": AxisPayload(
                "decision_policy", "observed", (f"policy:{a_name}",),
                f"{a_data['policy']} Step {idx % 5}.", ((0, 16),), src_id, tier,
            ),
            "voice": (
                AxisPayload("voice", "unavailable", (), "", (), src_id, tier)
                if voice_missing
                else AxisPayload("voice", "observed", (f"voice:{a_name}",), a_data["voice"], ((0, 12),), src_id, tier)
            ),
            "socioeconomic_background": AxisPayload(
                "socioeconomic_background", "observed", (f"bg:{s_name}:{a_name}",),
                f"{bg_desc} ({s_name}).", ((0, 16),), src_id, tier,
            ),
            "theme": AxisPayload(
                "theme", "inferred", (f"theme:{a_name}",), a_data["theme"], ((0, 12),), src_id, tier,
            ),
            "setting_genre": AxisPayload(
                "setting_genre", "observed", s_data["concepts"], s_data["summary"], ((0, 16),), src_id, tier,
            ),
            "cultural_tradition_era": AxisPayload(
                "cultural_tradition_era", "observed", (f"era:{s_name}",), s_data["era"], ((0, 12),), src_id, tier,
            ),
            "relationships_bonds": AxisPayload(
                "relationships_bonds", "observed", (f"bonds:{a_name}",), a_data["bonds"], ((0, 12),), src_id, tier,
            ),
            "capabilities_leverage": AxisPayload(
                "capabilities_leverage", "inferred", (f"cap:{a_name}",), a_data["leverage"], ((0, 12),), src_id, tier,
            ),
            "tone_register": (
                AxisPayload("tone_register", "unavailable", (), "", (), src_id, tier)
                if tone_missing
                else AxisPayload("tone_register", "inferred", (f"tone:{a_name}",), a_data["tone"], ((0, 12),), src_id, tier)
            ),
            "narrative_role_arc_stage": AxisPayload(
                "narrative_role_arc_stage", "inferred", (f"role:{a_name}",), a_data["role"], ((0, 12),), src_id, tier,
            ),
        }

        sheet = CharacterSheetV5(
            source_record_id=f"{src_id}:char_{idx:04d}",
            character_entity_id=f"ent_{idx:04d}",
            work_id=f"{franchise_id}_w{idx % 2}",
            franchise_component_id=franchise_id,
            phase_cutoff="pre_spoiler",
            display_name=f"Character_{idx:04d}",
            language=lang,  # type: ignore[arg-type]
            origin_culture=culture,  # type: ignore[arg-type]
            license_tier=tier,
            axes=axes,
        )
        model_in = serialize_model_input(CharacterRecordBundle(sheet=sheet), anonymize=True)
        texts = stage0_texts(model_in, slot_names=ALL_SLOT_NAMES)
        row_vecs = np.stack([hash_ngram_embed(texts[s], d_0) for s in ALL_SLOT_NAMES], axis=0)
        row_valid = [sheet.axes[s].status != "unavailable" for s in ALL_SLOT_NAMES]
        for j, ok in enumerate(row_valid):
            if not ok:
                row_vecs[j] = 0.0

        e0_rows.append(row_vecs)
        valid_rows.append(row_valid)
        slot_texts_rows.append({s: texts[s] for s in ALL_SLOT_NAMES})
        sources.append(src_id)
        franchise_ids.append(franchise_id)
        setting_labels.append(s_idx)
        archetype_labels.append(a_idx)
        splits.append(split_by_franchise[franchise_id])

    setting_queries = np.stack([
        hash_ngram_embed(
            f"{_SETTING_DATA[s]['summary']}\n" + "\n".join(_SETTING_DATA[s]["concepts"]), d_0
        )
        for s in SETTINGS
    ], axis=0).astype(np.float32)

    if trajectories_override is not None:
        trajectories, lineage_meta = trajectories_override
        all_tiers = tuple(sorted(sheet_tiers | set(lineage_meta["license_tiers"])))
        build_track = infer_build_track(
            all_tiers, [t.extractor_provenance for t in trajectories]
        )
        traj_sources = lineage_meta["trajectory_sources"]
        traj_sha = lineage_meta["trajectory_sha256"]
    else:
        trajectories = _build_synthetic_trajectories(num_trajectories, d_0)
        all_tiers = tuple(sorted(sheet_tiers))
        build_track = infer_build_track(all_tiers)
        traj_sources = ("synthetic",)
        traj_sha = None

    train_franchise_ids = [f for f, sp in zip(franchise_ids, splits, strict=True) if sp == "train"]
    dev_franchise_ids = [f for f, sp in zip(franchise_ids, splits, strict=True) if sp == "dev"]
    eval_franchise_ids = [f for f, sp in zip(franchise_ids, splits, strict=True) if sp == "eval"]

    e0_arr = np.stack(e0_rows, axis=0).astype(np.float32)
    valid_arr = np.asarray(valid_rows, dtype=bool)
    slot_prov = compute_slot_provenance(e0_arr, valid_arr, slot_texts=slot_texts_rows)

    return AblationDataset(
        e0=e0_arr,
        valid_mask=valid_arr,
        sources=sources,
        franchise_ids=franchise_ids,
        train_franchise_ids=train_franchise_ids,
        dev_franchise_ids=dev_franchise_ids,
        eval_franchise_ids=eval_franchise_ids,
        setting_labels=np.asarray(setting_labels, dtype=np.int64),
        archetype_labels=np.asarray(archetype_labels, dtype=np.int64),
        splits=splits,
        setting_query_e0=setting_queries,
        trajectories=trajectories,
        license_tiers=all_tiers,
        build_track=build_track,
        trajectory_sources=traj_sources,
        trajectory_sha256=traj_sha,
        character_data_kind="synthetic",
        embedder_spec=f"hash:{d_0}",
        slot_provenance=slot_prov,
    )


def _build_synthetic_trajectories(num_stories: int, d_0: int) -> list[AblationTrajectory]:
    textures_dev = (
        "in tense silence", "as rain hammers the roof", "before dawn breaks",
        "while alarms echo nearby", "under flickering lanterns", "as crowds scatter",
    )
    textures_eval = (
        "beneath grey clouds", "as footsteps fade downhill", "while bells toll afar",
        "across slick flagstones", "behind shuttered glass", "before watch changes",
    )
    n_eval = max(4, int(round(num_stories * 0.4)))
    n_dev = max(4, num_stories - n_eval)
    trajectories: list[AblationTrajectory] = []
    for split, count, arcs, textures in (
        ("dev", n_dev, _DEV_ARCS, textures_dev),
        ("eval", n_eval, _EVAL_ARCS, textures_eval),
    ):
        for i in range(count):
            phases = arcs[i % len(arcs)]
            texts = [
                f"{p} {textures[(i // len(arcs) + j) % len(textures)]} (v{i})"
                for j, p in enumerate(phases)
            ]
            vecs = np.stack([hash_ngram_embed(t, d_0) for t in texts], axis=0).astype(np.float32)
            trajectories.append(
                AblationTrajectory(
                    story_id=f"{split}_story_{i:04d}",
                    franchise_component_id=f"{split}_fr_{i % max(4, count // 2):03d}",
                    beat_e0=vecs,
                    split=split,  # type: ignore[arg-type]
                    source_id="synthetic",
                    license_tier="A_permissive",
                    beat_hashes=tuple(_beat_content_hash(t) for t in texts),
                )
            )
    return trajectories


# ---------------------------------------------------------------------------
# Unified Training & Held-Out Evaluation
# ---------------------------------------------------------------------------


@dataclass
class AblationConfig:
    d_0: int = 64
    num_characters: int = 96
    num_trajectories: int = 40
    epochs: int = 6
    dynamics_epochs: int = 8
    batch_size: int = 16
    lr: float = 5e-4
    dynamics_lr: float = 2e-3
    polar_weight: float = 0.005
    ortho_weight: float = 0.05
    ema_decay: float = 0.996
    patience: int = 4
    min_eligible_negatives: int = 20
    seed: int = 42
    device: str = "cpu"
    variants: tuple[VariantName, ...] = VARIANT_NAMES


def _sample_mask(
    valid_mask: Tensor,
    generator: torch.Generator,
    *,
    active_slot_indices: Sequence[int] | None = None,
) -> Tensor:
    bsz, n_slots = valid_mask.shape
    bg_idx = ALL_SLOT_NAMES.index("socioeconomic_background")
    active = (
        list(active_slot_indices)
        if active_slot_indices is not None
        else list(range(n_slots))
    )
    active_set = set(active)
    masked = torch.zeros_like(valid_mask)
    probs = torch.rand((bsz, n_slots), generator=generator, device=valid_mask.device)
    for b in range(bsz):
        valid_ids = [idx for idx in active if bool(valid_mask[b, idx].item())]
        if len(valid_ids) < 2:
            continue
        if bg_idx in active_set and probs[b, bg_idx] < 0.6 and bool(valid_mask[b, bg_idx].item()):
            masked[b, bg_idx] = True
        else:
            pick = valid_ids[int((probs[b, 0] * len(valid_ids)).item()) % len(valid_ids)]
            masked[b, pick] = True
        if len(valid_ids) >= 4 and probs[b, 1] < 0.35:
            others = [idx for idx in valid_ids if not bool(masked[b, idx].item())]
            if len(others) >= 2:
                pick2 = others[int((probs[b, 2] * len(others)).item()) % len(others)]
                masked[b, pick2] = True
    return masked


def _deterministic_dev_mask(
    valid_mask: Tensor,
    *,
    active_slot_indices: Sequence[int] | None = None,
) -> Tensor:
    masked = torch.zeros_like(valid_mask)
    bg_idx = ALL_SLOT_NAMES.index("socioeconomic_background")
    pol_idx = ALL_SLOT_NAMES.index("decision_policy")
    active = (
        list(active_slot_indices)
        if active_slot_indices is not None
        else list(range(valid_mask.size(1)))
    )
    active_set = set(active)
    for b in range(len(valid_mask)):
        obs = [idx for idx in active if bool(valid_mask[b, idx].item())]
        if len(obs) < 2:
            continue
        if bg_idx in active_set and bool(valid_mask[b, bg_idx].item()):
            masked[b, bg_idx] = True
        if (
            b % 2 == 1
            and pol_idx in active_set
            and bool(valid_mask[b, pol_idx].item())
            and (len(obs) >= 3 or not bool(masked[b, bg_idx].item()))
        ):
            masked[b, pol_idx] = True
        if not any(bool(masked[b, idx].item()) for idx in obs):
            masked[b, obs[b % len(obs)]] = True
    return masked


def _train_representation(
    model: JEPAAblationModel,
    ds: AblationDataset,
    cfg: AblationConfig,
    device: torch.device,
    seed_offset: int,
) -> dict[str, Any]:
    train_idx = [i for i, s in enumerate(ds.splits) if s == "train"]
    dev_idx = [i for i, s in enumerate(ds.splits) if s == "dev"]
    e0_tr = torch.as_tensor(ds.e0[train_idx], device=device)
    v_tr = torch.as_tensor(ds.valid_mask[train_idx], device=device)
    e0_dev = torch.as_tensor(ds.e0[dev_idx], device=device)
    v_dev = torch.as_tensor(ds.valid_mask[dev_idx], device=device)
    dev_sources = [ds.sources[i] for i in dev_idx]

    active_slot_indices = (
        model._slot_indices_in_all
        if isinstance(model, _SlotJEPAVariantBase)
        else list(range(len(ALL_SLOT_NAMES)))
    )
    dev_mask = _deterministic_dev_mask(v_dev, active_slot_indices=active_slot_indices)
    valid_dev_target_rows = (
        dev_mask[:, active_slot_indices] & v_dev[:, active_slot_indices]
    ).any(dim=1)
    valid_dev_indices = [
        i for i in range(len(dev_idx)) if bool(valid_dev_target_rows[i].item())
    ]
    has_train_targets = bool((v_tr[:, active_slot_indices].sum(dim=1) >= 2).any().item())

    if not valid_dev_indices or not has_train_targets:
        model.eval()
        return {
            "status": "unavailable",
            "unavailable_reason": "no_valid_eval_or_dev_targets",
            "representation_update_steps": 0,
            "best_epoch": None,
            "epochs_run": 0,
            "best_macro_val_loss": None,
            "best_val_loss_by_source": {},
            "early_stopping_criterion": "macro_unweighted_mean_across_sources",
            "epoch_seconds": 0.0,
            "total_train_seconds": 0.0,
            "steering_fit": None,
        }

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=1e-4,
    )
    gen = torch.Generator(device=device).manual_seed(cfg.seed + seed_offset)
    stopper = MacroEarlyStopper(patience=cfg.patience)
    t_start = time.perf_counter()
    representation_update_steps = 0
    valid_dev_sources = [dev_sources[i] for i in valid_dev_indices]

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(len(e0_tr), generator=gen, device=device)
        batch_losses: list[float] = []
        for start in range(0, len(e0_tr), cfg.batch_size):
            b_ids = perm[start:start + cfg.batch_size]
            if len(b_ids) < 4:
                continue
            bx, bv = e0_tr[b_ids], v_tr[b_ids]
            bm = _sample_mask(bv, gen, active_slot_indices=active_slot_indices)
            active_bv = bv[:, active_slot_indices]
            active_bm = bm[:, active_slot_indices] & active_bv
            has_supervised_target = bool(
                (active_bm.any(dim=1) & (active_bv & ~active_bm).any(dim=1)).any().item()
            )
            if not has_supervised_target:
                continue
            optimizer.zero_grad(set_to_none=True)
            loss = model.representation_step_loss(
                bx, bm, bv, polar_weight=cfg.polar_weight, ortho_weight=cfg.ortho_weight
            )
            if not torch.isfinite(loss) or not loss.requires_grad:
                LOGGER.warning(
                    "Skipping non-finite or non-differentiable representation loss (%s, requires_grad=%s) at epoch %d",
                    loss.item(),
                    loss.requires_grad,
                    epoch,
                )
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            model.update_ema(decay=cfg.ema_decay)
            representation_update_steps += 1
            batch_losses.append(float(loss.item()))

        if not batch_losses:
            continue

        model.eval()
        with torch.no_grad():
            per_example = model.eval_representation_loss_per_example(e0_dev, dev_mask, v_dev)
        valid_per_example = per_example[valid_dev_target_rows]
        if not torch.isfinite(valid_per_example).all():
            LOGGER.warning("Skipping non-finite dev validation loss at epoch %d", epoch)
            continue
        _, per_source = compute_macro_source_metric(
            valid_per_example.cpu().numpy(), valid_dev_sources
        )

        _, should_stop = stopper.step(
            epoch,
            per_source,
            model,
            train_loss=float(np.mean(batch_losses)),
        )
        if should_stop:
            break

    total_sec = time.perf_counter() - t_start
    if representation_update_steps == 0 or not stopper.history:
        model.eval()
        reason = (
            f"zero representation update steps "
            f"(train_rows={len(e0_tr)}, batch_size={cfg.batch_size}, min_batch_size=4)"
            if representation_update_steps == 0
            else "no_valid_eval_or_dev_targets"
        )
        return {
            "status": "unavailable",
            "unavailable_reason": reason,
            "representation_update_steps": representation_update_steps,
            "best_epoch": None,
            "epochs_run": 0,
            "best_macro_val_loss": None,
            "best_val_loss_by_source": {},
            "early_stopping_criterion": "macro_unweighted_mean_across_sources",
            "epoch_seconds": 0.0,
            "total_train_seconds": total_sec,
            "steering_fit": None,
        }

    if stopper.best_state is not None:
        model.load_state_dict(stopper.best_state)
    model.eval()

    # For flat_512_tclewm, fit post-hoc linear steering strictly on dev (never eval)
    steering_info: dict[str, Any] | None = None
    if isinstance(model, Flat512TCLeWMVariant):
        y_dev = torch.as_tensor(ds.setting_labels[dev_idx], device=device)
        steering_info = model.fit_steering_directions(e0_dev, v_dev, y_dev, split_name="dev")

    epochs_run = len(stopper.history)
    return {
        "status": "ok",
        "unavailable_reason": None,
        "representation_update_steps": representation_update_steps,
        "best_epoch": stopper.best_epoch,
        "epochs_run": epochs_run,
        "best_macro_val_loss": stopper.best_macro,
        "best_val_loss_by_source": stopper.best_per_source,
        "early_stopping_criterion": "macro_unweighted_mean_across_sources",
        "epoch_seconds": total_sec / max(1, epochs_run),
        "total_train_seconds": total_sec,
        "steering_fit": steering_info,
    }


def _mean_energy_score_against_pool(
    atoms: Tensor,
    weights: Tensor,
    neg_vecs: list[Tensor],
    *,
    chunk_size: int = 256,
) -> float:
    """Compute exact mean K-MDN energy score over the full negative pool in bounded memory."""
    total = 0.0
    count = len(neg_vecs)
    for start in range(0, count, chunk_size):
        chunk = torch.stack(neg_vecs[start:start + chunk_size], dim=0)
        chunk_es = float(
            energy_score_loss(
                atoms.expand(len(chunk), -1, -1),
                weights.expand(len(chunk), -1),
                chunk,
            ).item()
        )
        total += chunk_es * len(chunk)
    return total / max(1, count)


def _train_and_eval_dynamics(
    model: JEPAAblationModel,
    trajectories: list[AblationTrajectory],
    cfg: AblationConfig,
    device: torch.device,
    seed_offset: int = 0,
) -> dict[str, Any]:
    try:
        _validate_trajectory_embeddings(trajectories)
    except ValueError:
        return {
            "status": "unavailable",
            "unavailable_reason": "nonfinite_dynamics_metrics",
            "dynamics_conditioning_mode": "beat_only",
            "fake_story_context_stuffing": False,
            "energy_score": None,
            "hard_negative_energy_score": None,
            "energy_score_lift_vs_negatives": None,
            "cosine_lift_vs_negatives": None,
            "cosine_lift_vs_static": None,
            "recall_at_10": None,
            "dynamics_update_steps": 0,
            "eligible_queries": 0,
            "n_eval_queries": 0,
            "skipped_queries": 0,
        }

    # Canonicalize trajectory order so training and evaluation are invariant to input shard order.
    dev_trajs = sorted((t for t in trajectories if t.split == "dev"), key=lambda t: t.story_id)
    eval_trajs = sorted((t for t in trajectories if t.split == "eval"), key=lambda t: t.story_id)
    dyn_modules = model._dynamics_modules()
    dyn_params = [p for m in dyn_modules for p in m.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(dyn_params, lr=cfg.dynamics_lr, weight_decay=1e-4)

    # Keep representation encoder frozen in eval mode while beat-only dynamics head trains.
    model.eval()
    dev_tensors = [torch.as_tensor(t.beat_e0, device=device) for t in dev_trajs]
    torch.manual_seed(cfg.seed + seed_offset + 500)
    rng = random.Random(cfg.seed + seed_offset + 500)
    dynamics_update_steps = 0

    for _ in range(cfg.dynamics_epochs):
        for m in dyn_modules:
            m.train()
        order = list(range(len(dev_tensors)))
        rng.shuffle(order)
        by_len: dict[int, list[Tensor]] = defaultdict(list)
        for idx in order:
            by_len[len(dev_tensors[idx])].append(dev_tensors[idx])
        for seq_len in sorted(by_len):
            seq_list = by_len[seq_len]
            for start in range(0, len(seq_list), cfg.batch_size):
                batch = torch.stack(seq_list[start:start + cfg.batch_size], dim=0)
                if len(batch) < 2 or batch.size(1) < 3:
                    continue
                optimizer.zero_grad(set_to_none=True)
                raw_seq = model.encode_beat_raw(batch)
                beats = F.normalize(raw_seq, dim=-1)
                all_cands = beats.reshape(-1, beats.size(-1)).detach()

                e_losses: list[Tensor] = []
                nce_losses: list[Tensor] = []
                for t in range(1, batch.size(1) - 1):
                    prefix = beats[:, :t + 1]
                    target = beats[:, t + 1]
                    atoms, weights = model.predict_next_beat_from_latents(prefix, control=None)
                    e_losses.append(energy_score_loss(atoms, weights, target.detach()))
                    pred_dir = F.normalize((atoms * weights.unsqueeze(-1)).sum(dim=1), dim=-1)
                    logits = pred_dir @ all_cands.T / 0.1
                    target_cols = torch.arange(batch.size(0), device=device) * batch.size(1) + (t + 1)
                    nce_losses.append(F.cross_entropy(logits, target_cols))

                # tc_sigreg_loss already mean-centers each temporal window.
                tc_loss = tc_sigreg_loss(raw_seq, window_size=min(4, batch.size(1)))
                pr_loss = polar_reg_loss(raw_seq.reshape(-1, raw_seq.size(-1)))
                loss = (
                    torch.stack(e_losses).mean()
                    + 0.5 * torch.stack(nce_losses).mean()
                    + 0.01 * tc_loss
                    + 0.0005 * pr_loss
                )
                if not torch.isfinite(loss) or not loss.requires_grad:
                    LOGGER.warning(
                        "Skipping non-finite or non-differentiable dynamics loss (%s, requires_grad=%s)",
                        loss.item(),
                        loss.requires_grad,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(dyn_params, 2.0)
                optimizer.step()
                dynamics_update_steps += 1

    # Held-out evaluation on untouched eval split with order-independent deduplicated negatives
    for m in dyn_modules:
        m.eval()
    with torch.no_grad():
        encoded: list[tuple[AblationTrajectory, Tensor]] = []
        by_source: dict[str, list[tuple[str, int, int, str, Tensor]]] = defaultdict(list)
        for s_idx, traj in enumerate(eval_trajs):
            beat_t = torch.as_tensor(traj.beat_e0, device=device)
            z = model.encode_beat(beat_t)
            encoded.append((traj, z))
            for b_idx in range(len(z)):
                by_source[traj.source_id].append(
                    (traj.beat_hashes[b_idx], s_idx, b_idx, traj.story_id, z[b_idx])
                )
        for src in by_source:
            by_source[src].sort(key=lambda item: (item[0], item[3], item[2]))

        pos_energies: list[float] = []
        neg_energies: list[float] = []
        pos_cosines: list[float] = []
        neg_cosines: list[float] = []
        static_cosines: list[float] = []
        recalls_at_10: list[float] = []
        skipped_queries = 0

        for s_idx, (traj, z) in enumerate(encoded):
            source_cands = by_source[traj.source_id]
            for t in range(1, len(z) - 1):
                target_vec = z[t + 1]
                excluded = set(traj.beat_hashes[:t + 1]) | {traj.beat_hashes[t + 1]}
                seen_neg: set[str] = set()
                neg_vecs: list[Tensor] = []
                for ch, cs, cb, _story_id, cv in source_cands:
                    if cs == s_idx and cb <= t + 1:
                        continue
                    if ch in excluded or ch in seen_neg:
                        continue
                    seen_neg.add(ch)
                    neg_vecs.append(cv)

                if len(neg_vecs) < cfg.min_eligible_negatives:
                    skipped_queries += 1
                    continue

                pool = torch.stack([target_vec, *neg_vecs], dim=0)
                atoms, weights = model.predict_next_beat_from_latents(
                    z[:t + 1].unsqueeze(0), control=None
                )
                # Router-weighted cosine similarity over the full deterministic negative pool
                sims = (weights[0].unsqueeze(-1) * (atoms[0] @ pool.T)).sum(dim=0)
                pos_cos = float(sims[0].item())
                neg_cos = float(sims[1:].mean().item())
                static_cos = float((z[t] @ target_vec).item())

                # K-MDN Energy Score (lower is better) over the exact same full negative pool
                pos_es = float(energy_score_loss(atoms, weights, target_vec.unsqueeze(0)).item())
                neg_es = _mean_energy_score_against_pool(atoms, weights, neg_vecs)
                topk = sims.topk(min(10, len(sims))).indices.cpu().tolist()

                pos_energies.append(pos_es)
                neg_energies.append(neg_es)
                pos_cosines.append(pos_cos)
                neg_cosines.append(neg_cos)
                static_cosines.append(static_cos)
                recalls_at_10.append(1.0 if 0 in topk else 0.0)

    eligible_queries = len(pos_energies)
    reasons: list[str] = []
    if dynamics_update_steps == 0:
        reasons.append("zero_dynamics_update_steps")
    if eligible_queries == 0:
        reasons.append("zero_eligible_queries")

    if reasons:
        return {
            "status": "unavailable",
            "unavailable_reason": "_and_".join(reasons),
            "dynamics_conditioning_mode": "beat_only",
            "fake_story_context_stuffing": False,
            "energy_score": None,
            "hard_negative_energy_score": None,
            "energy_score_lift_vs_negatives": None,
            "cosine_lift_vs_negatives": None,
            "cosine_lift_vs_static": None,
            "recall_at_10": None,
            "dynamics_update_steps": dynamics_update_steps,
            "eligible_queries": eligible_queries,
            "n_eval_queries": eligible_queries,
            "skipped_queries": skipped_queries,
        }

    mean_pos_es = float(np.mean(pos_energies))
    mean_neg_es = float(np.mean(neg_energies))
    mean_pos_cos = float(np.mean(pos_cosines))
    mean_neg_cos = float(np.mean(neg_cosines))
    mean_static_cos = float(np.mean(static_cosines))
    recall_10 = float(np.mean(recalls_at_10))
    es_lift = mean_neg_es - mean_pos_es
    cos_lift = mean_pos_cos - mean_neg_cos
    static_lift = mean_pos_cos - mean_static_cos

    if not all(
        math.isfinite(v)
        for v in (mean_pos_es, mean_neg_es, es_lift, cos_lift, static_lift, recall_10)
    ):
        return {
            "status": "unavailable",
            "unavailable_reason": "nonfinite_dynamics_metrics",
            "dynamics_conditioning_mode": "beat_only",
            "fake_story_context_stuffing": False,
            "energy_score": None,
            "hard_negative_energy_score": None,
            "energy_score_lift_vs_negatives": None,
            "cosine_lift_vs_negatives": None,
            "cosine_lift_vs_static": None,
            "recall_at_10": None,
            "dynamics_update_steps": dynamics_update_steps,
            "eligible_queries": eligible_queries,
            "n_eval_queries": eligible_queries,
            "skipped_queries": skipped_queries,
        }

    return {
        "status": "ok",
        "unavailable_reason": None,
        "dynamics_conditioning_mode": "beat_only",
        "fake_story_context_stuffing": False,
        "energy_score": mean_pos_es,
        "hard_negative_energy_score": mean_neg_es,
        "energy_score_lift_vs_negatives": es_lift,
        "cosine_lift_vs_negatives": cos_lift,
        "cosine_lift_vs_static": static_lift,
        "recall_at_10": recall_10,
        "dynamics_update_steps": dynamics_update_steps,
        "eligible_queries": eligible_queries,
        "n_eval_queries": eligible_queries,
        "skipped_queries": skipped_queries,
    }


@torch.no_grad()
def _evaluate_heldout_representation(
    model: JEPAAblationModel,
    ds: AblationDataset,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate counterfactual swap transfer and franchise-leakage invariance on untouched eval."""
    model.eval()
    dev_idx = [i for i, s in enumerate(ds.splits) if s == "dev"]
    eval_idx = [i for i, s in enumerate(ds.splits) if s == "eval"]

    e0_dev = torch.as_tensor(ds.e0[dev_idx], device=device)
    v_dev = torch.as_tensor(ds.valid_mask[dev_idx], device=device)
    y_dev = torch.as_tensor(ds.setting_labels[dev_idx], device=device)

    e0_ev = torch.as_tensor(ds.e0[eval_idx], device=device)
    v_ev = torch.as_tensor(ds.valid_mask[eval_idx], device=device)
    y_ev = torch.as_tensor(ds.setting_labels[eval_idx], device=device)

    # 1. Genuine franchise-ID 1-NN leakage probe on disjoint held-out eval franchises,
    #    plus separate source_id and setting_genre leakage diagnostics (dev -> eval).
    #    Determine scorable eval rows purely from observed non-world core input slots so ALL
    #    variants are compared on the exact same eligible query and candidate pool.
    dev_enc = model.encode(e0_dev, v_dev)
    ev_enc = model.encode(e0_ev, v_ev)

    eval_fids = ds.eval_franchise_ids
    non_world_core_idx = [ALL_SLOT_NAMES.index(s) for s in NON_WORLD_CORE_SLOTS]
    scorable_eval_mask = v_ev[:, non_world_core_idx].any(dim=-1)
    scorable_indices = [
        i for i in range(len(eval_fids)) if bool(scorable_eval_mask[i].item())
    ]
    fid_counts = Counter(eval_fids[i] for i in scorable_indices)
    n_scorable_eval = len(scorable_indices)
    eligible_idx = (
        [i for i in scorable_indices if fid_counts[eval_fids[i]] >= 2]
        if n_scorable_eval >= 2
        else []
    )

    raw_nw = ev_enc["non_world"].float()
    nw_finite = torch.isfinite(raw_nw).all(dim=-1)
    nw_norms = torch.where(
        nw_finite,
        raw_nw.norm(dim=-1),
        torch.zeros(len(raw_nw), device=raw_nw.device, dtype=raw_nw.dtype),
    )
    valid_nw_mask = nw_finite & (nw_norms > 1e-8)

    if not eligible_idx:
        franchise_leakage_acc: float | None = None
        franchise_chance: float | None = None
        leakage_status = "unavailable"
        leakage_unavailable_reason: str | None = "zero_eligible_eval_franchise_queries"
        excess_over_chance: float | None = None
    elif not bool(valid_nw_mask[scorable_eval_mask].all().item()):
        franchise_leakage_acc = None
        franchise_chance = None
        leakage_status = "unavailable"
        leakage_unavailable_reason = "degenerate_non_world_representation"
        excess_over_chance = None
    else:
        safe_nw = torch.where(scorable_eval_mask.unsqueeze(-1), raw_nw, torch.zeros_like(raw_nw))
        z_ev = F.normalize(safe_nw, dim=-1)
        sim = z_ev @ z_ev.T
        sim[:, ~scorable_eval_mask] = -float("inf")
        sim.fill_diagonal_(-float("inf"))
        hits = sum(
            1 for i in eligible_idx if eval_fids[int(sim[i].argmax().item())] == eval_fids[i]
        )
        franchise_leakage_acc = float(hits / len(eligible_idx))
        franchise_chance = float(
            np.mean([(fid_counts[eval_fids[i]] - 1) / (n_scorable_eval - 1) for i in eligible_idx])
        )
        leakage_status = "ok"
        leakage_unavailable_reason = None
        excess_over_chance = float(max(0.0, franchise_leakage_acc - franchise_chance))

    unique_sources = sorted(set(ds.sources))
    src_to_id = {src: i for i, src in enumerate(unique_sources)}
    src_dev = torch.tensor([src_to_id[ds.sources[i]] for i in dev_idx], device=device, dtype=torch.long)
    src_ev = torch.tensor([src_to_id[ds.sources[i]] for i in eval_idx], device=device, dtype=torch.long)

    probes_finite = bool(
        torch.isfinite(dev_enc["non_world"]).all().item()
        and torch.isfinite(ev_enc["non_world"]).all().item()
    )
    if probes_finite:
        source_leakage_acc: float | None = float(
            setting_leakage_probe(dev_enc["non_world"], src_dev, ev_enc["non_world"], src_ev)
        )
        setting_leakage_acc: float | None = float(
            setting_leakage_probe(dev_enc["non_world"], y_dev, ev_enc["non_world"], y_ev)
        )
    else:
        source_leakage_acc = None
        setting_leakage_acc = None
    source_chance = 1.0 / max(1, len(unique_sources))
    setting_chance = 1.0 / len(SETTINGS)

    leakage_metrics = {
        "status": leakage_status,
        "unavailable_reason": leakage_unavailable_reason,
        "probe_accuracy": franchise_leakage_acc,
        "franchise_leakage_acc": franchise_leakage_acc,
        "franchise_chance_accuracy": franchise_chance,
        "franchise_probe_target": "franchise_id",
        "franchise_probe_method": "same_franchise_1nn_cosine",
        "n_eligible_franchise_queries": len(eligible_idx),
        "source_leakage_acc": source_leakage_acc,
        "source_chance_accuracy": float(source_chance),
        "setting_leakage_acc": setting_leakage_acc,
        "setting_chance_accuracy": float(setting_chance),
        "chance_accuracy": franchise_chance,
        "excess_over_chance": excess_over_chance,
        "n_dev_fit": len(dev_idx),
        "n_eval": len(eval_idx),
    }

    # 2. Counterfactual swap transfer on untouched scorable eval rows with wrong-target control.
    #    Derive a shared swap population requiring dev world-core evidence for BOTH the requested
    #    target setting AND the wrong-target control setting, and validate those exact centroids.
    world_core_idx = [ALL_SLOT_NAMES.index(s) for s in _WORLD_CORE_SLOTS]
    dev_world_mask = v_dev[:, world_core_idx].any(dim=-1)
    dev_supported_input_settings: set[int] = {
        c for c in range(len(SETTINGS)) if bool(((y_dev == c) & dev_world_mask).any().item())
    }

    supported_swap_positions: list[int] = []
    for pos in scorable_indices:
        src_s = int(ds.setting_labels[eval_idx[pos]])
        tgt_s = (src_s + 1) % len(SETTINGS)
        wrong_s = (src_s + 2) % len(SETTINGS)
        if tgt_s in dev_supported_input_settings and wrong_s in dev_supported_input_settings:
            supported_swap_positions.append(pos)

    if not scorable_indices or not dev_supported_input_settings or not supported_swap_positions:
        if not scorable_indices:
            swap_reason = "zero_scorable_eval_rows"
        elif not dev_supported_input_settings:
            swap_reason = "zero_dev_world_observations"
        else:
            swap_reason = "no_supported_swap_targets"
        swap_metrics = {
            "status": "unavailable",
            "unavailable_reason": swap_reason,
            "target_shift_magnitude": None,
            "target_alignment_before": None,
            "target_alignment_after": None,
            "target_alignment_gain": None,
            "wrong_target_alignment_before": None,
            "wrong_target_alignment_after": None,
            "wrong_target_alignment_gain": None,
            "wrong_target_control": None,
            "non_target_preservation": None,
            "non_target_leakage": None,
            "swap_transfer_score": None,
            "n_swaps": 0,
        }
        return swap_metrics, leakage_metrics

    swap_pos_tensor = torch.tensor(supported_swap_positions, device=device, dtype=torch.long)
    scorable_eval_idx = [eval_idx[i] for i in supported_swap_positions]
    e0_ev_s = e0_ev[swap_pos_tensor]
    v_ev_s = v_ev[swap_pos_tensor]
    src_settings = ds.setting_labels[scorable_eval_idx]
    tgt_settings = (src_settings + 1) % len(SETTINGS)
    wrong_settings = (src_settings + 2) % len(SETTINGS)
    setting_queries = torch.as_tensor(ds.setting_query_e0, device=device)
    tgt_query_e0 = setting_queries[torch.as_tensor(tgt_settings, device=device)]

    steering_dir: Tensor | None = None
    if isinstance(model, Flat512TCLeWMVariant) and model._steering_centroids:
        zero = torch.zeros(512)
        dirs = [
            model._steering_centroids.get(int(t), zero) - model._steering_centroids.get(int(s), zero)
            for s, t in zip(src_settings, tgt_settings, strict=True)
        ]
        steering_dir = torch.stack(dirs, dim=0).to(device)

    swapped = model.swap_axis(
        e0_ev_s, tgt_query_e0, valid_mask=v_ev_s, axis="setting_genre", steering_direction=steering_dir
    )
    # Dev-fitted target-setting centroids (strictly from dev rows with observed world slots)
    # measure directional alignment toward the requested target setting minus alignment toward a wrong target.
    world_dim = dev_enc["world"].size(-1)
    dev_world_centroids = torch.zeros((len(SETTINGS), world_dim), device=device, dtype=dev_enc["world"].dtype)
    for c in dev_supported_input_settings:
        c_mask = (y_dev == c) & dev_world_mask
        mean_vec = dev_enc["world"][c_mask].mean(dim=0)
        if torch.isfinite(mean_vec).all().item() and mean_vec.norm().item() > 1e-8:
            dev_world_centroids[c] = F.normalize(mean_vec, dim=-1)
    tgt_centroids = dev_world_centroids[torch.as_tensor(tgt_settings, device=device)]
    wrong_centroids = dev_world_centroids[torch.as_tensor(wrong_settings, device=device)]

    target_align_before = float(
        F.cosine_similarity(swapped["pre_world"], tgt_centroids, dim=-1).mean().item()
    )
    target_align_after = float(
        F.cosine_similarity(swapped["post_world"], tgt_centroids, dim=-1).mean().item()
    )
    target_alignment_gain = target_align_after - target_align_before

    wrong_align_before = float(
        F.cosine_similarity(swapped["pre_world"], wrong_centroids, dim=-1).mean().item()
    )
    wrong_align_after = float(
        F.cosine_similarity(swapped["post_world"], wrong_centroids, dim=-1).mean().item()
    )
    wrong_target_alignment_gain = wrong_align_after - wrong_align_before
    wrong_target_control = target_alignment_gain - wrong_target_alignment_gain

    target_shift = float(
        (1.0 - F.cosine_similarity(swapped["post_world"], swapped["pre_world"], dim=-1))
        .mean()
        .item()
    )
    non_target_pres = float(
        F.cosine_similarity(swapped["post_non_world"], swapped["pre_non_world"], dim=-1)
        .mean()
        .item()
    )
    non_target_leak = float(max(0.0, 1.0 - non_target_pres))
    controlled_gain = max(0.0, min(target_alignment_gain, wrong_target_control))
    swap_transfer_score = float(controlled_gain * max(0.0, non_target_pres))

    centroids_nonzero = bool(
        torch.isfinite(tgt_centroids).all().item()
        and torch.isfinite(wrong_centroids).all().item()
        and (tgt_centroids.norm(dim=-1) > 1e-8).all().item()
        and (wrong_centroids.norm(dim=-1) > 1e-8).all().item()
    )
    swap_vals_finite = all(
        math.isfinite(v)
        for v in (
            target_shift,
            target_align_before,
            target_align_after,
            target_alignment_gain,
            wrong_align_before,
            wrong_align_after,
            wrong_target_alignment_gain,
            wrong_target_control,
            non_target_pres,
            non_target_leak,
            swap_transfer_score,
        )
    )
    if not centroids_nonzero or not swap_vals_finite:
        swap_metrics = {
            "status": "unavailable",
            "unavailable_reason": "degenerate_swap_representation",
            "target_shift_magnitude": None,
            "target_alignment_before": None,
            "target_alignment_after": None,
            "target_alignment_gain": None,
            "wrong_target_alignment_before": None,
            "wrong_target_alignment_after": None,
            "wrong_target_alignment_gain": None,
            "wrong_target_control": None,
            "non_target_preservation": None,
            "non_target_leakage": None,
            "swap_transfer_score": None,
            "n_swaps": 0,
        }
        return swap_metrics, leakage_metrics

    swap_metrics = {
        "status": "ok",
        "unavailable_reason": None,
        "target_shift_magnitude": target_shift,
        "target_alignment_before": target_align_before,
        "target_alignment_after": target_align_after,
        "target_alignment_gain": target_alignment_gain,
        "wrong_target_alignment_before": wrong_align_before,
        "wrong_target_alignment_after": wrong_align_after,
        "wrong_target_alignment_gain": wrong_target_alignment_gain,
        "wrong_target_control": wrong_target_control,
        "non_target_preservation": non_target_pres,
        "non_target_leakage": non_target_leak,
        "swap_transfer_score": swap_transfer_score,
        "n_swaps": len(scorable_eval_idx),
    }
    return swap_metrics, leakage_metrics


def evaluate_ablation_decision(variant_results: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Explicit Wave 2 decision rule: keep slots only if they beat BOTH simpler baselines."""
    baselines = ("lrc_2stream", "flat_512_tclewm")
    slot_variants = ("v5_slots_11", "v5_slots_6")
    present_baselines = [b for b in baselines if b in variant_results]

    def _swap_score(name: str) -> float:
        return float(variant_results[name]["counterfactual_swap_transfer"]["swap_transfer_score"])

    def _leak_acc(name: str) -> float:
        lk = variant_results[name]["franchise_leakage_invariance"]
        return float(lk.get("franchise_leakage_acc", lk["probe_accuracy"]))

    representation_unavailable: list[str] = []
    dynamics_unavailable: list[str] = []
    for name, res in variant_results.items():
        tr = res.get("training")
        sw = res.get("counterfactual_swap_transfer")
        lk = res.get("franchise_leakage_invariance")
        if (
            (
                isinstance(tr, dict)
                and (tr.get("status") == "unavailable" or tr.get("representation_update_steps") == 0)
            )
            or (
                isinstance(sw, dict)
                and (sw.get("status") == "unavailable" or sw.get("swap_transfer_score") is None)
            )
            or (
                isinstance(lk, dict)
                and (
                    lk.get("status") == "unavailable"
                    or lk.get("franchise_leakage_acc", lk.get("probe_accuracy")) is None
                )
            )
        ):
            representation_unavailable.append(name)
        dy = res.get("dynamics_forecast_lift")
        if isinstance(dy, dict) and (
            dy.get("status") == "unavailable"
            or dy.get("dynamics_update_steps") == 0
            or dy.get("eligible_queries") == 0
            or dy.get("energy_score_lift_vs_negatives") is None
        ):
            dynamics_unavailable.append(name)

    warnings: list[str] = []
    if representation_unavailable:
        warnings.append(
            f"Representation training or held-out franchise probe unavailable (zero update steps "
            f"or zero eligible eval franchise queries) for variants: "
            f"{', '.join(representation_unavailable)}; architecture recommendation withheld."
        )
    if dynamics_unavailable:
        warnings.append(
            f"Dynamics forecast metrics unavailable (zero update steps or zero eligible queries) "
            f"for variants: {', '.join(dynamics_unavailable)}."
        )

    if representation_unavailable:
        return {
            "verdict": "unavailable",
            "recommended_variant": None,
            "slot_model_justified": None,
            "winning_slot_variant": None,
            "winning_baseline_if_not_justified": None,
            "slot_checks": {},
            "representation_unavailable_variants": representation_unavailable,
            "dynamics_unavailable_variants": dynamics_unavailable,
            "warnings": warnings,
            "recommendation": (
                f"Withheld: representation training or held-out franchise probe unavailable for "
                f"{', '.join(representation_unavailable)}. [WARNING: {' '.join(warnings)}]"
            ),
        }

    best_base_swap = max((_swap_score(b) for b in present_baselines), default=0.0)
    best_base_leak = min((_leak_acc(b) for b in present_baselines), default=1.0)

    checks: dict[str, dict[str, bool]] = {}
    passing_slots: list[str] = []
    for sv in slot_variants:
        if sv not in variant_results:
            continue
        beats_swap = _swap_score(sv) > best_base_swap
        beats_leak = _leak_acc(sv) < best_base_leak
        both = beats_swap and beats_leak
        checks[sv] = {
            "beats_both_baselines_swap_transfer": beats_swap,
            "beats_both_baselines_franchise_leakage": beats_leak,
            "beats_both_criteria": both,
        }
        if both:
            passing_slots.append(sv)

    present_slots = [sv for sv in slot_variants if sv in variant_results]
    baselines_phrase = " and ".join(present_baselines) if present_baselines else "both baselines"
    if len(present_slots) == 1:
        slots_not_justified_phrase = f"{present_slots[0]} did not"
    elif len(present_slots) == 2:
        slots_not_justified_phrase = f"neither {present_slots[0]} nor {present_slots[1]}"
    elif present_slots:
        slots_not_justified_phrase = f"none of ({', '.join(present_slots)})"
    else:
        slots_not_justified_phrase = "no evaluated slot variant"

    warn_suffix = f" [WARNING: {' '.join(warnings)}]" if warnings else ""
    if passing_slots:
        winner = max(passing_slots, key=lambda n: (_swap_score(n), -_leak_acc(n)))
        return {
            "verdict": "slots_justified",
            "recommended_variant": winner,
            "slot_model_justified": True,
            "winning_slot_variant": winner,
            "winning_baseline_if_not_justified": None,
            "slot_checks": checks,
            "representation_unavailable_variants": [],
            "dynamics_unavailable_variants": dynamics_unavailable,
            "warnings": warnings,
            "recommendation": (
                f"Keep {winner}: beats both {baselines_phrase} on "
                f"counterfactual swap transfer and franchise-leakage invariance.{warn_suffix}"
            ),
        }

    best_baseline = (
        max(present_baselines, key=lambda n: (_swap_score(n), -_leak_acc(n)))
        if present_baselines
        else None
    )
    return {
        "verdict": "baseline_preferred",
        "recommended_variant": best_baseline,
        "slot_model_justified": False,
        "winning_slot_variant": None,
        "winning_baseline_if_not_justified": best_baseline,
        "slot_checks": checks,
        "representation_unavailable_variants": [],
        "dynamics_unavailable_variants": dynamics_unavailable,
        "warnings": warnings,
        "recommendation": (
            f"Do NOT assume explicit slots are justified: {slots_not_justified_phrase} "
            f"beat both baselines on swap transfer and franchise-leakage invariance; "
            f"leading simpler baseline is {best_baseline}.{warn_suffix}"
        ),
    }


def _compute_effective_run_signature(
    cfg: AblationConfig,
    ds: AblationDataset,
    *,
    allow_synthetic_smoke: bool,
    dynamics_conditioning_mode: str,
    caller_run_signature: str | None,
) -> str:
    """Compute a deterministic, non-empty run signature bound to schema, config, and ALL effective inputs."""
    arr_hasher = hashlib.blake2b(digest_size=32)
    e0_c = np.ascontiguousarray(ds.e0, dtype=np.float32)
    vm_c = np.ascontiguousarray(ds.valid_mask, dtype=np.bool_)
    sl_c = np.ascontiguousarray(ds.setting_labels, dtype=np.int64)
    sq_c = np.ascontiguousarray(ds.setting_query_e0, dtype=np.float32)

    for tag, arr in (
        (b"e0", e0_c),
        (b"valid_mask", vm_c),
        (b"setting_labels", sl_c),
        (b"setting_query_e0", sq_c),
    ):
        arr_hasher.update(tag)
        arr_hasher.update(b"\x00")
        arr_hasher.update(repr(arr.shape).encode("utf-8"))
        arr_hasher.update(b"\x00")
        arr_hasher.update(arr.tobytes())
        arr_hasher.update(b"\x00")

    for tag, seq in (
        (b"splits", ds.splits),
        (b"sources", ds.sources),
        (b"franchise_ids", ds.franchise_ids),
        (b"eval_franchise_ids", ds.eval_franchise_ids),
    ):
        arr_hasher.update(tag)
        arr_hasher.update(b"\x00")
        arr_hasher.update(json.dumps(list(seq), ensure_ascii=False).encode("utf-8"))
        arr_hasher.update(b"\x00")

    arr_hasher.update(b"trajectories\x00")
    for traj in sorted(
        ds.trajectories,
        key=lambda t: (t.split, t.story_id, t.franchise_component_id, t.source_id),
    ):
        meta_json = json.dumps(
            [
                traj.story_id,
                traj.franchise_component_id,
                traj.split,
                traj.source_id,
                list(traj.beat_hashes),
            ],
            ensure_ascii=False,
        )
        arr_hasher.update(meta_json.encode("utf-8"))
        arr_hasher.update(b"\x00")
        beat_c = np.ascontiguousarray(traj.beat_e0, dtype=np.float32)
        arr_hasher.update(repr(beat_c.shape).encode("utf-8"))
        arr_hasher.update(b"\x00")
        arr_hasher.update(beat_c.tobytes())
        arr_hasher.update(b"\x00")

    payload = {
        "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
        "dynamics_conditioning_mode": dynamics_conditioning_mode,
        "allow_synthetic_smoke": bool(allow_synthetic_smoke),
        "config": asdict(cfg),
        "character_data_kind": ds.character_data_kind,
        "embedder_spec": ds.embedder_spec,
        "trajectory_sha256": ds.trajectory_sha256,
        "dataset_arrays_digest": arr_hasher.hexdigest(),
        "caller_run_signature": caller_run_signature,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


def _reseed_dynamics_modules(model: JEPAAblationModel, seed: int) -> None:
    """Reset beat-only dynamics modules with a dedicated fixed seed so all variants start identical."""
    cpu_state = torch.random.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        torch.manual_seed(seed)
        for dyn_mod in model._dynamics_modules():
            for sub in dyn_mod.modules():
                reset_fn = getattr(sub, "reset_parameters", None)
                if callable(reset_fn):
                    reset_fn()
    finally:
        torch.random.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def _try_load_variant_checkpoint(
    checkpoint_dir: Path,
    variant: str,
    run_signature: str,
) -> dict[str, Any] | None:
    """Load a completed variant checkpoint only if schema, signature, dynamics mode, JSON, and `.pt` verify."""
    if not isinstance(run_signature, str) or not run_signature:
        return None
    result_ckpt = checkpoint_dir / f"variant_{variant}.json"
    weights_ckpt = checkpoint_dir / f"{variant}.pt"
    if not result_ckpt.is_file() or not weights_ckpt.is_file():
        return None
    if weights_ckpt.stat().st_size == 0:
        LOGGER.warning("Checkpoint %s is zero bytes; rebuilding variant %s", weights_ckpt, variant)
        return None
    try:
        saved = json.loads(result_ckpt.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        LOGGER.warning("Corrupt checkpoint JSON %s (%s); rebuilding variant %s", result_ckpt, exc, variant)
        return None
    if not isinstance(saved, dict):
        return None
    if saved.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
        LOGGER.warning(
            "Checkpoint %s has stale/missing schema version %r (expected %r); rebuilding variant %s",
            result_ckpt,
            saved.get("checkpoint_schema_version"),
            CHECKPOINT_SCHEMA_VERSION,
            variant,
        )
        return None
    saved_sig = saved.get("run_signature")
    if not isinstance(saved_sig, str) or not saved_sig or saved_sig != run_signature:
        return None
    result = saved.get("result")
    if not isinstance(result, dict):
        return None
    dyn = result.get("dynamics_forecast_lift")
    if (
        not isinstance(dyn, dict)
        or dyn.get("dynamics_conditioning_mode") != "beat_only"
        or dyn.get("fake_story_context_stuffing") is not False
    ):
        LOGGER.warning(
            "Checkpoint %s has incompatible dynamics provenance; rebuilding variant %s",
            result_ckpt,
            variant,
        )
        return None
    expected_sha = saved.get("weights_sha256")
    if not isinstance(expected_sha, str) or not expected_sha:
        LOGGER.warning("Checkpoint %s missing weights_sha256; rebuilding variant %s", result_ckpt, variant)
        return None
    try:
        actual_sha = hashlib.sha256(weights_ckpt.read_bytes()).hexdigest()
    except OSError as exc:
        LOGGER.warning("Unreadable checkpoint weights %s (%s); rebuilding variant %s", weights_ckpt, exc, variant)
        return None
    if actual_sha != expected_sha:
        LOGGER.warning(
            "Checkpoint weights digest mismatch for %s (expected %s, got %s); rebuilding variant %s",
            weights_ckpt,
            expected_sha,
            actual_sha,
            variant,
        )
        return None
    try:
        state = torch.load(weights_ckpt, map_location="cpu", weights_only=False)
    except Exception as exc:
        LOGGER.warning("Corrupt checkpoint weights %s (%s); rebuilding variant %s", weights_ckpt, exc, variant)
        return None
    if not isinstance(state, dict) or not state:
        LOGGER.warning("Empty checkpoint weights %s; rebuilding variant %s", weights_ckpt, variant)
        return None
    return result


def _save_variant_checkpoint(
    checkpoint_dir: Path,
    variant: str,
    model: nn.Module,
    run_signature: str,
    result: dict[str, Any],
) -> None:
    """Remove stale receipt, atomically write `.pt` weights, then commit receipt bound to weights SHA-256."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    result_ckpt = checkpoint_dir / f"variant_{variant}.json"
    weights_ckpt = checkpoint_dir / f"{variant}.pt"
    tmp_weights = checkpoint_dir / f".{variant}.pt.tmp"

    if result_ckpt.exists():
        result_ckpt.unlink()

    torch.save(model.state_dict(), tmp_weights)
    weights_sha256 = hashlib.sha256(tmp_weights.read_bytes()).hexdigest()
    os.replace(tmp_weights, weights_ckpt)

    tmp_result = checkpoint_dir / f".variant_{variant}.json.tmp"
    tmp_result.write_text(
        json.dumps(
            {
                "checkpoint_schema_version": CHECKPOINT_SCHEMA_VERSION,
                "run_signature": run_signature,
                "weights_sha256": weights_sha256,
                "result": result,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_result, result_ckpt)


def run_ablation_suite(
    cfg: AblationConfig,
    *,
    trajectories_path: Path | Sequence[Path] | None = None,
    dataset: AblationDataset | None = None,
    checkpoint_dir: Path | None = None,
    resume: bool = False,
    run_signature: str | None = None,
    allow_synthetic_smoke: bool = False,
) -> dict[str, Any]:
    """Run JEPA ablation variants head-to-head and return the structured report."""
    device = torch.device(cfg.device)
    if dataset is None and not allow_synthetic_smoke:
        raise ValueError(
            "Fail-closed provenance guard: dataset is None (synthetic characters are disallowed "
            "unless allow_synthetic_smoke=True)."
        )

    if dataset is not None:
        ds = dataset
        mode = "real_dataset"
    else:
        traj_override: tuple[list[AblationTrajectory], dict[str, Any]] | None = None
        mode = "synthetic"
        if trajectories_path is not None:
            traj_override = load_ablation_trajectories(trajectories_path, d_0=cfg.d_0)
            mode = "trajectories"

        ds = build_synthetic_ablation_dataset(
            num_characters=cfg.num_characters,
            num_trajectories=cfg.num_trajectories,
            d_0=cfg.d_0,
            seed=cfg.seed,
            trajectories_override=traj_override,
        )

    # Always recompute vector-level slot provenance from live arrays and merge conservatively
    # with any cached text-level provenance (never trust cached ds.slot_provenance alone).
    live_vec_prov = compute_slot_provenance(ds.e0, ds.valid_mask)
    slot_prov = _merge_slot_provenance(live_vec_prov, ds.slot_provenance)
    dynamics_conditioning_mode = "beat_only"

    if not allow_synthetic_smoke:
        if ds.character_data_kind != "real":
            raise ValueError(
                f"Fail-closed provenance guard: character_data_kind={ds.character_data_kind!r} "
                f"is not 'real'; pass allow_synthetic_smoke=True for synthetic smoke runs."
            )
        if not is_real_semantic_embedder(ds.embedder_spec):
            raise ValueError(
                f"Fail-closed provenance guard: embedder_spec={ds.embedder_spec!r} is not an "
                f"allowed real semantic embedder ('hf:<model_id>'); hash_ngram_embed and custom "
                f"smoke embedders require allow_synthetic_smoke=True."
            )
        if int(slot_prov.get("invalid_observed_vector_count", 0)) > 0:
            raise ValueError(
                f"Fail-closed provenance guard: invalid_observed_vector_count="
                f"{slot_prov['invalid_observed_vector_count']} > 0 "
                f"(detected zero or non-finite observed slot vectors)."
            )
        if int(slot_prov.get("empty_observed_text_count", 0)) > 0:
            raise ValueError(
                f"Fail-closed provenance guard: empty_observed_text_count="
                f"{slot_prov['empty_observed_text_count']} > 0 "
                f"(detected empty observed slot text)."
            )
        non_dup_pct = float(slot_prov["overall_cross_slot_non_duplicate_pct"])
        if not math.isfinite(non_dup_pct) or non_dup_pct < 95.0:
            raise ValueError(
                f"Fail-closed provenance guard: overall_cross_slot_non_duplicate_pct="
                f"{non_dup_pct:.2f}% < 95.0% (or non-finite; detected duplicated/collapsed slot vectors)."
            )
        _validate_trajectory_embeddings(ds.trajectories)

    effective_run_signature = (
        _compute_effective_run_signature(
            cfg,
            ds,
            allow_synthetic_smoke=allow_synthetic_smoke,
            dynamics_conditioning_mode=dynamics_conditioning_mode,
            caller_run_signature=run_signature,
        )
        if checkpoint_dir is not None
        else None
    )

    effective_d0 = int(ds.e0.shape[2])
    input_provenance = {
        "character_data_kind": ds.character_data_kind,
        "embedder": ds.embedder_spec,
        "d_0": effective_d0,
        "allow_synthetic_smoke": bool(allow_synthetic_smoke),
        "dynamics_conditioning_mode": dynamics_conditioning_mode,
        "fake_story_context_stuffing": False,
        "slot_provenance": slot_prov,
    }
    variant_results: dict[str, dict[str, Any]] = {}
    for variant in cfg.variants:
        if resume and checkpoint_dir is not None and effective_run_signature is not None:
            cached_res = _try_load_variant_checkpoint(
                checkpoint_dir, variant, effective_run_signature
            )
            if cached_res is not None:
                LOGGER.info("Resumed completed variant %s from %s", variant, checkpoint_dir)
                variant_results[variant] = cached_res
                continue

        # Matched seeds & batch ordering across all variants so differences reflect architecture/representation.
        torch.manual_seed(cfg.seed)
        model = build_ablation_model(variant, d_0=effective_d0).to(device)
        if has_per_id_residual_table(model):
            raise RuntimeError(f"Variant {variant!r} violates zero per-ID residual table guardrail")

        train_info = _train_representation(model, ds, cfg, device, seed_offset=0)
        if train_info["status"] != "ok" or train_info["representation_update_steps"] == 0:
            reason = train_info["unavailable_reason"]
            swap_metrics: dict[str, Any] = {
                "status": "unavailable",
                "unavailable_reason": reason,
                "target_shift_magnitude": None,
                "target_alignment_before": None,
                "target_alignment_after": None,
                "target_alignment_gain": None,
                "wrong_target_alignment_before": None,
                "wrong_target_alignment_after": None,
                "wrong_target_alignment_gain": None,
                "wrong_target_control": None,
                "non_target_preservation": None,
                "non_target_leakage": None,
                "swap_transfer_score": None,
                "n_swaps": 0,
            }
            leakage_metrics: dict[str, Any] = {
                "status": "unavailable",
                "unavailable_reason": reason,
                "probe_accuracy": None,
                "franchise_leakage_acc": None,
                "franchise_chance_accuracy": None,
                "franchise_probe_target": "franchise_id",
                "franchise_probe_method": "same_franchise_1nn_cosine",
                "n_eligible_franchise_queries": 0,
                "source_leakage_acc": None,
                "source_chance_accuracy": None,
                "setting_leakage_acc": None,
                "setting_chance_accuracy": None,
                "chance_accuracy": None,
                "excess_over_chance": None,
                "n_dev_fit": 0,
                "n_eval": 0,
            }
        else:
            swap_metrics, leakage_metrics = _evaluate_heldout_representation(model, ds, device)
        # Re-seed decoupled beat-only dynamics modules with a dedicated fixed seed so all 4
        # variants start dynamics training from identical beat-head weights (no encoder RNG drift).
        _reseed_dynamics_modules(model, cfg.seed + 10_000)
        dynamics_metrics = _train_and_eval_dynamics(
            model, ds.trajectories, cfg, device, seed_offset=0
        )
        p_breakdown = model.parameter_breakdown()
        budget_report = {
            **p_breakdown,
            "epoch_seconds": train_info["epoch_seconds"],
            "total_train_seconds": train_info["total_train_seconds"],
            "best_epoch": train_info["best_epoch"],
            "epochs_run": train_info["epochs_run"],
            "representation_update_steps": train_info["representation_update_steps"],
            "representation_status": train_info["status"],
            "has_per_id_residual_table": False,
        }
        v_res = {
            "training": train_info,
            "counterfactual_swap_transfer": swap_metrics,
            "franchise_leakage_invariance": leakage_metrics,
            "dynamics_forecast_lift": dynamics_metrics,
            "budget_report": budget_report,
        }
        variant_results[variant] = v_res

        if checkpoint_dir is not None and effective_run_signature is not None:
            _save_variant_checkpoint(
                checkpoint_dir, variant, model, effective_run_signature, v_res
            )

    decision = evaluate_ablation_decision(variant_results)
    return {
        "mode": mode,
        "input_provenance": input_provenance,
        "config": asdict(cfg),
        "lineage": {
            "build_track": ds.build_track,
            "license_tiers": list(ds.license_tiers),
            "trajectory_sources": list(ds.trajectory_sources),
            "trajectory_sha256": ds.trajectory_sha256,
            "quarantine_checked": True,
        },
        "variants": variant_results,
        "decision": decision,
    }


def _fmt_optional_float(val: float | None, fmt: str) -> str:
    return "N/A" if val is None else format(val, fmt)


def render_ablation_summary_md(report: dict[str, Any]) -> str:
    """Render a concise human-readable Markdown comparison table for Wave 2/3 ablation reports."""
    lineage = report["lineage"]
    decision = report["decision"]
    stats = report.get("dataset_stats")
    is_real_scaleup = isinstance(stats, dict)
    prov = report.get("input_provenance") or {}
    n_variants = len(report["variants"])

    title = (
        f"# Wave 3 Real Character-Sheet + Trajectory {n_variants}-Way JEPA Scale-Up"
        if is_real_scaleup
        else "# Wave 2 JEPA Head-to-Head Ablation Summary"
    )
    char_kind = prov.get("character_data_kind", "real" if is_real_scaleup else "synthetic")
    embedder = str(prov.get("embedder", report.get("embedder", "hash")))
    d_0 = prov.get("d_0", report["config"]["d_0"])
    allow_smoke = bool(prov.get("allow_synthetic_smoke", False))
    dyn_mode = prov.get("dynamics_conditioning_mode", "beat_only")
    slot_prov = prov.get("slot_provenance")

    lines = [
        title,
        "",
        "## Input Provenance",
        "",
    ]
    if allow_smoke or char_kind == "synthetic" or not is_real_semantic_embedder(embedder):
        lines.extend([
            "> **SMOKE TEST ONLY — NOT A VALID ARCHITECTURAL VERDICT** "
            "(synthetic characters and/or non-HF smoke embedder active).",
            "",
        ])
    dyn_note = (
        " (decoupled from character-sheet slots; zero fake `b0/b1` stuffing)"
        if dyn_mode == "beat_only"
        else ""
    )
    lines.extend([
        f"- **Character data:** `{char_kind}`",
        f"- **Embedder:** `{embedder}` (`d_0={d_0}`)",
        f"- **Dynamics conditioning:** `{dyn_mode}`{dyn_note}",
    ])
    if isinstance(slot_prov, dict):
        sparse_ext = slot_prov.get("sparse_extended_slots") or []
        lines.extend([
            f"- **Cross-slot non-duplicate rate:** "
            f"`{slot_prov['overall_cross_slot_non_duplicate_pct']:.1f}%` "
            f"(populated core: `{slot_prov['populated_core_slots']}/6`, "
            f"extended: `{slot_prov['populated_extended_slots']}/5`)",
            f"- **Sparse extended slots (<10% coverage):** "
            f"`{', '.join(sparse_ext) if sparse_ext else 'none'}`",
        ])
        per_slot = slot_prov.get("per_slot")
        if isinstance(per_slot, dict):
            lines.extend([
                "",
                "### Per-Slot Observed Coverage & Uniqueness (All 11 Slots)",
                "",
                "| Slot | Group | Observed | Coverage % | Unique % | Cross-Slot Non-Dup % |",
                "|---|---|---:|---:|---:|---:|",
            ])
            for slot_name in ALL_SLOT_NAMES:
                entry = per_slot.get(slot_name)
                if not isinstance(entry, dict):
                    continue
                obs = f"{entry['observed_count']}/{entry['total_chars']}"
                cov_str = f"{entry['observed_pct']:.1f}%"
                uniq_str = f"{entry['unique_text_pct']:.1f}%"
                non_dup_val = entry.get("cross_slot_non_duplicate_pct")
                non_dup_str = "N/A" if non_dup_val is None else f"{non_dup_val:.1f}%"
                lines.append(
                    f"| `{slot_name}` | `{entry['group']}` | {obs} | {cov_str} | {uniq_str} | {non_dup_str} |"
                )

    lines.extend([
        "",
        "## Lineage Receipt",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Build track:** `{lineage['build_track']}`",
    ])
    lines.append(f"- **License tiers:** `{', '.join(lineage['license_tiers'])}`")
    if "character_sources" in lineage:
        lines.append(f"- **Character sources:** `{', '.join(lineage['character_sources'])}`")
    traj_suffix = (
        f" (`{lineage['num_trajectory_shards']}` shard(s))"
        if "num_trajectory_shards" in lineage
        else ""
    )
    lines.append(f"- **Trajectory sources:** `{', '.join(lineage['trajectory_sources'])}`{traj_suffix}")
    if lineage.get("manifest_sha256"):
        lines.append(f"- **Manifest SHA-256:** `{lineage['manifest_sha256']}`")
    if lineage.get("trajectory_sha256"):
        lines.append(f"- **Trajectories SHA-256:** `{lineage['trajectory_sha256']}`")
    lines.extend([
        f"- **Quarantine checked:** `{lineage.get('quarantine_checked', True)}`",
        f"- **Variants run:** `{', '.join(report['variants'].keys())}`",
        "- **Early stopping:** macro unweighted mean across sources (`best_epoch` per variant)",
        "- **Guardrail:** zero unconstrained per-ID residual tables verified for all variants",
    ])

    if is_real_scaleup:
        lines.extend([
            "",
            "## Real Character Counts (Per Source & Split)",
            "",
            "| Source | train | dev (loop-dev) | eval (audit-dev) | Total |",
            "|---|---:|---:|---:|---:|",
        ])
        for src, counts in sorted(stats["counts_by_source_split"].items()):
            lines.append(
                f"| `{src}` | {counts['train']} | {counts['dev']} | {counts['eval']} | {counts['total']} |"
            )
        fr = stats["franchises_by_split"]
        lines.extend([
            "",
            f"- **Total real characters:** `{stats['total_characters']}` "
            f"(disjoint franchises: train={fr['train']}, dev={fr['dev']}, eval={fr['eval']})",
            f"- **Total real trajectories:** `{stats['total_trajectories']}` "
            f"(dev={stats['trajectories_by_split']['dev']}, eval={stats['trajectories_by_split']['eval']})",
        ])

    lines.extend([
        "",
        "## Held-Out Character-Sheet Representation Eval",
        "",
        "| Variant | Params | Best Ep | Ep Sec | Swap Ctrl | Non-Tgt Pres | Swap Score | Frac Leak ↓ | Src Leak ↓ | Set Leak ↓ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for name, res in report["variants"].items():
        b = res["budget_report"]
        sw = res["counterfactual_swap_transfer"]
        lk = res["franchise_leakage_invariance"]
        best_ep_str = "N/A" if b["best_epoch"] is None else f"{b['best_epoch']}/{b['epochs_run']}"
        lines.append(
            f"| `{name}` | {b['parameter_count']:,} | {best_ep_str} "
            f"| {b['epoch_seconds']:.2f}s | {_fmt_optional_float(sw['wrong_target_control'], '+.3f')} "
            f"| {_fmt_optional_float(sw['non_target_preservation'], '.3f')} "
            f"| {_fmt_optional_float(sw['swap_transfer_score'], '.3f')} "
            f"| {_fmt_optional_float(lk['franchise_leakage_acc'], '.3f')} "
            f"| {_fmt_optional_float(lk['source_leakage_acc'], '.3f')} "
            f"| {_fmt_optional_float(lk['setting_leakage_acc'], '.3f')} |"
        )

    lines.extend([
        "",
        "## Decoupled Beat-Only Dynamics Eval (story_context=None)",
        "",
        "| Variant | Dyn ES Lift ↑ | Dyn Cos Lift ↑ | R@10 |",
        "|---|---:|---:|---:|",
    ])
    for name, res in report["variants"].items():
        dy = res["dynamics_forecast_lift"]
        lines.append(
            f"| `{name}` "
            f"| {_fmt_optional_float(dy['energy_score_lift_vs_negatives'], '+.3f')} "
            f"| {_fmt_optional_float(dy['cosine_lift_vs_negatives'], '+.3f')} "
            f"| {_fmt_optional_float(dy['recall_at_10'], '.3f')} |"
        )

    lines.extend([
        "",
        "## Decision Rule Verdict",
        "",
        f"- **Verdict:** `{decision.get('verdict', 'ok')}`",
        f"- **Recommended variant:** `{decision.get('recommended_variant')}`",
        f"- **Slot model justified:** `{decision['slot_model_justified']}`",
        f"- **Winning slot variant:** `{decision['winning_slot_variant']}`",
        f"- **Winning baseline (if not justified):** `{decision['winning_baseline_if_not_justified']}`",
        f"- **Recommendation:** {decision['recommendation']}",
    ])
    for w in decision.get("warnings", ()):
        lines.append(f"- **Warning:** {w}")
    lines.append("")
    return "\n".join(lines)
