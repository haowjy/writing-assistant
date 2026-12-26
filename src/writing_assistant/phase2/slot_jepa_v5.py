from copy import deepcopy
import hashlib

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from writing_assistant.priming.tags.steering import compute_csls_neighborhood_means, score_candidates

from .character_sheet import ALL_SLOT_NAMES, CORE_SLOT_NAMES, SlotName


class _Projector(nn.Sequential):
    def __init__(self, d_0: int, output: int, hidden: int = 512):
        super().__init__(nn.Linear(d_0, hidden), nn.GELU(), nn.Linear(hidden, output))

    def raw(self, x: Tensor) -> Tensor:
        return super().forward(x.to(self[0].weight.dtype))

    def forward(self, x: Tensor) -> Tensor:
        return F.normalize(self.raw(x), dim=-1)


@torch.no_grad()
def csls_retrieve(query_128: Tensor, bank_128: Tensor, top_k=10, k_nbr=10):
    """Exact CPU steering scores, returned as (values, indices) on the query device."""
    if query_128.size(-1) != 128 or bank_128.size(-1) != 128:
        raise ValueError("Expected 128-dimensional slot embeddings")
    bank = bank_128.float().cpu().numpy()
    means = compute_csls_neighborhood_means(bank, k=k_nbr)
    scores = np.stack([
        score_candidates(q, bank, k=k_nbr, r_k_tags=means)
        for q in query_128.reshape(-1, 128).float().cpu().numpy()
    ])
    scores = torch.as_tensor(scores, device=query_128.device).reshape(*query_128.shape[:-1], len(bank))
    return scores.topk(min(top_k, len(bank)))


def slot_infonce_loss(
    predictions: Tensor,
    targets: Tensor,
    masked: Tensor,
    valid_mask: Tensor,
    temperature: float = 0.1,
) -> Tensor:
    """Within-slot InfoNCE on masked valid slots; missing axes are excluded as negatives."""
    selected = masked & valid_mask
    loss = predictions.sum() * 0
    for i in range(predictions.size(1)):
        rows = selected[:, i]
        if rows.any():
            logits = predictions[rows, i] @ targets[valid_mask[:, i], i].T / temperature
            labels = valid_mask[:, i].long().cumsum(0)[rows] - 1
            loss = loss + F.cross_entropy(logits, labels, reduction="sum")
    return loss / selected.sum().clamp_min(1)


class CharacterSheetJEPAV5(nn.Module):
    """Inputs [batch, len(slot_names), d_0], boolean masks [batch, len(slot_names)]."""

    schema_version = 2

    def __init__(
        self,
        d_0: int = 2560,
        slot_names: tuple[SlotName, ...] = CORE_SLOT_NAMES,
        axis_hidden: int = 512,
    ):
        super().__init__()
        slot_names = tuple(slot_names)
        if not slot_names or len(set(slot_names)) != len(slot_names) or not set(slot_names).issubset(ALL_SLOT_NAMES):
            raise ValueError(f"Invalid slot_names: {slot_names!r}")
        self.slot_names = slot_names
        digest_bytes = hashlib.sha256(",".join(self.slot_names).encode("utf-8")).digest()
        self.register_buffer(
            "slot_order_digest",
            torch.tensor(list(digest_bytes), dtype=torch.uint8),
            persistent=True,
        )
        self.f_axis = nn.ModuleDict(
            {k: _Projector(d_0, 128, hidden=axis_hidden) for k in self.slot_names}
        )
        self.f_axis_ema = deepcopy(self.f_axis).requires_grad_(False)
        self.W_in = nn.ModuleDict({k: nn.Linear(128, 512) for k in self.slot_names})
        self.W_out = nn.ModuleDict({k: nn.Linear(512, 128) for k in self.slot_names})
        self.slot_emb = nn.Parameter(torch.randn(len(self.slot_names), 512) * 0.02)
        self.mask_tokens = nn.Parameter(torch.randn_like(self.slot_emb) * 0.02)
        layer = nn.TransformerEncoderLayer(512, 8, dropout=0., batch_first=True)
        self.predictor = nn.TransformerEncoder(layer, 4, enable_nested_tensor=False)
        self.f_beat = _Projector(d_0, 512)
        self.dynamics = MultimodalBeatPredictor()

    @torch.no_grad()
    def update_ema(self, decay=0.996):
        for target, online in zip(self.f_axis_ema.parameters(), self.f_axis.parameters(), strict=True):
            target.lerp_(online, 1 - decay)

    def encode_axes_raw(self, e0: Tensor, valid_mask: Tensor | None = None, *, ema: bool = False) -> Tensor:
        encoders = self.f_axis_ema if ema else self.f_axis
        clean = e0.masked_fill(~valid_mask.unsqueeze(-1), 0) if valid_mask is not None else e0
        if ema:
            clean = clean.detach()
        return torch.stack([encoders[k].raw(clean[:, i]) for i, k in enumerate(self.slot_names)], dim=1)

    def encode_axes(self, e0: Tensor, valid_mask: Tensor | None = None, *, ema: bool = False) -> Tensor:
        return F.normalize(self.encode_axes_raw(e0, valid_mask, ema=ema), dim=-1)

    def encode_beat_raw(self, beat_e0: Tensor) -> Tensor:
        return self.f_beat.raw(beat_e0)

    def encode_beat(self, beat_e0: Tensor) -> Tensor:
        return F.normalize(self.encode_beat_raw(beat_e0), dim=-1)

    def encode_concept_bank(self, slot: SlotName, concept_e0: Tensor) -> Tensor:
        return self.f_axis[slot](concept_e0)

    def predict_slots(self, u: Tensor, masked: Tensor, valid_mask: Tensor) -> Tensor:
        non_empty = valid_mask.any(dim=1)
        if not non_empty.any():
            return u.new_zeros(u.shape)
        inputs = torch.stack([self.W_in[k](u[:, i]) for i, k in enumerate(self.slot_names)], dim=1)
        tokens = torch.where(masked.unsqueeze(-1), self.mask_tokens, inputs) + self.slot_emb
        if non_empty.all():
            hidden = self.predictor(tokens, src_key_padding_mask=~valid_mask)
        else:
            hidden = tokens.new_zeros(tokens.shape)
            hidden[non_empty] = self.predictor(
                tokens[non_empty], src_key_padding_mask=~valid_mask[non_empty]
            )
        out = torch.stack([self.W_out[k](hidden[:, i]) for i, k in enumerate(self.slot_names)], dim=1)
        return F.normalize(out, dim=-1).masked_fill(~valid_mask.unsqueeze(-1), 0)

    def forward(self, e0: Tensor, masked: Tensor, valid_mask: Tensor) -> Tensor:
        return self.predict_slots(self.encode_axes(e0, valid_mask), masked, valid_mask)

    def slot_loss(self, e0: Tensor, masked: Tensor, valid_mask: Tensor, temperature=0.1):
        predictions = self(e0, masked, valid_mask)
        targets = self.encode_axes(e0, valid_mask, ema=True)
        return slot_infonce_loss(predictions, targets, masked, valid_mask, temperature=temperature)

    def swap_setting(self, source_e0: Tensor, e0_target_setting: Tensor,
                     valid_mask: Tensor | None = None, *, adapt_voice=False) -> dict[SlotName, Tensor]:
        source = source_e0.clone()
        setting = self.slot_names.index("setting_genre")
        source[:, setting] = e0_target_setting
        valid = (torch.ones(source.shape[:2], device=source.device, dtype=torch.bool)
                 if valid_mask is None else valid_mask.clone())
        masked = torch.zeros_like(valid)
        masked[:, self.slot_names.index("socioeconomic_background")] = True
        if "voice" in self.slot_names:
            masked[:, self.slot_names.index("voice")] = adapt_voice
        elif adapt_voice:
            raise ValueError("adapt_voice=True requires 'voice' in slot_names")
        valid[:, setting] = True
        input_valid = valid & (~masked)
        valid = valid | masked
        core = self.encode_axes(source, input_valid)
        predicted = self.predict_slots(core, masked, valid)
        result = torch.where(masked.unsqueeze(-1), predicted, core)
        return dict(zip(self.slot_names, result.masked_fill(~valid.unsqueeze(-1), 0).unbind(1), strict=True))


class MultimodalBeatPredictor(nn.Module):
    """Prefix [B,T,D]; optional prefix states and planning controls already embedded in D."""

    def __init__(self, d_beat=512, num_components=6):
        super().__init__()
        self.history = nn.GRU(d_beat, d_beat, batch_first=True)
        self.control = nn.Linear(d_beat, d_beat)
        self.router = nn.Linear(d_beat, num_components)
        self.atoms = nn.Linear(d_beat, num_components * d_beat)
        self.causal = nn.Sequential(nn.Linear(2 * d_beat, d_beat), nn.GELU(), nn.Linear(d_beat, 2))

    def forward(self, prefix: Tensor, states: Tensor | None = None, *, control: Tensor | None = None):
        if prefix.ndim == 2:
            prefix = prefix.unsqueeze(1)
        _, hidden = self.history(prefix if states is None else prefix + states)
        context = hidden[0]
        if control is not None:
            context = context + self.control(control)
        deltas = self.atoms(context).unflatten(-1, (-1, prefix.size(-1)))
        return F.normalize(prefix[:, -1:] + deltas, dim=-1), self.router(context).softmax(-1)

    def causal_logits(self, prefix: Tensor, candidate: Tensor):
        paired = torch.cat([prefix, candidate[:, None].expand_as(prefix)], dim=-1)
        logits = self.causal(paired)
        return logits[..., 0], logits[:, -1, 1]

    def causal_loss(self, prefix, candidate, parents, jumps_back):
        edges, chronology = self.causal_logits(prefix, candidate)
        return (F.binary_cross_entropy_with_logits(edges, parents.float())
                + F.binary_cross_entropy_with_logits(chronology, jumps_back.float()))


def energy_score_loss(pred_atoms: Tensor, router_weights: Tensor, target_z: Tensor) -> Tensor:
    atoms = pred_atoms.float()
    distance = (atoms - target_z.float().unsqueeze(-2)).norm(dim=-1)
    pairwise = torch.cdist(atoms, atoms)
    spread = (pairwise * router_weights.unsqueeze(-2)).sum(-1)
    return ((distance - 0.5 * spread) * router_weights).sum(-1).mean()


def polar_reg_loss(z: Tensor) -> Tensor:
    """Empirical squared W2 against Gaussian radii and sphere cosines. Use raw projections."""
    z = z.float()
    reference = torch.randn_like(z)
    radii = (z.norm(dim=-1).sort().values - reference.norm(dim=-1).sort().values).square().mean()
    if len(z) < 2:
        return radii
    i, j = torch.triu_indices(len(z), len(z), offset=1, device=z.device)

    def cosines(x):
        unit = F.normalize(x, dim=-1)
        return (unit @ unit.T)[i, j].sort().values

    return radii + (cosines(z) - cosines(reference)).square().mean()


def tc_sigreg_loss(z_seq: Tensor, window_size=4) -> Tensor:
    """Sliced characteristic-function test on within-window motion, not absolute position."""
    windows = z_seq.float().unfold(-2, min(window_size, z_seq.size(-2)), 1)
    residuals = (windows - windows.mean(-1, keepdim=True)).transpose(-1, -2)
    d = z_seq.size(-1)
    directions = F.normalize(torch.randn(d, 64, device=z_seq.device), dim=0)
    slices = residuals.reshape(-1, d) @ directions
    t = torch.linspace(0, 3, 17, device=z_seq.device)
    gaussian = torch.exp(-0.5 * t.square())
    phase = slices.unsqueeze(-1) * t
    error = (phase.cos().mean(0) - gaussian).square() + phase.sin().mean(0).square()
    return len(slices) * torch.trapezoid(error * gaussian, t).mean()


def orthogonality_penalty(u_core: Tensor, u_setting: Tensor) -> Tensor:
    core, setting = u_core.flatten(1).float(), u_setting.float()
    cross = (core - core.mean(0)).T @ (setting - setting.mean(0))
    return (cross / max(1, len(core) - 1)).square().sum()


@torch.no_grad()
def setting_leakage_probe(train_core: Tensor, train_labels: Tensor,
                          test_core: Tensor, test_labels: Tensor) -> float:
    """Held-out accuracy of a frozen-feature CPU ridge classifier on psychology + policy."""
    x = train_core.cpu().float().flatten(1)
    mean = x.mean(0)
    x = x - mean
    classes, indices = train_labels.cpu().unique(return_inverse=True)
    y = F.one_hot(indices).float()
    weights = torch.linalg.solve(x.T @ x + torch.eye(x.size(1)), x.T @ (y - y.mean(0)))
    scores = (test_core.cpu().float().flatten(1) - mean) @ weights + y.mean(0)
    return (classes[scores.argmax(1)] == test_labels.cpu()).float().mean().item()
