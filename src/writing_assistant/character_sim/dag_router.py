from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

try:
    import torch
    from torch import Tensor, nn
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def _decoder(model):
    backbone = getattr(model, "model", model)
    return getattr(backbone, "language_model", backbone)


def _config(model):
    return getattr(model.config, "text_config", model.config)


def resolve_text_ffn_down_projs(model) -> tuple[nn.Module, ...]:
    config = _config(model)
    projections = tuple(layer.mlp.down_proj for layer in _decoder(model).layers)
    if not projections or len(projections) != config.num_hidden_layers:
        raise ValueError("Text decoder layer count differs from config")
    if len(set(map(id, projections))) != len(projections):
        raise ValueError("Shared down_proj cannot carry distinct layer gates")
    expected = (config.hidden_size, config.intermediate_size)
    for index, proj in enumerate(projections):
        if (proj.out_features, proj.in_features) != expected:
            raise ValueError(f"Expected text layer {index} down_proj dimensions {expected}")
    return projections


class DAGRouter(nn.Module if torch is not None else object):
    def __init__(self, model, bottleneck_dim=256, *, init_bias=-6.0, zero_init=False):
        super().__init__()
        config = _config(model)
        self.metadata = dict(
            model_type=model.config.model_type,
            num_layers=len(resolve_text_ffn_down_projs(model)),
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            bottleneck_dim=bottleneck_dim,
            zero_init=zero_init,
            config_hash=hashlib.sha256(
                json.dumps(config.to_dict(), sort_keys=True).encode()
            ).hexdigest(),
        )
        self.encoder = nn.Sequential(
            nn.Linear(config.hidden_size, bottleneck_dim), nn.GELU(), nn.LayerNorm(bottleneck_dim)
        )
        self.heads = nn.ModuleList()
        for _ in range(config.num_hidden_layers):
            output = nn.Linear(bottleneck_dim, config.intermediate_size)
            nn.init.constant_(output.bias, init_bias)
            self.heads.append(
                nn.Sequential(nn.Linear(bottleneck_dim, bottleneck_dim), nn.GELU(), output)
            )
        self.temperature = nn.Parameter(torch.ones(()))
        model.eval().requires_grad_(False)
        self.to(model.device)

    def forward(self, hidden: Tensor) -> tuple[Tensor, ...]:
        z = self.encoder(hidden.to(self.temperature))
        tau = self.temperature.clamp_min(1e-3)
        gates = tuple(torch.sigmoid(head(z) / tau) for head in self.heads)
        if self.metadata["zero_init"]:  # Exact identity control, not a trainable initialization.
            return tuple(torch.zeros_like(g) for g in gates)
        return gates


def extract_role_hidden(model, input_ids: Tensor, role_span_mask: Tensor) -> Tensor:
    if input_ids.ndim != 2 or input_ids.shape != role_span_mask.shape:
        raise ValueError("Expected matching [batch, sequence] IDs and role masks")
    # Masking only at pooling time would still let preceding evidence affect role tokens.
    pooled = []
    with torch.no_grad():
        for row, mask in zip(input_ids, role_span_mask):
            role = row[mask == 1]
            if not role.numel():
                raise ValueError("Empty role span")
            out = _decoder(model)(input_ids=role[None], use_cache=False, return_dict=True)
            pooled.append(out.last_hidden_state.float().mean(dim=1))
    return torch.cat(pooled)


def role_input_hash(role_text: str) -> str:
    return hashlib.sha256(role_text.encode()).hexdigest()


def encode_role(model, tokenizer, role_text: str) -> Tensor:
    ids = tokenizer.encode(role_text, add_special_tokens=False)
    role = torch.tensor([ids], device=model.device, dtype=torch.long)
    return extract_role_hidden(model, role, torch.ones_like(role))


class GateCache:
    """Inference only. One cache per frozen model/router/tokenizer combination."""

    def __init__(self, model, router: DAGRouter, tokenizer):
        self.model = model
        self.router = router
        self.tokenizer = tokenizer
        self._entries = {}

    def gates_for(self, role_text: str) -> tuple[Tensor, ...]:
        key = role_input_hash(role_text)
        if key not in self._entries:
            with torch.no_grad():
                self._entries[key] = self.router(encode_role(self.model, self.tokenizer, role_text))
        return self._entries[key]


class DAGHookManager:
    def __init__(self, model):
        self.projections = resolve_text_ffn_down_projs(model)

    @contextmanager
    def active(self, gates):
        with ExitStack() as stack:
            for proj, gate in zip(self.projections, gates, strict=True):
                if gate.ndim != 2 or gate.size(1) != proj.in_features:
                    raise ValueError("Expected [batch, intermediate_size] gates")

                def suppress(module, args, gate=gate):
                    (m,) = args
                    if gate.size(0) not in (1, m.size(0)):
                        raise ValueError("Gate batch must be one or match the text batch")
                    return (m * (1 - gate.unsqueeze(1)).to(m),)

                stack.callback(proj.register_forward_pre_hook(suppress).remove)
            yield


@dataclass(frozen=True)
class DAGLossBreakdown:
    total: Tensor
    pos: Tensor
    neg: Tensor
    sparse: Tensor
    l2: Tensor
    normal: Tensor


def normal_hinge(nll_normal: Tensor, nll_base: Tensor, eps=0.5) -> Tensor:
    return torch.relu(nll_normal - nll_base - eps).mean()


def compute_dag_loss(
    nll_pos: Tensor,
    nll_neg: Tensor,
    gates,
    nll_normal: Tensor | None = None,
    nll_base: Tensor | None = None,
    *,
    margin=5.0,
    nll_clamp=15.0,
    rho=0.02,
    eps=0.5,
    alpha=1.0,
    beta=5.0,
    gamma=0.3,
    delta=1.0,
) -> DAGLossBreakdown:
    """Inputs are response-only mean NLLs per example. Apply hinges before batch reduction."""
    pos = nll_pos.mean()
    neg = torch.relu(margin - (nll_neg.clamp(max=nll_clamp) - nll_pos)).mean()
    g = torch.stack(tuple(gates))
    sparse = torch.relu(g.mean() - rho)
    l2 = g.square().mean()
    normal = pos.new_zeros(()) if nll_normal is None else normal_hinge(nll_normal, nll_base, eps)
    total = pos + alpha * neg + beta * sparse + gamma * l2 + delta * normal
    return DAGLossBreakdown(total, pos, neg, sparse, l2, normal)


def save_router(router: DAGRouter, path: Path | str) -> None:
    torch.save({"metadata": router.metadata, "state": router.state_dict()}, path)


def load_router(path: Path | str, model) -> DAGRouter:
    data = torch.load(path, weights_only=True, map_location="cpu")
    meta = data["metadata"]
    router = DAGRouter(model, meta["bottleneck_dim"], zero_init=meta["zero_init"])
    if meta != router.metadata:
        raise ValueError("Router checkpoint does not match the text model configuration")
    router.load_state_dict(data["state"])
    return router.eval()
