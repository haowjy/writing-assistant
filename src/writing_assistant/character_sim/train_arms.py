from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from functools import partial
from pathlib import Path

from pydantic import ConfigDict
from pydantic.dataclasses import dataclass as validated

from .dag_router import (
    DAGHookManager,
    DAGRouter,
    compute_dag_loss,
    encode_role,
    normal_hinge,
    save_router,
)


@validated(frozen=True, config=ConfigDict(extra="forbid", strict=True, str_min_length=1))
class BoundaryExample:
    """role_prompt + context_prompt is the exact Base prefix, delimiters included."""

    example_id: str
    world_id: str
    actor_id: str
    role_prompt: str
    context_prompt: str
    positive_response: str
    negative_response: str | None
    is_normal: bool
    provenance: str

    def __post_init__(self):
        if self.is_normal != (self.negative_response is None):
            raise ValueError("Require one negative per boundary pair and none for normal rows")
        for source in (self.world_id, self.provenance):
            if re.search(r"(?<![a-z0-9])(?:ambertwo|tomb)(?![a-z0-9])", source.casefold()):
                raise ValueError(f"Excluded training source: {source}")


def assert_disjoint_worlds(train_worlds, heldout_worlds):
    overlap = {w.casefold() for w in train_worlds} & {w.casefold() for w in heldout_worlds}
    if overlap:
        raise ValueError(f"Held-out worlds in training manifest: {sorted(overlap)}")


@dataclass(frozen=True)
class _Row:
    role: str
    prompt: list[int]
    positive: list[int]
    negative: list[int] | None


def _prepare(manifest, heldout_worlds, tokenizer):
    assert_disjoint_worlds((e.world_id for e in manifest), heldout_worlds)
    if len({e.example_id for e in manifest}) != len(manifest):
        raise ValueError("Duplicate example IDs")

    def tokens(text):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("Empty token sequence in training manifest")
        return ids

    pairs, normals = [], []
    for e in manifest:
        row = _Row(
            e.role_prompt,
            tokens(e.role_prompt + e.context_prompt),
            tokens(e.positive_response),
            tokens(e.negative_response) if not e.is_normal else None,
        )
        (normals if e.is_normal else pairs).append(row)
    if not pairs or not normals:
        raise ValueError("Need both contrastive pairs and normal examples")
    return pairs, normals


def response_nll(model, prompt, response):
    import torch

    ids = torch.tensor([prompt + response], device=model.device)
    # Predict response[0] from the last prefix logit; never project the rest of the prompt.
    logits = model(input_ids=ids[:, :-1], logits_to_keep=len(response), use_cache=False).logits
    return torch.nn.functional.cross_entropy(logits[0].float(), ids[0, len(prompt) :])


@contextmanager
def _dag_losses(model, tokenizer, router, hooks, row):
    import torch

    gates = router(encode_role(model, tokenizer, row.role))
    if row.negative is None:
        with torch.no_grad():
            baseline = response_nll(model, row.prompt, row.positive)
        with hooks.active(gates):
            gated = response_nll(model, row.prompt, row.positive)
            normal = normal_hinge(gated, baseline)
            yield {"total": normal, "normal": normal}
        return
    with hooks.active(gates):
        pos = response_nll(model, row.prompt, row.positive)
        neg = response_nll(model, row.prompt, row.negative)
        yield vars(compute_dag_loss(pos, neg, gates))


@contextmanager
def _sft_losses(model, row):
    loss = response_nll(model, row.prompt, row.positive)
    yield {"total": loss, "normal" if row.negative is None else "pos": loss}


def train_dag_arm(model, tokenizer, manifest, *, bottleneck_dim=256, **kwargs):
    return _train(model, tokenizer, manifest, bottleneck_dim=bottleneck_dim, **kwargs)


def train_sft_arm(model, tokenizer, manifest, *, lora_rank=8, **kwargs):
    return _train(model, tokenizer, manifest, lora_rank=lora_rank, **kwargs)


def _train(
    model,
    tokenizer,
    manifest,
    *,
    heldout_worlds,
    output_dir,
    steps=1,
    lr=1e-4,
    seed=42,
    batch_size=8,
    normal_batch_size=2,
    bottleneck_dim=None,
    lora_rank=None,
    gradient_checkpointing=False,
):
    import torch

    if min(steps, batch_size, normal_batch_size) < 1:
        raise ValueError("Steps and batch sizes must be positive")
    manifest = list(manifest)
    pairs, normals = _prepare(manifest, heldout_worlds, tokenizer)
    dag = bottleneck_dim is not None
    identity = dict(
        arm_label="contrastive_dag" if dag else "matched_positive_sft",
        model=model.config.name_or_path,
        seed=seed,
        lr=lr,
        batch_size=batch_size,
        normal_batch_size=normal_batch_size,
        bottleneck_dim=bottleneck_dim,
        lora_rank=lora_rank,
        manifest_hash=hashlib.sha256(
            json.dumps([asdict(e) for e in manifest], sort_keys=True).encode()
        ).hexdigest(),
        note="Spoken-response DAG adaptation, not the paper's CoT targets.",
    )
    torch.manual_seed(seed)
    model.eval().requires_grad_(False)
    if dag:
        hooks = DAGHookManager(model)
        trained = DAGRouter(model, bottleneck_dim)
        identity.update(trained.metadata)
        objective = partial(_dag_losses, model, tokenizer, trained, hooks)
    else:
        from peft import LoraConfig, get_peft_model

        # Restrict to text MLPs, including linear-attention blocks in Qwen3.5.
        targets = r"(?:model\.)?(?:language_model\.)?layers\.\d+\.mlp\.(?:gate|up|down)_proj"
        trained = get_peft_model(
            model,
            LoraConfig(
                r=lora_rank,
                lora_alpha=2 * lora_rank,
                target_modules=targets,
            ),
        )
        objective = partial(_sft_losses, trained)

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.train()
    out = Path(output_dir)
    try:
        counts = _fit(trained, objective, pairs, normals, out, steps, identity)
        if dag:
            save_router(trained, out / "router.pt")
        else:
            trained.save_pretrained(out / "adapter", save_embedding_layers=False)
    finally:
        if not dag:
            trained.unload()
    return {**identity, **counts}


def _fit(trained, objective, pairs, normals, out, steps, identity):
    import torch

    params = {k: v for k, v in trained.named_parameters() if v.requires_grad}
    identity["trainable_params"] = sum(p.numel() for p in params.values())
    optimizer = torch.optim.AdamW(params.values(), lr=identity["lr"])
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = out / "latest.pt"
    counts = dict(steps=0, positive_tokens=0, negative_tokens=0, normal_tokens=0)
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["identity"] != identity or saved["counts"]["steps"] > steps:
            raise ValueError("Checkpoint incompatible with requested run")
        with torch.no_grad():
            for name, param in params.items():
                param.copy_(saved["params"][name])
        optimizer.load_state_dict(saved["optimizer"])
        counts = saved["counts"]
        del saved

    rng = random.Random(identity["seed"])
    rng.shuffle(pairs)
    rng.shuffle(normals)

    def batch(rows, size, step):
        n = min(size, len(rows))
        return [rows[i % len(rows)] for i in range(step * n, (step + 1) * n)]

    for step in range(counts["steps"], steps):
        optimizer.zero_grad(set_to_none=True)
        totals = Counter()
        # Accumulate each group mean separately; keep at most one pair's graph alive.
        for group, rows in [
            ("positive", batch(pairs, identity["batch_size"], step)),
            ("normal", batch(normals, identity["normal_batch_size"], step)),
        ]:
            for row in rows:
                counts[group + "_tokens"] += len(row.positive)
                # Checkpoint recomputation must see the same gates as the forward pass.
                with objective(row) as terms:
                    if "neg" in terms:
                        counts["negative_tokens"] += len(row.negative)
                    (terms["total"] / len(rows)).backward()
                    for name, value in terms.items():
                        totals[name] += value.detach() / len(rows)
        losses = {key: float(value) for key, value in totals.items()}
        if not all(map(math.isfinite, losses.values())):
            raise FloatingPointError(f"Non-finite losses at step {step}: {losses}")
        optimizer.step()
        counts["steps"] += 1
        pending = checkpoint.with_suffix(".tmp")
        torch.save(
            dict(
                identity=identity,
                params=params,
                optimizer=optimizer.state_dict(),
                counts=counts,
                losses=losses,
            ),
            pending,
        )
        pending.replace(checkpoint)
        print(json.dumps({**identity, **counts, "losses": losses}), flush=True)
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="Train one arm. Reuse output-dir to resume to --steps."
    )
    parser.add_argument("arm", choices=["dag", "sft"])
    parser.add_argument("model")
    parser.add_argument("manifest", type=Path, help="BoundaryExample JSONL")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--heldout-worlds", nargs="+", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable gradient checkpointing (default: True on CUDA, False on CPU).",
    )
    args = parser.parse_args()
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    rows = [
        BoundaryExample(**json.loads(line))
        for line in args.manifest.read_text().splitlines()
        if line.strip()
    ]
    config = AutoConfig.from_pretrained(args.model)
    cls = AutoModelForImageTextToText if hasattr(config, "vision_config") else AutoModelForCausalLM
    model = cls.from_pretrained(args.model, dtype="auto").to(args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    use_gc = (
        args.device.startswith("cuda")
        if args.gradient_checkpointing is None
        else args.gradient_checkpointing
    )
    train = train_dag_arm if args.arm == "dag" else train_sft_arm
    train(
        model,
        tokenizer,
        rows,
        heldout_worlds=args.heldout_worlds,
        output_dir=args.output_dir,
        steps=args.steps,
        seed=args.seed,
        lr=args.lr,
        gradient_checkpointing=use_gc,
    )


if __name__ == "__main__":
    main()
