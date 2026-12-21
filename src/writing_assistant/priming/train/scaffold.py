"""SFT, DPO and GRPO with Unsloth + TRL: checkpoint resume, automatic batch size, any >= 24 GB card.

- Resume: checkpoints go to `<out>/checkpoint-*` every `save_steps`; a run started again with
  the same `out` resumes from the last one (a killed queue job, a Colab VM that was reclaimed).
- Batch size: the per-device batch starts at `batch` and halves on CUDA out-of-memory, with
  gradient accumulation doubled so the effective batch stays the same. The size that fit is
  written to `<out>/batch.json` and reused by a resume. For GRPO the batch counts completions;
  `effective_batch` must be whole groups of `num_generations`.
- Card: 4-bit base weights when bf16 weights would take more than 40% of the card's memory
  (Qwen3-8B on 24 GB), bf16 LoRA otherwise.
- Data: JSONL written by `priming.harness.export` (which checks every row's ancestors) with
  its receipt beside it; a file without a matching receipt is refused. `messages` for SFT,
  `prompt`/`chosen`/`rejected` for DPO, `prompt` for GRPO.
- GRPO rewards are named "module:function" (TRL reward function signature) so a track plugs
  its own reward in without touching this file.
"""

from __future__ import annotations

import gc
import importlib
import json
import math
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.harness.export import receipt_path


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["sft", "dpo", "grpo"]
    model: str  # "<repo>@<40-hex revision>", or a local directory (a trained checkpoint)
    data: str  # JSONL path
    out: str
    track: str
    seed: int = 0
    max_seq_length: int = 4096
    lora_r: int = 16
    lora_alpha: int = 32
    load_in_4bit: bool | None = None  # None: decided from the card
    lr: float = 1e-5
    epochs: float = 1.0
    max_steps: int = -1
    batch: int = 8  # per-device start; halves on OOM
    effective_batch: int = 32
    save_steps: int = 50
    # GRPO
    rewards: list[str] = []
    num_generations: int = 8
    max_completion_length: int = 1024
    temperature: float = 1.0
    beta: float = 0.0
    thinking: bool = False  # Qwen3's template thinks by default: a short completion budget never ends
    # DPO
    dpo_beta: float = 0.1
    report_to: str = "none"

    @model_validator(mode="after")
    def _checked(self) -> Run:
        if not Path(self.model).is_dir() and not re.fullmatch(r"[^@\s]+/[^@\s]+@[0-9a-f]{40}", self.model):
            raise ValueError(f"model {self.model!r}: pin it as repo@<40-hex revision>")
        if self.kind == "grpo" and self.effective_batch % self.num_generations:
            raise ValueError("GRPO: effective_batch must be a multiple of num_generations")
        return self


def last_checkpoint(out: Path) -> str | None:
    """The newest checkpoint the trainer finished saving (it writes `trainer_state.json` last)."""
    cks = sorted(out.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    return str(cks[-1].parent) if cks else None


def _snapshot(model: str) -> Path:
    """A local directory: the model itself, or the pinned revision's snapshot (the cache first:
    snapshot_download lists the repo on the Hub even for a cached commit)."""
    if Path(model).is_dir():
        return Path(model)
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    repo, rev = model.split("@")
    try:
        return Path(snapshot_download(repo, revision=rev, local_files_only=True))
    except LocalEntryNotFoundError:
        return Path(snapshot_download(repo, revision=rev))


def _load(run: Run):
    import torch
    from unsloth import FastLanguageModel

    # A local snapshot path, not the repo name: Unsloth swaps a Hub name for its own
    # `unsloth/...` re-upload, which is neither the pinned revision nor in the cache.
    path = _snapshot(run.model)
    four_bit = run.load_in_4bit
    if four_bit is None:
        four_bit = _weight_bytes(path) > 0.4 * torch.cuda.get_device_properties(0).total_memory
    model, tok = FastLanguageModel.from_pretrained(str(path), max_seq_length=run.max_seq_length,
                                                   load_in_4bit=four_bit, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=run.lora_r, lora_alpha=run.lora_alpha, random_state=run.seed,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    return model, tok


def _weight_bytes(path: Path) -> int:
    """bf16 weight bytes from the snapshot's safetensors."""
    index = path / "model.safetensors.index.json"
    if index.exists():
        return int(json.loads(index.read_text())["metadata"]["total_size"])
    return sum(f.stat().st_size for f in path.glob("*.safetensors"))


def _rewards(names: list[str]) -> list[Callable[..., list[float]]]:
    out = []
    for name in names:
        mod, _, fn = name.partition(":")
        out.append(getattr(importlib.import_module(mod), fn))
    return out


def grpo_generation_batch_size(batch: int, num_generations: int) -> int:
    """Smallest multiple of both `batch` and `num_generations`. Halving `batch` shrinks
    `generation_batch_size` in lockstep down to one group (`num_generations`), preventing
    TRL from defaulting to `batch * gradient_accumulation_steps` (which stays constant on OOM)."""
    return math.lcm(batch, num_generations)


def _trainer(run: Run, model, tok, data, batch: int):
    import trl

    common: dict[str, Any] = dict(
        output_dir=run.out, seed=run.seed, learning_rate=run.lr, num_train_epochs=run.epochs, max_steps=run.max_steps,
        per_device_train_batch_size=batch, gradient_accumulation_steps=max(1, run.effective_batch // batch),
        save_steps=run.save_steps, save_total_limit=2, logging_steps=1, bf16=True, report_to=run.report_to)
    if run.kind == "sft":
        return trl.SFTTrainer(model=model, processing_class=tok, train_dataset=data,
                              args=trl.SFTConfig(max_length=run.max_seq_length, **common))
    if run.kind == "dpo":
        return trl.DPOTrainer(model=model, ref_model=None, processing_class=tok, train_dataset=data,
                              args=trl.DPOConfig(beta=run.dpo_beta, max_length=run.max_seq_length, **common))
    # GRPO's batch counts completions; TRL needs each step's completions (per-device batch x
    # accumulation) to be whole groups, and generation_batch_size must also shrink with batch so
    # generation-time OOMs actually reduce the generate() batch instead of retrying effective_batch.
    gen_batch = grpo_generation_batch_size(batch, run.num_generations)
    return trl.GRPOTrainer(model=model, processing_class=tok, train_dataset=data, reward_funcs=_rewards(run.rewards),
                           args=trl.GRPOConfig(num_generations=run.num_generations, generation_batch_size=gen_batch,
                                               temperature=run.temperature,
                                               max_completion_length=run.max_completion_length, beta=run.beta,
                                               chat_template_kwargs={"enable_thinking": run.thinking}, **common))


def _receipted(data: Path) -> None:
    receipt = receipt_path(data)
    if not receipt.exists():
        raise PermissionError(f"{data}: no receipt; export training data with priming.harness.export")
    if json.loads(receipt.read_text())["sha256"] != sha256(data.read_bytes()):
        raise PermissionError(f"{data}: changed since it was exported")


def train(run: Run) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

    _receipted(Path(run.data))
    out = Path(run.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(run.model_dump_json(indent=1))
    sized = out / "batch.json"
    batch = json.loads(sized.read_text())["batch"] if sized.exists() else run.batch
    # The run's own datasets cache: the shared HF cache is not writable by every user.
    data = load_dataset("json", data_files=run.data, split="train", cache_dir=str(out / "datasets-cache"))
    model, tok = _load(run)
    while True:
        trainer = _trainer(run, model, tok, data, batch)
        try:
            result = trainer.train(resume_from_checkpoint=last_checkpoint(out))
            break
        except torch.OutOfMemoryError:
            if batch == 1:
                raise
            batch //= 2
            del trainer
            gc.collect()
            torch.cuda.empty_cache()
            info: dict[str, Any] = {"oom": True, "batch": batch}
            if run.kind == "grpo":
                info["generation_batch_size"] = grpo_generation_batch_size(batch, run.num_generations)
            print(json.dumps(info), flush=True)
        sized.write_text(json.dumps({"batch": batch}))
    sized.write_text(json.dumps({"batch": batch}))
    trainer.save_model(str(out / "final"))
    res: dict[str, Any] = {"batch": batch, "steps": result.global_step, "loss": result.training_loss}
    if run.kind == "grpo":
        res["generation_batch_size"] = grpo_generation_batch_size(batch, run.num_generations)
    return res
