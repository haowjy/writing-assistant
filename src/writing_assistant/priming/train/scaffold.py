"""SFT, DPO and GRPO with Unsloth + TRL: checkpoint resume, automatic batch size, any >= 24 GB card.

- Resume: checkpoints go to `<out>/checkpoint-*` every `save_steps`; a run started again with
  the same `out` resumes from the last one (a killed queue job, a Colab VM that was reclaimed).
- Batch size: the per-device batch starts at `batch` and halves on CUDA out-of-memory, with
  gradient accumulation doubled so the effective batch stays the same. The size that fit is
  written to `<out>/batch.json` and reused by a resume.
- Card: 4-bit base weights when bf16 weights would take more than 40% of the card's memory
  (Qwen3-8B on 24 GB), bf16 LoRA otherwise.
- Data: JSONL rows exported from the loop surface by the manifest's exporter (which checks
  ancestors); `messages` for SFT, `prompt`/`chosen`/`rejected` for DPO, `prompt` for GRPO.
- GRPO rewards are named "module:function" (TRL reward function signature) so a track plugs
  its own reward in without touching this file.
"""

from __future__ import annotations

import importlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict


class Run(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["sft", "dpo", "grpo"]
    model: str  # "<repo>@<revision>"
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


def last_checkpoint(out: Path) -> str | None:
    cks = sorted(out.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(cks[-1]) if cks else None


def _load(run: Run):
    import torch
    from unsloth import FastLanguageModel

    repo, _, rev = run.model.partition("@")
    four_bit = run.load_in_4bit
    if four_bit is None:
        four_bit = _weight_bytes(repo, rev) > 0.4 * torch.cuda.get_device_properties(0).total_memory
    # A local snapshot path, not the repo name: Unsloth swaps a Hub name for its own
    # `unsloth/...` re-upload, which is neither the pinned revision nor in the cache.
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:  # the cache first: snapshot_download lists the repo on the Hub even for a cached commit
        path = snapshot_download(repo, revision=rev or None, local_files_only=True)
    except LocalEntryNotFoundError:
        path = snapshot_download(repo, revision=rev or None)
    model, tok = FastLanguageModel.from_pretrained(path, max_seq_length=run.max_seq_length,
                                                   load_in_4bit=four_bit, dtype=None)
    model = FastLanguageModel.get_peft_model(
        model, r=run.lora_r, lora_alpha=run.lora_alpha, random_state=run.seed,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth")
    return model, tok


def _weight_bytes(repo: str, rev: str) -> int:
    """bf16 weight bytes from the snapshot's safetensors (the local cache first, so it works
    with HF_HUB_OFFLINE=1)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        index = hf_hub_download(repo, "model.safetensors.index.json", revision=rev or None)
        return int(json.loads(Path(index).read_text())["metadata"]["total_size"])
    except EntryNotFoundError:
        return Path(hf_hub_download(repo, "model.safetensors", revision=rev or None)).stat().st_size


def _rewards(names: list[str]) -> list[Callable[..., list[float]]]:
    out = []
    for name in names:
        mod, _, fn = name.partition(":")
        out.append(getattr(importlib.import_module(mod), fn))
    return out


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
    # GRPO's per-device batch counts completions and must divide into whole groups.
    gen = max(run.num_generations, batch - batch % run.num_generations)
    common |= {"per_device_train_batch_size": gen,
               "gradient_accumulation_steps": max(1, run.effective_batch // gen)}
    return trl.GRPOTrainer(model=model, processing_class=tok, train_dataset=data, reward_funcs=_rewards(run.rewards),
                           args=trl.GRPOConfig(num_generations=run.num_generations, temperature=run.temperature,
                                               max_completion_length=run.max_completion_length, beta=run.beta,
                                               chat_template_kwargs={"enable_thinking": run.thinking}, **common))


def train(run: Run) -> dict[str, Any]:
    import torch
    from datasets import load_dataset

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
            torch.cuda.empty_cache()
            print(json.dumps({"oom": True, "batch": batch}), flush=True)
        sized.write_text(json.dumps({"batch": batch}))
    sized.write_text(json.dumps({"batch": batch}))
    trainer.save_model(str(out / "final"))
    return {"batch": batch, "steps": result.global_step, "loss": result.training_loss}
