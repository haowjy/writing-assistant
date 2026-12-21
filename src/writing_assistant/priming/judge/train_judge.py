"""Qwen3-14B QLoRA pairwise judge trainer with verdict-token loss masking and GGUF export.

Important: `unsloth` is imported at the top of this module before `torch`/`transformers`/`peft`/`trl`
so Unsloth's kernel and memory patches apply cleanly.
"""

from __future__ import annotations

try:
    import unsloth  # noqa: F401
except ImportError:  # pragma: no cover - allows CPU-only tooling without unsloth
    unsloth = None  # type: ignore[assignment]

import json
import random
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments

from writing_assistant.priming.judge.calibrate import (
    DEFAULT_BASE_MODEL,
    compute_pair_metrics,
    encode_verdict_prompt,
    fit_temperature,
    load_pairs_jsonl,
    resolve_ab_token_ids,
    score_pairs_with_loaded_model,
)
from writing_assistant.priming.judge.prompts import PairKind

DEFAULT_LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
DEFAULT_GGUF_CONVERTER = Path("/data/llm-engines/llamAmpere/convert_lora_to_gguf.py")
DEFAULT_GGUF_BASE_MODEL_ID = "Qwen/Qwen3-14B"

LossMode = Literal["ce2", "masked_lm"]


# ---------------------------------------------------------------------------
# Symmetric A/B + B/A expansion & verdict-token dataset
# ---------------------------------------------------------------------------


def build_symmetric_examples(
    pairs: Sequence[dict[str, Any]],
    *,
    seed: int = 42,
    shuffle: bool = True,
) -> list[dict[str, Any]]:
    """Expand each `(chosen, rejected)` pair into two symmetric training examples.

    - Forward: `(A=chosen, B=rejected)` -> target `'A'` (`verdict_label=0`)
    - Reverse: `(A=rejected, B=chosen)` -> target `'B'` (`verdict_label=1`)
    """
    examples: list[dict[str, Any]] = []
    for pair in pairs:
        kind: PairKind = "plot" if pair.get("kind") == "plot" else "prose"
        context = str(pair.get("context") or "")
        pid = str(pair["pair_id"])
        examples.append(
            {
                "pair_id": pid,
                "order": "fwd",
                "text_a": str(pair["chosen"]),
                "text_b": str(pair["rejected"]),
                "context": context,
                "kind": kind,
                "verdict": "A",
                "verdict_label": 0,
                "bucket": str(pair.get("bucket", "unknown")),
                "subsource": str(pair.get("subsource", "unknown")),
            }
        )
        examples.append(
            {
                "pair_id": pid,
                "order": "rev",
                "text_a": str(pair["rejected"]),
                "text_b": str(pair["chosen"]),
                "context": context,
                "kind": kind,
                "verdict": "B",
                "verdict_label": 1,
                "bucket": str(pair.get("bucket", "unknown")),
                "subsource": str(pair.get("subsource", "unknown")),
            }
        )
    if shuffle:
        rng = random.Random(seed)
        rng.shuffle(examples)
    return examples


class VerdictPairwiseDataset(Dataset):
    """Tokenized prompt-only dataset where each item predicts a single verdict token (`A`/`B`)."""

    def __init__(
        self,
        examples: Sequence[dict[str, Any]],
        tokenizer: Any,
        *,
        max_seq_length: int = 4096,
    ) -> None:
        self.items: list[dict[str, Any]] = []
        for ex in examples:
            prompt_ids = encode_verdict_prompt(
                tokenizer,
                ex["text_a"],
                ex["text_b"],
                context=ex.get("context", ""),
                kind=ex.get("kind", "prose"),
                max_seq_length=max_seq_length,
            )
            self.items.append(
                {
                    "input_ids": prompt_ids,
                    "verdict_label": int(ex["verdict_label"]),
                }
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.items[idx]


@dataclass
class VerdictDataCollator:
    """Right-pads prompt sequences and tracks each item's exact verdict logit position."""

    pad_token_id: int

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, torch.Tensor]:
        max_len = max(len(f["input_ids"]) for f in features)
        bsz = len(features)
        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        verdict_pos = torch.empty(bsz, dtype=torch.long)
        verdict_label = torch.empty(bsz, dtype=torch.long)

        for i, feat in enumerate(features):
            seq = feat["input_ids"]
            n = len(seq)
            input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
            attention_mask[i, :n] = 1
            verdict_pos[i] = n - 1
            verdict_label[i] = int(feat["verdict_label"])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "verdict_pos": verdict_pos,
            "verdict_label": verdict_label,
        }


# ---------------------------------------------------------------------------
# Verdict-token-only loss & Trainer
# ---------------------------------------------------------------------------


def compute_verdict_loss(
    logits: torch.Tensor,
    verdict_pos: torch.Tensor,
    verdict_label: torch.Tensor,
    *,
    token_id_a: int,
    token_id_b: int,
    loss_mode: LossMode = "ce2",
) -> torch.Tensor:
    """Compute cross-entropy loss ONLY at the single verdict token position.

    - `ce2`: exact 2-class cross-entropy over `[logit(A), logit(B)]` at `verdict_pos`.
    - `masked_lm`: full-vocabulary cross-entropy at `verdict_pos` against `token_id_a`/`token_id_b`
      (equivalent to CausalLM loss with all prompt tokens masked to `-100`).
    """
    bsz = logits.shape[0]
    batch_idx = torch.arange(bsz, device=logits.device)
    verdict_logits = logits[batch_idx, verdict_pos, :].float()

    if loss_mode == "ce2":
        ab_logits = verdict_logits[:, [token_id_a, token_id_b]]
        return F.cross_entropy(ab_logits, verdict_label.to(logits.device))
    if loss_mode == "masked_lm":
        target_ids = torch.where(
            verdict_label.to(logits.device) == 0,
            torch.tensor(token_id_a, device=logits.device, dtype=torch.long),
            torch.tensor(token_id_b, device=logits.device, dtype=torch.long),
        )
        return F.cross_entropy(verdict_logits, target_ids)
    raise ValueError(f"Unsupported loss_mode: {loss_mode!r}")


class VerdictPairwiseTrainer(Trainer):
    """HuggingFace Trainer computing verdict-only CE loss at the assistant's first token."""

    def __init__(
        self,
        *args: Any,
        token_id_a: int,
        token_id_b: int,
        loss_mode: LossMode = "ce2",
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.token_id_a = token_id_a
        self.token_id_b = token_id_b
        self.loss_mode: LossMode = loss_mode
        # Ensure Trainer.training_step divides our mean-reduced loss by grad_accum steps.
        self.model_accepts_loss_kwargs = False

    def compute_loss(
        self,
        model: Any,
        inputs: dict[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> torch.Tensor | tuple[torch.Tensor, Any]:
        verdict_pos = inputs["verdict_pos"]
        verdict_label = inputs["verdict_label"]
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if hasattr(base, "model") and hasattr(base, "lm_head"):
            hidden = base.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
            ).last_hidden_state
            batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
            last_hidden = hidden[batch_idx, verdict_pos.to(hidden.device), :]
            verdict_logits = base.lm_head(last_hidden).float()
            # Wrap into (B, 1, V) so compute_verdict_loss works identically.
            zero_pos = torch.zeros_like(verdict_pos, device=verdict_logits.device)
            loss = compute_verdict_loss(
                verdict_logits.unsqueeze(1),
                zero_pos,
                verdict_label,
                token_id_a=self.token_id_a,
                token_id_b=self.token_id_b,
                loss_mode=self.loss_mode,
            )
            outputs = verdict_logits
        else:
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
            )
            loss = compute_verdict_loss(
                outputs.logits,
                verdict_pos,
                verdict_label,
                token_id_a=self.token_id_a,
                token_id_b=self.token_id_b,
                loss_mode=self.loss_mode,
            )
        return (loss, outputs) if return_outputs else loss


class SwapDebiasedEvalCallback(TrainerCallback):
    """Runs swap-debiased validation every `eval_steps` and saves `best_lora/` on best NLL."""

    def __init__(
        self,
        *,
        val_pairs: Sequence[dict[str, Any]],
        tokenizer: Any,
        output_dir: Path,
        eval_steps: int,
        eval_batch_size: int = 4,
        max_seq_length: int = 4096,
    ) -> None:
        self.val_pairs = list(val_pairs)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.eval_steps = eval_steps
        self.eval_batch_size = eval_batch_size
        self.max_seq_length = max_seq_length
        self.best_nll = float("inf")
        self.last_eval_step = -1

        self._publish_pending_best()
        best_file = self.output_dir / "best_metrics.json"
        if best_file.exists():
            try:
                prev = json.loads(best_file.read_text(encoding="utf-8"))
                self.best_nll = float(prev.get("nll", float("inf")))
            except (json.JSONDecodeError, TypeError, ValueError):
                pass

    def _publish_pending_best(self) -> None:
        # The pending metrics file commits a complete adapter. Finish either rename on resume.
        pending = self.output_dir / ".best_metrics.pending"
        if not pending.exists():
            return
        staged = self.output_dir / ".best_lora.next"
        best = self.output_dir / "best_lora"
        if staged.exists():
            if best.exists():
                shutil.rmtree(best)
            staged.rename(best)
        pending.replace(self.output_dir / "best_metrics.json")

    def evaluate_and_save(self, model: Any, step: int) -> dict[str, Any] | None:
        if not self.val_pairs or step == self.last_eval_step:
            return None
        self.last_eval_step = step

        scored = score_pairs_with_loaded_model(
            model,
            self.tokenizer,
            self.val_pairs,
            max_seq_length=self.max_seq_length,
            batch_size=self.eval_batch_size,
        )
        metrics = compute_pair_metrics(scored, temperature=1.0)
        fitted_t = fit_temperature([r["delta_ab"] for r in scored])
        metrics_cal = compute_pair_metrics(scored, temperature=fitted_t)

        record = {
            "step": step,
            "acc": metrics["acc"],
            "auc": metrics["auc"],
            "brier": metrics["brier"],
            "nll": metrics["nll"],
            "ece": metrics["ece"],
            "pos_bias_mean": metrics["pos_bias_mean"],
            "pos_bias_abs_mean": metrics["pos_bias_abs_mean"],
            "flip_rate": metrics["flip_rate"],
            "fitted_temperature": fitted_t,
            "nll_calibrated": metrics_cal["nll"],
        }
        with (self.output_dir / "eval_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
            fh.flush()

        is_best = metrics["nll"] < self.best_nll
        if is_best:
            staged = self.output_dir / ".best_lora.next"
            if staged.exists():
                shutil.rmtree(staged)
            staged.mkdir()
            model.save_pretrained(str(staged))
            self.tokenizer.save_pretrained(str(staged))
            tmp = self.output_dir / ".best_metrics.tmp"
            tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.output_dir / ".best_metrics.pending")
            self._publish_pending_best()
            self.best_nll = float(metrics["nll"])

        print(
            f"[val step={step}] acc={record['acc']:.4f} auc={record['auc']:.4f} "
            f"nll={record['nll']:.4f} (cal={record['nll_calibrated']:.4f} @ T={fitted_t:.2f}) "
            f"|pos_bias|={record['pos_bias_abs_mean']:.3f} flip={record['flip_rate']:.3f}"
            + (" *BEST*" if is_best else ""),
            flush=True,
        )
        return record

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if self.eval_steps > 0 and state.global_step > 0 and state.global_step % self.eval_steps == 0:
            self.evaluate_and_save(kwargs["model"], int(state.global_step))

    def on_epoch_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        self.evaluate_and_save(kwargs["model"], int(state.global_step))


# ---------------------------------------------------------------------------
# Checkpoint resume & GGUF LoRA export
# ---------------------------------------------------------------------------


def find_latest_checkpoint(output_dir: Path | str) -> str | None:
    """Return the newest completed `checkpoint-*` directory inside `output_dir`, if any."""
    out = Path(output_dir)
    candidates = sorted(
        out.glob("checkpoint-*/trainer_state.json"),
        key=lambda p: int(p.parent.name.split("-")[1]),
    )
    for path in reversed(candidates):
        # Trainer writes state last, but a kill can leave the JSON itself incomplete.
        try:
            state = json.loads(path.read_bytes())
            if state["global_step"] == int(path.parent.name.split("-")[1]):
                return str(path.parent)
        except (ValueError, KeyError, TypeError):
            pass
        print(f"[resume] skipping incomplete {path}", flush=True)
    return None


def build_gguf_export_cmd(
    lora_dir: Path | str,
    outfile: Path | str,
    *,
    base_model_id: str | None = DEFAULT_GGUF_BASE_MODEL_ID,
    base_dir: Path | str | None = None,
    outtype: str = "f16",
    converter_path: Path | str = DEFAULT_GGUF_CONVERTER,
    python_exe: str | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Construct the exact `convert_lora_to_gguf.py` command line."""
    py = python_exe or sys.executable
    cmd = [
        py,
        str(converter_path),
        str(lora_dir),
        "--outfile",
        str(outfile),
        "--outtype",
        outtype,
    ]
    if base_dir is not None:
        cmd.extend(["--base", str(base_dir)])
    elif base_model_id is not None:
        cmd.extend(["--base-model-id", base_model_id])
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def export_lora_to_gguf(
    lora_dir: Path | str,
    outfile: Path | str,
    *,
    base_model_id: str | None = DEFAULT_GGUF_BASE_MODEL_ID,
    base_dir: Path | str | None = None,
    outtype: str = "f16",
    converter_path: Path | str = DEFAULT_GGUF_CONVERTER,
    dry_run: bool = False,
) -> Path:
    """Convert a PEFT LoRA directory to GGUF via llamAmpere's `convert_lora_to_gguf.py`."""
    lora_path = Path(lora_dir)
    out_path = Path(outfile)
    converter = Path(converter_path)
    if not converter.exists():
        raise FileNotFoundError(f"GGUF converter not found: {converter}")
    if not lora_path.is_dir():
        raise FileNotFoundError(f"LoRA directory not found: {lora_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = build_gguf_export_cmd(
        lora_path,
        out_path,
        base_model_id=base_model_id,
        base_dir=base_dir,
        outtype=outtype,
        converter_path=converter,
        dry_run=dry_run,
    )
    print(f"[gguf] running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    return out_path


# ---------------------------------------------------------------------------
# Main training entry point
# ---------------------------------------------------------------------------


def train_judge(
    *,
    train_path: Path | str,
    val_path: Path | str | None,
    output_dir: Path | str,
    model_name: str = DEFAULT_BASE_MODEL,
    max_seq_length: int = 4096,
    load_in_4bit: bool = True,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.0,
    loss_mode: LossMode = "ce2",
    epochs: float = 2.0,
    max_steps: int = -1,
    batch_size: int = 1,
    grad_accum: int = 16,
    eval_batch_size: int = 4,
    lr: float = 1e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 20,
    save_steps: int = 50,
    eval_steps: int = 50,
    logging_steps: int = 10,
    seed: int = 42,
    resume_from_checkpoint: str | None = "auto",
    export_gguf: bool = False,
    gguf_out: Path | str | None = None,
    gguf_base_model_id: str | None = DEFAULT_GGUF_BASE_MODEL_ID,
    gguf_base_dir: Path | str | None = None,
    gguf_outtype: str = "f16",
    limit_train: int | None = None,
    limit_val: int | None = None,
) -> dict[str, Any]:
    """Train Qwen3-14B QLoRA pairwise judge with symmetric expansion and verdict-only loss."""
    from unsloth import FastLanguageModel

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    config_dump = {
        "train_path": str(train_path),
        "val_path": str(val_path) if val_path else None,
        "output_dir": str(out),
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "load_in_4bit": load_in_4bit,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "loss_mode": loss_mode,
        "epochs": epochs,
        "max_steps": max_steps,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_steps": warmup_steps,
        "save_steps": save_steps,
        "eval_steps": eval_steps,
        "seed": seed,
    }
    (out / "train_config.json").write_text(json.dumps(config_dump, indent=2) + "\n", encoding="utf-8")

    train_pairs = load_pairs_jsonl(train_path, limit=limit_train)
    val_pairs = load_pairs_jsonl(val_path, limit=limit_val) if val_path and Path(val_path).exists() else []
    train_examples = build_symmetric_examples(train_pairs, seed=seed, shuffle=True)
    print(
        f"[data] train_pairs={len(train_pairs)} -> symmetric_examples={len(train_examples)}, "
        f"val_pairs={len(val_pairs)}",
        flush=True,
    )

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
        dtype=None,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=list(DEFAULT_LORA_TARGET_MODULES),
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    token_id_a, token_id_b = resolve_ab_token_ids(tokenizer)
    print(f"[tokens] token_id('A')={token_id_a}, token_id('B')={token_id_b}", flush=True)

    train_dataset = VerdictPairwiseDataset(
        train_examples,
        tokenizer,
        max_seq_length=max_seq_length,
    )
    collator = VerdictDataCollator(pad_token_id=int(tokenizer.pad_token_id))

    eval_cb = SwapDebiasedEvalCallback(
        val_pairs=val_pairs,
        tokenizer=tokenizer,
        output_dir=out,
        eval_steps=eval_steps,
        eval_batch_size=eval_batch_size,
        max_seq_length=max_seq_length,
    )

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    training_args = TrainingArguments(
        output_dir=str(out),
        seed=seed,
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=use_bf16,
        fp16=not use_bf16 and torch.cuda.is_available(),
        logging_steps=logging_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        eval_strategy="no",  # Handled by SwapDebiasedEvalCallback for exact swap-debiased metrics
        remove_unused_columns=False,
        report_to="none",
        dataloader_num_workers=0,
    )

    trainer = VerdictPairwiseTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=collator,
        processing_class=tokenizer,
        callbacks=[eval_cb],
        token_id_a=token_id_a,
        token_id_b=token_id_b,
        loss_mode=loss_mode,
    )

    resume_arg: str | None = None
    if resume_from_checkpoint == "auto":
        resume_arg = find_latest_checkpoint(out)
    elif resume_from_checkpoint:
        resume_arg = resume_from_checkpoint
    if resume_arg:
        print(f"[resume] resuming from {resume_arg}", flush=True)

    train_result = trainer.train(resume_from_checkpoint=resume_arg)

    final_eval = eval_cb.evaluate_and_save(model, int(trainer.state.global_step))

    final_dir = out / "final_lora"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))

    best_dir = out / "best_lora"
    if not best_dir.exists():
        best_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(best_dir))
        tokenizer.save_pretrained(str(best_dir))

    gguf_path: Path | None = None
    if export_gguf:
        target_gguf = Path(gguf_out) if gguf_out else (out / f"judge-lora-{gguf_outtype}.gguf")
        gguf_path = export_lora_to_gguf(
            best_dir,
            target_gguf,
            base_model_id=gguf_base_model_id,
            base_dir=gguf_base_dir,
            outtype=gguf_outtype,
        )

    summary = {
        "global_step": int(train_result.global_step),
        "training_loss": float(train_result.training_loss),
        "best_lora": str(best_dir),
        "final_lora": str(final_dir),
        "final_eval": final_eval,
        "gguf_path": str(gguf_path) if gguf_path else None,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
