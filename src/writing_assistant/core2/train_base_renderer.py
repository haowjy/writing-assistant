import argparse
import hashlib
import json
import logging
import math
import random
from itertools import batched
from pathlib import Path

from .beat_dataset import format_beat_to_prose_prompt
from .jsonl_io import read_jsonl

BASE_MODEL = "Qwen/Qwen3.5-9B-Base"
_LOG = logging.getLogger(__name__)
_ACCUM = 8


def encode_example(row, tokenizer, max_seq_len):
    prompt = tokenizer.encode(format_beat_to_prose_prompt(row["beat_sheet"]), add_special_tokens=False)
    if len(prompt) >= max_seq_len:
        return None
    prose = row["prose"].strip()
    if not prose:
        raise ValueError("Empty prose")
    # Don't teach EOS at a truncation boundary.
    target = tokenizer.encode(prose + tokenizer.eos_token, add_special_tokens=False)
    target = target[: max_seq_len - len(prompt)]
    if not target:
        raise ValueError("No supervised tokens")
    return {
        "input_ids": prompt + target,
        "labels": [-100] * len(prompt) + target,
        "tokens": len(target),
    }


def load_base(base_model):
    import torch
    from transformers import (
        AutoTokenizer,
        BitsAndBytesConfig,
        Qwen3_5ForConditionalGeneration,
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        base_model,
        device_map={"": 0},
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            llm_int8_skip_modules=["model.visual", "lm_head"],
        ),
    )
    return tokenizer, model


def freeze_and_find_targets(model):
    model.requires_grad_(False)
    projections = {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "in_proj_qkv",
        "in_proj_z",
        "in_proj_a",
        "in_proj_b",
        "out_proj",
    }
    return [
        name
        for name, _ in model.named_modules()
        if name.startswith("model.language_model.layers.") and name.split(".")[-1] in projections
    ]


def _loss(model, example):
    import torch

    inputs = {key: torch.tensor([example[key]], device=model.device) for key in ("input_ids", "labels")}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(**inputs, use_cache=False).loss


def train(dataset: Path, out_dir: Path, base_model: str, epochs: int, max_seq_len: int):
    import torch
    from bitsandbytes.optim import PagedAdamW8bit
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )
    from transformers import get_cosine_schedule_with_warmup

    out_dir.mkdir(parents=True, exist_ok=True)
    identity = {
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "base_model": base_model,
        "epochs": epochs,
        "max_seq_len": max_seq_len,
    }
    checkpoint = out_dir / "last.pt"
    state = (
        torch.load(checkpoint, map_location="cpu", weights_only=True) if checkpoint.exists() else None
    )
    if state and identity != state["identity"]:
        raise ValueError("Checkpoint belongs to a different training run")
    torch.manual_seed(42)
    tokenizer, base = load_base(base_model)
    splits = {"train": [], "val": []}
    dropped = 0
    for row in read_jsonl(dataset):
        example = encode_example(row, tokenizer, max_seq_len)
        if example is None:
            dropped += 1
        else:
            splits[row["split"]].append(example)
    train_rows, val = splits["train"], splits["val"]
    _LOG.info("Train %d, val %d, dropped %d", len(train_rows), len(val), dropped)
    if not train_rows or not val or epochs < 1:
        raise ValueError("Need train and val examples and at least one epoch")

    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=32,
        lora_alpha=64,
        lora_dropout=0.05,
        target_modules=freeze_and_find_targets(base),
    )
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = PagedAdamW8bit(params, lr=1.5e-4)
    steps = math.ceil(len(train_rows) / _ACCUM) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, math.ceil(steps * 0.05), steps)
    history = []
    if state:
        set_peft_model_state_dict(model, state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history = state["history"]
        _LOG.info("Resuming after epoch %d", len(history))
        del state

    for epoch in range(len(history) + 1, epochs + 1):
        torch.manual_seed(42 + epoch)
        model.train()
        order = random.Random(42 + epoch).sample(train_rows, len(train_rows))
        for step, group in enumerate(batched(order, _ACCUM), 1):
            optimizer.zero_grad(set_to_none=True)
            tokens = sum(row["tokens"] for row in group)
            nll = 0.0
            for row in group:
                loss = _loss(model, row) * (row["tokens"] / tokens)
                loss.backward()
                nll += loss.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            _LOG.info("Epoch %d step %d NLL %.4f", epoch, step, nll.item())

        model.eval()
        with torch.no_grad():
            total = sum(_loss(model, row).item() * row["tokens"] for row in val)
        val_nll = total / sum(row["tokens"] for row in val)
        metrics = {"epoch": epoch, "val_nll": val_nll, "perplexity": math.exp(val_nll)}
        _LOG.info("%s", metrics)
        if not math.isfinite(val_nll):
            raise ValueError("Non-finite validation loss")
        if not history or val_nll < min(m["val_nll"] for m in history):
            model.save_pretrained(out_dir / "best_lora")
            tokenizer.save_pretrained(out_dir / "best_lora")
        history.append(metrics)
        tmp = out_dir / "last.tmp"
        torch.save(
            {
                "identity": identity,
                "history": history,
                "adapter": get_peft_model_state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
            },
            tmp,
        )
        (out_dir / "train_metrics.json").write_text(
            json.dumps({**identity, "history": history}, indent=2) + "\n"
        )
        tmp.replace(checkpoint)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    train(**vars(parser.parse_args()))
