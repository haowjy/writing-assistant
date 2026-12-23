"""Completion-only QLoRA. Colab: install transformers==4.57.3 peft accelerate bitsandbytes.
Pass train and validation *trace* files, not raw preference pairs. Use a fresh
output directory for each run; an existing checkpoint resumes automatically.
"""

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
TRACE = re.compile(r"<think>((?:(?!</?think>).)+)</think>\nVerdict: ([AB])", re.DOTALL)


def encode_example(tokenizer, messages):
    reply = messages[-1]
    match = TRACE.fullmatch(reply["content"])
    if reply["role"] != "assistant" or not match or not match[1].strip():
        raise ValueError("Expected assistant <think>...</think> followed by a verdict")
    # Qwen's template can strip reasoning from past assistant turns. Render only the prefix.
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    prefix = tokenizer.encode(prompt, add_special_tokens=False)
    ids = tokenizer.encode(prompt + reply["content"], add_special_tokens=False)
    if (
        ids[: len(prefix)] != prefix
        or tokenizer.decode(ids[len(prefix) :]) != reply["content"]
    ):
        raise ValueError("Assistant boundary does not round-trip")
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(prefix) + ids[len(prefix) :],
    }


def load(path, tokenizer, limit, *, drop_overlong=False):
    examples = []
    dropped = 0
    with path.open() as stream:
        for i, line in enumerate(stream, 1):
            example = encode_example(tokenizer, json.loads(line)["messages"])
            if len(example["input_ids"]) > limit:
                if drop_overlong:
                    dropped += 1
                    continue
                raise ValueError(
                    f"{path}:{i}: exceeds {limit} tokens; refusing to truncate verdict"
                )
            examples.append(example)
    if not examples:
        raise ValueError(f"No traces in {path}")
    print(
        path,
        len(examples),
        "examples;",
        f"dropped={dropped};" if dropped else "",
        "max length",
        max(len(e["labels"]) for e in examples),
        "supervised tokens",
        sum(sum(x != -100 for x in e["labels"]) for e in examples),
    )
    return examples


def train(args, tokenizer, train_data, val_data, options):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoModelForCausalLM,
        BitsAndBytesConfig,
        Trainer,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )
    from transformers.trainer_utils import get_last_checkpoint

    class StopOnRise(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == state.max_steps:
                control.should_save = control.should_evaluate = True

        def on_evaluate(self, args, state, control, **kwargs):
            losses = [
                entry["eval_loss"]
                for entry in state.log_history
                if "eval_loss" in entry
            ]
            if len(losses) >= 3 and losses[-1] > losses[-2] > losses[-3]:
                control.should_training_stop = True

    set_seed(options["seed"])
    load_kwargs = {"torch_dtype": torch.bfloat16, "device_map": {"": 0}}
    if "bnb-4bit" not in args.model.lower():
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32, target_modules=TARGETS),
    )
    class CompletionLossTrainer(Trainer):
        """Compute lm_head logits only on supervised completion positions (20x less VRAM)."""

        def compute_loss(
            self, model, inputs, return_outputs=False, num_items_in_batch=None
        ):
            labels = inputs["labels"]
            shift_labels = labels[:, 1:]
            supervised = (shift_labels != -100).any(dim=0).nonzero(as_tuple=False)
            first_pos = int(supervised[0].item()) if supervised.numel() else labels.shape[1] - 1
            keep = labels.shape[1] - first_pos
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                logits_to_keep=keep,
                use_cache=False,
            )
            logits = outputs.logits[:, :-1, :].float()
            target = labels[:, first_pos + 1 :]
            if num_items_in_batch is not None:
                loss = (
                    torch.nn.functional.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        target.reshape(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    / num_items_in_batch
                )
            else:
                loss = torch.nn.functional.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    target.reshape(-1),
                    ignore_index=-100,
                    reduction="mean",
                )
            return (loss, outputs) if return_outputs else loss

    trainer = CompletionLossTrainer(
        model=model,
        args=TrainingArguments(output_dir=str(args.out), **options),
        train_dataset=train_data,
        eval_dataset=val_data,
        callbacks=[StopOnRise()],
    )
    args.out.mkdir(parents=True, exist_ok=True)
    trainer.train(resume_from_checkpoint=get_last_checkpoint(str(args.out)))
    best = args.out / "best_lora"
    trainer.save_model(str(best))
    tokenizer.save_pretrained(best)
    if args.export_gguf:
        base_id = args.base_model_id or (
            "Qwen/Qwen3-14B" if "qwen3-14b" in args.model.lower() else args.model
        )
        subprocess.run(
            [
                sys.executable,
                args.converter,
                str(best),
                "--outfile",
                str(args.out / "best_lora.gguf"),
                "--outtype",
                "f16",
                "--base-model-id",
                base_id,
            ],
            check=True,
        )


def main():
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--val", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--model", default="Qwen/Qwen3-14B")
    p.add_argument("--base-model-id")
    p.add_argument("--tokenizer")
    p.add_argument("--max-seq-length", type=int, default=8192)
    p.add_argument("--drop-overlong", action="store_true")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--optim", default="paged_adamw_8bit")
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--export-gguf", action="store_true")
    p.add_argument(
        "--converter", default="/data/llm-engines/llamAmpere/convert_lora_to_gguf.py"
    )
    args = p.parse_args()
    if (
        not 0 < args.max_seq_length <= 12288
        or args.save_steps < 1
        or args.epochs < 1
        or (args.max_steps != -1 and args.max_steps < 1)
    ):
        p.error("Require sequence length 1..12288 and positive step/epoch counts")
    if not args.dry_run and not (args.val and args.out):
        p.error("Training requires --val and --out")
    options = {
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 16,
        "num_train_epochs": args.epochs,
        "max_steps": args.max_steps,
        "learning_rate": 1e-4,
        "lr_scheduler_type": "cosine",
        "optim": args.optim,
        "seed": 42,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "bf16": True,
        "eval_strategy": "steps",
        "eval_steps": args.save_steps,
        "save_strategy": "steps",
        "save_steps": args.save_steps,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "prediction_loss_only": True,
        "logging_steps": 1,
        "logging_nan_inf_filter": False,
        "report_to": "none",
    }
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
    training = load(
        args.train, tokenizer, args.max_seq_length, drop_overlong=args.drop_overlong
    )
    val = (
        load(args.val, tokenizer, args.max_seq_length, drop_overlong=args.drop_overlong)
        if args.val
        else None
    )
    print(
        json.dumps(
            dict(
                options,
                max_seq_length=args.max_seq_length,
                base=args.model,
                quantization="nf4",
                lora_targets=TARGETS,
            )
        )
    )
    if not args.dry_run:
        train(args, tokenizer, training, val, options)


if __name__ == "__main__":
    main()
