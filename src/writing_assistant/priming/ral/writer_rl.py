"""Local Dr. GRPO writer RL loop against a remote pairwise judge (e.g. minibox:8401) + Layer-0 veto.

Designed for single-GPU (RTX 3090) QLoRA training of Qwen3-8B with:
- Official Qwen3 non-thinking sampling (T=0.7, top_p=0.8, top_k=20, enable_thinking=False)
  or thinking sampling (T=0.6, top_p=0.95, top_k=20, enable_thinking=True), zero word limits.
- Deterministic Layer-0 hard veto (`check_layer0_veto`) before any candidate reaches the judge.
- Within-group all-pairs swap-debiased tournament scoring via `PairwiseOpenAIAdapter`.
- Unmasked truncated rollouts with explicit truncation penalty so length blowups get penalized.
- Resident 4-bit writer model across steps with persistent AdamW, resumable step state,
  intermediate checkpoints, and automatic fail-fast stop rules.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.judges.adapters import PairwiseOpenAIAdapter
from writing_assistant.judges.layer0_gate import check_layer0_veto
from writing_assistant.judges.fiction_prompts import format_fiction_messages
from writing_assistant.priming.ral.loop import (
    _completion_token_logprobs,
    compute_dr_grpo_advantages,
    compute_masked_dr_grpo_loss,
)
from writing_assistant.priming.ral.rollout import (
    DEFAULT_WRITER_MODEL,
    LORA_TARGET_MODULES,
    atomic_write_json,
    atomic_write_text,
    free_cuda,
    resolve_model_path,
    split_thinking_tokens,
    surface_diagnostics,
)

DEFAULT_RL_MIX_PATH = Path("/data/jimyao/research/writing-assistant/prompts-v2/rl_mix_v1/rl_mix_v1.jsonl")
DEFAULT_JUDGE_BASE_URL = "http://minibox:8401/v1"
DEFAULT_JUDGE_MODEL = "qwen3-14b-judge-v3.1"
DEFAULT_JUDGE_TEMPERATURE = 1.4472
SINGLE_TURN_TASK_TYPES = ("fresh_draft", "continue_scene", "edit_draft")


@dataclass
class WriterRLConfig:
    out_dir: Path
    rl_mix_path: Path = DEFAULT_RL_MIX_PATH
    writer_model: str = DEFAULT_WRITER_MODEL
    judge_base_url: str = DEFAULT_JUDGE_BASE_URL
    judge_model: str = DEFAULT_JUDGE_MODEL
    judge_temperature: float = DEFAULT_JUDGE_TEMPERATURE
    judge_concurrency: int = 4
    # Splits & horizon
    val_size: int = 24
    num_steps: int = 30
    prompts_per_step: int = 4
    group_size: int = 4
    save_every: int = 10
    # Sampling (official Qwen3 non-thinking: T=0.7, top_p=0.8, top_k=20)
    enable_thinking: bool = False
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    max_seq_len: int = 4096
    max_new_tokens: int = 1536
    # Optimization (Dr. GRPO)
    lora_r: int = 16
    lora_alpha: int = 32
    lr: float = 3e-5
    kl_beta: float = 0.04
    clip_low: float = 0.20
    clip_high: float = 0.28
    trunc_penalty: float = 0.25
    # Fail-fast guardrails
    max_kl_stop: float = 0.10
    min_words_ratio_stop: float = 0.70
    max_words_ratio_stop: float = 2.00
    max_veto_rate_stop: float = 0.15
    hard_veto_rate_stop: float = 0.30
    max_jsat_stop: float = 1.00
    max_trunc_stop: float = 1.00
    seed: int = 42


@dataclass
class WriterRollout:
    prompt_id: str
    task_type: str
    genre: str
    prompt: str
    sample_idx: int
    prompt_token_ids: list[int]
    completion_token_ids: list[int]
    raw_text: str
    prose: str
    hit_eos: bool
    word_count: int
    layer0_passed: bool
    layer0_reasons: list[str] = field(default_factory=list)
    think_tokens: int = 0
    prose_tokens: int = 0
    unclosed_think: bool = False
    win_rate: float = 0.0
    reward: float = 0.0
    advantage: float = 0.0


@dataclass
class WriterRLState:
    step: int = -1
    baseline_median_words: float | None = None
    length_violation_streak: int = 0
    veto_violation_streak: int = 0
    jsat_violation_streak: int = 0
    trunc_violation_streak: int = 0
    stopped_early: bool = False
    stop_reason: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        atomic_write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> WriterRLState:
        return cls(**json.loads(path.read_text(encoding="utf-8")))


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    atomic_write_text(path, text)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(line) for line in rows if line.strip()]


def build_stratified_splits(
    rl_mix_path: Path,
    *,
    val_size: int = 24,
    seed: int = 42,
    allowed_task_types: Sequence[str] = SINGLE_TURN_TASK_TYPES,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Filter single-turn prompts and split deterministically into stratified val and train schedules.

    The returned train schedule is interleaved round-robin across `(task_type, genre)` strata
    so every training batch mixes task types and genres without replacement.
    """
    allowed = set(allowed_task_types)
    rows = [r for r in _read_jsonl(rl_mix_path) if r.get("task_type") in allowed and not r.get("requires_workspace")]
    if len(rows) <= val_size:
        raise ValueError(f"Not enough single-turn prompts ({len(rows)}) for val_size={val_size}")

    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (str(r.get("task_type", "unknown")), str(r.get("genre", "unknown")))
        by_stratum[key].append(r)

    keys = sorted(by_stratum.keys())
    for k in keys:
        rng.shuffle(by_stratum[k])

    # Round-robin pick for val across task_type x genre strata
    val_rows: list[dict[str, Any]] = []
    # Sort strata by size descending so largest strata contribute first
    sized_keys = sorted(keys, key=lambda k: (-len(by_stratum[k]), k))
    while len(val_rows) < val_size:
        progressed = False
        for k in sized_keys:
            if len(val_rows) >= val_size:
                break
            if len(by_stratum[k]) > 1:  # keep at least 1 for train
                val_rows.append(by_stratum[k].pop())
                progressed = True
        if not progressed:
            raise ValueError(f"Cannot reserve {val_size} validation prompts while retaining every train stratum")

    # Interleave remaining train prompts round-robin across shuffled strata
    train_rows: list[dict[str, Any]] = []
    rng.shuffle(sized_keys)
    while True:
        added = False
        for k in sized_keys:
            if by_stratum[k]:
                train_rows.append(by_stratum[k].pop())
                added = True
        if not added:
            break

    return val_rows, train_rows


def score_group_tournament(
    rollouts: list[WriterRollout],
    adapter: PairwiseOpenAIAdapter,
    *,
    trunc_penalty: float = 0.25,
) -> dict[str, float]:
    """Score valid rollouts within each prompt group via swap-debiased all-pairs tournament."""
    by_prompt: dict[str, list[WriterRollout]] = defaultdict(list)
    for r in rollouts:
        by_prompt[r.prompt_id].append(r)

    pairs: list[dict[str, Any]] = []
    pair_refs: list[tuple[WriterRollout, WriterRollout]] = []

    for grp in by_prompt.values():
        valid = [r for r in grp if r.layer0_passed]
        if len(valid) == 1:
            valid[0].win_rate = 0.5
        elif len(valid) >= 2:
            for i in range(len(valid)):
                for j in range(i + 1, len(valid)):
                    ri, rj = valid[i], valid[j]
                    pairs.append(
                        {
                            "pair_id": f"{ri.prompt_id}_s{ri.sample_idx}_vs_s{rj.sample_idx}",
                            "chosen": ri.prose,
                            "rejected": rj.prose,
                            "context": ri.prompt,
                            "kind": "prose",
                        }
                    )
                    pair_refs.append((ri, rj))

    scored: list[dict[str, Any]] = []
    if pairs:
        scored = asyncio.run(adapter.score_pairs_async(pairs))

    wins: dict[int, float] = defaultdict(float)
    counts: dict[int, int] = defaultdict(int)
    p_vals: list[float] = []
    pos_biases: list[float] = []
    valid_pair_count = 0

    for (ri, rj), sc in zip(pair_refs, scored, strict=True):
        if sc.get("valid") and sc.get("p_a") is not None:
            pa = float(sc["p_a"])
            wins[id(ri)] += pa
            wins[id(rj)] += 1.0 - pa
            counts[id(ri)] += 1
            counts[id(rj)] += 1
            p_vals.append(pa)
            if sc.get("pos_bias") is not None:
                pos_biases.append(abs(float(sc["pos_bias"])))
            valid_pair_count += 1
        else:
            wins[id(ri)] += 0.5
            wins[id(rj)] += 0.5
            counts[id(ri)] += 1
            counts[id(rj)] += 1

    if pairs and not valid_pair_count:
        raise ValueError("No valid judge pairs for training step")

    for r in rollouts:
        if not r.layer0_passed:
            r.win_rate = 0.0
            r.reward = 0.0
            continue
        c = counts.get(id(r), 0)
        if c > 0:
            r.win_rate = wins[id(r)] / c
        pen = 0.0 if r.hit_eos else trunc_penalty
        r.reward = max(0.0, r.win_rate - pen)

    # Compute Dr. GRPO mean-only advantages per prompt group
    for grp in by_prompt.values():
        advs = compute_dr_grpo_advantages([r.reward for r in grp], None)
        for r, a in zip(grp, advs, strict=True):
            r.advantage = a

    sat_count = sum(1 for p in p_vals if p <= 0.05 or p >= 0.95)
    return {
        "judge_pairs": float(len(pairs)),
        "judge_valid_rate": (valid_pair_count / len(pairs)) if pairs else 1.0,
        "judge_std_p": float(np.std(p_vals)) if len(p_vals) >= 2 else 0.0,
        "judge_sat_rate": (sat_count / len(p_vals)) if p_vals else 0.0,
        "judge_pos_bias": float(np.mean(pos_biases)) if pos_biases else 0.0,
    }


def check_stop_rules(
    cfg: WriterRLConfig,
    state: WriterRLState,
    *,
    kl: float,
    median_words: float,
    veto_rate: float,
    judge_sat_rate: float = 0.0,
    trunc_rate: float = 0.0,
) -> tuple[bool, str]:
    """Evaluate fail-fast stop rules and update streak counters on `state`."""
    if state.baseline_median_words is None and median_words > 0:
        state.baseline_median_words = float(median_words)

    if kl > cfg.max_kl_stop:
        return True, f"kl_exploded:{kl:.4f}>{cfg.max_kl_stop}"

    if veto_rate > cfg.hard_veto_rate_stop:
        return True, f"layer0_veto_spike:{veto_rate:.3f}>{cfg.hard_veto_rate_stop}"

    if veto_rate > cfg.max_veto_rate_stop:
        state.veto_violation_streak += 1
        if state.veto_violation_streak >= 2:
            return True, f"layer0_veto_sustained:{veto_rate:.3f}>{cfg.max_veto_rate_stop}"
    else:
        state.veto_violation_streak = 0

    if judge_sat_rate > cfg.max_jsat_stop:
        state.jsat_violation_streak += 1
        if state.jsat_violation_streak >= 2:
            return True, f"judge_sat_sustained:{judge_sat_rate:.3f}>{cfg.max_jsat_stop}"
    else:
        state.jsat_violation_streak = 0

    if trunc_rate > cfg.max_trunc_stop:
        state.trunc_violation_streak += 1
        if state.trunc_violation_streak >= 2:
            return True, f"trunc_sustained:{trunc_rate:.3f}>{cfg.max_trunc_stop}"
    else:
        state.trunc_violation_streak = 0

    base_w = state.baseline_median_words or 0.0
    if base_w > 0:
        ratio = median_words / base_w
        if ratio < cfg.min_words_ratio_stop or ratio > cfg.max_words_ratio_stop:
            state.length_violation_streak += 1
            if state.length_violation_streak >= 2:
                return True, f"length_collapse_or_spike:median={median_words:.1f},base={base_w:.1f},ratio={ratio:.2f}"
        else:
            state.length_violation_streak = 0

    return False, ""


def _encode_prompt(tok: Any, prompt_text: str, enable_thinking: bool, budget: int) -> list[int]:
    chat_str = tok.apply_chat_template(
        [{"role": "user", "content": prompt_text}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    prompt_ids = tok.encode(chat_str, add_special_tokens=False)
    if len(prompt_ids) > budget:
        raise ValueError(f"Chat prompt needs {len(prompt_ids)} tokens, only {budget} available")
    return prompt_ids


def _generate_prompt_group(
    model: Any,
    tok: Any,
    prompt_row: dict[str, Any],
    *,
    cfg: WriterRLConfig,
) -> list[WriterRollout]:
    """Generate `cfg.group_size` rollouts for one prompt in a single GPU batch."""
    import torch

    prompt_text = str(prompt_row["prompt"])
    prompt_ids = _encode_prompt(tok, prompt_text, cfg.enable_thinking, cfg.max_seq_len - cfg.max_new_tokens)

    batch_ids = torch.tensor([prompt_ids] * cfg.group_size, dtype=torch.long, device=model.device)
    attn_mask = torch.ones_like(batch_ids)
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    with torch.inference_mode():
        gen = model.generate(
            input_ids=batch_ids,
            attention_mask=attn_mask,
            max_new_tokens=cfg.max_new_tokens,
            do_sample=True,
            temperature=cfg.temperature,
            top_p=cfg.top_p,
            top_k=cfg.top_k,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
            use_cache=True,
        )

    prompt_len = len(prompt_ids)
    close_ids = tok.encode("</think>", add_special_tokens=False) if cfg.enable_thinking else []
    close_think_id = int(close_ids[-1]) if close_ids else None
    results: list[WriterRollout] = []
    for s_idx in range(cfg.group_size):
        raw_comp = gen[s_idx, prompt_len:].tolist()
        # Trim trailing padding after first EOS (if EOS occurred)
        hit_eos = False
        comp_ids: list[int] = []
        for tid in raw_comp:
            comp_ids.append(int(tid))
            if eos_id is not None and tid == eos_id:
                hit_eos = True
                break
        if not hit_eos and pad_id is not None:
            while comp_ids and comp_ids[-1] == pad_id:
                comp_ids.pop()

        raw_text = tok.decode(comp_ids, skip_special_tokens=True)
        if cfg.enable_thinking:
            prose, unclosed, think_toks, prose_toks = split_thinking_tokens(comp_ids, raw_text, close_think_id)
        else:
            prose, unclosed, think_toks, prose_toks = raw_text.strip(), False, 0, len(comp_ids)
        if unclosed:
            veto_res = {"passed": False, "reasons": ["unclosed_think_tag"]}
        else:
            veto_res = check_layer0_veto(prose, prompt=prompt_text)

        results.append(
            WriterRollout(
                prompt_id=str(prompt_row["prompt_id"]),
                task_type=str(prompt_row.get("task_type", "")),
                genre=str(prompt_row.get("genre", "")),
                prompt=prompt_text,
                sample_idx=s_idx,
                prompt_token_ids=prompt_ids,
                completion_token_ids=comp_ids,
                raw_text=raw_text,
                prose=prose,
                hit_eos=hit_eos,
                word_count=len(prose.split()),
                layer0_passed=bool(veto_res["passed"]),
                layer0_reasons=list(veto_res["reasons"]),
                think_tokens=think_toks,
                prose_tokens=prose_toks,
                unclosed_think=unclosed,
            )
        )
    return results


def _load_resident_writer(cfg: WriterRLConfig, resume_lora_dir: Path | None) -> tuple[Any, Any]:
    import unsloth  # noqa: F401
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    from unsloth import FastLanguageModel

    model_path = resolve_model_path(cfg.writer_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=cfg.max_seq_len,
        load_in_4bit=True,
        dtype=None,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        random_state=cfg.seed,
        target_modules=LORA_TARGET_MODULES,
        lora_dropout=0.0,
        bias="none",
        use_gradient_checkpointing="unsloth",
    )
    if resume_lora_dir is not None:
        weights_path = resume_lora_dir / "adapter_model.safetensors"
        if not weights_path.is_file():
            raise FileNotFoundError(f"Missing recovery adapter weights: {weights_path}")
        incompatible = set_peft_model_state_dict(model, load_file(str(weights_path)))
        missing_lora = [k for k in getattr(incompatible, "missing_keys", ()) if "lora_" in k]
        unexpected = list(getattr(incompatible, "unexpected_keys", ()))
        if missing_lora or unexpected:
            raise RuntimeError(f"Adapter state mismatch on resume: missing_lora={missing_lora[:5]}, unexpected={unexpected[:5]}")
    return model, tok


def run_writer_rl(cfg: WriterRLConfig) -> WriterRLState:
    """Run (or resume) the local Dr. GRPO writer RL pilot."""
    import torch
    from unsloth import FastLanguageModel

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    config_path = cfg.out_dir / "config.json"
    config = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    streak_limits = {
        "length_violation_streak": ("min_words_ratio_stop", "max_words_ratio_stop"),
        "veto_violation_streak": ("max_veto_rate_stop",),
        "jsat_violation_streak": ("max_jsat_stop",),
        "trunc_violation_streak": ("max_trunc_stop",),
    }
    reset_streaks = []
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        mutable_on_resume = {"num_steps", "max_kl_stop", "hard_veto_rate_stop"}
        for streak, limits in streak_limits.items():
            mutable_on_resume.update(limits)
            if any(previous.get(k) != config[k] for k in limits):
                reset_streaks.append(streak)
        changed = [k for k in config if k not in mutable_on_resume and previous.get(k) != config[k]]
        if changed or previous["num_steps"] > cfg.num_steps:
            raise ValueError(f"Only extending num_steps or adjusting stop guardrails is supported on resume; changed: {changed}")

    if not config_path.exists():
        atomic_write_json(config_path, config)

    val_path = cfg.out_dir / "val_prompts.jsonl"
    train_path = cfg.out_dir / "train_schedule.jsonl"
    if val_path.exists() and train_path.exists():
        val_prompts = _read_jsonl(val_path)
        train_schedule = _read_jsonl(train_path)
    else:
        val_prompts, train_schedule = build_stratified_splits(
            cfg.rl_mix_path, val_size=cfg.val_size, seed=cfg.seed
        )
        _write_jsonl(val_path, val_prompts)
        _write_jsonl(train_path, train_schedule)

    needed = cfg.num_steps * cfg.prompts_per_step
    if len(train_schedule) < needed:
        raise ValueError(f"train_schedule has {len(train_schedule)} prompts, need {needed}")

    state_path = cfg.out_dir / "state.json"
    metrics_jsonl = cfg.out_dir / "metrics.jsonl"
    if state_path.exists():
        state = WriterRLState.load(state_path)
        start_step = state.step + 1
        resume_lora = cfg.out_dir / f"recovery_{state.step % 2}"
        opt_state_path = resume_lora / "optimizer.pt"
        _write_jsonl(metrics_jsonl, state.history)
        print(f"[WriterRL] Resuming from step {state.step} -> starting step {start_step}", flush=True)
    else:
        state = WriterRLState()
        start_step = 0
        resume_lora = None
        print(
            f"[WriterRL] Fresh run: {cfg.num_steps} steps x {cfg.prompts_per_step} prompts x G={cfg.group_size} "
            f"(val={len(val_prompts)}, train={len(train_schedule)}, lr={cfg.lr}, kl_beta={cfg.kl_beta}, "
            f"thinking={cfg.enable_thinking}, T={cfg.temperature}, top_p={cfg.top_p}, top_k={cfg.top_k})",
            flush=True,
        )

    if state.stopped_early or start_step >= cfg.num_steps:
        print(f"[WriterRL] Already finished (step={state.step}, stopped_early={state.stopped_early})", flush=True)
        return state

    torch.manual_seed(cfg.seed + start_step)
    random.seed(cfg.seed + start_step)
    np.random.seed(cfg.seed + start_step)

    adapter = PairwiseOpenAIAdapter(
        checkpoint_id=cfg.judge_model,
        base_url=cfg.judge_base_url,
        model=cfg.judge_model,
        format_messages=format_fiction_messages,
        concurrency=cfg.judge_concurrency,
        temperature=cfg.judge_temperature,
    )

    if resume_lora is not None and not (resume_lora / "adapter_config.json").is_file():
        raise FileNotFoundError(f"Missing recovery checkpoint: {resume_lora}")
    model, tok = _load_resident_writer(cfg, resume_lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=0.0)
    if resume_lora is not None:
        optimizer.load_state_dict(torch.load(opt_state_path, map_location="cpu", weights_only=True))

    if reset_streaks and resume_lora is not None:
        for streak in reset_streaks:
            setattr(state, streak, 0)
        state.save(state_path)
    atomic_write_json(config_path, config)
    try:
        for step in range(start_step, cfg.num_steps):
            torch.manual_seed(cfg.seed + step)
            t0 = time.monotonic()
            step_dir = cfg.out_dir / f"step_{step:04d}"
            step_dir.mkdir(parents=True, exist_ok=True)

            p_start = step * cfg.prompts_per_step
            step_prompts = train_schedule[p_start : p_start + cfg.prompts_per_step]

            # --- Phase 1: Batched Rollout Generation ---
            t_gen0 = time.monotonic()
            FastLanguageModel.for_inference(model)
            rollouts: list[WriterRollout] = []
            for p_row in step_prompts:
                rollouts.extend(_generate_prompt_group(model, tok, p_row, cfg=cfg))
            gen_s = time.monotonic() - t_gen0

            # --- Phase 2: Layer-0 Veto + Remote Pairwise Tournament ---
            t_judge0 = time.monotonic()
            judge_stats = score_group_tournament(rollouts, adapter, trunc_penalty=cfg.trunc_penalty)
            judge_s = time.monotonic() - t_judge0

            # --- Phase 3: Dr. GRPO Update ---
            t_upd0 = time.monotonic()
            FastLanguageModel.for_training(model, use_gradient_checkpointing="unsloth")
            optimizer.zero_grad()

            active = [r for r in rollouts if r.completion_token_ids and (cfg.kl_beta > 0 or r.advantage != 0.0)]
            denom_batch = max(1, len(rollouts))
            norm_len = float(max(1, cfg.max_new_tokens))
            pg_losses: list[float] = []
            kl_vals: list[float] = []

            for r in active:
                max_comp = max(1, cfg.max_seq_len - len(r.prompt_token_ids))
                comp_ids = r.completion_token_ids[:max_comp]
                loss_mask = torch.ones(len(comp_ids), dtype=torch.float32, device=model.device)

                model.eval()
                with torch.inference_mode():
                    with model.disable_adapter():
                        logp_ref = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()
                    logp_old = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()

                model.train()
                logp_pi = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids)
                loss, pg_val, kl_val = compute_masked_dr_grpo_loss(
                    logp_pi,
                    logp_old,
                    logp_ref,
                    loss_mask,
                    r.advantage,
                    kl_beta=cfg.kl_beta,
                    clip_low=cfg.clip_low,
                    clip_high=cfg.clip_high,
                    norm_len=norm_len,
                    denom_batch=denom_batch,
                )
                if not math.isfinite(kl_val) or not math.isfinite(pg_val):
                    raise FloatingPointError(f"Nonfinite writer loss at step {step}")
                loss.backward()
                pg_losses.append(pg_val)
                kl_vals.append(kl_val)

            grad_norm = 0.0
            if active:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0, error_if_nonfinite=True).item())
                optimizer.step()
                optimizer.zero_grad()
            upd_s = time.monotonic() - t_upd0

            # --- Telemetry & Checkpointing ---
            words = [r.word_count for r in rollouts]
            rewards = [r.reward for r in rollouts]
            think_toks = [r.think_tokens for r in rollouts]
            prose_toks = [r.prose_tokens for r in rollouts]
            median_words = float(statistics.median(words)) if words else 0.0
            mean_words = float(np.mean(words)) if words else 0.0
            think_med = float(statistics.median(think_toks)) if think_toks else 0.0
            think_p90 = float(np.percentile(think_toks, 90)) if think_toks else 0.0
            prose_tok_med = float(statistics.median(prose_toks)) if prose_toks else 0.0
            unclosed_rate = sum(1 for r in rollouts if r.unclosed_think) / max(1, len(rollouts))
            empty_prose_rate = sum(1 for r in rollouts if not r.prose.strip()) / max(1, len(rollouts))
            trunc_rate = sum(1 for r in rollouts if not r.hit_eos) / max(1, len(rollouts))
            veto_rate = sum(1 for r in rollouts if not r.layer0_passed) / max(1, len(rollouts))
            mean_kl = float(np.mean(kl_vals)) if kl_vals else 0.0
            mean_pg = float(np.mean(pg_losses)) if pg_losses else 0.0
            mean_reward = float(np.mean(rewards)) if rewards else 0.0
            std_reward = float(np.std(rewards)) if len(rewards) >= 2 else 0.0
            diag_list = [surface_diagnostics(r.prose) for r in rollouts if r.prose]
            mean_dialogue = float(np.mean([d["dialogue_ratio"] for d in diag_list])) if diag_list else 0.0
            elapsed_s = time.monotonic() - t0

            step_summary: dict[str, Any] = {
                "step": step,
                "reward_mean": round(mean_reward, 4),
                "reward_std": round(std_reward, 4),
                "kl": round(mean_kl, 5),
                "pg_loss": round(mean_pg, 5),
                "grad_norm": round(grad_norm, 4),
                "median_words": round(median_words, 1),
                "mean_words": round(mean_words, 1),
                "think_tokens_median": round(think_med, 1),
                "think_tokens_p90": round(think_p90, 1),
                "prose_tokens_median": round(prose_tok_med, 1),
                "unclosed_think_rate": round(unclosed_rate, 4),
                "empty_prose_rate": round(empty_prose_rate, 4),
                "dialogue_ratio": round(mean_dialogue, 3),
                "trunc_rate": round(trunc_rate, 4),
                "layer0_veto_rate": round(veto_rate, 4),
                "judge_pairs": int(judge_stats["judge_pairs"]),
                "judge_valid_rate": round(judge_stats["judge_valid_rate"], 4),
                "judge_std_p": round(judge_stats["judge_std_p"], 4),
                "judge_sat_rate": round(judge_stats["judge_sat_rate"], 4),
                "judge_pos_bias": round(judge_stats["judge_pos_bias"], 4),
                "gen_s": round(gen_s, 1),
                "judge_s": round(judge_s, 1),
                "upd_s": round(upd_s, 1),
                "elapsed_s": round(elapsed_s, 1),
            }

            _write_jsonl(
                step_dir / "rollouts.jsonl",
                [
                    {
                        "step": step,
                        "prompt_id": r.prompt_id,
                        "task_type": r.task_type,
                        "genre": r.genre,
                        "sample_idx": r.sample_idx,
                        "word_count": r.word_count,
                        "comp_tokens": len(r.completion_token_ids),
                        "think_tokens": r.think_tokens,
                        "prose_tokens": r.prose_tokens,
                        "unclosed_think": r.unclosed_think,
                        "hit_eos": r.hit_eos,
                        "layer0_passed": r.layer0_passed,
                        "layer0_reasons": r.layer0_reasons,
                        "win_rate": round(r.win_rate, 4),
                        "reward": round(r.reward, 4),
                        "advantage": round(r.advantage, 4),
                        "prose": r.prose,
                    }
                    for r in rollouts
                ],
            )
            atomic_write_json(step_dir / "metrics.json", step_summary)
            # state.json commits the slot only after both files are complete.
            recovery = cfg.out_dir / f"recovery_{step % 2}"
            recovery.mkdir(exist_ok=True)
            model.save_pretrained(str(recovery))
            torch.save(optimizer.state_dict(), recovery / "optimizer.pt")

            # Save numbered checkpoint at save_every intervals (1-indexed step count: 10, 20, 30...)
            completed = step + 1
            if completed % cfg.save_every == 0 or completed == cfg.num_steps:
                ckpt_dir = cfg.out_dir / f"ckpt_step_{completed:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))

            should_stop, stop_reason = check_stop_rules(
                cfg,
                state,
                kl=mean_kl,
                median_words=median_words,
                veto_rate=veto_rate,
                judge_sat_rate=float(judge_stats["judge_sat_rate"]),
                trunc_rate=trunc_rate,
            )
            state.step = step
            state.history.append(step_summary)
            if should_stop:
                state.stopped_early = True
                state.stop_reason = stop_reason
                ckpt_dir = cfg.out_dir / f"ckpt_early_stop_step_{completed:04d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(ckpt_dir))
            state.save(state_path)
            _write_jsonl(metrics_jsonl, state.history)

            think_str = f" think={think_med:.0f}(p90={think_p90:.0f})" if cfg.enable_thinking else ""
            print(
                f"[step {completed:02d}/{cfg.num_steps}] "
                f"rew={mean_reward:.3f}±{std_reward:.3f} kl={mean_kl:.4f} gnorm={grad_norm:.3f} "
                f"med_w={median_words:.0f}{think_str} trunc={trunc_rate:.0%} veto={veto_rate:.0%} "
                f"j_stdP={judge_stats['judge_std_p']:.3f} j_sat={judge_stats['judge_sat_rate']:.0%} "
                f"({elapsed_s:.1f}s: gen={gen_s:.1f} j={judge_s:.1f} upd={upd_s:.1f})",
                flush=True,
            )

            if should_stop:
                print(f"[WriterRL] EARLY STOP triggered at step {completed}: {stop_reason}", flush=True)
                break
    finally:
        del optimizer, model, tok
        free_cuda()

    return state


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Local Dr. GRPO writer RL pilot against minibox pairwise judge.")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--rl-mix-path", type=Path, default=DEFAULT_RL_MIX_PATH)
    parser.add_argument("--writer-model", type=str, default=DEFAULT_WRITER_MODEL)
    parser.add_argument("--judge-base-url", type=str, default=DEFAULT_JUDGE_BASE_URL)
    parser.add_argument("--judge-model", type=str, default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--judge-temperature", type=float, default=DEFAULT_JUDGE_TEMPERATURE)
    parser.add_argument("--num-steps", type=int, default=30)
    parser.add_argument("--prompts-per-step", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--save-every", type=int, default=10)
    parser.add_argument("--val-size", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--max-new-tokens", type=int, default=1536)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-kl-stop", type=float, default=0.10)
    parser.add_argument("--min-words-ratio-stop", type=float, default=0.70)
    parser.add_argument("--max-words-ratio-stop", type=float, default=2.00)
    parser.add_argument("--max-jsat-stop", type=float, default=1.00)
    parser.add_argument("--max-trunc-stop", type=float, default=1.00)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    temp, top_p = (0.6, 0.95) if args.enable_thinking else (0.7, 0.8)
    max_seq_len = args.max_seq_len if args.max_seq_len is not None else max(4096, args.max_new_tokens + 1024)
    cfg = WriterRLConfig(
        out_dir=args.out_dir,
        rl_mix_path=args.rl_mix_path,
        writer_model=args.writer_model,
        judge_base_url=args.judge_base_url,
        judge_model=args.judge_model,
        judge_temperature=args.judge_temperature,
        num_steps=args.num_steps,
        prompts_per_step=args.prompts_per_step,
        group_size=args.group_size,
        save_every=args.save_every,
        val_size=args.val_size,
        lr=args.lr,
        kl_beta=args.kl_beta,
        max_seq_len=max_seq_len,
        max_new_tokens=args.max_new_tokens,
        max_kl_stop=args.max_kl_stop,
        min_words_ratio_stop=args.min_words_ratio_stop,
        max_words_ratio_stop=args.max_words_ratio_stop,
        max_jsat_stop=args.max_jsat_stop,
        max_trunc_stop=args.max_trunc_stop,
        enable_thinking=args.enable_thinking,
        temperature=temp,
        top_p=top_p,
        top_k=20,
        seed=args.seed,
    )
    run_writer_rl(cfg)


if __name__ == "__main__":
    main()
