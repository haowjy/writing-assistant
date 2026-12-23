"""Paired Writer + Judge RAL co-training loop (Phases A-D, gated judge, Dr. GRPO, Polyak EMA)."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from writing_assistant.judges.pairwise.scoring import (
    encode_verdict_prompt,
    forward_verdict_logits,
    resolve_ab_token_ids,
    score_pairs_with_loaded_model,
    sigmoid,
)
from writing_assistant.priming.judge.prompts import format_fiction_messages
from writing_assistant.priming.ral.rollout import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_WRITER_MODEL,
    DESCRIPTIONS_PATH,
    VOCAB_PATH,
    HumanReferencePool,
    RolloutRecord,
    Track1GlossSampler,
    atomic_write_json,
    atomic_write_text,
    free_cuda,
    generate_two_stage_rollout,
    load_judge_4bit,
    load_train_fiction_prompts,
    load_writer_4bit,
    surface_diagnostics,
    validate_rollout,
)

JudgeUpdateMode = Literal["frozen_ema", "online_gated"]


@dataclass
class RALConfig:
    out_dir: Path
    judge_init_lora: Path
    human_pool_path: Path | None = None
    train_prompts_path: Path | None = None
    writer_model: str = DEFAULT_WRITER_MODEL
    judge_model: str = DEFAULT_JUDGE_MODEL
    judge_temperature: float = 1.0
    # Training horizon & batching
    num_steps: int = 20
    prompts_per_step: int = 8
    group_size: int = 4
    # Writer two-stage generation & Dr. GRPO
    writer_max_seq_len: int = 4096
    thinking_budget: int = 768
    max_prose_tokens: int = 1024
    temperature: float = 1.0
    top_p: float = 0.95
    writer_lora_r: int = 16
    writer_lora_alpha: int = 32
    writer_lr: float = 5e-6
    kl_beta: float = 0.02
    clip_low: float = 0.20
    clip_high: float = 0.28
    # Judge & RAL stabilization
    judge_max_seq_len: int = 4096
    judge_lr: float = 1e-5
    judge_batch_size: int = 2
    judge_grad_accum: int = 8
    within_group_weight: float = 0.0
    polyak_tau: float = 0.05
    judge_update_mode: JudgeUpdateMode = "online_gated"
    gate_threshold: float = 0.75
    gate_ema_decay: float = 0.95
    gate_warmup_steps: int = 2
    gate_max_skip_streak: int = 5
    gate_prob_low: float = 0.15
    gate_prob_high: float = 0.85
    gate_sat_prob: float = 0.90
    replay_capacity: int = 2048
    replay_sample_size: int = 32
    # Format/length guards & matching
    min_words: int = 120
    length_match_tol: float = 0.20
    # Track 1 gloss priming
    descriptions_path: Path = DESCRIPTIONS_PATH
    vocab_path: Path = VOCAB_PATH
    # Before/after eval
    eval_prompts: int = 20
    eval_samples_per_prompt: int = 2
    run_eval: bool = True
    seed: int = 0

    @property
    def max_new_tokens(self) -> int:
        return self.thinking_budget + self.max_prose_tokens


@dataclass
class RALState:
    step: int = -1
    acc_ema: float | None = None
    skip_streak: int = 0
    judge_updates: int = 0
    total_valid_rollouts: int = 0
    total_malformed_rollouts: int = 0
    active_learner_lora: str = ""
    active_ema_lora: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        atomic_write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> RALState:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(**raw)


@dataclass
class ReplayItem:
    prompt_id: str
    prompt: str
    prose: str
    human_ref: str
    step: int
    word_count: int


# ---------------------------------------------------------------------------
# Pure Core Math (CPU-testable)
# ---------------------------------------------------------------------------


def compute_dr_grpo_advantages(
    rewards: Sequence[float],
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Compute Dr. GRPO group advantages: `A_i = r_i - mean(r_group)` (no std division)."""
    n = len(rewards)
    if n == 0:
        return []
    if valid_mask is not None and len(valid_mask) != n:
        raise ValueError(f"rewards ({n}) and valid_mask ({len(valid_mask)}) length mismatch")
    eff = [float(rewards[i]) if (valid_mask is None or valid_mask[i]) else 0.0 for i in range(n)]
    mean_r = sum(eff) / n
    return [r - mean_r for r in eff]


def compute_masked_dr_grpo_loss(
    logp_pi: Any,
    logp_old: Any,
    logp_ref: Any,
    token_loss_mask: Any,
    advantage: float,
    *,
    kl_beta: float,
    clip_low: float,
    clip_high: float,
    norm_len: float,
    denom_batch: int = 1,
) -> tuple[Any, float, float]:
    """Compute Dr. GRPO PG + Schulman KL loss masked by `token_loss_mask`.

    Tokens with `token_loss_mask == 0` (such as forced `</think>` control tokens) contribute
    exact `0.0` to both PG loss, KL penalty, and gradients.
    """
    import torch

    mask = token_loss_mask.to(device=logp_pi.device, dtype=torch.float32)
    ratio = torch.exp(logp_pi - logp_old)
    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    adv = torch.tensor(advantage, dtype=torch.float32, device=logp_pi.device)
    pg_token = -torch.minimum(ratio * adv, clipped * adv) * mask

    log_ratio_ref = logp_ref - logp_pi
    kl_token = (torch.exp(log_ratio_ref) - log_ratio_ref - 1.0) * mask

    denom_norm = float(max(1.0, norm_len))
    loss = (pg_token.sum() + kl_beta * kl_token.sum()) / (denom_norm * max(1, denom_batch))
    active_tokens = max(1.0, float(mask.sum().item()))
    return loss, float((pg_token.sum() / denom_norm).item()), float((kl_token.sum() / active_tokens).item())


def effective_polyak_tau(tau: float, skipped_steps: int = 0) -> float:
    """Fold `skipped_steps` gated skips into Polyak step size: `1 - (1 - tau) ** (k + 1)`."""
    if not (0.0 < tau <= 1.0):
        raise ValueError(f"polyak tau must be in (0, 1], got {tau}")
    if skipped_steps < 0:
        raise ValueError(f"skipped_steps must be >= 0, got {skipped_steps}")
    return 1.0 - (1.0 - tau) ** (skipped_steps + 1)


def polyak_blend_state_dicts(
    ema_state: dict[str, Any],
    learner_state: dict[str, Any],
    tau: float,
    *,
    skipped_steps: int = 0,
) -> dict[str, Any]:
    """Blend `learner_state` into `ema_state` via Polyak EMA in float32, preserving original dtype."""
    alpha = effective_polyak_tau(tau, skipped_steps=skipped_steps)
    blended: dict[str, Any] = {}
    for k, ema_val in ema_state.items():
        if k not in learner_state:
            raise KeyError(f"key {k!r} missing from learner_state")
        learn_val = learner_state[k]
        if hasattr(ema_val, "detach") and hasattr(ema_val, "is_floating_point"):
            if ema_val.is_floating_point():
                res = (1.0 - alpha) * ema_val.detach().float() + alpha * learn_val.detach().float()
                blended[k] = res.to(dtype=ema_val.dtype)
            else:
                blended[k] = learn_val.detach().clone()
        else:
            ema_arr = np.asarray(ema_val, dtype=np.float64)
            learn_arr = np.asarray(learn_val, dtype=np.float64)
            blended[k] = ((1.0 - alpha) * ema_arr + alpha * learn_arr).astype(np.asarray(ema_val).dtype)
    return blended


def blend_lora_checkpoints(
    ema_dir: Path,
    learner_dir: Path,
    out_dir: Path,
    tau: float,
    *,
    skipped_steps: int = 0,
) -> float:
    """CPU-side Polyak EMA blend of two PEFT LoRA checkpoint directories (zero GPU VRAM)."""
    import safetensors.torch as st

    ema_sf = ema_dir / "adapter_model.safetensors"
    learner_sf = learner_dir / "adapter_model.safetensors"
    if not ema_sf.exists() or not learner_sf.exists():
        raise FileNotFoundError(f"Expected adapter_model.safetensors in {ema_dir} and {learner_dir}")

    ema_sd = st.load_file(str(ema_sf), device="cpu")
    learner_sd = st.load_file(str(learner_sf), device="cpu")
    alpha = effective_polyak_tau(tau, skipped_steps=skipped_steps)
    blended = polyak_blend_state_dicts(ema_sd, learner_sd, tau, skipped_steps=skipped_steps)

    tmp_dir = out_dir.parent / f".{out_dir.name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for item in learner_dir.iterdir():
        if item.name != "adapter_model.safetensors" and item.is_file():
            shutil.copy2(item, tmp_dir / item.name)
    st.save_file(blended, str(tmp_dir / "adapter_model.safetensors"))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.replace(out_dir)
    return alpha


class JudgeUpdateGate:
    """Calibrated-margin judge update gate with explicit `frozen_ema` vs `online_gated` mode.

    When the learner judge is already saturated (`mean_p_ref >= sat_prob`), neither `warmup`
    nor `max_skip_streak` forces an update that would over-sharpen margins further.
    """

    def __init__(
        self,
        *,
        mode: JudgeUpdateMode = "online_gated",
        threshold: float = 0.75,
        ema_decay: float = 0.95,
        warmup_steps: int = 2,
        max_skip_streak: int = 5,
        prob_low: float = 0.15,
        prob_high: float = 0.85,
        sat_prob: float = 0.90,
        acc_ema: float | None = None,
        skip_streak: int = 0,
    ) -> None:
        self.mode: JudgeUpdateMode = mode
        self.threshold = threshold
        self.ema_decay = ema_decay
        self.warmup_steps = warmup_steps
        self.max_skip_streak = max_skip_streak
        self.prob_low = prob_low
        self.prob_high = prob_high
        self.sat_prob = sat_prob
        self.acc_ema = acc_ema
        self.skip_streak = skip_streak

    def step_decision(
        self,
        step: int,
        current_batch_acc: float | None,
        *,
        current_batch_mean_p_ref: float | None = None,
    ) -> tuple[bool, str, int]:
        """Decide whether to update the learner judge this step.

        Returns `(should_update, reason, skipped_before_update)`.
        """
        if self.mode == "frozen_ema":
            self.skip_streak += 1
            return False, "frozen_ema", 0

        if current_batch_acc is None:
            self.skip_streak += 1
            return False, "no_valid_rollouts", 0

        if self.acc_ema is None:
            self.acc_ema = float(current_batch_acc)
        else:
            self.acc_ema = self.ema_decay * self.acc_ema + (1.0 - self.ema_decay) * float(current_batch_acc)

        # Never force warmup or streak updates when the learner is already saturated.
        if current_batch_mean_p_ref is not None and current_batch_mean_p_ref >= self.sat_prob:
            self.skip_streak += 1
            return False, "saturated_skip", 0

        in_margin_band = (
            current_batch_mean_p_ref is not None
            and self.prob_low <= current_batch_mean_p_ref <= self.prob_high
        )

        if step < self.warmup_steps:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "warmup", skipped

        if self.acc_ema < self.threshold:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "below_threshold", skipped

        if in_margin_band:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "within_margin_band", skipped

        if self.skip_streak >= self.max_skip_streak:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "max_skip_streak", skipped

        self.skip_streak += 1
        return False, "gated_skip", 0


class ReplayBuffer:
    """Sliding-window replay buffer of past valid generator rollouts (JSONL-persisted)."""

    def __init__(self, capacity: int = 2048) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be > 0, got {capacity}")
        self.capacity = capacity
        self._items: deque[ReplayItem] = deque(maxlen=capacity)

    def __len__(self) -> int:
        return len(self._items)

    def append(self, item: ReplayItem) -> None:
        self._items.append(item)

    def extend(self, items: Sequence[ReplayItem]) -> None:
        self._items.extend(items)

    def sample(self, n: int, rng: random.Random) -> list[ReplayItem]:
        if n <= 0 or not self._items:
            return []
        return rng.sample(list(self._items), min(n, len(self._items)))

    def save(self, path: Path) -> None:
        lines = [json.dumps(asdict(it), ensure_ascii=False) for it in self._items]
        atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")

    @classmethod
    def load(cls, path: Path, *, capacity: int = 2048) -> ReplayBuffer:
        buf = cls(capacity=capacity)
        if not path.exists():
            return buf
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                buf.append(ReplayItem(**json.loads(line)))
        return buf


# ---------------------------------------------------------------------------
# RAL Phases A, B, C, D
# ---------------------------------------------------------------------------


def _phase_a_generate_rollouts(
    cfg: RALConfig,
    step: int,
    step_prompts: list[dict[str, str]],
    writer_lora_dir: Path | None,
    gloss_sampler: Track1GlossSampler,
) -> list[RolloutRecord]:
    model, tok = load_writer_4bit(
        cfg.writer_model,
        max_seq_len=cfg.writer_max_seq_len,
        lora_dir=writer_lora_dir,
        for_training=False,
        lora_r=cfg.writer_lora_r,
        lora_alpha=cfg.writer_lora_alpha,
        seed=cfg.seed,
    )
    records: list[RolloutRecord] = []
    try:
        for p in step_prompts:
            for s_idx in range(cfg.group_size):
                sample_uid = step * cfg.group_size + s_idx
                primed_prompt, ideas = gloss_sampler.build_primed_prompt(
                    p["text"], prompt_id=p["row_id"], sample_idx=sample_uid, seed=cfg.seed
                )
                chat_str = tok.apply_chat_template(
                    [{"role": "user", "content": primed_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                max_prompt_len = max(256, cfg.writer_max_seq_len - cfg.max_new_tokens)
                prompt_ids = tok.encode(chat_str, add_special_tokens=False)[:max_prompt_len]
                think_ids, prose_ids, comp_ids, loss_mask = generate_two_stage_rollout(
                    model,
                    tok,
                    prompt_ids,
                    thinking_budget=cfg.thinking_budget,
                    max_prose_tokens=cfg.max_prose_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                )
                raw_text = tok.decode(comp_ids, skip_special_tokens=True)
                is_valid, prose, reason = validate_rollout(raw_text, min_words=cfg.min_words)
                records.append(
                    RolloutRecord(
                        prompt_id=p["row_id"],
                        prompt=p["text"],
                        primed_prompt=primed_prompt,
                        sample_idx=s_idx,
                        ideas=ideas,
                        raw_text=raw_text,
                        prose=prose,
                        is_valid=is_valid,
                        invalid_reason=reason,
                        prompt_token_ids=prompt_ids,
                        think_token_ids=think_ids,
                        prose_token_ids=prose_ids,
                        completion_token_ids=comp_ids,
                        token_loss_mask=loss_mask,
                    )
                )
    finally:
        del model, tok
        free_cuda()
    return records


def _phase_bc_score_and_update_judge(
    cfg: RALConfig,
    step: int,
    rollouts: list[RolloutRecord],
    human_pool: HumanReferencePool,
    replay_buffer: ReplayBuffer,
    gate: JudgeUpdateGate,
    ema_lora_dir: Path,
    learner_lora_dir: Path,
    step_dir: Path,
) -> tuple[dict[str, Any], Path, Path]:
    """Phase B (EMA scoring) + Phase C (gated learner update + Polyak EMA) via `judges/pairwise/`."""
    import torch

    rng = random.Random(cfg.seed + step * 997 + 17)
    model, tok = load_judge_4bit(
        cfg.judge_model,
        max_seq_len=cfg.judge_max_seq_len,
        adapter_dir=ema_lora_dir,
        adapter_name="ema",
        is_trainable=False,
    )
    id_a, id_b = resolve_ab_token_ids(tok)
    next_learner_dir = learner_lora_dir
    next_ema_dir = ema_lora_dir

    try:
        model.set_adapter("ema")
        model.eval()

        valid_rollouts = [r for r in rollouts if r.is_valid]
        for r in rollouts:
            if not r.is_valid:
                r.reward = 0.0
                continue
            diag = surface_diagnostics(r.prose)
            r.human_ref = human_pool.sample_matched(
                int(diag["word_count"]),
                target_dialogue_ratio=diag["dialogue_ratio"],
                tol=cfg.length_match_tol,
                rng=rng,
            )

        ema_pairs = [
            {"pair_id": f"r{i}", "chosen": r.prose, "rejected": r.human_ref, "context": r.prompt, "kind": "prose"}
            for i, r in enumerate(valid_rollouts)
        ]
        if ema_pairs:
            ema_scored = score_pairs_with_loaded_model(
                model,
                tok,
                ema_pairs,
                format_messages=format_fiction_messages,
                max_seq_length=cfg.judge_max_seq_len,
                batch_size=cfg.judge_batch_size,
                temperature=cfg.judge_temperature,
            )
            for r, sc in zip(valid_rollouts, ema_scored, strict=True):
                r.delta_ab_ema = float(sc["delta_ab"])
                r.p_win_human = float(sc["p_a"])
                r.reward = r.p_win_human

        if cfg.within_group_weight > 0.0:
            by_prompt: dict[str, list[RolloutRecord]] = {}
            for r in valid_rollouts:
                by_prompt.setdefault(r.prompt_id, []).append(r)
            w = float(cfg.within_group_weight)
            wg_pairs: list[dict[str, Any]] = []
            wg_refs: list[tuple[list[RolloutRecord], int, int]] = []
            for grp in by_prompt.values():
                if len(grp) < 2:
                    for r in grp:
                        r.p_win_group = 0.5
                    continue
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        wg_pairs.append(
                            {
                                "pair_id": f"wg{len(wg_pairs)}",
                                "chosen": grp[i].prose,
                                "rejected": grp[j].prose,
                                "context": grp[i].prompt,
                                "kind": "prose",
                            }
                        )
                        wg_refs.append((grp, i, j))
            if wg_pairs:
                wg_scored = score_pairs_with_loaded_model(
                    model,
                    tok,
                    wg_pairs,
                    format_messages=format_fiction_messages,
                    max_seq_length=cfg.judge_max_seq_len,
                    batch_size=cfg.judge_batch_size,
                    temperature=cfg.judge_temperature,
                )
                wins_map: dict[int, list[float]] = {id(grp): [0.0] * len(grp) for grp in by_prompt.values()}
                for (grp, i, j), sc in zip(wg_refs, wg_scored, strict=True):
                    wins_map[id(grp)][i] += float(sc["p_a"])
                    wins_map[id(grp)][j] += 1.0 - float(sc["p_a"])
                for grp in by_prompt.values():
                    if len(grp) >= 2:
                        denom = len(grp) - 1
                        for i, r in enumerate(grp):
                            r.p_win_group = wins_map[id(grp)][i] / denom
                            r.reward = (1.0 - w) * r.p_win_human + w * r.p_win_group

        # ---- Phase C: Learner evaluation & gated update ----
        current_batch_acc: float | None = None
        current_batch_mean_p_ref: float | None = None
        if cfg.judge_update_mode == "online_gated" and valid_rollouts:
            model.load_adapter(str(learner_lora_dir), adapter_name="learner", is_trainable=True)
            model.set_adapter("learner")
            if hasattr(model, "delete_adapter"):
                try:
                    model.delete_adapter("ema")
                except Exception:
                    pass
            model.eval()
            learner_scored = score_pairs_with_loaded_model(
                model,
                tok,
                ema_pairs,
                format_messages=format_fiction_messages,
                max_seq_length=cfg.judge_max_seq_len,
                batch_size=cfg.judge_batch_size,
                temperature=cfg.judge_temperature,
            )
            correct = sum(1 for sc in learner_scored if float(sc["delta_ab"]) < 0.0)
            current_batch_acc = correct / len(valid_rollouts)
            t = max(float(cfg.judge_temperature), 1e-4)
            current_batch_mean_p_ref = float(np.mean([sigmoid(-float(sc["delta_ab"]) / t) for sc in learner_scored]))

        should_update, gate_reason, skipped_before = gate.step_decision(
            step, current_batch_acc, current_batch_mean_p_ref=current_batch_mean_p_ref
        )

        judge_loss_mean = 0.0
        polyak_alpha = 0.0

        if should_update:
            from writing_assistant.judges.pairwise.train_verdict import compute_verdict_loss

            replay_items = replay_buffer.sample(cfg.replay_sample_size, rng)
            train_examples: list[tuple[dict[str, Any], Literal["fwd", "rev"], int]] = []
            for r in valid_rollouts:
                pair = {"chosen": r.human_ref, "rejected": r.prose, "context": r.prompt, "kind": "prose"}
                train_examples.append((pair, "fwd", 0))
                train_examples.append((pair, "rev", 1))
            for it in replay_items:
                pair = {"chosen": it.human_ref, "rejected": it.prose, "context": it.prompt, "kind": "prose"}
                train_examples.append((pair, "fwd", 0))
                train_examples.append((pair, "rev", 1))
            rng.shuffle(train_examples)

            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.train()
            for name, param in model.named_parameters():
                param.requires_grad = ("lora_" in name) and ("learner" in name)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=cfg.judge_lr, weight_decay=0.01)
            optimizer.zero_grad()

            losses: list[float] = []
            accum = max(1, cfg.judge_grad_accum)
            for idx, (pair, order, label) in enumerate(train_examples):
                ids = encode_verdict_prompt(
                    tok, pair, order, format_messages=format_fiction_messages, max_seq_length=cfg.judge_max_seq_len
                )
                input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
                vpos = torch.tensor([len(ids) - 1], dtype=torch.long, device=model.device)
                vlabel = torch.tensor([label], dtype=torch.long, device=model.device)
                vlogits = forward_verdict_logits(model, input_ids, verdict_pos=vpos)
                loss = compute_verdict_loss(vlogits, vpos, vlabel, token_id_a=id_a, token_id_b=id_b, loss_mode="ce2")
                group_size = min(accum, len(train_examples) - (idx // accum) * accum)
                (loss / group_size).backward()
                losses.append(float(loss.item()))
                if (idx + 1) % accum == 0 or (idx + 1) == len(train_examples):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            judge_loss_mean = float(np.mean(losses)) if losses else 0.0
            new_learner_dir = step_dir / "judge_learner_lora"
            new_ema_dir = step_dir / "judge_ema_lora"
            if new_learner_dir.exists():
                shutil.rmtree(new_learner_dir)
            model.save_pretrained(str(new_learner_dir), selected_adapters=["learner"])
            nested = new_learner_dir / "learner"
            if nested.is_dir():
                for f in nested.iterdir():
                    shutil.move(str(f), str(new_learner_dir / f.name))
                nested.rmdir()

            polyak_alpha = blend_lora_checkpoints(
                ema_lora_dir, new_learner_dir, new_ema_dir, cfg.polyak_tau, skipped_steps=skipped_before
            )
            next_learner_dir = new_learner_dir
            next_ema_dir = new_ema_dir

        for r in valid_rollouts:
            replay_buffer.append(
                ReplayItem(
                    prompt_id=r.prompt_id,
                    prompt=r.prompt,
                    prose=r.prose,
                    human_ref=r.human_ref,
                    step=step,
                    word_count=len(r.prose.split()),
                )
            )
        replay_buffer.save(step_dir / "replay_buffer.jsonl")

        judge_metrics = {
            "valid_rollouts": len(valid_rollouts),
            "malformed_rollouts": len(rollouts) - len(valid_rollouts),
            "mean_reward_valid": float(np.mean([r.reward for r in valid_rollouts])) if valid_rollouts else 0.0,
            "mean_reward_all": float(np.mean([r.reward for r in rollouts])) if rollouts else 0.0,
            "learner_current_acc": current_batch_acc,
            "learner_mean_p_ref": current_batch_mean_p_ref,
            "acc_ema": float(gate.acc_ema) if gate.acc_ema is not None else 0.0,
            "gate_updated": should_update,
            "gate_reason": gate_reason,
            "skip_streak": int(gate.skip_streak),
            "judge_loss": float(judge_loss_mean),
            "polyak_alpha": float(polyak_alpha),
            "replay_size": len(replay_buffer),
        }
    finally:
        del model, tok
        free_cuda()

    return judge_metrics, next_learner_dir, next_ema_dir


def _completion_token_logprobs(model: Any, prompt_ids: list[int], comp_ids: list[int]) -> Any:
    import torch
    import torch.nn.functional as F

    full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=model.device)
    start = len(prompt_ids) - 1
    end = start + len(comp_ids)
    targets = torch.tensor(comp_ids, dtype=torch.long, device=model.device)

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        hidden = base.model(input_ids=full_ids, use_cache=False).last_hidden_state[0, start:end, :]
        chunks = [
            -F.cross_entropy(base.lm_head(hidden[i : i + 128]).float(), targets[i : i + 128], reduction="none")
            for i in range(0, hidden.shape[0], 128)
        ]
        return torch.cat(chunks, dim=0)

    logits = model(input_ids=full_ids).logits[0, start:end, :]
    return F.log_softmax(logits.float(), dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _phase_d_writer_dr_grpo_update(
    cfg: RALConfig,
    rollouts: list[RolloutRecord],
    writer_lora_dir: Path | None,
    out_writer_lora_dir: Path,
) -> dict[str, float]:
    import torch

    by_prompt: dict[str, list[RolloutRecord]] = {}
    for r in rollouts:
        by_prompt.setdefault(r.prompt_id, []).append(r)
    for grp in by_prompt.values():
        advs = compute_dr_grpo_advantages([r.reward for r in grp], [r.is_valid for r in grp])
        for r, a in zip(grp, advs, strict=True):
            r.advantage = a

    model, tok = load_writer_4bit(
        cfg.writer_model,
        max_seq_len=cfg.writer_max_seq_len,
        lora_dir=writer_lora_dir,
        for_training=True,
        lora_r=cfg.writer_lora_r,
        lora_alpha=cfg.writer_lora_alpha,
        seed=cfg.seed,
    )
    pg_losses: list[float] = []
    kl_vals: list[float] = []

    try:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg.writer_lr, weight_decay=0.0)
        optimizer.zero_grad()

        active = [r for r in rollouts if r.completion_token_ids and (cfg.kl_beta or r.advantage)]
        denom_batch = max(1, len(rollouts))
        norm_len = float(max(1, cfg.max_new_tokens))

        for r in active:
            max_comp = max(1, cfg.writer_max_seq_len - len(r.prompt_token_ids))
            comp_ids = r.completion_token_ids[:max_comp]
            raw_mask = r.token_loss_mask[:max_comp] if r.token_loss_mask else [1] * len(comp_ids)
            loss_mask = torch.tensor(raw_mask, dtype=torch.float32, device=model.device)

            model.eval()
            with torch.inference_mode():
                with model.disable_adapter():
                    logp_ref = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()
                logp_old = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()

            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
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
            loss.backward()
            pg_losses.append(pg_val)
            kl_vals.append(kl_val)

        if active:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()

        out_writer_lora_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_writer_lora_dir))
    finally:
        del model, tok
        free_cuda()

    return {
        "writer_active_rollouts": float(len(pg_losses)),
        "writer_pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "writer_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
    }


def find_latest_completed_step(out_dir: Path) -> int:
    best = -1
    if not out_dir.exists():
        return best
    for d in out_dir.glob("step_*"):
        if d.is_dir() and (d / "state.json").exists():
            try:
                best = max(best, int(d.name.split("_", 1)[1]))
            except ValueError:
                continue
    return best


def run_ral_pilot(cfg: RALConfig) -> RALState:
    """Run (or resume) the paired Writer + Judge RAL pilot on local RTX 3090."""
    from writing_assistant.priming.ral.eval_before_after import run_before_after_eval

    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.judge_init_lora.exists():
        raise FileNotFoundError(f"Cold-start judge LoRA not found: {cfg.judge_init_lora}")
    if cfg.human_pool_path is None or not cfg.human_pool_path.exists():
        raise FileNotFoundError(f"Human reference pool JSONL required, got: {cfg.human_pool_path}")

    gloss_sampler = Track1GlossSampler.from_files(cfg.descriptions_path, cfg.vocab_path)
    human_pool = HumanReferencePool.from_jsonl(cfg.human_pool_path, min_words=max(80, cfg.min_words - 20))
    train_schedule = load_train_fiction_prompts(
        cfg.out_dir, needed=cfg.num_steps * cfg.prompts_per_step, seed=cfg.seed, train_prompts_path=cfg.train_prompts_path
    )

    last_step = find_latest_completed_step(cfg.out_dir)
    if last_step >= 0:
        last_dir = cfg.out_dir / f"step_{last_step:04d}"
        state = RALState.load(last_dir / "state.json")
        replay_buffer = ReplayBuffer.load(last_dir / "replay_buffer.jsonl", capacity=cfg.replay_capacity)
        writer_lora_dir: Path | None = last_dir / "writer_lora"
        learner_lora_dir = Path(state.active_learner_lora) if state.active_learner_lora else (last_dir / "judge_learner_lora")
        ema_lora_dir = Path(state.active_ema_lora) if state.active_ema_lora else (last_dir / "judge_ema_lora")
        start_step = last_step + 1
        print(f"[RAL] Resuming from step {last_step} -> starting step {start_step}", flush=True)
    else:
        state = RALState()
        replay_buffer = ReplayBuffer(capacity=cfg.replay_capacity)
        writer_lora_dir = None
        init_dir = cfg.out_dir / "init"
        learner_lora_dir = init_dir / "judge_learner_lora"
        ema_lora_dir = init_dir / "judge_ema_lora"
        shutil.copytree(cfg.judge_init_lora, learner_lora_dir, dirs_exist_ok=True)
        shutil.copytree(cfg.judge_init_lora, ema_lora_dir, dirs_exist_ok=True)
        start_step = 0
        print(f"[RAL] Starting fresh pilot for {cfg.num_steps} steps in {cfg.out_dir}", flush=True)

    gate = JudgeUpdateGate(
        mode=cfg.judge_update_mode,
        threshold=cfg.gate_threshold,
        ema_decay=cfg.gate_ema_decay,
        warmup_steps=cfg.gate_warmup_steps,
        max_skip_streak=cfg.gate_max_skip_streak,
        prob_low=cfg.gate_prob_low,
        prob_high=cfg.gate_prob_high,
        sat_prob=cfg.gate_sat_prob,
        acc_ema=state.acc_ema,
        skip_streak=state.skip_streak,
    )

    for step in range(start_step, cfg.num_steps):
        t0 = time.monotonic()
        step_dir = cfg.out_dir / f"step_{step:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        p_start = step * cfg.prompts_per_step
        step_prompts = train_schedule[p_start : p_start + cfg.prompts_per_step]

        rollouts = _phase_a_generate_rollouts(cfg, step, step_prompts, writer_lora_dir, gloss_sampler)
        judge_metrics, learner_lora_dir, ema_lora_dir = _phase_bc_score_and_update_judge(
            cfg=cfg,
            step=step,
            rollouts=rollouts,
            human_pool=human_pool,
            replay_buffer=replay_buffer,
            gate=gate,
            ema_lora_dir=ema_lora_dir,
            learner_lora_dir=learner_lora_dir,
            step_dir=step_dir,
        )
        new_writer_lora_dir = step_dir / "writer_lora"
        writer_metrics = _phase_d_writer_dr_grpo_update(
            cfg=cfg, rollouts=rollouts, writer_lora_dir=writer_lora_dir, out_writer_lora_dir=new_writer_lora_dir
        )

        rollout_lines = [
            json.dumps(
                {
                    "prompt_id": r.prompt_id,
                    "sample_idx": r.sample_idx,
                    "ideas": r.ideas,
                    "is_valid": r.is_valid,
                    "invalid_reason": r.invalid_reason,
                    "reward": r.reward,
                    "advantage": r.advantage,
                    "delta_ab_ema": r.delta_ab_ema,
                    "word_count": len(r.prose.split()),
                    "think_tokens": len(r.think_token_ids),
                    "prose_tokens": len(r.prose_token_ids),
                    "masked_tokens": sum(1 for m in r.token_loss_mask if m == 0),
                    "prose": r.prose,
                },
                ensure_ascii=False,
            )
            for r in rollouts
        ]
        atomic_write_text(step_dir / "rollouts.jsonl", "\n".join(rollout_lines) + "\n")

        step_summary = {"step": step, "elapsed_s": round(time.monotonic() - t0, 2), **judge_metrics, **writer_metrics}
        atomic_write_json(step_dir / "metrics.json", step_summary)

        state.step = step
        state.acc_ema = gate.acc_ema
        state.skip_streak = gate.skip_streak
        if judge_metrics["gate_updated"]:
            state.judge_updates += 1
        state.total_valid_rollouts += int(judge_metrics["valid_rollouts"])
        state.total_malformed_rollouts += int(judge_metrics["malformed_rollouts"])
        state.active_learner_lora = str(learner_lora_dir)
        state.active_ema_lora = str(ema_lora_dir)
        state.history.append(step_summary)
        state.save(step_dir / "state.json")

        writer_lora_dir = new_writer_lora_dir
        print(
            f"[RAL step {step:04d}] valid={judge_metrics['valid_rollouts']}/{len(rollouts)} "
            f"reward={judge_metrics['mean_reward_valid']:.3f} "
            f"judge_acc={judge_metrics['learner_current_acc']} "
            f"p_ref={judge_metrics['learner_mean_p_ref']} "
            f"gate={judge_metrics['gate_reason']} "
            f"kl={writer_metrics['writer_kl']:.4f} ({step_summary['elapsed_s']:.1f}s)",
            flush=True,
        )

    if cfg.run_eval and writer_lora_dir is not None:
        run_before_after_eval(cfg, final_writer_lora=writer_lora_dir)

    return state
