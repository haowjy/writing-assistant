"""Paired Writer (Qwen3-8B) + Judge (Qwen3-14B) RAL pilot for RTX 3090 (24 GB VRAM).

Architecture follows Edison RAL (`arXiv:2610.38851`, §3 & Appendix C.5):
- Separate Writer LoRA (`Qwen/Qwen3-8B`) and Judge LoRA (`Qwen/Qwen3-14B`), never shared weights.
- Two Judge LoRA weight states on disk/CPU:
    * `learner` (phi): trained by exact 2-class cross-entropy on `[id("A"), id("B")]` in
      symmetric `(Ref, Gen)` + `(Gen, Ref)` orders on current-policy rollouts + replay buffer.
    * `ema` (phi_bar): Polyak shadow copy updated via `phi_bar <- (1 - alpha) * phi_bar + alpha * phi`
      where `alpha = 1 - (1 - tau) ** (skipped_steps + 1)`. All writer rewards come ONLY from `ema`.
- Alternating-phase GPU execution (one model loaded at a time, CUDA cache cleared between phases):
    * Phase A: Writer rollouts with Track 1 gloss priming (1–2 uniform TV Tropes ideas + 1-line gloss).
    * Phase B: EMA Judge scoring (swap-debiased pairwise vs length/register-matched human ref,
      optional within-group pairwise) + format/length guard (malformed rollouts get reward 0.0 and
      are excluded from judge training).
    * Phase C: Gated learner Judge update (accuracy EMA computed on current-policy rollouts only,
      excluding replay) + Polyak EMA blend + replay buffer append.
    * Phase D: Writer Dr. GRPO update (`A_i = r_i - mean(r_group)`, no std division, fixed
      `max_new_tokens` denominator, KL penalty against frozen base via `disable_adapter()`).
- Resumable step checkpoints (`step_XXXX/`).
- Frozen before/after evaluation on a fixed 20-prompt subset of `loop-dev` fiction prompts
  (never `audit-dev` or `test`) with concrete side-by-side prose excerpts.
"""

from __future__ import annotations

import gc
import json
import math
import os
import random
import re
import shutil
import time
from collections import deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.priming.contract import CP, sha256
from writing_assistant.priming.judge.prompts import format_pairwise_messages, swap_debiased_score

# Track 1 settled baseline constants (matching scripts/priming/draws.py & draws_gloss.py).
REQUIRED_TEMPLATE = (
    "Write the story requested below. Build every listed idea into the plot: each idea must "
    "affect what happens, not just be mentioned. Do not discuss the instructions.\n\n"
    "Prompt:\n{original_prompt}\n\n"
    "Ideas:\n{ideas}"
)
DESCRIPTIONS_PATH = CP / "tracks/t2/protocol-fix/tvtropes/20000/description-input-16384/tvtropes.json"
VOCAB_PATH = CP / "tracks/t2/protocol-fix/tvtropes/20000/matrix/train/vocab.json"

DEFAULT_WRITER_MODEL = "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"
DEFAULT_JUDGE_MODEL = "Qwen/Qwen3-14B"

LORA_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]

# Surface-diagnostic patterns.
_QUOTE_RE = re.compile(r'["“”]')
_PARTICIPIAL_RE = re.compile(r",\s+[A-Za-z]{3,}ing\b")
_CLICHE_PATTERNS = [
    re.compile(r"\bnot\s+(?:just\s+|merely\s+|only\s+)?[^,.!?;]{2,40},\s+but\b", re.IGNORECASE),
    re.compile(r"\bwasn['’]t\s+[^,.!?;—–-]{2,35}[—–-]\s*it\s+was\b", re.IGNORECASE),
    re.compile(r"\ba\s+testament\s+to\b", re.IGNORECASE),
    re.compile(r"\bbreath\s+(?:he|she|they|i)\s+didn['’]t\s+(?:know|realize)\b", re.IGNORECASE),
    re.compile(r"\bweight\s+of\s+(?:the\s+|his\s+|her\s+|their\s+|it\s+all)\b", re.IGNORECASE),
    re.compile(r"\bsomething\s+unspoken\b", re.IGNORECASE),
    re.compile(r"\bechoed\s+through\b", re.IGNORECASE),
    re.compile(r"\bsent\s+a\s+shiver\s+down\b", re.IGNORECASE),
]
_META_PREFIX_RE = re.compile(
    r"^\s*(?:sure[,!.]?\s+here(?:'s|\s+is)|here(?:'s|\s+is)\s+(?:a|the)\s+story|"
    r"prompt:|ideas:|certainly[,!.]|of\s+course[,!.])",
    re.IGNORECASE,
)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def _resolve_model_path(model_spec: str) -> str:
    """Resolve `repo@40-hex-rev` to local HF cache snapshot so Unsloth uses exact pinned weights."""
    if Path(model_spec).is_dir():
        return str(Path(model_spec).resolve())
    if "@" in model_spec:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError

        repo, rev = model_spec.split("@", 1)
        try:
            return str(Path(snapshot_download(repo, revision=rev, local_files_only=True)))
        except LocalEntryNotFoundError:
            return str(Path(snapshot_download(repo, revision=rev)))
    return model_spec


# ---------------------------------------------------------------------------
# Configuration & State
# ---------------------------------------------------------------------------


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
    # Writer generation & Dr. GRPO
    writer_max_seq_len: int = 4096
    max_new_tokens: int = 1536
    thinking_budget: int = 768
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
    gate_threshold: float = 0.75
    gate_ema_decay: float = 0.95
    gate_warmup_steps: int = 2
    gate_max_skip_streak: int = 5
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


@dataclass
class RALState:
    step: int = -1
    acc_ema: float | None = None
    skip_streak: int = 0
    judge_updates: int = 0
    total_valid_rollouts: int = 0
    total_malformed_rollouts: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        _atomic_write_json(path, asdict(self))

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


@dataclass
class RolloutRecord:
    prompt_id: str
    prompt: str
    primed_prompt: str
    sample_idx: int
    ideas: list[dict[str, str]]
    raw_text: str
    prose: str
    is_valid: bool
    invalid_reason: str = ""
    human_ref: str = ""
    delta_ab_ema: float = 0.0
    p_win_human: float = 0.0
    p_win_group: float = 0.0
    reward: float = 0.0
    advantage: float = 0.0
    prompt_token_ids: list[int] = field(default_factory=list)
    completion_token_ids: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Pure Core Components (tested on CPU without GPU)
# ---------------------------------------------------------------------------


def strip_thinking(text: str) -> tuple[str, bool]:
    """Strip Qwen3 `<think>...</think>` blocks from a completion.

    Returns `(prose, has_unclosed_think)`. If an opening `<think>` tag is never
    closed, returns `("", True)` so reasoning traces NEVER leak into the judge.
    """
    if "<think>" not in text:
        # Handle stray closing tag if chat template injected `<think>` in the prompt prefix.
        if "</think>" in text:
            _, after = text.split("</think>", 1)
            return after.strip(), False
        return text.strip(), False

    # Check if every <think> is properly closed.
    last_open = text.rfind("<think>")
    last_close = text.rfind("</think>")
    if last_close < last_open:
        return "", True

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned or "</think>" in cleaned:
        return "", True
    return cleaned.strip(), False


def validate_rollout(raw_text: str, *, min_words: int = 120) -> tuple[bool, str, str]:
    """Validate a raw writer rollout before scoring or judge training.

    Returns `(is_valid, prose, reason)`. Malformed/too-short rollouts get reward 0.0
    and are excluded from judge training (per Edison RAL §3).
    """
    prose, unclosed = strip_thinking(raw_text)
    if unclosed:
        return False, "", "unclosed_think"
    if not prose:
        return False, "", "empty_prose"
    if "<think>" in prose or "</think>" in prose:
        return False, "", "residual_think_tag"
    if _META_PREFIX_RE.search(prose):
        return False, "", "meta_chatter"
    words = prose.split()
    if len(words) < min_words:
        return False, prose, f"too_short:{len(words)}<{min_words}"
    return True, prose, "ok"


def surface_diagnostics(text: str) -> dict[str, float]:
    """Compute surface prose diagnostics for before/after eval and anti-hack monitoring."""
    words = text.split()
    word_count = len(words)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    quote_lines = sum(1 for ln in lines if _QUOTE_RE.search(ln))
    dialogue_ratio = (quote_lines / len(lines)) if lines else 0.0

    part_matches = len(_PARTICIPIAL_RE.findall(text))
    participial_rate = (100.0 * part_matches / word_count) if word_count > 0 else 0.0

    cliche_hits = sum(len(pat.findall(text)) for pat in _CLICHE_PATTERNS)
    cliche_rate = (1000.0 * cliche_hits / word_count) if word_count > 0 else 0.0

    return {
        "word_count": float(word_count),
        "dialogue_ratio": float(dialogue_ratio),
        "participial_rate": float(participial_rate),
        "cliche_rate": float(cliche_rate),
        "is_dialogue_heavy": float(dialogue_ratio >= 0.25),
    }


def compute_dr_grpo_advantages(
    rewards: Sequence[float],
    valid_mask: Sequence[bool] | None = None,
) -> list[float]:
    """Compute Dr. GRPO group advantages: `A_i = r_i - mean(r_group)`.

    - Malformed rollouts (`valid_mask[i] == False`) receive effective reward `0.0`.
    - Deliberately omits division by group std (Dr. GRPO) to avoid amplifying tiny noise
      in low-variance groups and inducing length-shrinkage bias.
    """
    n = len(rewards)
    if n == 0:
        return []
    if valid_mask is not None and len(valid_mask) != n:
        raise ValueError(f"rewards ({n}) and valid_mask ({len(valid_mask)}) length mismatch")

    eff = [
        float(rewards[i]) if (valid_mask is None or valid_mask[i]) else 0.0
        for i in range(n)
    ]
    mean_r = sum(eff) / n
    return [r - mean_r for r in eff]


def effective_polyak_tau(tau: float, skipped_steps: int = 0) -> float:
    """Fold `skipped_steps` gated skips into the Polyak step size (Edison RAL Appendix C.5).

    With `k = skipped_steps + 1` steps elapsed since the last broadcast:
    `alpha = 1 - (1 - tau) ** k`.
    """
    if not (0.0 < tau <= 1.0):
        raise ValueError(f"polyak tau must be in (0, 1], got {tau}")
    if skipped_steps < 0:
        raise ValueError(f"skipped_steps must be >= 0, got {skipped_steps}")
    k = skipped_steps + 1
    return 1.0 - (1.0 - tau) ** k


def polyak_blend_state_dicts(
    ema_state: dict[str, Any],
    learner_state: dict[str, Any],
    tau: float,
    *,
    skipped_steps: int = 0,
) -> dict[str, Any]:
    """Blend `learner_state` into `ema_state` via Polyak EMA: `(1 - alpha) * ema + alpha * learner`.

    Works on PyTorch tensors or NumPy arrays. Performs math in float32 and preserves original dtype.
    """
    alpha = effective_polyak_tau(tau, skipped_steps=skipped_steps)
    blended: dict[str, Any] = {}
    for k, ema_val in ema_state.items():
        if k not in learner_state:
            raise KeyError(f"key {k!r} missing from learner_state")
        learn_val = learner_state[k]
        # PyTorch Tensor branch
        if hasattr(ema_val, "detach") and hasattr(ema_val, "is_floating_point"):
            if ema_val.is_floating_point():
                orig_dtype = ema_val.dtype
                res = (1.0 - alpha) * ema_val.detach().float() + alpha * learn_val.detach().float()
                blended[k] = res.to(dtype=orig_dtype)
            else:
                blended[k] = learn_val.detach().clone()
        else:
            # NumPy / numeric fallback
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
    """CPU-side Polyak EMA blend of two PEFT LoRA checkpoint directories (zero GPU VRAM).

    Returns the effective alpha used.
    """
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
        if item.name == "adapter_model.safetensors":
            continue
        if item.is_file():
            shutil.copy2(item, tmp_dir / item.name)
    st.save_file(blended, str(tmp_dir / "adapter_model.safetensors"))

    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp_dir.replace(out_dir)
    return alpha


class JudgeUpdateGate:
    """Edison RAL accuracy-EMA judge update gate with warmup and max skip streak.

    Important: `current_batch_acc` MUST be computed strictly on current-policy rollouts,
    excluding replay buffer samples (Edison RAL Appendix C.5).
    """

    def __init__(
        self,
        *,
        threshold: float = 0.75,
        ema_decay: float = 0.95,
        warmup_steps: int = 2,
        max_skip_streak: int = 5,
        acc_ema: float | None = None,
        skip_streak: int = 0,
    ) -> None:
        self.threshold = threshold
        self.ema_decay = ema_decay
        self.warmup_steps = warmup_steps
        self.max_skip_streak = max_skip_streak
        self.acc_ema = acc_ema
        self.skip_streak = skip_streak

    def step_decision(self, step: int, current_batch_acc: float) -> tuple[bool, str, int]:
        """Update `acc_ema` and decide whether to update the learner judge this step.

        Returns `(should_update, reason, skipped_before_update)`.
        When `should_update` is True, `skipped_before_update` is the number of consecutive
        skipped steps immediately preceding this update (for folding into Polyak EMA).
        """
        if self.acc_ema is None:
            self.acc_ema = float(current_batch_acc)
        else:
            self.acc_ema = self.ema_decay * self.acc_ema + (1.0 - self.ema_decay) * float(current_batch_acc)

        if step < self.warmup_steps:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "warmup", skipped

        if self.acc_ema < self.threshold:
            skipped = self.skip_streak
            self.skip_streak = 0
            return True, "below_threshold", skipped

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
        k = min(n, len(self._items))
        return rng.sample(list(self._items), k)

    def save(self, path: Path) -> None:
        lines = [json.dumps(asdict(it), ensure_ascii=False) for it in self._items]
        _atomic_write_text(path, ("\n".join(lines) + "\n") if lines else "")

    @classmethod
    def load(cls, path: Path, *, capacity: int = 2048) -> ReplayBuffer:
        buf = cls(capacity=capacity)
        if not path.exists():
            return buf
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            buf.append(ReplayItem(**json.loads(line)))
        return buf


class Track1GlossSampler:
    """Track 1 settled baseline: 1–2 uniform TV Tropes ideas with 1-line source glosses."""

    def __init__(self, entries: Sequence[dict[str, str]]) -> None:
        if len(entries) < 2:
            raise ValueError(f"Track1GlossSampler needs at least 2 entries, got {len(entries)}")
        self.entries = list(entries)

    @classmethod
    def from_files(
        cls,
        descriptions_path: Path = DESCRIPTIONS_PATH,
        vocab_path: Path = VOCAB_PATH,
    ) -> Track1GlossSampler:
        desc_data = json.loads(descriptions_path.read_text(encoding="utf-8"))
        descriptions: dict[str, str] = desc_data["descriptions"]
        vocab: dict[str, dict[str, Any]] = {}
        if vocab_path.exists():
            vocab = json.loads(vocab_path.read_text(encoding="utf-8"))

        entries: list[dict[str, str]] = []
        for tag in sorted(descriptions.keys()):
            raw_desc = descriptions[tag]
            if not raw_desc:
                continue
            first_sent = re.split(r"(?<=[.!?])\s", raw_desc.strip(), maxsplit=1)[0].strip()
            if not (first_sent and first_sent[-1] in ".!?" and len(first_sent.split()) >= 6):
                continue
            if tag in vocab and "term" in vocab[tag]:
                term = str(vocab[tag]["term"])
            else:
                # Fallback camel-case split from tag name (e.g. Main/NewYearHasCome -> New Year Has Come)
                leaf = tag.split("/", 1)[-1]
                term = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", leaf)
            entries.append({"tag": tag, "term": term, "gloss": first_sent})
        return cls(entries)

    def sample_ideas(
        self,
        rng: random.Random,
        *,
        n_ideas: int | None = None,
    ) -> list[dict[str, str]]:
        """Uniformly sample 1 or 2 ideas with 1-line glosses."""
        k = n_ideas if n_ideas is not None else rng.choice([1, 2])
        if k not in (1, 2):
            raise ValueError(f"Track 1 gloss priming expects 1 or 2 ideas, got {k}")
        return rng.sample(self.entries, k)

    def format_prompt(
        self,
        original_prompt: str,
        ideas: Sequence[dict[str, str]],
    ) -> str:
        labels = "\n".join(f"- {d['term']}: {d['gloss']}" for d in ideas)
        return REQUIRED_TEMPLATE.format(original_prompt=original_prompt.strip(), ideas=labels)

    def build_primed_prompt(
        self,
        original_prompt: str,
        *,
        prompt_id: str,
        sample_idx: int,
        seed: int = 0,
        n_ideas: int | None = None,
    ) -> tuple[str, list[dict[str, str]]]:
        rng = random.Random(int(sha256(f"ral-track1:{seed}:{prompt_id}:{sample_idx}")[:16], 16))
        ideas = self.sample_ideas(rng, n_ideas=n_ideas)
        return self.format_prompt(original_prompt, ideas), ideas


class HumanReferencePool:
    """Length- and register-matched human reference pool for pairwise judge scoring & training."""

    def __init__(self, passages: Sequence[str]) -> None:
        if not passages:
            raise ValueError("HumanReferencePool requires at least one passage")
        self.items: list[dict[str, Any]] = []
        for text in passages:
            clean = text.strip()
            if not clean:
                continue
            diag = surface_diagnostics(clean)
            self.items.append({
                "text": clean,
                "word_count": int(diag["word_count"]),
                "dialogue_ratio": float(diag["dialogue_ratio"]),
            })
        if not self.items:
            raise ValueError("HumanReferencePool has no non-empty passages")

    @classmethod
    def from_jsonl(cls, path: Path, *, min_words: int = 100) -> HumanReferencePool:
        """Load human passages from a JSONL file.

        Supports:
        - `{"text": ...}` (optionally filtered by `is_human` / `label` if present)
        - `{"human": ...}`
        - Pairwise judge dataset rows (`{"text_a": ..., "text_b": ..., "winner": "A"|"B", ...}`)
          extracting the human winning passage (skipping plot summaries).
        """
        passages: list[str] = []
        seen: set[str] = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") == "plot":
                continue
            text = ""
            if "human" in row and isinstance(row["human"], str):
                text = row["human"]
            elif "text" in row and isinstance(row["text"], str):
                if row.get("is_human") is False:
                    continue
                text = row["text"]
            elif "chosen" in row and isinstance(row["chosen"], str):
                bucket = str(row.get("bucket", ""))
                if bucket not in ("prose_narration", "prose_dialogue"):
                    continue
                text = row["chosen"]
            elif "text_a" in row and "text_b" in row and "winner" in row:
                # Extract winning side from pairwise training data (human side in human-vs-AI buckets).
                bucket = str(row.get("bucket", ""))
                if bucket.startswith("3") or "plot" in bucket:
                    continue
                text = row["text_a"] if row["winner"] == "A" else row["text_b"]
            clean = text.strip()
            if not clean or len(clean.split()) < min_words:
                continue
            key = sha256(clean)[:16]
            if key not in seen:
                seen.add(key)
                passages.append(clean)
        return cls(passages)

    def sample_matched(
        self,
        target_words: int,
        *,
        target_dialogue_ratio: float | None = None,
        tol: float = 0.20,
        rng: random.Random,
    ) -> str:
        """Sample a human reference matched within `±tol` word count (and register if available)."""
        lo = max(1, int(round(target_words * (1.0 - tol))))
        hi = max(lo, int(round(target_words * (1.0 + tol))))
        in_len = [it for it in self.items if lo <= it["word_count"] <= hi]

        if in_len and target_dialogue_ratio is not None:
            want_dialogue = target_dialogue_ratio >= 0.25
            want_narration = target_dialogue_ratio < 0.15
            if want_dialogue:
                reg = [it for it in in_len if it["dialogue_ratio"] >= 0.20]
            elif want_narration:
                reg = [it for it in in_len if it["dialogue_ratio"] < 0.20]
            else:
                reg = in_len
            if reg:
                return rng.choice(reg)["text"]
        if in_len:
            return rng.choice(in_len)["text"]

        # Fallback: closest 5 passages by word count.
        ranked = sorted(self.items, key=lambda it: abs(it["word_count"] - target_words))
        return rng.choice(ranked[: min(5, len(ranked))])["text"]


# ---------------------------------------------------------------------------
# Prompt Loading (strict split discipline: NEVER read audit-dev or test)
# ---------------------------------------------------------------------------


def load_train_fiction_prompts(
    cfg: RALConfig,
    *,
    needed: int,
) -> list[dict[str, str]]:
    """Load strictly `train` split fiction prompts (cached to `out_dir/train_schedule.json`)."""
    cache_path = cfg.out_dir / "train_schedule.json"
    from writing_assistant.priming import manifest

    # An override may select train rows, never introduce unverified prompts.
    train = {
        r.row_id: str(r.meta["text"])
        for r in manifest.read("loop", splits=["train"])
        if r.split == "train" and r.meta.get("fiction") and "text" in r.meta
    }
    prompts = []
    if cfg.train_prompts_path is not None:
        for line in cfg.train_prompts_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split", "train") != "train" or train.get(row["row_id"]) != str(row["text"]):
                raise ValueError(f"Not a manifest train fiction prompt: {row['row_id']}")
            prompts.append({"row_id": row["row_id"], "text": row["text"]})
    else:
        prompts = [{"row_id": key, "text": text} for key, text in train.items()]

    if not prompts:
        raise RuntimeError("No fiction training prompts found")

    rng = random.Random(cfg.seed + 1337)
    rng.shuffle(prompts)
    # Repeat with wrap-around only if the prompt pool is smaller than `needed`.
    schedule = [prompts[i % len(prompts)] for i in range(needed)]
    if cache_path.exists():
        previous = json.loads(cache_path.read_text(encoding="utf-8"))
        if previous[:needed] != schedule[:len(previous)]:
            raise ValueError("Training schedule changed; use a new output directory")
    _atomic_write_json(cache_path, schedule)
    return schedule


def load_loop_dev_eval_prompts(count: int = 20) -> list[dict[str, str]]:
    """Load a fixed subset of the 45 `loop-dev` fiction prompts (NEVER `audit-dev` or `test`)."""
    from writing_assistant.priming import manifest
    from writing_assistant.priming.harness.evaluate import select

    rows = manifest.read("loop", splits=["loop-dev"])
    for r in rows:
        if r.split != "loop-dev":
            raise RuntimeError(f"Split leak detected: got split={r.split!r} in loop-dev loader")
    panel = select(
        rows,
        source=("writingprompts", "noveltybench"),
        split="loop-dev",
        count=60,
        stratify="fiction",
    )
    fiction = [p for p in panel if p.row.meta.get("fiction")]
    picked = fiction[:count]
    if len(picked) < count:
        raise RuntimeError(f"Requested {count} loop-dev fiction prompts, only {len(picked)} available")
    return [{"row_id": p.row.row_id, "text": p.text} for p in picked]


# ---------------------------------------------------------------------------
# GPU Model Helpers (Unsloth 4-bit QLoRA, alternating phases for 24 GB VRAM)
# ---------------------------------------------------------------------------


def _make_thinking_budget_processor(tokenizer: Any, prompt_len: int, thinking_budget: int):
    """Force `</think>` if the model is still thinking past `thinking_budget` tokens."""
    from transformers import LogitsProcessor

    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    open_ids = tokenizer.encode("<think>", add_special_tokens=False)
    close_id = close_ids[-1] if close_ids else None
    open_id = open_ids[-1] if open_ids else None

    class ThinkingBudgetProcessor(LogitsProcessor):
        def __call__(self, input_ids, scores):
            gen_len = input_ids.shape[1] - prompt_len
            if close_id is None or gen_len < thinking_budget:
                return scores
            for b in range(input_ids.shape[0]):
                gen_tokens = input_ids[b, prompt_len:]
                has_close = bool((gen_tokens == close_id).any().item())
                has_open = True if open_id is None else bool((gen_tokens == open_id).any().item())
                if has_open and not has_close:
                    scores[b, :] = float("-inf")
                    scores[b, close_id] = 0.0
            return scores

    return ThinkingBudgetProcessor()


def _load_writer_4bit(
    cfg: RALConfig,
    *,
    lora_dir: Path | None,
    for_training: bool,
):
    import unsloth  # noqa: F401 — must be imported before transformers/peft
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model_path = _resolve_model_path(cfg.writer_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=cfg.writer_max_seq_len,
        load_in_4bit=True,
        dtype=None,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left" if not for_training else "right"

    if lora_dir is not None and (lora_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(lora_dir), is_trainable=for_training)
    elif for_training:
        model = FastLanguageModel.get_peft_model(
            model,
            r=cfg.writer_lora_r,
            lora_alpha=cfg.writer_lora_alpha,
            random_state=cfg.seed,
            target_modules=LORA_TARGET_MODULES,
            use_gradient_checkpointing="unsloth",
        )

    if not for_training:
        FastLanguageModel.for_inference(model)
    return model, tok


def _load_judge_4bit(
    cfg: RALConfig,
    *,
    adapter_dir: Path,
    adapter_name: str = "default",
    is_trainable: bool = False,
):
    import unsloth  # noqa: F401
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model_path = _resolve_model_path(cfg.judge_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=cfg.judge_max_seq_len,
        load_in_4bit=True,
        dtype=None,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    model = PeftModel.from_pretrained(
        model,
        str(adapter_dir),
        adapter_name=adapter_name,
        is_trainable=is_trainable,
    )
    return model, tok


def _verdict_token_ids(tokenizer: Any) -> tuple[int, int]:
    ids_a = tokenizer.encode("A", add_special_tokens=False)
    ids_b = tokenizer.encode("B", add_special_tokens=False)
    if len(ids_a) != 1 or len(ids_b) != 1:
        raise ValueError(f"Expected single-token A/B ids, got A={ids_a}, B={ids_b}")
    return ids_a[0], ids_b[0]


def _judge_ab_logits(
    model: Any,
    tokenizer: Any,
    text_a: str,
    text_b: str,
    *,
    context: str,
    id_a: int,
    id_b: int,
    max_seq_len: int,
) -> tuple[float, float]:
    """Single forward pass returning `(logit_A, logit_B)` at the verdict position."""
    import torch

    messages = format_pairwise_messages(text_a, text_b, context=context, kind="prose")
    prompt_str = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    enc = tokenizer(
        prompt_str,
        return_tensors="pt",
        truncation=True,
        max_length=max_seq_len,
    ).to(model.device)
    with torch.inference_mode():
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        if hasattr(base, "model") and hasattr(base, "lm_head"):
            hidden = base.model(**enc, use_cache=False).last_hidden_state
            last_logits = base.lm_head(hidden[0, -1, :]).float()
        else:
            out = model(**enc)
            last_logits = out.logits[0, -1, :]
        return float(last_logits[id_a].item()), float(last_logits[id_b].item())


def _judge_swap_debiased_pair(
    model: Any,
    tokenizer: Any,
    first: str,
    second: str,
    *,
    context: str,
    id_a: int,
    id_b: int,
    temperature: float,
    max_seq_len: int,
) -> dict[str, float]:
    """Score `(first, second)` in both orders and cancel additive position bias."""
    la_fwd, lb_fwd = _judge_ab_logits(
        model, tokenizer, first, second, context=context, id_a=id_a, id_b=id_b, max_seq_len=max_seq_len
    )
    la_rev, lb_rev = _judge_ab_logits(
        model, tokenizer, second, first, context=context, id_a=id_a, id_b=id_b, max_seq_len=max_seq_len
    )
    return swap_debiased_score(la_fwd, lb_fwd, la_rev, lb_rev, temperature=temperature)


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
    """Phase A: Generate `B * G` rollouts with `Qwen3-8B` + Writer LoRA and Track 1 gloss priming."""
    import torch
    from transformers import LogitsProcessorList

    model, tok = _load_writer_4bit(cfg, lora_dir=writer_lora_dir, for_training=False)
    records: list[RolloutRecord] = []
    try:
        for p_idx, p in enumerate(step_prompts):
            for s_idx in range(cfg.group_size):
                sample_uid = step * cfg.group_size + s_idx
                primed_prompt, ideas = gloss_sampler.build_primed_prompt(
                    p["text"],
                    prompt_id=p["row_id"],
                    sample_idx=sample_uid,
                    seed=cfg.seed,
                )
                messages = [{"role": "user", "content": primed_prompt}]
                chat_str = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                enc = tok(
                    chat_str,
                    return_tensors="pt",
                    truncation=True,
                    max_length=cfg.writer_max_seq_len - cfg.max_new_tokens,
                ).to(model.device)
                prompt_len = int(enc["input_ids"].shape[1])
                processors = LogitsProcessorList([
                    _make_thinking_budget_processor(tok, prompt_len, cfg.thinking_budget)
                ])
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=True,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        logits_processor=processors,
                        pad_token_id=tok.pad_token_id,
                    )
                comp_ids = gen_ids[0, prompt_len:].tolist()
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
                        prompt_token_ids=enc["input_ids"][0].tolist(),
                        completion_token_ids=comp_ids,
                    )
                )
    finally:
        del model, tok
        _free_cuda()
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
) -> dict[str, Any]:
    """Phase B (EMA Judge Scoring) + Phase C (Gated Learner Judge Update + Polyak EMA)."""
    import torch
    import torch.nn.functional as F

    rng = random.Random(cfg.seed + step * 997 + 17)
    model, tok = _load_judge_4bit(cfg, adapter_dir=ema_lora_dir, adapter_name="ema", is_trainable=False)
    id_a, id_b = _verdict_token_ids(tok)
    judge_metrics: dict[str, Any] = {}

    try:
        # ---- Phase B: Score valid rollouts ONLY with `ema` adapter ----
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
            score = _judge_swap_debiased_pair(
                model,
                tok,
                r.prose,
                r.human_ref,
                context=r.prompt,
                id_a=id_a,
                id_b=id_b,
                temperature=cfg.judge_temperature,
                max_seq_len=cfg.judge_max_seq_len,
            )
            r.delta_ab_ema = score["delta_ab"]
            r.p_win_human = score["p_a"]
            r.reward = r.p_win_human

        # Optional within-group pairwise win rate
        if cfg.within_group_weight > 0.0:
            by_prompt: dict[str, list[RolloutRecord]] = {}
            for r in valid_rollouts:
                by_prompt.setdefault(r.prompt_id, []).append(r)
            w = float(cfg.within_group_weight)
            for grp in by_prompt.values():
                if len(grp) < 2:
                    for r in grp:
                        r.p_win_group = 0.5
                    continue
                wins = [0.0] * len(grp)
                for i in range(len(grp)):
                    for j in range(i + 1, len(grp)):
                        sc = _judge_swap_debiased_pair(
                            model,
                            tok,
                            grp[i].prose,
                            grp[j].prose,
                            context=grp[i].prompt,
                            id_a=id_a,
                            id_b=id_b,
                            temperature=cfg.judge_temperature,
                            max_seq_len=cfg.judge_max_seq_len,
                        )
                        wins[i] += sc["p_a"]
                        wins[j] += 1.0 - sc["p_a"]
                denom = len(grp) - 1
                for i, r in enumerate(grp):
                    r.p_win_group = wins[i] / denom
                    r.reward = (1.0 - w) * r.p_win_human + w * r.p_win_group

        # ---- Phase C: Swap to `learner` adapter, evaluate current-batch gate accuracy ----
        model.load_adapter(str(learner_lora_dir), adapter_name="learner", is_trainable=True)
        model.set_adapter("learner")
        if hasattr(model, "delete_adapter"):
            try:
                model.delete_adapter("ema")
            except Exception:
                pass
        model.eval()

        correct = 0
        for r in valid_rollouts:
            sc = _judge_swap_debiased_pair(
                model,
                tok,
                r.prose,
                r.human_ref,
                context=r.prompt,
                id_a=id_a,
                id_b=id_b,
                temperature=cfg.judge_temperature,
                max_seq_len=cfg.judge_max_seq_len,
            )
            # delta_ab < 0 means learner correctly prefers human_ref over generated prose.
            if sc["delta_ab"] < 0.0:
                correct += 1

        current_batch_acc = (correct / len(valid_rollouts)) if valid_rollouts else 1.0
        should_update, gate_reason, skipped_before = gate.step_decision(step, current_batch_acc)

        new_learner_dir = step_dir / "judge_learner_lora"
        new_ema_dir = step_dir / "judge_ema_lora"
        judge_loss_mean = 0.0
        polyak_alpha = 0.0

        if should_update and valid_rollouts:
            # Build symmetric (Ref, Gen)->A and (Gen, Ref)->B training examples:
            # current valid rollouts + replay sample.
            replay_items = replay_buffer.sample(cfg.replay_sample_size, rng)
            train_examples: list[tuple[str, str, str, int]] = []
            for r in valid_rollouts:
                train_examples.append((r.prompt, r.human_ref, r.prose, 0))  # A=Ref wins
                train_examples.append((r.prompt, r.prose, r.human_ref, 1))  # B=Ref wins
            for it in replay_items:
                train_examples.append((it.prompt, it.human_ref, it.prose, 0))
                train_examples.append((it.prompt, it.prose, it.human_ref, 1))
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
            ab_idx = torch.tensor([id_a, id_b], device=model.device)
            accum = max(1, cfg.judge_grad_accum)
            for idx, (ctx, text_a, text_b, label) in enumerate(train_examples):
                messages = format_pairwise_messages(text_a, text_b, context=ctx, kind="prose")
                prompt_str = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                enc = tok(
                    prompt_str,
                    return_tensors="pt",
                    truncation=True,
                    max_length=cfg.judge_max_seq_len,
                ).to(model.device)
                base = model.get_base_model() if hasattr(model, "get_base_model") else model
                if hasattr(base, "model") and hasattr(base, "lm_head"):
                    hidden = base.model(**enc, use_cache=False).last_hidden_state
                    verdict_logits = base.lm_head(hidden[:, -1, :]).float().index_select(-1, ab_idx)
                else:
                    out = model(**enc)
                    verdict_logits = out.logits[:, -1, :].index_select(-1, ab_idx)
                target = torch.tensor([label], dtype=torch.long, device=model.device)
                loss = F.cross_entropy(verdict_logits, target)
                (loss / accum).backward()
                losses.append(float(loss.item()))

                if (idx + 1) % accum == 0 or (idx + 1) == len(train_examples):
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    optimizer.step()
                    optimizer.zero_grad()

            judge_loss_mean = float(np.mean(losses)) if losses else 0.0
            if new_learner_dir.exists():
                shutil.rmtree(new_learner_dir)
            model.save_pretrained(str(new_learner_dir), selected_adapters=["learner"])
            # PEFT saves multi-adapter under `<dir>/learner/`; flatten if nested.
            nested = new_learner_dir / "learner"
            if nested.is_dir():
                for f in nested.iterdir():
                    shutil.move(str(f), str(new_learner_dir / f.name))
                nested.rmdir()

            polyak_alpha = blend_lora_checkpoints(
                ema_lora_dir,
                new_learner_dir,
                new_ema_dir,
                cfg.polyak_tau,
                skipped_steps=skipped_before,
            )
        else:
            shutil.copytree(learner_lora_dir, new_learner_dir, dirs_exist_ok=True)
            shutil.copytree(ema_lora_dir, new_ema_dir, dirs_exist_ok=True)

        # Append current valid rollouts to sliding-window replay buffer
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
            "learner_current_acc": float(current_batch_acc),
            "acc_ema": float(gate.acc_ema) if gate.acc_ema is not None else 0.0,
            "gate_updated": bool(should_update and valid_rollouts),
            "gate_reason": gate_reason,
            "skip_streak": int(gate.skip_streak),
            "judge_loss": float(judge_loss_mean),
            "polyak_alpha": float(polyak_alpha),
            "replay_size": len(replay_buffer),
        }
    finally:
        del model, tok
        _free_cuda()

    return judge_metrics


def _completion_token_logprobs(model: Any, prompt_ids: list[int], comp_ids: list[int]) -> Any:
    """Return 1D tensor of log-probabilities for each token in `comp_ids` (chunked lm_head)."""
    import torch
    import torch.nn.functional as F

    full_ids = torch.tensor([prompt_ids + comp_ids], dtype=torch.long, device=model.device)
    start = len(prompt_ids) - 1
    end = start + len(comp_ids)
    targets = torch.tensor(comp_ids, dtype=torch.long, device=model.device)

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        hidden = base.model(input_ids=full_ids, use_cache=False).last_hidden_state[0, start:end, :]
        chunks = []
        chunk_sz = 128
        for i in range(0, hidden.shape[0], chunk_sz):
            h_c = hidden[i : i + chunk_sz]
            t_c = targets[i : i + chunk_sz]
            logits_c = base.lm_head(h_c).float()
            chunks.append(-F.cross_entropy(logits_c, t_c, reduction="none"))
        return torch.cat(chunks, dim=0)

    logits = model(input_ids=full_ids).logits[0]  # (seq_len, vocab)
    step_logits = logits[start:end, :]
    log_probs = F.log_softmax(step_logits.float(), dim=-1)
    return log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def _phase_d_writer_dr_grpo_update(
    cfg: RALConfig,
    rollouts: list[RolloutRecord],
    writer_lora_dir: Path | None,
    out_writer_lora_dir: Path,
) -> dict[str, float]:
    """Phase D: Update Writer LoRA with Dr. GRPO advantages and KL penalty vs frozen base."""
    import torch

    # Compute Dr. GRPO advantages per prompt group.
    by_prompt: dict[str, list[RolloutRecord]] = {}
    for r in rollouts:
        by_prompt.setdefault(r.prompt_id, []).append(r)
    for grp in by_prompt.values():
        advs = compute_dr_grpo_advantages(
            [r.reward for r in grp],
            [r.is_valid for r in grp],
        )
        for r, a in zip(grp, advs, strict=True):
            r.advantage = a

    model, tok = _load_writer_4bit(cfg, lora_dir=writer_lora_dir, for_training=True)
    pg_losses: list[float] = []
    kl_vals: list[float] = []

    try:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=cfg.writer_lr, weight_decay=0.0)
        optimizer.zero_grad()

        active = [r for r in rollouts if len(r.completion_token_ids) > 0 and abs(r.advantage) > 1e-8]
        denom_batch = max(1, len(active))
        norm_len = float(max(1, cfg.max_new_tokens))

        for r in active:
            # Truncate to writer_max_seq_len if needed
            max_comp = max(1, cfg.writer_max_seq_len - len(r.prompt_token_ids))
            comp_ids = r.completion_token_ids[:max_comp]

            # Frozen base reference log-probs (zero extra VRAM via disable_adapter)
            model.eval()
            with torch.inference_mode():
                with model.disable_adapter():
                    logp_ref = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()
                logp_old = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids).detach()

            # Policy forward with grad
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            model.train()
            logp_pi = _completion_token_logprobs(model, r.prompt_token_ids, comp_ids)
            ratio = torch.exp(logp_pi - logp_old)
            clipped = torch.clamp(ratio, 1.0 - cfg.clip_low, 1.0 + cfg.clip_high)
            adv = torch.tensor(r.advantage, dtype=torch.float32, device=model.device)
            pg_token = -torch.minimum(ratio * adv, clipped * adv)

            # Schulman unbiased KL estimator: exp(ref - pi) - (ref - pi) - 1
            log_ratio_ref = logp_ref - logp_pi
            kl_token = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

            # Dr. GRPO unbiased fixed-horizon length normalization (divide by max_new_tokens, not len)
            loss = (pg_token.sum() + cfg.kl_beta * kl_token.sum()) / (norm_len * denom_batch)
            loss.backward()

            pg_losses.append(float((pg_token.sum() / norm_len).item()))
            kl_vals.append(float((kl_token.sum() / max(1, len(comp_ids))).item()))

        if active:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad()

        out_writer_lora_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_writer_lora_dir))
    finally:
        del model, tok
        _free_cuda()

    return {
        "writer_active_rollouts": float(len(pg_losses)),
        "writer_pg_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
        "writer_kl": float(np.mean(kl_vals)) if kl_vals else 0.0,
    }


# ---------------------------------------------------------------------------
# Checkpoint Resume & Main RAL Pilot Loop
# ---------------------------------------------------------------------------


def _find_latest_completed_step(out_dir: Path) -> int:
    best = -1
    if not out_dir.exists():
        return best
    for d in out_dir.glob("step_*"):
        if not d.is_dir():
            continue
        state_file = d / "state.json"
        if not state_file.exists():
            continue
        try:
            idx = int(d.name.split("_", 1)[1])
        except ValueError:
            continue
        if idx > best:
            best = idx
    return best


def run_ral_pilot(cfg: RALConfig) -> RALState:
    """Run (or resume) the paired Writer + Judge RAL pilot on local RTX 3090."""
    cfg.out_dir.mkdir(parents=True, exist_ok=True)
    if not cfg.judge_init_lora.exists():
        raise FileNotFoundError(f"Cold-start judge LoRA not found: {cfg.judge_init_lora}")
    if cfg.human_pool_path is None or not cfg.human_pool_path.exists():
        raise FileNotFoundError(f"Human reference pool JSONL required, got: {cfg.human_pool_path}")

    gloss_sampler = Track1GlossSampler.from_files(cfg.descriptions_path, cfg.vocab_path)
    human_pool = HumanReferencePool.from_jsonl(cfg.human_pool_path, min_words=max(80, cfg.min_words - 20))
    train_schedule = load_train_fiction_prompts(cfg, needed=cfg.num_steps * cfg.prompts_per_step)

    # Check for resume
    last_step = _find_latest_completed_step(cfg.out_dir)
    if last_step >= 0:
        last_dir = cfg.out_dir / f"step_{last_step:04d}"
        state = RALState.load(last_dir / "state.json")
        replay_buffer = ReplayBuffer.load(last_dir / "replay_buffer.jsonl", capacity=cfg.replay_capacity)
        writer_lora_dir: Path | None = last_dir / "writer_lora"
        learner_lora_dir = last_dir / "judge_learner_lora"
        ema_lora_dir = last_dir / "judge_ema_lora"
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
        threshold=cfg.gate_threshold,
        ema_decay=cfg.gate_ema_decay,
        warmup_steps=cfg.gate_warmup_steps,
        max_skip_streak=cfg.gate_max_skip_streak,
        acc_ema=state.acc_ema,
        skip_streak=state.skip_streak,
    )

    for step in range(start_step, cfg.num_steps):
        t0 = time.monotonic()
        step_dir = cfg.out_dir / f"step_{step:04d}"
        step_dir.mkdir(parents=True, exist_ok=True)

        p_start = step * cfg.prompts_per_step
        step_prompts = train_schedule[p_start : p_start + cfg.prompts_per_step]

        # Phase A: Writer Rollouts
        rollouts = _phase_a_generate_rollouts(cfg, step, step_prompts, writer_lora_dir, gloss_sampler)

        # Phase B + C: EMA Judge Scoring + Gated Learner Update + Polyak EMA
        judge_metrics = _phase_bc_score_and_update_judge(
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

        # Phase D: Writer Dr. GRPO Update
        new_writer_lora_dir = step_dir / "writer_lora"
        writer_metrics = _phase_d_writer_dr_grpo_update(
            cfg=cfg,
            rollouts=rollouts,
            writer_lora_dir=writer_lora_dir,
            out_writer_lora_dir=new_writer_lora_dir,
        )

        # Persist rollouts (excluding huge token ID lists) and step metrics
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
                    "prose": r.prose,
                },
                ensure_ascii=False,
            )
            for r in rollouts
        ]
        _atomic_write_text(step_dir / "rollouts.jsonl", "\n".join(rollout_lines) + "\n")

        step_summary = {
            "step": step,
            "elapsed_s": round(time.monotonic() - t0, 2),
            **judge_metrics,
            **writer_metrics,
        }
        _atomic_write_json(step_dir / "metrics.json", step_summary)

        # Advance state and commit step_dir/state.json last (marks checkpoint complete)
        state.step = step
        state.acc_ema = gate.acc_ema
        state.skip_streak = gate.skip_streak
        if judge_metrics["gate_updated"]:
            state.judge_updates += 1
        state.total_valid_rollouts += int(judge_metrics["valid_rollouts"])
        state.total_malformed_rollouts += int(judge_metrics["malformed_rollouts"])
        state.history.append(step_summary)
        state.save(step_dir / "state.json")

        writer_lora_dir = new_writer_lora_dir
        learner_lora_dir = step_dir / "judge_learner_lora"
        ema_lora_dir = step_dir / "judge_ema_lora"

        print(
            f"[RAL step {step:04d}] valid={judge_metrics['valid_rollouts']}/{len(rollouts)} "
            f"reward={judge_metrics['mean_reward_valid']:.3f} "
            f"judge_acc={judge_metrics['learner_current_acc']:.3f} "
            f"acc_ema={judge_metrics['acc_ema']:.3f} "
            f"gate={judge_metrics['gate_reason']} "
            f"kl={writer_metrics['writer_kl']:.4f} "
            f"({step_summary['elapsed_s']:.1f}s)",
            flush=True,
        )

    if cfg.run_eval and writer_lora_dir is not None:
        run_before_after_eval(cfg, final_writer_lora=writer_lora_dir)

    return state


# ---------------------------------------------------------------------------
# Frozen Before/After Evaluation & Prose Excerpt Dumper
# ---------------------------------------------------------------------------


def _generate_eval_arm(
    cfg: RALConfig,
    prompts: list[dict[str, str]],
    gloss_sampler: Track1GlossSampler,
    *,
    writer_lora_dir: Path | None,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Generate (or reload) paired eval stories for one arm (Before or After)."""
    if out_path.exists():
        rows = [json.loads(ln) for ln in out_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) == len(prompts) * cfg.eval_samples_per_prompt:
            return rows

    import torch
    from transformers import LogitsProcessorList

    model, tok = _load_writer_4bit(cfg, lora_dir=writer_lora_dir, for_training=False)
    rows: list[dict[str, Any]] = []
    try:
        for p in prompts:
            for s in range(cfg.eval_samples_per_prompt):
                primed_prompt, ideas = gloss_sampler.build_primed_prompt(
                    p["text"],
                    prompt_id=p["row_id"],
                    sample_idx=s,
                    seed=cfg.seed + 7777,
                )
                messages = [{"role": "user", "content": primed_prompt}]
                chat_str = tok.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                enc = tok(
                    chat_str,
                    return_tensors="pt",
                    truncation=True,
                    max_length=cfg.writer_max_seq_len - cfg.max_new_tokens,
                ).to(model.device)
                prompt_len = int(enc["input_ids"].shape[1])
                processors = LogitsProcessorList([
                    _make_thinking_budget_processor(tok, prompt_len, cfg.thinking_budget)
                ])
                with torch.inference_mode():
                    gen_ids = model.generate(
                        **enc,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=True,
                        temperature=cfg.temperature,
                        top_p=cfg.top_p,
                        logits_processor=processors,
                        pad_token_id=tok.pad_token_id,
                    )
                comp_ids = gen_ids[0, prompt_len:].tolist()
                raw_text = tok.decode(comp_ids, skip_special_tokens=True)
                is_valid, prose, reason = validate_rollout(raw_text, min_words=cfg.min_words)
                rows.append({
                    "prompt_id": p["row_id"],
                    "prompt": p["text"],
                    "sample_idx": s,
                    "ideas": ideas,
                    "is_valid": is_valid,
                    "invalid_reason": reason,
                    "prose": prose,
                    "diag": surface_diagnostics(prose),
                })
    finally:
        del model, tok
        _free_cuda()

    _atomic_write_text(
        out_path,
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
    )
    return rows


def _format_before_after_readme(
    summary: dict[str, Any],
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    pair_scores: list[dict[str, Any]],
) -> str:
    """Build `eval_before_after/README.md` with plain-English metrics and side-by-side excerpts."""
    b = summary["before"]
    a = summary["after"]
    h2h = summary["head_to_head"]

    lines = [
        "# Paired Writer + Judge RAL Pilot: Before vs After Evaluation",
        "",
        "All metrics below are computed with **frozen** evaluators on a fixed subset of `loop-dev` "
        "fiction prompts (never `audit-dev` or `test`), paired by exact prompt + Track 1 trope draw + gloss.",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Before (Step 0 Base) | After (RAL Writer LoRA) | Delta | What it measures |",
        "|---|---:|---:|---:|---|",
        f"| Frozen Judge: After vs Before win rate | — | **{h2h['after_win_rate']:.1%}** "
        f"(mean p={h2h['mean_p_after_wins']:.3f}) | — | Frozen cold-start judge preference (swap-debiased) |",
        f"| Frozen Judge vs Human (mean p_win) | {b['judge_vs_human_p']:.3f} | {a['judge_vs_human_p']:.3f} | "
        f"{a['judge_vs_human_p'] - b['judge_vs_human_p']:+.3f} | Probability frozen judge picks model over matched human ref |",
        f"| WQRM-PRE (all paragraphs) | {b['wqrm_all']:.3f} | {a['wqrm_all']:.3f} | "
        f"{a['wqrm_all'] - b['wqrm_all']:+.3f} | Frozen Salesforce WQRM-PRE prose score (0–10) |",
        f"| WQRM-PRE (narration, quote < 15%) | {b['wqrm_narration']:.3f} | {a['wqrm_narration']:.3f} | "
        f"{a['wqrm_narration'] - b['wqrm_narration']:+.3f} | Narration-heavy stories |",
        f"| WQRM-PRE (dialogue, quote >= 25%) | {b['wqrm_dialogue']:.3f} | {a['wqrm_dialogue']:.3f} | "
        f"{a['wqrm_dialogue'] - b['wqrm_dialogue']:+.3f} | Dialogue-heavy stories (checks against dialogue stripping) |",
        f"| Jina Diversity (100 × mean cos dist) | {b['jina_diversity']:.2f} | {a['jina_diversity']:.2f} | "
        f"{a['jina_diversity'] - b['jina_diversity']:+.2f} | Within-prompt semantic spread across samples |",
        f"| Mean Word Count | {b['mean_words']:.1f} | {a['mean_words']:.1f} | "
        f"{a['mean_words'] - b['mean_words']:+.1f} | Checks against GRPO length shrinkage |",
        f"| Dialogue Ratio (quote-line share) | {b['mean_dialogue_ratio']:.1%} | {a['mean_dialogue_ratio']:.1%} | "
        f"{(a['mean_dialogue_ratio'] - b['mean_dialogue_ratio']) * 100:+.1f} pp | Share of lines containing dialogue |",
        f"| Participial Rate (per 100 words) | {b['mean_participial_rate']:.2f} | {a['mean_participial_rate']:.2f} | "
        f"{a['mean_participial_rate'] - b['mean_participial_rate']:+.2f} | Comma + `-ing` trailing clause tell |",
        f"| Cliché Rate (per 1,000 words) | {b['mean_cliche_rate']:.2f} | {a['mean_cliche_rate']:.2f} | "
        f"{a['mean_cliche_rate'] - b['mean_cliche_rate']:+.2f} | 'not X, but Y' and LLM stock phrases |",
        "",
        "## Side-by-Side Before vs After Prose Excerpts",
        "",
    ]

    # Pick at least 2 narration-focused and 2 dialogue-focused matched pairs.
    paired = list(zip(before_rows, after_rows, pair_scores, strict=True))
    narration_pairs = [
        item for item in paired
        if item[0]["is_valid"] and item[1]["is_valid"]
        and item[1]["diag"]["dialogue_ratio"] < 0.15
    ]
    dialogue_pairs = [
        item for item in paired
        if item[0]["is_valid"] and item[1]["is_valid"]
        and item[1]["diag"]["dialogue_ratio"] >= 0.25
    ]
    # Fallback if fewer than 2 strict matches exist
    valid_all = [item for item in paired if item[0]["is_valid"] and item[1]["is_valid"]]
    narration_pick = (narration_pairs + [x for x in valid_all if x not in narration_pairs])[:2]
    dialogue_pick = (dialogue_pairs + [x for x in valid_all if x not in narration_pick and x not in dialogue_pairs])[:2]

    def _append_section(title: str, picks: list[tuple[dict, dict, dict]]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        for idx, (br, ar, sc) in enumerate(picks, start=1):
            idea_str = "; ".join(f"**{d['term']}**: {d['gloss']}" for d in ar["ideas"])
            lines.extend([
                f"#### Pair {idx} (`{ar['prompt_id']}`, sample {ar['sample_idx']})",
                f"- **Prompt:** {ar['prompt']}",
                f"- **Track 1 Ideas:** {idea_str}",
                f"- **Frozen Judge (After vs Before):** `p(After > Before) = {sc['p_after_vs_before']:.3f}` "
                f"(`delta = {sc['delta_after_vs_before']:+.2f}`)",
                f"- **Before stats:** {int(br['diag']['word_count'])} words, "
                f"dialogue {br['diag']['dialogue_ratio']:.0%}, WQRM-PRE {br.get('wqrm_pre', float('nan')):.2f}",
                f"- **After stats:** {int(ar['diag']['word_count'])} words, "
                f"dialogue {ar['diag']['dialogue_ratio']:.0%}, WQRM-PRE {ar.get('wqrm_pre', float('nan')):.2f}",
                "",
                "**Before (Step 0 Base):**",
                "",
                "> " + br["prose"].replace("\n", "\n> "),
                "",
                "**After (RAL Writer LoRA):**",
                "",
                "> " + ar["prose"].replace("\n", "\n> "),
                "",
            ])

    _append_section("Narration-Focused Pairs", narration_pick)
    _append_section("Dialogue-Focused Pairs", dialogue_pick)
    return "\n".join(lines) + "\n"


def run_before_after_eval(
    cfg: RALConfig,
    *,
    final_writer_lora: Path,
) -> dict[str, Any]:
    """Run frozen before/after evaluation on `loop-dev` fiction prompts and dump `README.md`."""
    from writing_assistant.priming.harness.metrics import diversity
    from writing_assistant.priming.harness.scorers import JinaEmbedder
    from writing_assistant.priming.harness.style import WqrmScorer

    if cfg.human_pool_path is None or not cfg.human_pool_path.exists():
        raise FileNotFoundError(f"Human reference pool JSONL required, got: {cfg.human_pool_path}")

    eval_dir = cfg.out_dir / "eval_before_after"
    eval_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_loop_dev_eval_prompts(count=cfg.eval_prompts)
    gloss_sampler = Track1GlossSampler.from_files(cfg.descriptions_path, cfg.vocab_path)
    human_pool = HumanReferencePool.from_jsonl(cfg.human_pool_path, min_words=max(80, cfg.min_words - 20))

    before_rows = _generate_eval_arm(
        cfg, prompts, gloss_sampler, writer_lora_dir=None, out_path=eval_dir / "before_generations.jsonl"
    )
    after_rows = _generate_eval_arm(
        cfg, prompts, gloss_sampler, writer_lora_dir=final_writer_lora, out_path=eval_dir / "after_generations.jsonl"
    )

    # 1. Frozen cold-start judge (`--judge-init-lora`, calibrated T)
    rng = random.Random(cfg.seed + 2026)
    pair_scores: list[dict[str, Any]] = []
    model, tok = _load_judge_4bit(cfg, adapter_dir=cfg.judge_init_lora, adapter_name="frozen", is_trainable=False)
    id_a, id_b = _verdict_token_ids(tok)
    try:
        model.eval()
        for br, ar in zip(before_rows, after_rows, strict=True):
            if br["is_valid"] and ar["is_valid"]:
                h2h = _judge_swap_debiased_pair(
                    model, tok, ar["prose"], br["prose"],
                    context=ar["prompt"], id_a=id_a, id_b=id_b,
                    temperature=cfg.judge_temperature, max_seq_len=cfg.judge_max_seq_len,
                )
            else:
                h2h = {"delta_ab": 0.0, "p_a": 0.5}

            ref_b = human_pool.sample_matched(
                max(cfg.min_words, int(br["diag"]["word_count"])),
                target_dialogue_ratio=br["diag"]["dialogue_ratio"],
                tol=cfg.length_match_tol,
                rng=rng,
            )
            ref_a = human_pool.sample_matched(
                max(cfg.min_words, int(ar["diag"]["word_count"])),
                target_dialogue_ratio=ar["diag"]["dialogue_ratio"],
                tol=cfg.length_match_tol,
                rng=rng,
            )
            sc_bh = (
                _judge_swap_debiased_pair(
                    model, tok, br["prose"], ref_b, context=br["prompt"],
                    id_a=id_a, id_b=id_b, temperature=cfg.judge_temperature, max_seq_len=cfg.judge_max_seq_len,
                )["p_a"]
                if br["is_valid"] else 0.0
            )
            sc_ah = (
                _judge_swap_debiased_pair(
                    model, tok, ar["prose"], ref_a, context=ar["prompt"],
                    id_a=id_a, id_b=id_b, temperature=cfg.judge_temperature, max_seq_len=cfg.judge_max_seq_len,
                )["p_a"]
                if ar["is_valid"] else 0.0
            )
            br["judge_vs_human_p"] = sc_bh
            ar["judge_vs_human_p"] = sc_ah
            pair_scores.append({
                "prompt_id": ar["prompt_id"],
                "sample_idx": ar["sample_idx"],
                "delta_after_vs_before": h2h["delta_ab"],
                "p_after_vs_before": h2h["p_a"],
                "after_won": bool(h2h["delta_ab"] > 0.0),
            })
    finally:
        del model, tok
        _free_cuda()

    # 2. Frozen WQRM-PRE
    wqrm = WqrmScorer(name="wqrm-pre")
    try:
        for rows in (before_rows, after_rows):
            scores = wqrm.score_documents([r["prose"] for r in rows])
            for r, s in zip(rows, scores, strict=True):
                r["wqrm_pre"] = float(s) if math.isfinite(s) else float("nan")
    finally:
        del wqrm
        _free_cuda()

    # 3. Frozen Jina diversity
    jina = JinaEmbedder()
    arm_div: dict[str, float] = {}
    try:
        for name, rows in (("before", before_rows), ("after", after_rows)):
            by_p: dict[str, list[str]] = {}
            for r in rows:
                if r["is_valid"]:
                    by_p.setdefault(r["prompt_id"], []).append(r["prose"])
            divs = []
            for texts in by_p.values():
                if len(texts) >= 2:
                    emb = jina(texts)
                    divs.append(100.0 * float(diversity(emb)))
            arm_div[name] = float(np.mean(divs)) if divs else 0.0
    finally:
        del jina
        _free_cuda()

    def _agg(rows: list[dict[str, Any]], div_val: float) -> dict[str, float]:
        valid = [r for r in rows if r["is_valid"]]
        wqrm_all = [r["wqrm_pre"] for r in valid if math.isfinite(r.get("wqrm_pre", float("nan")))]
        wqrm_narr = [
            r["wqrm_pre"] for r in valid
            if r["diag"]["dialogue_ratio"] < 0.15 and math.isfinite(r.get("wqrm_pre", float("nan")))
        ]
        wqrm_dial = [
            r["wqrm_pre"] for r in valid
            if r["diag"]["dialogue_ratio"] >= 0.25 and math.isfinite(r.get("wqrm_pre", float("nan")))
        ]
        return {
            "n_total": float(len(rows)),
            "n_valid": float(len(valid)),
            "judge_vs_human_p": float(np.mean([r["judge_vs_human_p"] for r in valid])) if valid else 0.0,
            "wqrm_all": float(np.mean(wqrm_all)) if wqrm_all else float("nan"),
            "wqrm_narration": float(np.mean(wqrm_narr)) if wqrm_narr else float("nan"),
            "wqrm_dialogue": float(np.mean(wqrm_dial)) if wqrm_dial else float("nan"),
            "jina_diversity": div_val,
            "mean_words": float(np.mean([r["diag"]["word_count"] for r in valid])) if valid else 0.0,
            "mean_dialogue_ratio": float(np.mean([r["diag"]["dialogue_ratio"] for r in valid])) if valid else 0.0,
            "mean_participial_rate": float(np.mean([r["diag"]["participial_rate"] for r in valid])) if valid else 0.0,
            "mean_cliche_rate": float(np.mean([r["diag"]["cliche_rate"] for r in valid])) if valid else 0.0,
        }

    summary = {
        "before": _agg(before_rows, arm_div["before"]),
        "after": _agg(after_rows, arm_div["after"]),
        "head_to_head": {
            "n_pairs": len(pair_scores),
            "after_win_rate": float(np.mean([s["after_won"] for s in pair_scores])) if pair_scores else 0.0,
            "mean_p_after_wins": float(np.mean([s["p_after_vs_before"] for s in pair_scores])) if pair_scores else 0.5,
        },
    }
    _atomic_write_json(eval_dir / "metrics.json", summary)
    _atomic_write_text(
        eval_dir / "README.md",
        _format_before_after_readme(summary, before_rows, after_rows, pair_scores),
    )
    return summary
