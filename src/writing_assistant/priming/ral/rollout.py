"""Writer rollout generation (two-stage thinking/prose budget with token loss mask) and pools."""

from __future__ import annotations

import gc
import json
import os
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from writing_assistant.priming.contract import CP, sha256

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


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except ImportError:
        pass


def resolve_model_path(model_spec: str) -> str:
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
    think_token_ids: list[int] = field(default_factory=list)
    prose_token_ids: list[int] = field(default_factory=list)
    completion_token_ids: list[int] = field(default_factory=list)
    token_loss_mask: list[int] = field(default_factory=list)  # 0 on forced </think> / control tokens


def strip_thinking(text: str) -> tuple[str, bool]:
    """Strip Qwen3 `<think>...</think>` blocks from a completion."""
    if "<think>" not in text:
        if "</think>" in text:
            _, after = text.split("</think>", 1)
            return after.strip(), False
        return text.strip(), False

    last_open = text.rfind("<think>")
    last_close = text.rfind("</think>")
    if last_close < last_open:
        return "", True

    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    if "<think>" in cleaned or "</think>" in cleaned:
        return "", True
    return cleaned.strip(), False


def split_thinking_tokens(
    comp_ids: Sequence[int],
    raw_text: str,
    close_think_id: int | None,
) -> tuple[str, bool, int, int]:
    """Split a thinking-mode completion into `(prose, unclosed_think, think_tokens, prose_tokens)`.

    Uses exact token boundary on `close_think_id` (`</think>`) when present, and falls back
    to `strip_thinking` so unclosed or malformed `<think>` blocks are always flagged.
    """
    prose, unclosed = strip_thinking(raw_text)
    total = len(comp_ids)
    if unclosed:
        return "", True, total, 0
    if close_think_id is not None and close_think_id in comp_ids:
        # Use the last </think> token index to match strip_thinking
        last_idx = total - 1 - list(reversed(comp_ids)).index(close_think_id)
        think_tokens = last_idx + 1
        prose_tokens = max(0, total - think_tokens)
        return prose, False, think_tokens, prose_tokens
    return prose, False, 0, total


_MD_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
_MD_HR_RE = re.compile(r"^[ \t]*(?:\*{3,}|-{3,}|_{3,})[ \t]*$", re.MULTILINE)
_MD_BOLD_STAR_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_BOLD_UNDER_RE = re.compile(r"__(.+?)__")
_MD_ITALIC_STAR_RE = re.compile(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)")
_MD_ITALIC_UNDER_RE = re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")


def normalize_markdown_formatting(text: str) -> str:
    """Strip markdown emphasis/headings/rules while preserving prose words and paragraph breaks."""
    out = _MD_HEADING_RE.sub("", text)
    out = _MD_HR_RE.sub("", out)
    # Apply twice to unwrap nested ***bold italic***
    for _ in range(2):
        out = _MD_BOLD_STAR_RE.sub(r"\1", out)
        out = _MD_BOLD_UNDER_RE.sub(r"\1", out)
        out = _MD_ITALIC_STAR_RE.sub(r"\1", out)
        out = _MD_ITALIC_UNDER_RE.sub(r"\1", out)
    out = _MD_CODE_RE.sub(r"\1", out)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def validate_rollout(raw_text: str, *, min_words: int = 120) -> tuple[bool, str, str]:
    """Validate a raw writer rollout before scoring or judge training."""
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


def assemble_two_stage_rollout(
    stage1_ids: Sequence[int],
    stage2_ids: Sequence[int],
    *,
    forced_close_ids: Sequence[int] = (),
    forced_close_applied: bool = False,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Combine Stage 1 thinking tokens, optional forced `</think>` tokens, and Stage 2 prose tokens.

    Returns `(think_token_ids, prose_token_ids, completion_token_ids, token_loss_mask)` where
    `token_loss_mask` is `0` on every forced control token so KL/PG updates never train on them.
    """
    s1 = [int(t) for t in stage1_ids]
    s2 = [int(t) for t in stage2_ids]
    forced = [int(t) for t in forced_close_ids] if forced_close_applied else []

    think_ids = s1 + forced
    think_mask = [1] * len(s1) + [0] * len(forced)
    prose_mask = [1] * len(s2)
    return think_ids, s2, think_ids + s2, think_mask + prose_mask


def generate_two_stage_rollout(
    model: Any,
    tokenizer: Any,
    prompt_ids: list[int],
    *,
    thinking_budget: int,
    max_prose_tokens: int,
    temperature: float,
    top_p: float,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Two-stage generation: bounded thinking stage + separate prose stage with exact loss mask."""
    import torch

    eos_id = tokenizer.eos_token_id
    close_ids = tokenizer.encode("</think>", add_special_tokens=False)
    close_id = int(close_ids[-1]) if close_ids else None
    forced_close_ids = tokenizer.encode("</think>\n\n", add_special_tokens=False)

    stage1_eos: Any = [eos_id, close_id] if (eos_id is not None and close_id is not None) else eos_id
    p_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    p_mask = torch.ones_like(p_tensor)

    with torch.inference_mode():
        gen1 = model.generate(
            input_ids=p_tensor,
            attention_mask=p_mask,
            max_new_tokens=max(1, thinking_budget),
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=stage1_eos,
            pad_token_id=tokenizer.pad_token_id,
        )
    stage1_ids = gen1[0, len(prompt_ids) :].tolist()

    hit_eos = eos_id is not None and bool(stage1_ids) and stage1_ids[-1] == eos_id
    closed_naturally = close_id is not None and close_id in stage1_ids
    forced_close_applied = (not hit_eos) and (not closed_naturally) and bool(forced_close_ids)

    if hit_eos:
        return assemble_two_stage_rollout(stage1_ids, [], forced_close_applied=False)

    prefix_ids = prompt_ids + stage1_ids + (list(forced_close_ids) if forced_close_applied else [])
    s2_tensor = torch.tensor([prefix_ids], dtype=torch.long, device=model.device)
    s2_mask = torch.ones_like(s2_tensor)
    with torch.inference_mode():
        gen2 = model.generate(
            input_ids=s2_tensor,
            attention_mask=s2_mask,
            max_new_tokens=max(1, max_prose_tokens),
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            eos_token_id=eos_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    stage2_ids = gen2[0, len(prefix_ids) :].tolist()
    return assemble_two_stage_rollout(
        stage1_ids,
        stage2_ids,
        forced_close_ids=forced_close_ids,
        forced_close_applied=forced_close_applied,
    )


def load_writer_4bit(
    writer_model: str,
    *,
    max_seq_len: int,
    lora_dir: Path | None,
    for_training: bool,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 0,
):
    import unsloth  # noqa: F401
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model_path = resolve_model_path(writer_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=max_seq_len,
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
            r=lora_r,
            lora_alpha=lora_alpha,
            random_state=seed,
            target_modules=LORA_TARGET_MODULES,
            use_gradient_checkpointing="unsloth",
        )

    if not for_training:
        FastLanguageModel.for_inference(model)
    return model, tok


def load_judge_4bit(
    judge_model: str,
    *,
    max_seq_len: int,
    adapter_dir: Path,
    adapter_name: str = "default",
    is_trainable: bool = False,
):
    import unsloth  # noqa: F401
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model_path = resolve_model_path(judge_model)
    model, tok = FastLanguageModel.from_pretrained(
        model_path,
        max_seq_length=max_seq_len,
        load_in_4bit=True,
        dtype=None,
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    model = PeftModel.from_pretrained(model, str(adapter_dir), adapter_name=adapter_name, is_trainable=is_trainable)
    return model, tok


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
        vocab: dict[str, dict[str, Any]] = json.loads(vocab_path.read_text(encoding="utf-8")) if vocab_path.exists() else {}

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
                leaf = tag.split("/", 1)[-1]
                term = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", leaf)
            entries.append({"tag": tag, "term": term, "gloss": first_sent})
        return cls(entries)

    def sample_ideas(self, rng: random.Random, *, n_ideas: int | None = None) -> list[dict[str, str]]:
        k = n_ideas if n_ideas is not None else rng.choice([1, 2])
        if k not in (1, 2):
            raise ValueError(f"Track 1 gloss priming expects 1 or 2 ideas, got {k}")
        return rng.sample(self.entries, k)

    def format_prompt(self, original_prompt: str, ideas: Sequence[dict[str, str]]) -> str:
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
            self.items.append(
                {"text": clean, "word_count": int(diag["word_count"]), "dialogue_ratio": float(diag["dialogue_ratio"])}
            )
        if not self.items:
            raise ValueError("HumanReferencePool has no non-empty passages")

    @classmethod
    def from_jsonl(cls, path: Path, *, min_words: int = 100) -> HumanReferencePool:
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
                if str(row.get("bucket", "")) not in ("prose_narration", "prose_dialogue"):
                    continue
                text = row["chosen"]
            elif "text_a" in row and "text_b" in row and "winner" in row:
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
        lo = max(1, int(round(target_words * (1.0 - tol))))
        hi = max(lo, int(round(target_words * (1.0 + tol))))
        in_len = [it for it in self.items if lo <= it["word_count"] <= hi]
        if in_len and target_dialogue_ratio is not None:
            if target_dialogue_ratio >= 0.25:
                reg = [it for it in in_len if it["dialogue_ratio"] >= 0.20]
            elif target_dialogue_ratio < 0.15:
                reg = [it for it in in_len if it["dialogue_ratio"] < 0.20]
            else:
                reg = in_len
            if reg:
                return rng.choice(reg)["text"]
        if in_len:
            return rng.choice(in_len)["text"]
        ranked = sorted(self.items, key=lambda it: abs(it["word_count"] - target_words))
        return rng.choice(ranked[: min(5, len(ranked))])["text"]


def load_train_fiction_prompts(
    out_dir: Path,
    *,
    needed: int,
    seed: int = 0,
    train_prompts_path: Path | None = None,
) -> list[dict[str, str]]:
    """Load strictly `train` split fiction prompts (cached to `out_dir/train_schedule.json`)."""
    cache_path = out_dir / "train_schedule.json"
    from writing_assistant.priming import manifest

    train = {
        r.row_id: str(r.meta["text"])
        for r in manifest.read("loop", splits=["train"])
        if r.split == "train" and r.meta.get("fiction") and "text" in r.meta
    }
    prompts = []
    if train_prompts_path is not None:
        for line in train_prompts_path.read_text(encoding="utf-8").splitlines():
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

    rng = random.Random(seed + 1337)
    rng.shuffle(prompts)
    schedule = [prompts[i % len(prompts)] for i in range(needed)]
    if cache_path.exists():
        previous = json.loads(cache_path.read_text(encoding="utf-8"))
        if previous[:needed] != schedule[: len(previous)]:
            raise ValueError("Training schedule changed; use a new output directory")
    atomic_write_json(cache_path, schedule)
    return schedule


def load_loop_dev_eval_prompts(count: int = 20) -> list[dict[str, str]]:
    """Load a fixed subset of the 45 `loop-dev` fiction prompts (NEVER `audit-dev` or `test`)."""
    from writing_assistant.priming import manifest
    from writing_assistant.priming.harness.evaluate import select

    rows = manifest.read("loop", splits=["loop-dev"])
    for r in rows:
        if r.split != "loop-dev":
            raise RuntimeError(f"Split leak detected: got split={r.split!r} in loop-dev loader")
    panel = select(rows, source=("writingprompts", "noveltybench"), split="loop-dev", count=60, stratify="fiction")
    picked = [p for p in panel if p.row.meta.get("fiction")][:count]
    if len(picked) < count:
        raise RuntimeError(f"Requested {count} loop-dev fiction prompts, only {len(picked)} available")
    return [{"row_id": p.row.row_id, "text": p.text} for p in picked]
