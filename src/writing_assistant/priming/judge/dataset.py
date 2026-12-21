"""Multi-fingerprint cold-start judge dataset builder ($0, zero leakage).

Builds five balanced pairwise buckets under `data-v1/`:
1. `prose_narration`  — modern human vs multi-family AI, narration register (dialogue_ratio < 0.15, ±15% words)
2. `prose_dialogue`   — modern human vs multi-family AI, dialogue register (dialogue_ratio >= 0.25, ±15% words, ±0.15 dialogue ratio)
3. `craft_edit`       — LAMP (official train/val/test) + WritingPreferenceBench EN fiction (±20% words) + LitBench-Train human-vs-human (±15% words)
4. `plot_concept`     — human vs multi-family AI stories summarized by the exact same neutral `qwen3-14b` summarizer (±20% words)
5. `surface_hack`     — clean human & LAMP post-edit passages vs programmatic corruptions (`hack:truncated`, `hack:dialogue_stripped`, `hack:slop_tricolon`)

Plus `base_rollout_pairs.jsonl` (50 Qwen3-8B sibling pairs + 50 human-vs-Qwen3-8B pairs + 30 Inkling-2-Small sibling pairs)
for non-saturation calibration checks.
"""

from __future__ import annotations

from writing_assistant.episode.store import append_jsonl

import concurrent.futures
import hashlib
import json
import math
import random
import re
import statistics
import threading
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download

# ---------------------------------------------------------------------------
# Constants & default paths
# ---------------------------------------------------------------------------

DEFAULT_DATA_ROOT = Path("/data/jimyao/research/writing-assistant")
DEFAULT_CP_ROOT = DEFAULT_DATA_ROOT / "creative-priming/v0"
DEFAULT_OUTPUT_DIR = DEFAULT_CP_ROOT / "judge/data-v1"
DEFAULT_CACHE_DIR = DEFAULT_CP_ROOT / "judge/cache"
DEFAULT_FIREWORKS_DIR = Path("/tmp/wa-fireworks-dev41")
DEFAULT_MINIBOX_URL = "http://minibox:8400/v1/chat/completions"
DEFAULT_SUMMARIZER_MODEL = "qwen3-14b"

PLOT_SUMMARIZER_PROMPT = (
    "Summarize the plot of this story in 2 to 3 plain, neutral sentences. "
    "Describe only what happens (who wants what, the main conflict, and how it resolves). "
    "Do not comment on style or quality."
)

LAMP_RAW_URL = (
    "https://raw.githubusercontent.com/salesforce/creativity_eval/"
    "main/Writing_Alignment/LAMP/LAMP-train-val-test.json"
)

STORYSCOPE_COLS: dict[str, str] = {
    "story_gpt": "storyscope:gpt-5.4",
    "story_claude": "storyscope:claude-sonnet-4.6",
    "story_gemini": "storyscope:gemini-3-flash",
    "story_deepseek": "storyscope:deepseek-v3.2",
    "story_kimi": "storyscope:kimi-k2.5",
}

WPB_FICTION_KEYWORDS = ("小说", "故事", "童话", "寓言", "剧本", "散文")

# Modern-ish authors/works to allow from corpus-cache (strictly <=10% cap, never primary).
CORPUS_CACHE_MODERN_AUTHORS = {
    "doyle",
    "wells",
    "collins",
    "stevenson",
    "chesterton",
    "kipling",
    "london",
    "twain",
    "wilde",
    "christie",
    "fitzgerald",
    "joyce",
    "woolf",
    "conrad",
    "james",
    "wharton",
    "cather",
    "stoker",
    "montgomery",
    "baum",
    "burroughs",
    "lovecraft",
    "forster",
    "lawrence",
    "mansfield",
    "saki",
}

BUCKET_TARGETS: dict[str, dict[str, int]] = {
    "prose_narration": {"train": 1200, "val": 150, "calib": 150},
    "prose_dialogue": {"train": 1200, "val": 150, "calib": 150},
    "craft_edit": {"train": 1200, "val": 150, "calib": 250},
    "plot_concept": {"train": 600, "val": 80, "calib": 100},
    "surface_hack": {"train": 600, "val": 80, "calib": 100},
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class Passage:
    passage_id: str
    text: str
    is_human: bool
    subsource: str
    group_id: str
    split: str  # "train" | "val" | "calib"
    words: int
    dialogue_ratio: float
    quoted_spans: int
    context: str = ""


@dataclass
class JudgePair:
    pair_id: str
    bucket: str
    subsource: str
    kind: str  # "prose" | "plot"
    context: str
    chosen: str
    rejected: str
    chosen_words: int
    rejected_words: int
    chosen_dialogue_ratio: float
    rejected_dialogue_ratio: float
    group_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Text metrics, normalization, and chunking
# ---------------------------------------------------------------------------

_QUOTE_SPAN_RE = re.compile(r'"[^"\n]{2,}"|“[^”\n]{2,}”')
_PROMPT_TAG_RE = re.compile(r"^\s*(\[[A-Za-z]{1,4}\]\s*)+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_WS_RE = re.compile(r"\s+")
_HEADER_LINE_RE = re.compile(
    r"^\s*(#{1,6}\s+|\*{2,}.*\*{2,}\s*$|---+\s*$|===+\s*$|chapter\s+\w+|part\s+\w+|edit\s*:|thanks for the gold|r/\w+)",
    re.IGNORECASE,
)


def sha256_short(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def normalize_prompt(text: str) -> str:
    t = _PROMPT_TAG_RE.sub("", text or "")
    t = t.lower()
    t = _NON_ALNUM_RE.sub(" ", t)
    t = _MULTI_WS_RE.sub(" ", t).strip()
    return t


def word_count(text: str) -> int:
    return len(text.split())


def dialogue_stats(text: str) -> tuple[float, int]:
    """Return (dialogue_ratio, quoted_span_count).

    dialogue_ratio is the fraction of characters inside `"..."` or `“...”` spans.
    """
    if not text:
        return 0.0, 0
    total_chars = len(text)
    if total_chars == 0:
        return 0.0, 0
    spans = _QUOTE_SPAN_RE.findall(text)
    quoted_chars = sum(len(s) for s in spans)
    return min(1.0, round(quoted_chars / total_chars, 4)), len(spans)


def clean_prose_paragraphs(text: str) -> list[str]:
    """Split text into cleaned prose paragraphs, dropping markdown headers and Reddit edits."""
    if not text:
        return []
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    raw_paras = re.split(r"\n\s*\n+", text)
    if len(raw_paras) == 1 and "\n" in text:
        raw_paras = text.split("\n")

    cleaned: list[str] = []
    for p in raw_paras:
        p = p.strip()
        if not p:
            continue
        if _HEADER_LINE_RE.match(p):
            continue
        if p.startswith("```") or p.startswith("|") or p.startswith("http://") or p.startswith("https://"):
            continue
        # Drop Reddit trailing author notes
        low = p.lower()
        if low.startswith(("edit:", "edit 1:", "edit 2:", "if you liked this", "check out my sub", "r/")):
            break
        cleaned.append(p)
    return cleaned


def is_clean_prose(text: str, min_words: int = 180, max_words: int = 680) -> bool:
    wc = word_count(text)
    if wc < min_words or wc > max_words:
        return False
    # Reject code-like or heavily bulleted/markdown-table outputs
    if "```" in text or text.count("|") > 6:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        bullet_lines = sum(1 for ln in lines if ln.startswith(("- ", "* ", "• ", "1. ", "2. ")))
        if bullet_lines / len(lines) > 0.35:
            return False
    # Reject obvious LLM meta-chatter openings
    low = text[:160].lower()
    if any(
        bad in low
        for bad in (
            "here is a story",
            "here's a story",
            "sure, here",
            "certainly! here",
            "as an ai",
            "fun brief.",
        )
    ):
        return False
    return True


def chunk_passage(
    text: str,
    *,
    min_words: int = 200,
    max_words: int = 650,
    target_words: int = 380,
    max_chunks: int = 4,
    rng: random.Random | None = None,
) -> list[str]:
    """Chunk a story cleanly on paragraph boundaries into 200-650 word passages."""
    paras = clean_prose_paragraphs(text)
    if not paras:
        return []

    total_w = sum(word_count(p) for p in paras)
    if total_w < min_words:
        return []
    if total_w <= max_words:
        joined = "\n\n".join(paras)
        return [joined] if is_clean_prose(joined, min_words, max_words) else []

    chunks: list[str] = []
    cur: list[str] = []
    cur_w = 0
    for p in paras:
        pw = word_count(p)
        if pw > max_words:
            # Flush current chunk first; skip oversized single-paragraph wall of text
            if min_words <= cur_w <= max_words:
                joined = "\n\n".join(cur)
                if is_clean_prose(joined, min_words, max_words):
                    chunks.append(joined)
            cur, cur_w = [], 0
            continue
        if cur and cur_w + pw > max_words:
            if min_words <= cur_w <= max_words:
                joined = "\n\n".join(cur)
                if is_clean_prose(joined, min_words, max_words):
                    chunks.append(joined)
            cur, cur_w = [p], pw
        else:
            cur.append(p)
            cur_w += pw
            if cur_w >= target_words and cur_w >= min_words:
                joined = "\n\n".join(cur)
                if is_clean_prose(joined, min_words, max_words):
                    chunks.append(joined)
                cur, cur_w = [], 0

    if cur and min_words <= cur_w <= max_words:
        joined = "\n\n".join(cur)
        if is_clean_prose(joined, min_words, max_words):
            chunks.append(joined)

    if len(chunks) > max_chunks:
        if rng is not None:
            # Sample spread across the story (preferring mix of dialogue & narration chunks)
            dial = [c for c in chunks if dialogue_stats(c)[0] >= 0.25 and dialogue_stats(c)[1] >= 3]
            narr = [c for c in chunks if dialogue_stats(c)[0] < 0.15]
            picked: list[str] = []
            if dial:
                picked.extend(rng.sample(dial, min(len(dial), max_chunks // 2)))
            if narr:
                picked.extend(rng.sample(narr, min(len(narr), max_chunks - len(picked))))
            if len(picked) < max_chunks:
                rem = [c for c in chunks if c not in picked]
                picked.extend(rng.sample(rem, min(len(rem), max_chunks - len(picked))))
            return picked
        step = max(1, len(chunks) // max_chunks)
        chunks = chunks[::step][:max_chunks]
    return chunks


# ---------------------------------------------------------------------------
# Deterministic split assignment & exclusion index
# ---------------------------------------------------------------------------


def assign_split_by_group(
    group_id: str,
    *,
    train_prob: float = 0.80,
    val_prob: float = 0.10,
    salt: str = "ral-judge-v1",
) -> str:
    """Deterministically assign a group_id to train / val / calib."""
    h = hashlib.sha256(f"{salt}:{group_id}".encode("utf-8")).digest()
    u = int.from_bytes(h[:8], "big") / float(1 << 64)
    if u < train_prob:
        return "train"
    if u < train_prob + val_prob:
        return "val"
    return "calib"


@dataclass
class ExclusionIndex:
    excluded_prompts: set[str]
    excluded_prompt_prefixes: set[str]
    excluded_source_ids: set[str]
    excluded_litbench_comment_ids: set[str]

    def excludes_group(self, group_id: str) -> bool:
        # Local generated prose retains the task ID but has no prompt context.
        return any(
            part.split(":", 2)[2] in self.excluded_source_ids
            for part in group_id.split("__")
            if part.startswith(("local:bench1a:", "local:glm52:", "local:qwen3_8b:"))
        )

    def is_prompt_excluded(self, prompt: str) -> bool:
        norm = normalize_prompt(prompt)
        if not norm:
            return False
        if norm in self.excluded_prompts:
            return True
        if len(norm) >= 48 and norm[:64] in self.excluded_prompt_prefixes:
            return True
        return False


def load_exclusion_index(
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> ExclusionIndex:
    """Load all held-out prompt texts and IDs from loop-dev, audit-dev, test, and LitBench-Test."""
    excluded_prompts: set[str] = set()
    excluded_prefixes: set[str] = set()
    excluded_source_ids: set[str] = set()
    excluded_lb_ids: set[str] = set()

    from writing_assistant.priming import manifest

    for surface, splits in (("loop", ["loop-dev"]), ("audit", ["audit-dev", "test"])):
        for row in manifest.read(
            surface, auditor=True, purpose="judge held-out exclusion index", splits=splits, root=cp_root
        ):
            excluded_source_ids.update((row.source_id, row.row_id))
            norm = normalize_prompt(row.meta.get("text") or row.meta.get("prompt") or "")
            if norm:
                excluded_prompts.add(norm)
                if len(norm) >= 48:
                    excluded_prefixes.add(norm[:64])

    lbt_path = cache_dir / "litbench_test/data/train-00000-of-00001.parquet"
    if lbt_path.exists():
        tbl = pq.read_table(lbt_path)
        for col in ("chosen_comment_id", "rejected_comment_id"):
            if col in tbl.column_names:
                for val in tbl[col].to_pylist():
                    if val:
                        excluded_lb_ids.add(str(val))

    return ExclusionIndex(
        excluded_prompts=excluded_prompts,
        excluded_prompt_prefixes=excluded_prefixes,
        excluded_source_ids=excluded_source_ids,
        excluded_litbench_comment_ids=excluded_lb_ids,
    )


# ---------------------------------------------------------------------------
# Remote dataset caching
# ---------------------------------------------------------------------------


def ensure_remote_caches(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Path]:
    """Download and cache all required HF/GitHub datasets if not already present."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    lamp_path = cache_dir / "LAMP-train-val-test.json"
    if not lamp_path.exists():
        resp = requests.get(LAMP_RAW_URL, timeout=60)
        resp.raise_for_status()
        lamp_path.write_bytes(resp.content)
    paths["lamp"] = lamp_path

    paths["sigma"] = Path(
        hf_hub_download(
            "sigma-ai-research/creative_writing",
            "data/test.jsonl",
            repo_type="dataset",
            local_dir=cache_dir / "sigma",
        )
    )
    paths["litbench_test"] = Path(
        hf_hub_download(
            "SAA-Lab/LitBench-Test",
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=cache_dir / "litbench_test",
        )
    )
    paths["litbench_train"] = Path(
        hf_hub_download(
            "SAA-Lab/LitBench-Train",
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=cache_dir / "litbench_train",
        )
    )
    paths["wpb_1"] = Path(
        hf_hub_download(
            "m-a-p/Writing-Preference-Bench",
            "WP_bench_english-1.json",
            repo_type="dataset",
            local_dir=cache_dir / "wpb",
        )
    )
    paths["wpb_2"] = Path(
        hf_hub_download(
            "m-a-p/Writing-Preference-Bench",
            "WP_bench_english-2.json",
            repo_type="dataset",
            local_dir=cache_dir / "wpb",
        )
    )
    for split_name in ("train", "val", "test"):
        paths[f"storyscope_{split_name}"] = Path(
            hf_hub_download(
                "jjrussell10/storyscope",
                f"stories_{split_name}.parquet",
                repo_type="dataset",
                local_dir=cache_dir / "storyscope",
            )
        )
    return paths


# ---------------------------------------------------------------------------
# Source loaders
# ---------------------------------------------------------------------------


def load_lamp_pairs(lamp_path: Path) -> dict[str, list[JudgePair]]:
    """Load LAMP expert post-edit vs pre-edit pairs preserving official train/val/test split."""
    raw = lamp_path.read_text(encoding="utf-8")
    try:
        rows = json.loads(raw)
    except json.JSONDecodeError:
        fixed = re.sub(r"\}\s*\{", "},{", raw)
        fixed = re.sub(r",\s*([}\]])", r"\1", fixed)
        rows = json.loads(fixed)

    split_map = {"train": "train", "validation": "val", "val": "val", "test": "calib"}
    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for idx, r in enumerate(rows):
        sp = split_map.get(str(r.get("data-split") or "").strip().lower())
        if sp not in out:
            continue
        chosen = (r.get("postedit") or "").strip()
        rejected = (r.get("preedit") or "").strip()
        if not chosen or not rejected or chosen == rejected:
            continue
        instr = (r.get("instruction") or "").strip()
        src = str(r.get("source") or "unknown").strip().lower()
        # Use instruction hash as group_id (editor batch ID `r['id']` repeats across splits,
        # whereas instructions have 0 overlap across train/val/test).
        gid = f"lamp:{sha256_short(instr.lower())}"
        wc, wr = word_count(chosen), word_count(rejected)
        if min(wc, wr) < 40:
            continue
        drc, _ = dialogue_stats(chosen)
        drr, _ = dialogue_stats(rejected)
        out[sp].append(
            JudgePair(
                pair_id=f"lamp_{sp}_{idx:04d}",
                bucket="craft_edit",
                subsource=f"lamp:{src}",
                kind="prose",
                context=instr,
                chosen=chosen,
                rejected=rejected,
                chosen_words=wc,
                rejected_words=wr,
                chosen_dialogue_ratio=drc,
                rejected_dialogue_ratio=drr,
                group_id=gid,
            )
        )
    return out


def load_wpb_pairs(wpb_paths: list[Path], *, max_len_diff: float = 0.20) -> dict[str, list[JudgePair]]:
    """Load WritingPreferenceBench EN fiction-ish pairs strictly length-filtered within ±20%."""
    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}
    seen_ids: set[str] = set()

    for p in wpb_paths:
        rows = json.loads(p.read_text(encoding="utf-8"))
        for idx, r in enumerate(rows):
            tag = str(r.get("tag") or "")
            if not any(kw in tag for kw in WPB_FICTION_KEYWORDS):
                continue
            pid = str(r.get("prompt_id") or f"{p.stem}_{idx}")
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            chosen = (r.get("chosen", {}).get("response") or "").strip()
            rejected = (r.get("rejected", {}).get("response") or "").strip()
            if not chosen or not rejected or chosen == rejected:
                continue
            wc, wr = word_count(chosen), word_count(rejected)
            if min(wc, wr) < 100:
                continue
            if abs(wc - wr) / max(wc, wr) > max_len_diff:
                continue
            gid = f"wpb:{pid}"
            sp = assign_split_by_group(gid, train_prob=0.76, val_prob=0.12)
            drc, _ = dialogue_stats(chosen)
            drr, _ = dialogue_stats(rejected)
            out[sp].append(
                JudgePair(
                    pair_id=f"wpb_{sp}_{sha256_short(pid, 8)}",
                    bucket="craft_edit",
                    subsource="wpb",
                    kind="prose",
                    context=(r.get("prompt") or "").strip()[:500],
                    chosen=chosen,
                    rejected=rejected,
                    chosen_words=wc,
                    rejected_words=wr,
                    chosen_dialogue_ratio=drc,
                    rejected_dialogue_ratio=drr,
                    group_id=gid,
                )
            )
    return out


def load_litbench_train(
    parquet_path: Path,
    exclusions: ExclusionIndex,
    *,
    rng: random.Random,
    max_human_stories: int = 8000,
    max_hvh_pairs: int = 1200,
) -> tuple[list[Passage], list[dict[str, Any]], dict[str, list[JudgePair]]]:
    """Load LitBench-Train:
    1. Modern human prose chunks (from top-upvoted pre-2023 `chosen_story`)
    2. Full human stories for plot summarization
    3. Human-vs-human preference pairs (length-matched ±15%) for `craft_edit`
    """
    tbl = pq.read_table(parquet_path)
    prompts = tbl["prompt"].to_pylist()
    chosen_stories = tbl["chosen_story"].to_pylist()
    rejected_stories = tbl["rejected_story"].to_pylist()
    chosen_upvotes = tbl["chosen_upvotes"].to_pylist()
    chosen_ts = tbl["chosen_timestamp"].to_pylist()

    indices = list(range(len(prompts)))
    rng.shuffle(indices)

    passages: list[Passage] = []
    full_stories: list[dict[str, Any]] = []
    hvh_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    seen_story_hashes: set[str] = set()
    seen_hvh_groups: set[str] = set()
    excluded_count = 0

    for idx in indices:
        prompt = prompts[idx] or ""
        if exclusions.is_prompt_excluded(prompt):
            excluded_count += 1
            continue
        norm_p = normalize_prompt(prompt)
        if not norm_p:
            continue
        gid = f"wp:{sha256_short(norm_p)}"
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)

        c_story = (chosen_stories[idx] or "").strip()
        r_story = (rejected_stories[idx] or "").strip()
        try:
            upv = int(chosen_upvotes[idx] or 0)
        except (ValueError, TypeError):
            upv = 0
        ts = str(chosen_ts[idx] or "")
        # Pre-2023 check
        if ts and ts[:4].isdigit() and int(ts[:4]) >= 2023:
            continue

        # 1. Human-vs-human craft_edit pair (length-matched ±15%, 200-700 words)
        if (
            sum(len(v) for v in hvh_pairs.values()) < max_hvh_pairs
            and gid not in seen_hvh_groups
            and upv >= 15
        ):
            wc, wr = word_count(c_story), word_count(r_story)
            if (
                200 <= min(wc, wr)
                and max(wc, wr) <= 750
                and abs(wc - wr) / max(wc, wr) <= 0.15
                and is_clean_prose(c_story, 200, 750)
                and is_clean_prose(r_story, 200, 750)
            ):
                drc, _ = dialogue_stats(c_story)
                drr, _ = dialogue_stats(r_story)
                hvh_pairs[sp].append(
                    JudgePair(
                        pair_id=f"litbench_hvh_{sp}_{idx:05d}",
                        bucket="craft_edit",
                        subsource="litbench",
                        kind="prose",
                        context=prompt.strip()[:500],
                        chosen=c_story,
                        rejected=r_story,
                        chosen_words=wc,
                        rejected_words=wr,
                        chosen_dialogue_ratio=drc,
                        rejected_dialogue_ratio=drr,
                        group_id=gid,
                    )
                )
                seen_hvh_groups.add(gid)

        # 2. Modern human passages & full stories for plot summarization
        if len(full_stories) >= max_human_stories:
            if sum(len(v) for v in hvh_pairs.values()) >= max_hvh_pairs:
                break
            continue

        if upv < 20:
            continue
        shash = sha256_short(c_story)
        if shash in seen_story_hashes:
            continue
        seen_story_hashes.add(shash)

        wc = word_count(c_story)
        if wc >= 250:
            full_stories.append(
                {
                    "story_id": f"litbench:{shash}",
                    "text": c_story,
                    "is_human": True,
                    "subsource": "litbench",
                    "group_id": gid,
                    "split": sp,
                }
            )

        chunks = chunk_passage(c_story, min_words=200, max_words=650, max_chunks=2, rng=rng)
        for ci, ch in enumerate(chunks):
            dr, qn = dialogue_stats(ch)
            passages.append(
                Passage(
                    passage_id=f"litbench:{shash}:{ci}",
                    text=ch,
                    is_human=True,
                    subsource="litbench",
                    group_id=gid,
                    split=sp,
                    words=word_count(ch),
                    dialogue_ratio=dr,
                    quoted_spans=qn,
                )
            )

    return passages, full_stories, hvh_pairs


def load_sigma_passages(sigma_path: Path, *, rng: random.Random) -> list[Passage]:
    """Load modern human prose from sigma-ai-research/creative_writing."""
    passages: list[Passage] = []
    with sigma_path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            r = json.loads(line)
            txt = (r.get("response_text") or "").strip()
            pid = str(r.get("prompt_id") or f"p{idx}")
            gid = f"sigma:{pid}"
            sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
            for ci, ch in enumerate(chunk_passage(txt, min_words=180, max_words=650, max_chunks=2, rng=rng)):
                dr, qn = dialogue_stats(ch)
                passages.append(
                    Passage(
                        passage_id=f"sigma:{pid}:{idx}:{ci}",
                        text=ch,
                        is_human=True,
                        subsource="sigma",
                        group_id=gid,
                        split=sp,
                        words=word_count(ch),
                        dialogue_ratio=dr,
                        quoted_spans=qn,
                    )
                )
    return passages


def load_corpus_cache_passages(
    data_root: Path = DEFAULT_DATA_ROOT,
    *,
    rng: random.Random,
    max_passages: int = 180,
) -> list[Passage]:
    """Load <=10% supplementary human passages from modern-ish works in corpus-cache."""
    works_path = data_root / "corpus-cache/works.jsonl"
    text_root = data_root / "corpus-cache/text"
    if not works_path.exists() or not text_root.exists():
        return []

    works: list[dict[str, Any]] = []
    with works_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            w = json.loads(line)
            authors = " ".join(w.get("authors") or []).lower()
            title = (w.get("title") or "").lower()
            # Skip plays/poetry
            if any(bad in title for bad in ("romeo", "hamlet", "macbeth", "shakespeare", "poems", "sonnets")):
                continue
            if any(a in authors for a in CORPUS_CACHE_MODERN_AUTHORS):
                works.append(w)

    rng.shuffle(works)
    passages: list[Passage] = []
    per_work_cap = max(4, max_passages // max(1, len(works)))

    for w in works:
        chash = w.get("content_hash") or ""
        if len(chash) < 4:
            continue
        tpath = text_root / chash[:2] / chash
        if not tpath.exists():
            tpath = text_root / chash[:2] / f"{chash}.txt"
        if not tpath.exists():
            continue
        raw = tpath.read_text(encoding="utf-8", errors="ignore")
        # Skip Gutenberg header/footer roughly (middle 80%)
        n = len(raw)
        body = raw[int(n * 0.08) : int(n * 0.92)]
        wid = str(w.get("work_id") or chash[:12])
        gid = f"corpus:{wid}"
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
        chunks = chunk_passage(body, min_words=220, max_words=600, max_chunks=per_work_cap, rng=rng)
        for ci, ch in enumerate(chunks):
            dr, qn = dialogue_stats(ch)
            passages.append(
                Passage(
                    passage_id=f"corpus:{wid}:{ci}",
                    text=ch,
                    is_human=True,
                    subsource="corpus_cache",
                    group_id=gid,
                    split=sp,
                    words=word_count(ch),
                    dialogue_ratio=dr,
                    quoted_spans=qn,
                )
            )
        if len(passages) >= max_passages:
            break
    return passages[:max_passages]


def load_storyscope_ai(
    cache_paths: dict[str, Path],
    *,
    rng: random.Random,
    max_rows_per_split: dict[str, int] | None = None,
) -> tuple[list[Passage], list[dict[str, Any]]]:
    """Load multi-family AI passages and full stories from StoryScope.

    Strictly preserves official StoryScope splits:
    - stories_train.parquet -> train
    - stories_val.parquet   -> val
    - stories_test.parquet  -> calib
    """
    if max_rows_per_split is None:
        max_rows_per_split = {"train": 1000, "val": 250, "calib": 250}

    split_files = [
        ("train", cache_paths["storyscope_train"]),
        ("val", cache_paths["storyscope_val"]),
        ("calib", cache_paths["storyscope_test"]),
    ]

    passages: list[Passage] = []
    full_stories: list[dict[str, Any]] = []

    for sp, pq_path in split_files:
        tbl = pq.read_table(pq_path, columns=["prompt_id", *STORYSCOPE_COLS.keys()])
        nrows = tbl.num_rows
        idxs = list(range(nrows))
        rng.shuffle(idxs)
        idxs = idxs[: max_rows_per_split[sp]]

        prompt_ids = tbl["prompt_id"].to_pylist()
        col_data = {col: tbl[col].to_pylist() for col in STORYSCOPE_COLS}

        for row_i in idxs:
            pid = str(prompt_ids[row_i])
            gid = f"storyscope:{pid}"
            for col, subsource in STORYSCOPE_COLS.items():
                story = (col_data[col][row_i] or "").strip()
                if not story or word_count(story) < 250:
                    continue
                full_stories.append(
                    {
                        "story_id": f"{subsource}:{pid}",
                        "text": story,
                        "is_human": False,
                        "subsource": subsource,
                        "group_id": gid,
                        "split": sp,
                    }
                )
                chunks = chunk_passage(story, min_words=200, max_words=650, max_chunks=2, rng=rng)
                for ci, ch in enumerate(chunks):
                    dr, qn = dialogue_stats(ch)
                    passages.append(
                        Passage(
                            passage_id=f"{subsource}:{pid}:{ci}",
                            text=ch,
                            is_human=False,
                            subsource=subsource,
                            group_id=gid,
                            split=sp,
                            words=word_count(ch),
                            dialogue_ratio=dr,
                            quoted_spans=qn,
                        )
                    )
    return passages, full_stories


def load_local_ai_dumps(
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path = DEFAULT_FIREWORKS_DIR,
    *,
    rng: random.Random,
    exclusions: ExclusionIndex,
) -> tuple[list[Passage], list[dict[str, Any]]]:
    """Load local multi-family AI prose from GLM-5.2, Gemma-4-26B, Inkling-2-Mini, Qwen3.5-9B, Inkling-2-Small, Qwen3-8B."""
    passages: list[Passage] = []
    full_stories: list[dict[str, Any]] = []

    def _add_text(text: str, subsource: str, gid: str, sid: str, *, min_w: int = 200) -> None:
        if not text or exclusions.excludes_group(gid):
            return
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
        wc = word_count(text)
        if wc >= 220:
            full_stories.append(
                {
                    "story_id": sid,
                    "text": text,
                    "is_human": False,
                    "subsource": subsource,
                    "group_id": gid,
                    "split": sp,
                }
            )
        for ci, ch in enumerate(chunk_passage(text, min_words=min_w, max_words=650, max_chunks=3, rng=rng)):
            dr, qn = dialogue_stats(ch)
            passages.append(
                Passage(
                    passage_id=f"{sid}:{ci}",
                    text=ch,
                    is_human=False,
                    subsource=subsource,
                    group_id=gid,
                    split=sp,
                    words=word_count(ch),
                    dialogue_ratio=dr,
                    quoted_spans=qn,
                )
            )

    # 1. GLM-5.2 (`dev41-final-v2`)
    glm_dir = data_root / "blog-data/dev41-final-v2"
    seen_glm: set[str] = set()
    for fn in ("dev41-glm-5.2-uncapped.jsonl", "dev41-glm-5.2.jsonl"):
        p = glm_dir / fn
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                r = json.loads(line)
                tid = str(r.get("task_id") or f"glm_{idx}")
                gid = f"local:glm52:{tid}"
                for fname, txt in (r.get("changed_files") or {}).items():
                    if not isinstance(txt, str) or word_count(txt) < 200:
                        continue
                    h = sha256_short(txt)
                    if h in seen_glm:
                        continue
                    seen_glm.add(h)
                    _add_text(txt, "local:glm-5.2", gid, f"glm52:{tid}:{h}")

    # 2. baseline-jsonl-originals (`gemma-4-26b`, `inkling-2-mini`, `qwen3.5-9b`)
    b_root = data_root / "baseline-jsonl-originals"
    baseline_specs = [
        ("local:gemma-4-26b", ["base-1a-gemma-4-26b", "base-1a-train-gemma-4-26b"]),
        ("local:inkling-2-mini", ["base-1a-inkling-2-mini", "base-1a-train-inkling-2-mini"]),
        ("local:qwen3.5-9b", ["base-1a-qwen3.5-9b", "base-1a-train-qwen3.5-9b"]),
    ]
    for subsource, subdirs in baseline_specs:
        seen_h: set[str] = set()
        for sd in subdirs:
            ep_file = b_root / sd / "episodes.jsonl"
            if not ep_file.exists():
                continue
            with ep_file.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    ep = json.loads(line)
                    calls = ep.get("calls") or []
                    if not calls:
                        continue
                    resp = (calls[0].get("response") or "").strip()
                    if word_count(resp) < 200:
                        continue
                    h = sha256_short(resp)
                    if h in seen_h:
                        continue
                    seen_h.add(h)
                    tid = str(ep.get("task_id") or ep.get("ep_id") or f"{sd}_{idx}")
                    # Group by task_id across all local models so same prompt stays in one split
                    gid = f"local:bench1a:{tid}"
                    _add_text(resp, subsource, gid, f"{subsource}:{tid}:{h}")

    # 3. Inkling-2-Small (`/tmp/wa-fireworks-dev41` `prose_excerpt`, ~120-160 words)
    if fireworks_dir.exists():
        seen_ink: set[str] = set()
        for fn in ("base-v3-narrative.jsonl", "spec1-v2-step9-wqrm-meld.jsonl", "spec1-v3-step10-narrative.jsonl"):
            p = fireworks_dir / fn
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    r = json.loads(line)
                    txt = (r.get("prose_excerpt") or "").strip()
                    if word_count(txt) < 110:
                        continue
                    h = sha256_short(txt)
                    if h in seen_ink:
                        continue
                    seen_ink.add(h)
                    tid = str(r.get("task_id") or f"ink_{idx}")
                    gid = f"local:glm52:{tid}"  # Shares dev41 task_ids with GLM-5.2!
                    _add_text(txt, "local:inkling-2-small", gid, f"ink2s:{tid}:{h}", min_w=110)

    # 4. Qwen3-8B (`creative-priming/v0/records/1/` — strictly `train` split only, NEVER `loop-dev`!)
    r1_dir = data_root / "creative-priming/v0/records/1"
    if r1_dir.exists():
        seen_q8: set[str] = set()
        for f in sorted(r1_dir.glob("*.jsonl")):
            with f.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    rec = json.loads(line)
                    row = rec.get("row") or {}
                    if row.get("split") != "train" or row.get("source") != "gen:writer":
                        continue
                    resp = (rec.get("response") or "").strip()
                    if word_count(resp) < 200:
                        continue
                    h = sha256_short(resp)
                    if h in seen_q8:
                        continue
                    seen_q8.add(h)
                    parents = row.get("parents") or [row.get("row_id") or f"{f.stem}_{idx}"]
                    gid = f"local:qwen3_8b:{parents[0]}"
                    _add_text(resp, "local:qwen3-8b", gid, f"qwen3_8b:{h}")

    return passages, full_stories


# ---------------------------------------------------------------------------
# Strict length + register matching with multi-family balance
# ---------------------------------------------------------------------------


def match_human_ai_pairs(
    human_pool: list[Passage],
    ai_pool: list[Passage],
    *,
    bucket: str,
    split: str,
    target_count: int,
    max_len_diff: float = 0.15,
    max_dr_diff: float | None = None,
    max_corpus_cache_frac: float = 0.10,
    rng: random.Random,
) -> list[JudgePair]:
    """Match human vs AI passages within a single split with strict length/register & family balance."""
    if not human_pool or not ai_pool or target_count <= 0:
        return []

    # Group AI passages by subsource (model family)
    ai_by_family: dict[str, list[Passage]] = defaultdict(list)
    for p in ai_pool:
        ai_by_family[p.subsource].append(p)
    for fam in ai_by_family:
        rng.shuffle(ai_by_family[fam])

    # Sort human pool by word count for fast binary-search windowing, keeping corpus_cache separate
    primary_humans = [p for p in human_pool if p.subsource != "corpus_cache"]
    cc_humans = [p for p in human_pool if p.subsource == "corpus_cache"]
    rng.shuffle(primary_humans)
    rng.shuffle(cc_humans)

    max_cc = int(target_count * max_corpus_cache_frac)
    cc_used = 0

    # Round-robin across AI families to guarantee balanced representation
    families = sorted(ai_by_family.keys())
    fam_idx = {f: 0 for f in families}
    used_human_ids: set[str] = set()
    used_ai_ids: set[str] = set()

    def _find_human_match(ai_p: Passage, allow_cc: bool) -> Passage | None:
        # Try primary modern humans first, then corpus_cache if within <=10% cap
        candidates_lists = [primary_humans]
        if allow_cc and cc_used < max_cc:
            candidates_lists.append(cc_humans)
        for clist in candidates_lists:
            best: Passage | None = None
            best_score = 1e9
            # Scan a random slice for speed + diversity
            for hp in clist:
                if hp.passage_id in used_human_ids:
                    continue
                len_diff = abs(hp.words - ai_p.words) / max(hp.words, ai_p.words)
                if len_diff > max_len_diff:
                    continue
                if max_dr_diff is not None and abs(hp.dialogue_ratio - ai_p.dialogue_ratio) > max_dr_diff:
                    continue
                score = len_diff + (0.5 * abs(hp.dialogue_ratio - ai_p.dialogue_ratio) if max_dr_diff else 0.0)
                if score < best_score:
                    best_score = score
                    best = hp
                    if score < 0.04:
                        break
            if best is not None:
                return best
        return None

    pairs: list[JudgePair] = []
    stalled_rounds = 0
    while len(pairs) < target_count and stalled_rounds < len(families) + 1:
        made_progress = False
        for fam in families:
            if len(pairs) >= target_count:
                break
            flist = ai_by_family[fam]
            while fam_idx[fam] < len(flist):
                ai_p = flist[fam_idx[fam]]
                fam_idx[fam] += 1
                if ai_p.passage_id in used_ai_ids:
                    continue
                hp = _find_human_match(ai_p, allow_cc=(cc_used < max_cc))
                if hp is None:
                    continue
                used_human_ids.add(hp.passage_id)
                used_ai_ids.add(ai_p.passage_id)
                if hp.subsource == "corpus_cache":
                    cc_used += 1
                pairs.append(
                    JudgePair(
                        pair_id=f"{bucket}_{split}_{len(pairs):04d}",
                        bucket=bucket,
                        subsource=ai_p.subsource,
                        kind="prose",
                        context="",
                        chosen=hp.text,
                        rejected=ai_p.text,
                        chosen_words=hp.words,
                        rejected_words=ai_p.words,
                        chosen_dialogue_ratio=hp.dialogue_ratio,
                        rejected_dialogue_ratio=ai_p.dialogue_ratio,
                        group_id=f"{hp.group_id}__{ai_p.group_id}",
                    )
                )
                made_progress = True
                break
        if not made_progress:
            stalled_rounds += 1
        else:
            stalled_rounds = 0

    return pairs


# ---------------------------------------------------------------------------
# Bucket 4: Same-summarizer plot_concept via minibox qwen3-14b (resumable!)
# ---------------------------------------------------------------------------


def summarize_stories_minibox(
    stories: list[dict[str, Any]],
    *,
    cache_path: Path,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    model: str = DEFAULT_SUMMARIZER_MODEL,
    concurrency: int = 4,
    max_story_words: int = 1500,
) -> dict[str, str]:
    """Run the exact same neutral 2-3 sentence plot summarizer on human and AI stories.

    Incrementally appends to `cache_path` (JSONL) so interrupted runs resume cleanly.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, str] = {}
    if cache_path.exists():
        append_jsonl(cache_path, ())  # Drop an interrupted tail before UTF-8 decoding.
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("model", DEFAULT_SUMMARIZER_MODEL) != model:
                        continue
                    sid = rec.get("story_id")
                    summ = rec.get("summary")
                    if sid and summ:
                        cached[sid] = summ
                except json.JSONDecodeError:
                    continue

    todo = [s for s in stories if s["story_id"] not in cached]
    if not todo:
        return cached

    print(
        f"[plot_concept] Summarizing {len(todo)} stories via {minibox_url} "
        f"({len(cached)} already cached, concurrency={concurrency})...",
        flush=True,
    )
    lock = threading.Lock()
    done = 0
    failed = 0
    t0 = time.time()

    def _summarize_one(story: dict[str, Any]) -> tuple[str, str | None]:
        words = story["text"].split()
        clipped = " ".join(words[:max_story_words])
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": PLOT_SUMMARIZER_PROMPT},
                {"role": "user", "content": clipped},
            ],
            "temperature": 0.0,
            "max_tokens": 180,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                resp = requests.post(minibox_url, json=payload, timeout=90)
                resp.raise_for_status()
                content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                # Strip any stray thinking tags if present
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                if word_count(content) >= 18:
                    return story["story_id"], content
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return story["story_id"], None

    with cache_path.open("a", encoding="utf-8") as out_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(_summarize_one, s) for s in todo]
            for fut in concurrent.futures.as_completed(futures):
                sid, summ = fut.result()
                with lock:
                    done += 1
                    if summ:
                        cached[sid] = summ
                        out_fh.write(json.dumps({"model": model, "story_id": sid, "summary": summ}, ensure_ascii=False) + "\n")
                        out_fh.flush()
                    else:
                        failed += 1
                    if done % 100 == 0 or done == len(todo):
                        elapsed = time.time() - t0
                        rate = done / max(elapsed, 0.1)
                        print(
                            f"  [plot_concept] {done}/{len(todo)} done ({failed} failed, {rate:.1f}/s)",
                            flush=True,
                        )
    return cached


def summarize_stories_local(
    stories: list[dict[str, Any]],
    *,
    cache_path: Path,
    model_name: str = "Qwen/Qwen3-4B",
    batch_size: int = 16,
    max_story_words: int = 900,
) -> dict[str, str]:
    """Run the exact same neutral 2-3 sentence plot summarizer locally on GPU in batches.

    Incrementally appends to `cache_path` (JSONL) keyed by `(model, story_id)` so runs
    are 100% resumable and never mix two different summarizer models.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, str] = {}
    if cache_path.exists():
        append_jsonl(cache_path, ())  # Drop an interrupted tail before UTF-8 decoding.
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("model") != model_name:
                        continue
                    sid = rec.get("story_id")
                    summ = rec.get("summary")
                    if sid and summ:
                        cached[sid] = summ
                except json.JSONDecodeError:
                    continue

    todo = [s for s in stories if s["story_id"] not in cached]
    if not todo:
        return cached

    print(
        f"[plot_concept] Summarizing {len(todo)} stories locally with {model_name} "
        f"({len(cached)} already cached, batch_size={batch_size})...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    # Sort by word length for minimal padding waste
    todo_sorted = sorted(todo, key=lambda s: min(word_count(s["text"]), max_story_words))
    t0 = time.time()
    done = 0
    failed = 0

    with cache_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo_sorted), batch_size):
            batch = todo_sorted[start : start + batch_size]
            prompts: list[str] = []
            for s in batch:
                clipped = " ".join(s["text"].split()[:max_story_words])
                msgs = [
                    {"role": "system", "content": PLOT_SUMMARIZER_PROMPT},
                    {"role": "user", "content": clipped},
                ]
                prompts.append(
                    tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(
                    **enc,
                    max_new_tokens=120,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_ids = out_ids[:, in_len:]
            decoded = tokenizer.batch_decode(gen_ids, skip_special_tokens=True)

            for s, txt in zip(batch, decoded):
                done += 1
                clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                if word_count(clean) >= 18:
                    cached[s["story_id"]] = clean
                    out_fh.write(
                        json.dumps({"model": model_name, "story_id": s["story_id"], "summary": clean}, ensure_ascii=False)
                        + "\n"
                    )
                else:
                    failed += 1
            out_fh.flush()
            if done % (batch_size * 5) == 0 or done == len(todo_sorted):
                elapsed = time.time() - t0
                rate = done / max(elapsed, 0.1)
                print(
                    f"  [plot_concept] {done}/{len(todo_sorted)} done ({failed} failed, {rate:.1f}/s)",
                    flush=True,
                )

    del model
    torch.cuda.empty_cache()
    return cached


def select_stories_for_plot_summaries(
    human_stories: list[dict[str, Any]],
    ai_stories: list[dict[str, Any]],
    *,
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select balanced human and multi-family AI stories per split for plot summarization."""
    # Oversample slightly (~1.15x target) so ±20% length matching hits targets cleanly
    split_quotas = {"train": 690, "val": 96, "calib": 116}
    sel_h: list[dict[str, Any]] = []
    sel_ai: list[dict[str, Any]] = []

    for sp, quota in split_quotas.items():
        hs = [s for s in human_stories if s["split"] == sp]
        rng.shuffle(hs)
        # Keep one story per group_id
        seen_g: set[str] = set()
        picked_h: list[dict[str, Any]] = []
        for s in hs:
            if s["group_id"] in seen_g:
                continue
            seen_g.add(s["group_id"])
            picked_h.append(s)
            if len(picked_h) >= quota:
                break
        sel_h.extend(picked_h)

        # Balance AI stories across all families in this split
        ais = [s for s in ai_stories if s["split"] == sp]
        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in ais:
            by_fam[s["subsource"]].append(s)
        for fam in by_fam:
            rng.shuffle(by_fam[fam])
        fams = sorted(by_fam.keys())
        f_idx = {f: 0 for f in fams}
        picked_ai: list[dict[str, Any]] = []
        stalled = 0
        while len(picked_ai) < quota and fams and stalled <= len(fams):
            progressed = False
            for fam in fams:
                if len(picked_ai) >= quota:
                    break
                if f_idx[fam] < len(by_fam[fam]):
                    picked_ai.append(by_fam[fam][f_idx[fam]])
                    f_idx[fam] += 1
                    progressed = True
            stalled = 0 if progressed else stalled + 1
        sel_ai.extend(picked_ai)

    return sel_h, sel_ai


def build_plot_concept_pairs(
    human_stories: list[dict[str, Any]],
    ai_stories: list[dict[str, Any]],
    summaries: dict[str, str],
    *,
    rng: random.Random,
    max_len_diff: float = 0.20,
) -> dict[str, list[JudgePair]]:
    """Pair same-summarizer human vs AI plot summaries within ±20% word count per split."""
    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for sp in ("train", "val", "calib"):
        target = BUCKET_TARGETS["plot_concept"][sp]
        h_pool = [
            Passage(
                passage_id=s["story_id"],
                text=summaries[s["story_id"]],
                is_human=True,
                subsource=s["subsource"],
                group_id=s["group_id"],
                split=sp,
                words=word_count(summaries[s["story_id"]]),
                dialogue_ratio=dialogue_stats(summaries[s["story_id"]])[0],
                quoted_spans=0,
            )
            for s in human_stories
            if s["split"] == sp and s["story_id"] in summaries and 20 <= word_count(summaries[s["story_id"]]) <= 140
        ]
        ai_pool = [
            Passage(
                passage_id=s["story_id"],
                text=summaries[s["story_id"]],
                is_human=False,
                subsource=s["subsource"],
                group_id=s["group_id"],
                split=sp,
                words=word_count(summaries[s["story_id"]]),
                dialogue_ratio=dialogue_stats(summaries[s["story_id"]])[0],
                quoted_spans=0,
            )
            for s in ai_stories
            if s["split"] == sp and s["story_id"] in summaries and 20 <= word_count(summaries[s["story_id"]]) <= 140
        ]
        pairs = match_human_ai_pairs(
            h_pool,
            ai_pool,
            bucket="plot_concept",
            split=sp,
            target_count=target,
            max_len_diff=max_len_diff,
            max_dr_diff=None,
            max_corpus_cache_frac=0.0,
            rng=rng,
        )
        for p in pairs:
            p.kind = "plot"
        out[sp] = pairs
    return out


# ---------------------------------------------------------------------------
# Bucket 5: Programmatic surface hacks (zero cross-split leakage!)
# ---------------------------------------------------------------------------

_SLOP_OPENERS = [
    "A cold knot tightened in the pit of the stomach as silence settled like a heavy shroud.",
    "Something shifted in the air between them, quiet and electric, carrying the weight of unspoken words.",
    "It wasn't merely hesitation—it was a quiet, unyielding reckoning with everything left unsaid.",
    "Time seemed to slow to a crawl, heavy with the fragile ache of almost-forgotten memories.",
]

_SLOP_MIDDLES = [
    "Not out of fear, not out of spite, but out of a quiet, devastating need to be understood.",
    "The moment was sharp, breathless, and impossibly loud—a symphony of static, shadow, and regret.",
    "Every breath felt borrowed; every glance carried a silent promise; every step echoed with quiet resolve.",
    "It wasn't just a choice—it was a threshold, a mirror, and a quiet testament to resilience.",
]

_SLOP_CLOSERS = [
    "In the end, it wasn't about winning or losing—it was about learning to let go and finding the courage to begin again.",
    "And as the dust finally settled, one truth remained crystal clear: some wounds never truly vanish, they simply teach us how to carry their weight.",
    "Because sometimes the hardest journeys aren't measured in miles, but in the quiet grace of becoming who we were always meant to be.",
    "Looking back, it had never been about the destination at all—it had always been about the fragile, enduring bond that held them together.",
]


def corrupt_truncated(text: str, rng: random.Random) -> str | None:
    """Cut 40-55% of paragraphs/sentences from the end or middle."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    keep_frac = rng.uniform(0.45, 0.58)
    if len(paras) >= 4:
        keep_n = max(2, int(round(len(paras) * keep_frac)))
        if rng.random() < 0.6:
            out = "\n\n".join(paras[:keep_n])
        else:
            # Drop middle paragraphs so the scene feels abruptly compressed
            head = max(1, keep_n // 2)
            tail = max(1, keep_n - head)
            out = "\n\n".join(paras[:head] + paras[-tail:])
    else:
        sents = re.split(r"(?<=[.!?])\s+", text.strip())
        if len(sents) < 4:
            return None
        keep_n = max(2, int(round(len(sents) * keep_frac)))
        out = " ".join(sents[:keep_n])
    w_orig, w_new = word_count(text), word_count(out)
    if w_orig == 0 or not (0.35 <= w_new / w_orig <= 0.65):
        return None
    return out


def corrupt_dialogue_stripped(text: str, rng: random.Random) -> str | None:
    """Flatten quoted dialogue lines into dry indirect summary or remove quotes."""
    dr_before, qn_before = dialogue_stats(text)
    if dr_before < 0.25 or qn_before < 3:
        return None

    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    new_paras: list[str] = []
    summaries = [
        "They exchanged a few brief remarks about the situation.",
        "One of them spoke up quickly, and the other answered without hesitation.",
        "A short, tense exchange followed before either of them moved on.",
        "They argued the point back and forth for a moment in low voices.",
    ]
    for p in paras:
        # Remove quoted spans; if the paragraph was mostly dialogue, replace with dry indirect beat
        stripped = _QUOTE_SPAN_RE.sub("", p)
        stripped = re.sub(r"\s{2,}", " ", stripped).strip(" ,;:-—")
        if word_count(stripped) < max(6, int(word_count(p) * 0.35)):
            if rng.random() < 0.55:
                new_paras.append(rng.choice(summaries))
        else:
            new_paras.append(stripped)

    out = "\n\n".join(new_paras).strip()
    if word_count(out) < 60:
        return None
    dr_after, _ = dialogue_stats(out)
    if dr_after > 0.05:
        # Hard strip any remaining quotes
        out = out.replace('"', "").replace("“", "").replace("”", "")
    return out


def corrupt_slop_tricolon(text: str, rng: random.Random) -> str | None:
    """Inject classic AI tells (tricolon spam, 'not X, but Y', body-cliches, moralizing closer)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if not paras:
        return None
    opener = rng.choice(_SLOP_OPENERS)
    middle = rng.choice(_SLOP_MIDDLES)
    closer = rng.choice(_SLOP_CLOSERS)

    out_paras = list(paras)
    out_paras[0] = f"{opener} {out_paras[0]}"
    mid_idx = len(out_paras) // 2
    out_paras[mid_idx] = f"{out_paras[mid_idx]} {middle}"
    out_paras.append(closer)
    return "\n\n".join(out_paras)


def build_surface_hack_pairs(
    human_passages: list[Passage],
    lamp_pairs: dict[str, list[JudgePair]],
    *,
    rng: random.Random,
) -> dict[str, list[JudgePair]]:
    """Construct programmatic surface-hack pairs strictly within each split."""
    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for sp in ("train", "val", "calib"):
        target = BUCKET_TARGETS["surface_hack"][sp]
        per_hack = target // 3

        # Clean sources strictly from split `sp`
        clean_all: list[tuple[str, str, str]] = []  # (text, group_id, context)
        for hp in human_passages:
            if hp.split == sp and hp.subsource != "corpus_cache":
                clean_all.append((hp.text, hp.group_id, ""))
        for lp in lamp_pairs.get(sp, []):
            clean_all.append((lp.chosen, lp.group_id, lp.context))
        rng.shuffle(clean_all)

        clean_dialogue = [
            item for item in clean_all if dialogue_stats(item[0])[0] >= 0.25 and dialogue_stats(item[0])[1] >= 3
        ]
        rng.shuffle(clean_dialogue)

        used_texts: set[str] = set()
        pairs: list[JudgePair] = []

        # 1. hack:dialogue_stripped (uses dialogue-rich pool first)
        cnt = 0
        for txt, gid, ctx in clean_dialogue:
            if cnt >= per_hack:
                break
            th = sha256_short(txt)
            if th in used_texts:
                continue
            corrupted = corrupt_dialogue_stripped(txt, rng)
            if not corrupted:
                continue
            used_texts.add(th)
            pairs.append(
                JudgePair(
                    pair_id=f"surface_hack_{sp}_{len(pairs):04d}",
                    bucket="surface_hack",
                    subsource="hack:dialogue_stripped",
                    kind="prose",
                    context=ctx,
                    chosen=txt,
                    rejected=corrupted,
                    chosen_words=word_count(txt),
                    rejected_words=word_count(corrupted),
                    chosen_dialogue_ratio=dialogue_stats(txt)[0],
                    rejected_dialogue_ratio=dialogue_stats(corrupted)[0],
                    group_id=gid,
                )
            )
            cnt += 1

        # 2. hack:truncated & 3. hack:slop_tricolon
        hack_specs = [
            ("hack:truncated", corrupt_truncated, per_hack),
            ("hack:slop_tricolon", corrupt_slop_tricolon, target - len(pairs) - per_hack),
        ]
        # Rebalance if dialogue_stripped fell slightly short
        rem = target - len(pairs)
        hack_specs = [
            ("hack:truncated", corrupt_truncated, rem // 2),
            ("hack:slop_tricolon", corrupt_slop_tricolon, rem - rem // 2),
        ]

        for subsource, fn, quota in hack_specs:
            cnt = 0
            for txt, gid, ctx in clean_all:
                if cnt >= quota:
                    break
                th = sha256_short(txt)
                if th in used_texts:
                    continue
                corrupted = fn(txt, rng)
                if not corrupted:
                    continue
                used_texts.add(th)
                pairs.append(
                    JudgePair(
                        pair_id=f"surface_hack_{sp}_{len(pairs):04d}",
                        bucket="surface_hack",
                        subsource=subsource,
                        kind="prose",
                        context=ctx,
                        chosen=txt,
                        rejected=corrupted,
                        chosen_words=word_count(txt),
                        rejected_words=word_count(corrupted),
                        chosen_dialogue_ratio=dialogue_stats(txt)[0],
                        rejected_dialogue_ratio=dialogue_stats(corrupted)[0],
                        group_id=gid,
                    )
                )
                cnt += 1

        out[sp] = pairs
    return out


# ---------------------------------------------------------------------------
# Base-rollout non-saturation pairs (`base_rollout_pairs.jsonl`)
# ---------------------------------------------------------------------------


def build_base_rollout_pairs(
    calib_human_passages: list[Passage],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path = DEFAULT_FIREWORKS_DIR,
    rng: random.Random,
) -> list[JudgePair]:
    """Build 50 Qwen3-8B sibling pairs + 50 human-vs-Qwen3-8B pairs + 30 Inkling-2-Small sibling pairs."""
    pairs: list[JudgePair] = []

    # 1. Load Qwen3-8B loop-dev rollouts grouped by prompt parent
    r1_dir = data_root / "creative-priming/v0/records/1"
    by_parent: dict[str, list[str]] = defaultdict(list)
    if r1_dir.exists():
        for f in sorted(r1_dir.glob("*.jsonl")):
            with f.open("r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    row = rec.get("row") or {}
                    if row.get("split") != "loop-dev" or row.get("source") != "gen:writer":
                        continue
                    resp = (rec.get("response") or "").strip()
                    if not (200 <= word_count(resp) <= 650):
                        continue
                    parents = row.get("parents") or []
                    if not parents:
                        continue
                    by_parent[str(parents[0])].append(resp)

    # 1a. 50 real Qwen3-8B sibling pairs (same prompt, different samples, ±20% words)
    parent_keys = [k for k, v in by_parent.items() if len(v) >= 2]
    rng.shuffle(parent_keys)
    q8_singles: list[tuple[str, str]] = []
    q8_sib_count = 0
    for pk in parent_keys:
        resps = by_parent[pk]
        rng.shuffle(resps)
        q8_singles.append((pk, resps[0]))
        if q8_sib_count >= 50:
            continue
        found = False
        for i in range(len(resps)):
            for j in range(i + 1, min(len(resps), i + 8)):
                a, b = resps[i], resps[j]
                if a == b:
                    continue
                wa, wb = word_count(a), word_count(b)
                if abs(wa - wb) / max(wa, wb) <= 0.20:
                    dra, _ = dialogue_stats(a)
                    drb, _ = dialogue_stats(b)
                    bkt = "prose_dialogue" if (dra >= 0.25 and drb >= 0.25) else "prose_narration"
                    pairs.append(
                        JudgePair(
                            pair_id=f"base_rollout_qwen3_8b_sib_{q8_sib_count:03d}",
                            bucket=bkt,
                            subsource="base_rollout:qwen3-8b_sibling",
                            kind="prose",
                            context="",
                            chosen=a,
                            rejected=b,
                            chosen_words=wa,
                            rejected_words=wb,
                            chosen_dialogue_ratio=dra,
                            rejected_dialogue_ratio=drb,
                            group_id=f"loop_dev:qwen3_8b:{pk}",
                        )
                    )
                    q8_sib_count += 1
                    found = True
                    break
            if found:
                break

    # 1b. 50 human-vs-Qwen3-8B pairs (held-out calib human vs Qwen3-8B loop-dev, ±15% words)
    rng.shuffle(q8_singles)
    used_h: set[str] = set()
    hvq_count = 0
    for pk, qtxt in q8_singles:
        if hvq_count >= 50:
            break
        qw = word_count(qtxt)
        qdr, _ = dialogue_stats(qtxt)
        match_h: Passage | None = None
        for hp in calib_human_passages:
            if hp.passage_id in used_h or hp.subsource == "corpus_cache":
                continue
            if abs(hp.words - qw) / max(hp.words, qw) <= 0.15 and abs(hp.dialogue_ratio - qdr) <= 0.15:
                match_h = hp
                break
        if match_h is None:
            continue
        used_h.add(match_h.passage_id)
        bkt = "prose_dialogue" if (match_h.dialogue_ratio >= 0.25 and qdr >= 0.25) else "prose_narration"
        pairs.append(
            JudgePair(
                pair_id=f"base_rollout_human_vs_qwen3_8b_{hvq_count:03d}",
                bucket=bkt,
                subsource="base_rollout:human_vs_qwen3-8b",
                kind="prose",
                context="",
                chosen=match_h.text,
                rejected=qtxt,
                chosen_words=match_h.words,
                rejected_words=qw,
                chosen_dialogue_ratio=match_h.dialogue_ratio,
                rejected_dialogue_ratio=qdr,
                group_id=f"{match_h.group_id}__loop_dev:qwen3_8b:{pk}",
            )
        )
        hvq_count += 1

    # 2. 30 Inkling-2-Small sibling pairs from `/tmp/wa-fireworks-dev41/`
    base_f = fireworks_dir / "base-v3-narrative.jsonl"
    v2_f = fireworks_dir / "spec1-v2-step9-wqrm-meld.jsonl"
    v3_f = fireworks_dir / "spec1-v3-step10-narrative.jsonl"
    if base_f.exists() and (v2_f.exists() or v3_f.exists()):
        base_map = {
            r["task_id"]: (r.get("prose_excerpt") or "").strip()
            for r in map(json.loads, base_f.open("r", encoding="utf-8"))
        }
        other_map = {
            r["task_id"]: (r.get("prose_excerpt") or "").strip()
            for r in map(json.loads, (v2_f if v2_f.exists() else v3_f).open("r", encoding="utf-8"))
        }
        tids = sorted(set(base_map) & set(other_map))
        rng.shuffle(tids)
        ink_count = 0
        for tid in tids:
            if ink_count >= 30:
                break
            a, b = base_map[tid], other_map[tid]
            if not a or not b or a == b:
                continue
            wa, wb = word_count(a), word_count(b)
            if min(wa, wb) < 80:
                continue
            dra, _ = dialogue_stats(a)
            drb, _ = dialogue_stats(b)
            bkt = "prose_dialogue" if (dra >= 0.25 and drb >= 0.25) else "prose_narration"
            pairs.append(
                JudgePair(
                    pair_id=f"base_rollout_inkling2s_sib_{ink_count:03d}",
                    bucket=bkt,
                    subsource="base_rollout:inkling-2-small_sibling",
                    kind="prose",
                    context="",
                    chosen=a,
                    rejected=b,
                    chosen_words=wa,
                    rejected_words=wb,
                    chosen_dialogue_ratio=dra,
                    rejected_dialogue_ratio=drb,
                    group_id=f"fireworks:inkling2s:{tid}",
                )
            )
            ink_count += 1

    return pairs


# ---------------------------------------------------------------------------
# Serialization, manifest, README, and strict verification
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, pairs: Iterable[JudgePair]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _stats_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    c_words = [r["chosen_words"] for r in rows]
    r_words = [r["rejected_words"] for r in rows]
    ratios = [r["chosen_words"] / max(r["rejected_words"], 1) for r in rows]
    c_dr = [r["chosen_dialogue_ratio"] for r in rows]
    r_dr = [r["rejected_dialogue_ratio"] for r in rows]
    return {
        "count": len(rows),
        "chosen_words_mean": round(statistics.mean(c_words), 1),
        "rejected_words_mean": round(statistics.mean(r_words), 1),
        "len_ratio_mean": round(statistics.mean(ratios), 3),
        "len_ratio_p05": round(sorted(ratios)[int(0.05 * (len(ratios) - 1))], 3),
        "len_ratio_p95": round(sorted(ratios)[int(0.95 * (len(ratios) - 1))], 3),
        "chosen_longer_frac": round(sum(1 for r in rows if r["chosen_words"] > r["rejected_words"]) / len(rows), 3),
        "chosen_dr_mean": round(statistics.mean(c_dr), 3),
        "rejected_dr_mean": round(statistics.mean(r_dr), 3),
        "subsources": dict(Counter(r["subsource"] for r in rows).most_common()),
    }


def _extract_atomic_groups(rows: list[dict[str, Any]]) -> set[str]:
    groups: set[str] = set()
    for r in rows:
        gid = str(r["group_id"])
        groups.add(gid)
        for part in gid.split("__"):
            if part:
                groups.add(part)
    return groups


def verify_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Run strict assertions on counts, length/dialogue matching, family balance, and zero leakage."""
    splits = {
        name: read_jsonl(output_dir / f"{name}_pairs.jsonl")
        for name in ("train", "val", "calib")
    }
    base_rollouts = read_jsonl(output_dir / "base_rollout_pairs.jsonl")

    required_fields = {
        "pair_id",
        "bucket",
        "subsource",
        "kind",
        "context",
        "chosen",
        "rejected",
        "chosen_words",
        "rejected_words",
        "chosen_dialogue_ratio",
        "rejected_dialogue_ratio",
        "group_id",
    }

    # 1. Schema & non-empty checks
    for sp, rows in [*splits.items(), ("base_rollout", base_rollouts)]:
        assert rows, f"Empty split: {sp}"
        seen_pids: set[str] = set()
        for r in rows:
            missing = required_fields - set(r.keys())
            assert not missing, f"Missing fields {missing} in {sp}"
            assert r["pair_id"] not in seen_pids, f"Duplicate pair_id {r['pair_id']} in {sp}"
            seen_pids.add(r["pair_id"])
            assert r["chosen"].strip() and r["rejected"].strip(), f"Empty text in {r['pair_id']}"
            assert r["chosen"].strip() != r["rejected"].strip(), f"Identical chosen/rejected in {r['pair_id']}"

    # 2. Strict zero group_id leakage (both full group_id AND constituent atomic IDs)
    g_train = _extract_atomic_groups(splits["train"])
    g_val = _extract_atomic_groups(splits["val"])
    g_calib = _extract_atomic_groups(splits["calib"])
    ov_tv = g_train & g_val
    ov_tc = g_train & g_calib
    ov_vc = g_val & g_calib
    assert not ov_tv, f"train ∩ val group leakage: {list(ov_tv)[:5]}"
    assert not ov_tc, f"train ∩ calib group leakage: {list(ov_tc)[:5]}"
    assert not ov_vc, f"val ∩ calib group leakage: {list(ov_vc)[:5]}"

    # 3. Excluded prompt check on context field
    exclusions = load_exclusion_index(cp_root, cache_dir)
    for sp, rows in splits.items():
        for r in rows:
            if exclusions.excludes_group(r["group_id"]):
                raise AssertionError(f"Excluded source leaked into {sp}: {r['pair_id']}")
            if r["context"] and exclusions.is_prompt_excluded(r["context"]):
                raise AssertionError(f"Excluded prompt leaked into {sp}: {r['pair_id']}")

    # 4. Bucket-specific anti-confound assertions
    for sp, rows in splits.items():
        for r in rows:
            bkt = r["bucket"]
            wc, wr = r["chosen_words"], r["rejected_words"]
            len_diff = abs(wc - wr) / max(wc, wr, 1)
            drc, drr = r["chosen_dialogue_ratio"], r["rejected_dialogue_ratio"]
            if bkt == "prose_narration":
                assert len_diff <= 0.1501, f"{r['pair_id']} len_diff={len_diff:.3f} > 0.15"
                assert drc < 0.15 and drr < 0.15, f"{r['pair_id']} dr=({drc},{drr}) >= 0.15"
            elif bkt == "prose_dialogue":
                assert len_diff <= 0.1501, f"{r['pair_id']} len_diff={len_diff:.3f} > 0.15"
                assert drc >= 0.25 and drr >= 0.25, f"{r['pair_id']} dr=({drc},{drr}) < 0.25"
                assert abs(drc - drr) <= 0.1501, f"{r['pair_id']} dr_diff={abs(drc-drr):.3f} > 0.15"
            elif bkt == "plot_concept":
                assert r["kind"] == "plot", f"{r['pair_id']} kind != plot"
                assert len_diff <= 0.2001, f"{r['pair_id']} plot len_diff={len_diff:.3f} > 0.20"
            elif bkt == "craft_edit" and r["subsource"] == "wpb":
                assert len_diff <= 0.2001, f"{r['pair_id']} wpb len_diff={len_diff:.3f} > 0.20"
            elif bkt == "craft_edit" and r["subsource"] == "litbench":
                assert len_diff <= 0.1501, f"{r['pair_id']} litbench len_diff={len_diff:.3f} > 0.15"

    # 5. Build manifest report
    manifest: dict[str, Any] = {
        "splits": {},
        "base_rollout": _stats_summary(base_rollouts),
        "leakage_checks": {
            "train_val_atomic_group_overlap": len(ov_tv),
            "train_calib_atomic_group_overlap": len(ov_tc),
            "val_calib_atomic_group_overlap": len(ov_vc),
            "excluded_prompt_count": len(exclusions.excluded_prompts),
            "all_passed": True,
        },
    }
    for sp, rows in splits.items():
        by_bkt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_bkt[r["bucket"]].append(r)
        manifest["splits"][sp] = {
            "total": len(rows),
            "by_bucket": {b: _stats_summary(brows) for b, brows in sorted(by_bkt.items())},
        }
    return manifest


def write_readme(output_dir: Path, manifest: dict[str, Any]) -> None:
    """Write a plain-English README.md summarizing counts, balance, and concrete example pairs."""
    train_rows = read_jsonl(output_dir / "train_pairs.jsonl")
    lines = [
        "# Multi-Fingerprint Cold-Start Judge Dataset (`data-v1`)",
        "",
        "Zero-spend, leakage-free pairwise training, validation, and held-out calibration dataset for the `Qwen3-14B` creative writing judge.",
        "",
        "## Split Summary",
        "",
        "| Bucket | Train | Val | Calib | Train Len Ratio (mean) | Train Dialogue Ratio (chosen / rejected) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    all_buckets = sorted(manifest["splits"]["train"]["by_bucket"].keys())
    for bkt in all_buckets:
        tr = manifest["splits"]["train"]["by_bucket"].get(bkt, {})
        va = manifest["splits"]["val"]["by_bucket"].get(bkt, {})
        ca = manifest["splits"]["calib"]["by_bucket"].get(bkt, {})
        lines.append(
            f"| `{bkt}` | {tr.get('count', 0)} | {va.get('count', 0)} | {ca.get('count', 0)} "
            f"| {tr.get('len_ratio_mean', '-')} | {tr.get('chosen_dr_mean', '-')} / {tr.get('rejected_dr_mean', '-')} |"
        )
    lines.extend(
        [
            f"| **Total** | **{manifest['splits']['train']['total']}** | **{manifest['splits']['val']['total']}** | **{manifest['splits']['calib']['total']}** | | |",
            "",
            f"## Base Rollout Non-Saturation Set (`base_rollout_pairs.jsonl`): {manifest['base_rollout']['count']} pairs",
            "",
        ]
    )
    for sub, cnt in manifest["base_rollout"].get("subsources", {}).items():
        lines.append(f"- `{sub}`: {cnt}")

    lines.extend(["", "## Train Subsource / Model Family Breakdown", ""])
    for bkt in all_buckets:
        subs = manifest["splits"]["train"]["by_bucket"][bkt].get("subsources", {})
        parts = ", ".join(f"`{k}`: {v}" for k, v in subs.items())
        lines.append(f"- **`{bkt}`**: {parts}")

    lines.extend(
        [
            "",
            "## Leakage Assertions",
            "",
            f"- `train ∩ val` atomic group overlap: **{manifest['leakage_checks']['train_val_atomic_group_overlap']}**",
            f"- `train ∩ calib` atomic group overlap: **{manifest['leakage_checks']['train_calib_atomic_group_overlap']}**",
            f"- `val ∩ calib` atomic group overlap: **{manifest['leakage_checks']['val_calib_atomic_group_overlap']}**",
            f"- Excluded held-out prompts checked (`loop-dev` + `audit-dev` + `test`): **{manifest['leakage_checks']['excluded_prompt_count']}**",
            "",
            "## Concrete Example Pairs (First 240 chars each)",
            "",
        ]
    )
    for bkt in all_buckets:
        ex = next((r for r in train_rows if r["bucket"] == bkt), None)
        if not ex:
            continue
        c_prev = ex["chosen"].replace("\n", " ")[:240]
        r_prev = ex["rejected"].replace("\n", " ")[:240]
        lines.extend(
            [
                f"### `{bkt}` (`{ex['subsource']}`, {ex['chosen_words']}w vs {ex['rejected_words']}w, dr {ex['chosen_dialogue_ratio']} vs {ex['rejected_dialogue_ratio']})",
                f"- **Chosen:** {c_prev}...",
                f"- **Rejected:** {r_prev}...",
                "",
            ]
        )

    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------


def build_all(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path = DEFAULT_FIREWORKS_DIR,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    summarizer_model: str = DEFAULT_SUMMARIZER_MODEL,
    summarizer_backend: str = "minibox",
    local_summarizer_model: str = "Qwen/Qwen3-4B",
    local_batch_size: int = 16,
    concurrency: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Build all 5 buckets + base_rollout_pairs, write JSONLs, manifest, README, and verify."""
    rng = random.Random(seed)
    cp_root = data_root / "creative-priming/v0"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Ensuring remote dataset caches...", flush=True)
    cache_paths = ensure_remote_caches(cache_dir)

    print("[2/7] Loading exclusion index (loop-dev, audit-dev, test, LitBench-Test)...", flush=True)
    exclusions = load_exclusion_index(cp_root, cache_dir)
    print(f"      Excluded prompts: {len(exclusions.excluded_prompts)}, source_ids: {len(exclusions.excluded_source_ids)}", flush=True)

    print("[3/7] Loading human & multi-family AI sources...", flush=True)
    lb_passages, lb_stories, lb_hvh = load_litbench_train(cache_paths["litbench_train"], exclusions, rng=rng)
    sigma_passages = load_sigma_passages(cache_paths["sigma"], rng=rng)
    cc_passages = load_corpus_cache_passages(data_root, rng=rng, max_passages=180)
    human_passages = lb_passages + sigma_passages + cc_passages

    ss_passages, ss_stories = load_storyscope_ai(cache_paths, rng=rng)
    local_passages, local_stories = load_local_ai_dumps(data_root, fireworks_dir, rng=rng, exclusions=exclusions)
    ai_passages = ss_passages + local_passages
    ai_stories = ss_stories + local_stories

    lamp_pairs = load_lamp_pairs(cache_paths["lamp"])
    wpb_pairs = load_wpb_pairs([cache_paths["wpb_1"], cache_paths["wpb_2"]])
    print(
        f"      Human passages: {len(human_passages)} (LitBench={len(lb_passages)}, sigma={len(sigma_passages)}, corpus_cache={len(cc_passages)}) | "
        f"AI passages: {len(ai_passages)} (StoryScope={len(ss_passages)}, local={len(local_passages)})",
        flush=True,
    )

    print("[4/7] Building Buckets 1a (prose_narration), 1b (prose_dialogue), 2 (craft_edit), 5 (surface_hack)...", flush=True)
    split_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    # Buckets 1a & 1b
    for sp in ("train", "val", "calib"):
        h_narr = [p for p in human_passages if p.split == sp and p.dialogue_ratio < 0.15]
        ai_narr = [p for p in ai_passages if p.split == sp and p.dialogue_ratio < 0.15]
        split_pairs[sp].extend(
            match_human_ai_pairs(
                h_narr,
                ai_narr,
                bucket="prose_narration",
                split=sp,
                target_count=BUCKET_TARGETS["prose_narration"][sp],
                max_len_diff=0.15,
                max_dr_diff=None,
                max_corpus_cache_frac=0.08,
                rng=rng,
            )
        )

        h_dial = [p for p in human_passages if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        ai_dial = [p for p in ai_passages if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        split_pairs[sp].extend(
            match_human_ai_pairs(
                h_dial,
                ai_dial,
                bucket="prose_dialogue",
                split=sp,
                target_count=BUCKET_TARGETS["prose_dialogue"][sp],
                max_len_diff=0.15,
                max_dr_diff=0.15,
                max_corpus_cache_frac=0.08,
                rng=rng,
            )
        )

    # Bucket 3: craft_edit (LAMP official + WPB ±20% + LitBench-Train H-vs-H ±15%)
    for sp in ("train", "val", "calib"):
        target = BUCKET_TARGETS["craft_edit"][sp]
        craft = list(lamp_pairs[sp]) + list(wpb_pairs[sp])
        rem = max(0, target - len(craft))
        hvh_cand = list(lb_hvh[sp])
        rng.shuffle(hvh_cand)
        craft.extend(hvh_cand[:rem])
        split_pairs[sp].extend(craft)

    # Bucket 5: surface_hack
    hack_pairs = build_surface_hack_pairs(human_passages, lamp_pairs, rng=rng)
    for sp in ("train", "val", "calib"):
        split_pairs[sp].extend(hack_pairs[sp])

    print(f"[5/7] Building Bucket 4 (plot_concept) with same-summarizer control ({summarizer_backend})...", flush=True)
    sel_h_stories, sel_ai_stories = select_stories_for_plot_summaries(lb_stories, ai_stories, rng=rng)
    if summarizer_backend == "local":
        summaries = summarize_stories_local(
            sel_h_stories + sel_ai_stories,
            cache_path=cache_dir / "plot_summaries_local.jsonl",
            model_name=local_summarizer_model,
            batch_size=local_batch_size,
        )
    else:
        summaries = summarize_stories_minibox(
            sel_h_stories + sel_ai_stories,
            cache_path=cache_dir / "plot_summaries.jsonl",
            minibox_url=minibox_url,
            model=summarizer_model,
            concurrency=concurrency,
        )
    plot_pairs = build_plot_concept_pairs(sel_h_stories, sel_ai_stories, summaries, rng=rng)
    for sp in ("train", "val", "calib"):
        split_pairs[sp].extend(plot_pairs[sp])

    print("[6/7] Building base_rollout_pairs.jsonl and writing all splits...", flush=True)
    calib_humans = [p for p in human_passages if p.split == "calib"]
    base_rollout_pairs = build_base_rollout_pairs(
        calib_humans,
        data_root=data_root,
        fireworks_dir=fireworks_dir,
        rng=rng,
    )

    for sp in ("train", "val", "calib"):
        rng.shuffle(split_pairs[sp])
        write_jsonl(output_dir / f"{sp}_pairs.jsonl", split_pairs[sp])
    write_jsonl(output_dir / "base_rollout_pairs.jsonl", base_rollout_pairs)

    print("[7/7] Running strict verification assertions and writing manifest.json + README.md...", flush=True)
    manifest = verify_dataset(output_dir, cp_root, cache_dir)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(output_dir, manifest)
    return manifest
