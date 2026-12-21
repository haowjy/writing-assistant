"""Source loaders, exclusion index, plot summarizers, and minibox tagger for judge datasets."""

from __future__ import annotations

import concurrent.futures
import hashlib
import html
import json
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
import requests

from writing_assistant.episode.store import append_jsonl
from writing_assistant.priming.judge.corruptions import (
    normalize_pair_headings,
    strip_flawed_fictions_end_residue,
    strip_leading_headings,
)

DEFAULT_DATA_ROOT = Path("/data/jimyao/research/writing-assistant")
DEFAULT_CP_ROOT = DEFAULT_DATA_ROOT / "creative-priming/v0"
DEFAULT_CACHE_DIR = DEFAULT_CP_ROOT / "judge/cache"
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

ROYALROAD_PRE2022_SHARDS = (
    "data/train-00030-of-00047.parquet",
    "data/train-00036-of-00047.parquet",
    "data/train-00042-of-00047.parquet",
)
ROYALROAD_CUTOFF_DATE = "2022-11-30"
LITRPG_KEYWORDS = ("litrpg", "gamelit", "progression", "stat")

ALLOWED_GENRES = (
    "fantasy",
    "scifi",
    "literary",
    "thriller",
    "romance",
    "horror",
    "historical",
    "comedy",
    "drama",
    "other",
)
ALLOWED_MEDIUMS = ("prose", "screenplay", "webserial", "short_story")
ALLOWED_POVS = ("first", "third", "script", "other")
ALLOWED_TONES = ("dark", "light", "neutral", "melancholic", "tense", "comedic")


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
    tag_hash: str = ""


@dataclass
class JudgePair:
    pair_id: str
    bucket: str
    subsource: str
    kind: str  # "prose" | "plot" | "continuity"
    context: str
    chosen: str
    rejected: str
    chosen_words: int
    rejected_words: int
    chosen_dialogue_ratio: float
    rejected_dialogue_ratio: float
    group_id: str
    chosen_source: str = ""
    chosen_tags: dict[str, str] = field(default_factory=dict)
    rejected_tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Text metrics, chunking, split assignment, and exclusion index
# ---------------------------------------------------------------------------

_QUOTE_SPAN_RE = re.compile(r'"[^"\n]{2,}"|“[^”\n]{2,}”')
_PROMPT_TAG_RE = re.compile(r"^\s*(\[[A-Za-z]{1,4}\]\s*)+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_WS_RE = re.compile(r"\s+")
_HEADER_LINE_RE = re.compile(
    r"^\s*(#{1,6}\s+|\*{2,}.*\*{2,}\s*$|---+\s*$|===+\s*$|chapter\s+\w+|part\s+\w+|edit\s*:|thanks for the gold|r/\w+)",
    re.IGNORECASE,
)
STOCK_CAST_RE = re.compile(r"\b(?:Ysolde|Lio|Bren|Corin|Orin|Dace|Mira|Tam|Jory|Fennick|Ash)\b")
_TITLE_SAFE_SENT_SPLIT_RE = re.compile(
    r"(?<!\bMr)(?<!\bMrs)(?<!\bMs)(?<!\bDr)(?<!\bSt)(?<!\bProf)(?<!\bCapt)(?<!\bSgt)"
    r"(?<!\bLt)(?<!\bGen)(?<!\bRev)(?<!\bCol)(?<!\bSr)(?<!\bJr)(?<=[.!?\"”])\s+(?=[A-Z\"“])"
)


def sha256_short(text: str, length: int = 12) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:length]


def normalize_prompt(text: str) -> str:
    t = _PROMPT_TAG_RE.sub("", text or "").lower()
    t = _NON_ALNUM_RE.sub(" ", t)
    return _MULTI_WS_RE.sub(" ", t).strip()


def word_count(text: str) -> int:
    return len(text.split())


def dialogue_stats(text: str) -> tuple[float, int]:
    """Return `(dialogue_ratio, quoted_span_count)`."""
    if not text:
        return 0.0, 0
    spans = _QUOTE_SPAN_RE.findall(text)
    quoted_chars = sum(len(s) for s in spans)
    return min(1.0, round(quoted_chars / len(text), 4)), len(spans)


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
        if not p or _HEADER_LINE_RE.match(p):
            continue
        if p.startswith(("```", "|", "http://", "https://")):
            continue
        low = p.lower()
        if low.startswith(("edit:", "edit 1:", "edit 2:", "if you liked this", "check out my sub", "r/")):
            break
        cleaned.append(p)
    return cleaned


def is_clean_prose(text: str, min_words: int = 180, max_words: int = 680) -> bool:
    wc = word_count(text)
    if wc < min_words or wc > max_words:
        return False
    if "```" in text or text.count("|") > 6:
        return False
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines:
        bullet_lines = sum(1 for ln in lines if ln.startswith(("- ", "* ", "• ", "1. ", "2. ")))
        if bullet_lines / len(lines) > 0.35:
            return False
    low = text[:160].lower()
    return not any(
        bad in low
        for bad in ("here is a story", "here's a story", "sure, here", "certainly! here", "as an ai", "fun brief.")
    )


def chunk_passage(
    text: str,
    *,
    min_words: int = 200,
    max_words: int = 650,
    target_words: int = 380,
    max_chunks: int = 4,
    rng: random.Random | None = None,
) -> list[str]:
    """Chunk a story cleanly on paragraph boundaries into `min_words..max_words` passages."""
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


def assign_split_by_group(
    group_id: str,
    *,
    train_prob: float = 0.80,
    val_prob: float = 0.10,
    salt: str = "ral-judge-v1",
) -> str:
    """Deterministically assign a `group_id` to `train` / `val` / `calib`."""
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

    def excludes_group(self, group_id: str) -> bool:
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
        return len(norm) >= 48 and norm[:64] in self.excluded_prompt_prefixes


def load_exclusion_index(
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> ExclusionIndex:
    """Load held-out prompt texts and source IDs from `loop-dev`, `audit-dev`, and `test`.

    `SAA-Lab/LitBench-Test` is never ingested; we only load `SAA-Lab/LitBench-Train` and
    rely on SAA-Lab's published train/test split.
    """
    _ = cache_dir
    excluded_prompts: set[str] = set()
    excluded_prefixes: set[str] = set()
    excluded_source_ids: set[str] = set()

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

    return ExclusionIndex(
        excluded_prompts=excluded_prompts,
        excluded_prompt_prefixes=excluded_prefixes,
        excluded_source_ids=excluded_source_ids,
    )


# ---------------------------------------------------------------------------
# Remote dataset caching
# ---------------------------------------------------------------------------


def ensure_caches(cache_dir: Path = DEFAULT_CACHE_DIR, *, cache_only: bool = False) -> dict[str, Any]:
    """Download and cache all active HF/GitHub datasets under `cache_dir` (or resolve local files when `cache_only`)."""
    if cache_only:
        paths: dict[str, Any] = {
            "lamp": cache_dir / "LAMP-train-val-test.json",
            "sigma": cache_dir / "sigma/data/test.jsonl",
            "litbench_train": cache_dir / "litbench_train/data/train-00000-of-00001.parquet",
            "storyscope_train": cache_dir / "storyscope/stories_train.parquet",
            "storyscope_val": cache_dir / "storyscope/stories_val.parquet",
            "storyscope_test": cache_dir / "storyscope/stories_test.parquet",
            "royalroad_shards": [cache_dir / "royalroad" / shard for shard in ROYALROAD_PRE2022_SHARDS],
            "moviesum_train": cache_dir / "moviesum/train.jsonl",
            "moviesum_val": cache_dir / "moviesum/val.jsonl",
            "moviesum_test": cache_dir / "moviesum/test.jsonl",
            "chapterbreak": cache_dir / "chapterbreak/chapterbreak_ctx_2048.json",
            "flawed_fictions": cache_dir / "flawed_fictions/data/flawed_fictions-00000-of-00001.parquet",
            "flawed_fictions_long": cache_dir / "flawed_fictions/data/flawed_fictions_long-00000-of-00001.parquet",
        }
        missing: list[str] = []
        for k, v in paths.items():
            items = v if isinstance(v, list) else [v]
            for item in items:
                if not Path(item).exists():
                    missing.append(f"{k}:{item}")
        if missing:
            raise FileNotFoundError(f"Missing cached dataset files in cache-only mode: {missing}")
        return paths

    from huggingface_hub import hf_hub_download

    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {}

    lamp_path = cache_dir / "LAMP-train-val-test.json"
    if not lamp_path.exists():
        resp = requests.get(LAMP_RAW_URL, timeout=60)
        resp.raise_for_status()
        lamp_path.write_bytes(resp.content)
    paths["lamp"] = lamp_path

    paths["sigma"] = Path(
        hf_hub_download("sigma-ai-research/creative_writing", "data/test.jsonl", repo_type="dataset", local_dir=cache_dir / "sigma")
    )
    paths["litbench_train"] = Path(
        hf_hub_download("SAA-Lab/LitBench-Train", "data/train-00000-of-00001.parquet", repo_type="dataset", local_dir=cache_dir / "litbench_train")
    )
    for split_name in ("train", "val", "test"):
        paths[f"storyscope_{split_name}"] = Path(
            hf_hub_download("jjrussell10/storyscope", f"stories_{split_name}.parquet", repo_type="dataset", local_dir=cache_dir / "storyscope")
        )
    paths["royalroad_shards"] = [
        Path(hf_hub_download("OmniAICreator/RoyalRoad-1.61M", shard, repo_type="dataset", local_dir=cache_dir / "royalroad"))
        for shard in ROYALROAD_PRE2022_SHARDS
    ]
    for split_name in ("train", "val", "test"):
        paths[f"moviesum_{split_name}"] = Path(
            hf_hub_download("rohitsaxena/MovieSum", f"{split_name}.jsonl", repo_type="dataset", local_dir=cache_dir / "moviesum")
        )
    paths["chapterbreak"] = Path(
        hf_hub_download("simsun131/chapterbreak", "chapterbreak_ctx_2048.json", repo_type="dataset", local_dir=cache_dir / "chapterbreak")
    )
    paths["flawed_fictions"] = Path(
        hf_hub_download("kahuja/flawed-fictions", "data/flawed_fictions-00000-of-00001.parquet", repo_type="dataset", local_dir=cache_dir / "flawed_fictions")
    )
    paths["flawed_fictions_long"] = Path(
        hf_hub_download("kahuja/flawed-fictions", "data/flawed_fictions_long-00000-of-00001.parquet", repo_type="dataset", local_dir=cache_dir / "flawed_fictions")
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
        gid = f"lamp:{sha256_short(instr.lower())}"
        wc, wr = word_count(chosen), word_count(rejected)
        if min(wc, wr) < 40:
            continue
        drc, _ = dialogue_stats(chosen)
        drr, _ = dialogue_stats(rejected)
        out[sp].append(
            JudgePair(
                pair_id=f"lamp_{sp}_{idx:04d}",
                bucket="craft_quality",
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
                chosen_source="lamp",
            )
        )
    return out


def load_litbench_train(
    parquet_path: Path,
    exclusions: ExclusionIndex,
    *,
    rng: random.Random,
    max_human_stories: int = 3500,
    max_hvh_pairs: int = 400,
    excluded_source_ids: frozenset[str] = frozenset(),
    preferred_story_ids: set[str] | None = None,
) -> tuple[list[Passage], list[dict[str, Any]], dict[str, list[JudgePair]]]:
    """Load LitBench-Train human prose chunks, full stories for plot summarization, and H-vs-H pairs."""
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

    for idx in indices:
        if excluded_source_ids and f"litbench:{idx}" in excluded_source_ids:
            continue
        prompt = prompts[idx] or ""
        if exclusions.is_prompt_excluded(prompt):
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
        if ts and ts[:4].isdigit() and int(ts[:4]) >= 2023:
            continue

        if sum(len(v) for v in hvh_pairs.values()) < max_hvh_pairs and gid not in seen_hvh_groups and upv >= 15:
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
                        bucket="craft_quality",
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
                        chosen_source="litbench",
                    )
                )
                seen_hvh_groups.add(gid)

        if upv < 20:
            continue
        shash = sha256_short(c_story)
        if shash in seen_story_hashes:
            continue
        sid = f"litbench:{shash}"
        is_pref = bool(preferred_story_ids and sid in preferred_story_ids)

        if len(full_stories) >= max_human_stories and not is_pref:
            if not preferred_story_ids and sum(len(v) for v in hvh_pairs.values()) >= max_hvh_pairs:
                break
            continue

        seen_story_hashes.add(shash)

        if word_count(c_story) >= 250:
            full_stories.append(
                {
                    "story_id": sid,
                    "text": c_story,
                    "is_human": True,
                    "subsource": "litbench",
                    "group_id": gid,
                    "split": sp,
                }
            )

        if len(full_stories) <= max_human_stories:
            for ci, ch in enumerate(chunk_passage(c_story, min_words=200, max_words=650, max_chunks=2, rng=rng)):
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
    """Load modern human prose from `sigma-ai-research/creative_writing`."""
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


def load_storyscope_ai(
    cache_paths: dict[str, Any],
    *,
    rng: random.Random,
    max_rows_per_split: dict[str, int] | None = None,
    preferred_story_ids: set[str] | None = None,
) -> tuple[list[Passage], list[dict[str, Any]]]:
    """Load multi-family AI passages and full stories from StoryScope preserving official splits."""
    if max_rows_per_split is None:
        max_rows_per_split = {"train": 1000, "val": 250, "calib": 250}

    passages: list[Passage] = []
    full_stories: list[dict[str, Any]] = []
    for sp, key in (("train", "storyscope_train"), ("val", "storyscope_val"), ("calib", "storyscope_test")):
        tbl = pq.read_table(cache_paths[key], columns=["prompt_id", *STORYSCOPE_COLS.keys()])
        all_idxs = list(range(tbl.num_rows))
        rng.shuffle(all_idxs)
        sampled_set = set(all_idxs[: max_rows_per_split[sp]])
        prompt_ids = tbl["prompt_id"].to_pylist()
        col_data = {col: tbl[col].to_pylist() for col in STORYSCOPE_COLS}

        for row_i in all_idxs:
            pid = str(prompt_ids[row_i])
            in_sample = row_i in sampled_set
            if not in_sample:
                if not preferred_story_ids:
                    continue
                if not any(f"{sub}:{pid}" in preferred_story_ids for sub in STORYSCOPE_COLS.values()):
                    continue
            gid = f"storyscope:{pid}"
            for col, subsource in STORYSCOPE_COLS.items():
                sid = f"{subsource}:{pid}"
                if not in_sample and (not preferred_story_ids or sid not in preferred_story_ids):
                    continue
                story = (col_data[col][row_i] or "").strip()
                if not story or word_count(story) < 250:
                    continue
                full_stories.append(
                    {
                        "story_id": sid,
                        "text": story,
                        "is_human": False,
                        "subsource": subsource,
                        "group_id": gid,
                        "split": sp,
                    }
                )
                if in_sample:
                    for ci, ch in enumerate(chunk_passage(story, min_words=200, max_words=650, max_chunks=2, rng=rng)):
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
    fireworks_dir: Path | None = None,
    *,
    rng: random.Random,
    exclusions: ExclusionIndex,
    drop_stock_casts: bool = False,
    group_by_project: bool = False,
) -> tuple[list[Passage], list[dict[str, Any]]]:
    """Load local multi-family AI prose from local dumps (strictly honoring `exclusions`)."""
    passages: list[Passage] = []
    full_stories: list[dict[str, Any]] = []

    def _add_text(
        text: str,
        subsource: str,
        gid: str,
        sid: str,
        *,
        min_w: int = 200,
        excl_gid: str | None = None,
    ) -> None:
        if not text or exclusions.excludes_group(excl_gid or gid) or exclusions.excludes_group(gid):
            return
        if drop_stock_casts and STOCK_CAST_RE.search(text):
            return
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
        if word_count(text) >= 220:
            full_stories.append(
                {"story_id": sid, "text": text, "is_human": False, "subsource": subsource, "group_id": gid, "split": sp}
            )
        for ci, ch in enumerate(chunk_passage(text, min_words=min_w, max_words=650, max_chunks=3, rng=rng)):
            if drop_stock_casts and STOCK_CAST_RE.search(ch):
                continue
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
                raw_gid = f"local:glm52:{tid}"
                gid = f"local:glm52:{tid.split('/')[0]}" if group_by_project else raw_gid
                for txt in (r.get("changed_files") or {}).values():
                    if not isinstance(txt, str) or word_count(txt) < 200:
                        continue
                    h = sha256_short(txt)
                    if h not in seen_glm:
                        seen_glm.add(h)
                        _add_text(txt, "local:glm-5.2", gid, f"glm52:{tid}:{h}", excl_gid=raw_gid)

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
                    _add_text(resp, subsource, f"local:bench1a:{tid}", f"{subsource}:{tid}:{h}")

    if fireworks_dir is not None and fireworks_dir.exists():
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
                    raw_gid = f"local:glm52:{tid}"
                    gid = f"local:glm52:{tid.split('/')[0]}" if group_by_project else raw_gid
                    _add_text(txt, "local:inkling-2-small", gid, f"ink2s:{tid}:{h}", min_w=110, excl_gid=raw_gid)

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
                    _add_text(resp, "local:qwen3-8b", f"local:qwen3_8b:{parents[0]}", f"qwen3_8b:{h}")

    return passages, full_stories


def _parse_rr_tags(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if x]
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x).strip() for x in parsed if x]
        except json.JSONDecodeError:
            return [t.strip() for t in raw.split(",") if t.strip()]
    return []


def _is_rr_litrpg(tags: list[str]) -> bool:
    return any(any(k in t.lower() for k in LITRPG_KEYWORDS) for t in tags)


def _rr_primary_genre(tags: list[str]) -> str:
    low = {t.lower() for t in tags}
    for genre, kws in (
        ("scifi", ("sci-fi", "cyberpunk", "space opera", "post apocalyptic")),
        ("horror", ("horror", "psychological", "grimdark")),
        ("thriller", ("mystery", "thriller", "intrigue")),
        ("romance", ("romance",)),
        ("comedy", ("comedy", "satire")),
        ("historical", ("historical",)),
        ("drama", ("drama", "slice of life", "tragedy", "contemporary")),
        ("fantasy", ("fantasy", "high fantasy", "low fantasy", "urban fantasy", "magic")),
    ):
        if any(x in low for x in kws):
            return genre
    return "other"


def load_royalroad_data(
    shard_paths: list[Path],
    *,
    rng: random.Random,
    quality_targets: dict[str, int],
    max_good_passages: int = 3600,
    max_litrpg_frac: float = 0.25,
    max_passages_per_fiction: int = 4,
    normalize_typo: bool = False,
) -> tuple[list[Passage], dict[str, list[JudgePair]]]:
    """Load pre-Nov-2022 original RoyalRoad passages (LitRPG-capped) + good-vs-weak pairs."""
    cols = [
        "fiction_id", "chapter_id", "release_datetime", "is_original",
        "tags", "followers", "favorites", "average_views", "text",
    ]
    good_non_litrpg: list[tuple[Passage, str, bool]] = []
    good_litrpg: list[tuple[Passage, str, bool]] = []
    weak_pool: list[tuple[Passage, str, bool]] = []
    fic_good_counts: Counter[str] = Counter()
    fic_weak_counts: Counter[str] = Counter()
    seen_hashes: set[str] = set()

    for spath in shard_paths:
        tbl = pq.read_table(spath, columns=cols)
        idxs = list(range(tbl.num_rows))
        rng.shuffle(idxs)
        orig_col = tbl["is_original"].to_pylist()
        dt_col = tbl["release_datetime"].to_pylist()
        fid_col = tbl["fiction_id"].to_pylist()
        cid_col = tbl["chapter_id"].to_pylist()
        tags_col = tbl["tags"].to_pylist()
        fol_col = tbl["followers"].to_pylist()
        fav_col = tbl["favorites"].to_pylist()
        views_col = tbl["average_views"].to_pylist()
        text_col = tbl["text"].to_pylist()

        for i in idxs:
            if orig_col[i] != 1 or not dt_col[i] or str(dt_col[i]) >= ROYALROAD_CUTOFF_DATE:
                continue
            fid = str(fid_col[i])
            fol = int(fol_col[i] or 0)
            fav = float(fav_col[i] or 0.0)
            views = int(views_col[i] or 0)

            is_good = fol >= 50 and fav >= 10
            is_weak = fol <= 3 and fav <= 1 and views <= 400
            if not is_good and not is_weak:
                continue
            if is_good and fic_good_counts[fid] >= max_passages_per_fiction:
                continue
            if is_weak and (fic_weak_counts[fid] >= 2 or len(weak_pool) >= 2200):
                continue

            raw_txt = (text_col[i] or "").strip()
            if len(raw_txt) < 1200:
                continue
            tags = _parse_rr_tags(tags_col[i])
            is_litrpg = _is_rr_litrpg(tags)
            genre = _rr_primary_genre(tags)
            gid = f"rr:{fid}"
            sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)

            for ci, ch in enumerate(chunk_passage(raw_txt, min_words=220, max_words=640, max_chunks=2, rng=rng)):
                ch = strip_leading_headings(ch)
                if not is_clean_prose(ch, 210, 650) or ch.count("[") > 6 or ch.count("]") > 6:
                    continue
                h = sha256_short(ch)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                dr, qn = dialogue_stats(ch)
                p = Passage(
                    passage_id=f"rr:{fid}:{cid_col[i]}:{ci}",
                    text=ch,
                    is_human=True,
                    subsource="royalroad",
                    group_id=gid,
                    split=sp,
                    words=word_count(ch),
                    dialogue_ratio=dr,
                    quoted_spans=qn,
                )
                if is_good:
                    fic_good_counts[fid] += 1
                    (good_litrpg if is_litrpg else good_non_litrpg).append((p, genre, is_litrpg))
                    if fic_good_counts[fid] >= max_passages_per_fiction:
                        break
                else:
                    fic_weak_counts[fid] += 1
                    weak_pool.append((p, genre, is_litrpg))
                    if fic_weak_counts[fid] >= 2:
                        break

    rng.shuffle(good_non_litrpg)
    rng.shuffle(good_litrpg)
    good_passages: list[Passage] = []
    good_for_quality: dict[str, list[tuple[Passage, str, bool]]] = defaultdict(list)

    for sp in ("train", "val", "calib"):
        non_lit = [item for item in good_non_litrpg if item[0].split == sp]
        lit = [item for item in good_litrpg if item[0].split == sp]
        sp_cap = int(max_good_passages * (0.80 if sp == "train" else 0.10))
        non_lit_take = non_lit[: int(sp_cap * (1.0 - max_litrpg_frac)) + 100]
        max_lit_allowed = int(len(non_lit_take) * (max_litrpg_frac / (1.0 - max_litrpg_frac)))
        combined = non_lit_take + lit[: min(len(lit), max_lit_allowed)]
        rng.shuffle(combined)
        for p, genre, is_lit in combined[:sp_cap]:
            good_passages.append(p)
            good_for_quality[sp].append((p, genre, is_lit))

    rr_quality_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}
    weak_by_split_genre: dict[tuple[str, str], list[tuple[Passage, bool]]] = defaultdict(list)
    for wp, wgenre, wlit in weak_pool:
        weak_by_split_genre[(wp.split, wgenre)].append((wp, wlit))
    for k in weak_by_split_genre:
        rng.shuffle(weak_by_split_genre[k])

    for sp in ("train", "val", "calib"):
        target = quality_targets[sp]
        max_lit_pairs = int(target * max_litrpg_frac)
        lit_pairs = 0
        used_weak: set[str] = set()
        used_good_fics: set[str] = set()
        cands = list(good_for_quality[sp])
        rng.shuffle(cands)

        for gp, ggenre, glit in cands:
            if len(rr_quality_pairs[sp]) >= target:
                break
            if (glit and lit_pairs >= max_lit_pairs) or gp.group_id in used_good_fics:
                continue
            best_w: Passage | None = None
            best_diff = 1e9
            for wp, wlit in weak_by_split_genre.get((sp, ggenre), []):
                if wp.passage_id in used_weak or wp.group_id == gp.group_id:
                    continue
                if wlit and not glit and lit_pairs >= max_lit_pairs:
                    continue
                ld = abs(gp.words - wp.words) / max(gp.words, wp.words)
                if ld <= 0.15 and ld < best_diff:
                    best_diff, best_w = ld, wp
                    if ld < 0.04:
                        break
            if best_w is None:
                continue
            used_weak.add(best_w.passage_id)
            used_good_fics.add(gp.group_id)
            if glit:
                lit_pairs += 1
            pair = JudgePair(
                pair_id=f"rr_qual_{sp}_{len(rr_quality_pairs[sp]):04d}",
                bucket="craft_quality",
                subsource="royalroad:quality",
                kind="prose",
                context="",
                chosen=gp.text,
                rejected=best_w.text,
                chosen_words=gp.words,
                rejected_words=best_w.words,
                chosen_dialogue_ratio=gp.dialogue_ratio,
                rejected_dialogue_ratio=best_w.dialogue_ratio,
                group_id=f"{gp.group_id}__{best_w.group_id}",
                chosen_source="royalroad",
            )
            normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
            if normed is not None:
                rr_quality_pairs[sp].append(normed)

    return good_passages, rr_quality_pairs


def _detok_ptb(text: str) -> str:
    if not text:
        return ""
    s = html.unescape(text)
    s = s.replace("-LRB-", "(").replace("-RRB-", ")").replace("-LSB-", "[").replace("-RSB-", "]")
    s = s.replace("``", '"').replace("''", '"')
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+('s|'t|'re|'ve|'ll|'d|'m|n't)\b", r"\1", s, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", s).strip()


def _parse_moviesum_scenes(xml_str: str) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    valid_tags = ("stage_direction", "scene_description", "character", "parenthetical", "dialogue")
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        for rs in re.findall(r"<scene>(.*?)</scene>", xml_str, flags=re.DOTALL):
            blocks = [
                (tag, txt)
                for tag, body in re.findall(
                    r"<(stage_direction|scene_description|character|parenthetical|dialogue)>(.*?)</\1>",
                    rs,
                    flags=re.DOTALL,
                )
                if (txt := _detok_ptb(body))
            ]
            if blocks:
                scenes.append({"blocks": blocks})
        return scenes

    for sc in root.findall(".//scene"):
        blocks = [
            (child.tag.strip().lower(), txt)
            for child in sc
            if child.tag.strip().lower() in valid_tags and (txt := _detok_ptb("".join(child.itertext())))
        ]
        if blocks:
            scenes.append({"blocks": blocks})
    return scenes


def _render_scene_screenplay(scene: dict[str, Any]) -> str:
    lines: list[str] = []
    i = 0
    blocks = scene["blocks"]
    while i < len(blocks):
        tag, txt = blocks[i]
        if tag == "stage_direction":
            lines.append(txt.upper())
        elif tag in ("scene_description", "dialogue"):
            lines.append(txt)
        elif tag == "character":
            block_lines = [txt.upper()]
            j = i + 1
            while j < len(blocks) and blocks[j][0] in ("parenthetical", "dialogue"):
                block_lines.append(blocks[j][1])
                j += 1
            lines.append("\n".join(block_lines))
            i = j
            continue
        i += 1
    return "\n\n".join(lines).strip()


def _render_scene_prose_compatible(scene: dict[str, Any]) -> str:
    paras: list[str] = []
    i = 0
    blocks = scene["blocks"]
    while i < len(blocks):
        tag, txt = blocks[i]
        if tag == "stage_direction":
            i += 1
            continue
        if tag == "scene_description":
            paras.append(txt)
        elif tag == "character":
            speaker = txt.title()
            j = i + 1
            paren = ""
            dial_parts: list[str] = []
            while j < len(blocks) and blocks[j][0] in ("parenthetical", "dialogue"):
                if blocks[j][0] == "parenthetical":
                    paren = blocks[j][1].strip("() ").strip()
                else:
                    dial_parts.append(blocks[j][1])
                j += 1
            if dial_parts:
                spoken = " ".join(dial_parts).strip().strip('"')
                paras.append(f'{speaker} ({paren}): "{spoken}"' if paren else f'{speaker}: "{spoken}"')
            i = j
            continue
        elif tag == "dialogue":
            paras.append(f'"{txt.strip().strip(chr(34))}"')
        i += 1
    return "\n\n".join(paras).strip()


def load_moviesum_data(
    cache_paths: dict[str, Any],
    *,
    rng: random.Random,
    continuity_targets: dict[str, int],
    min_year: int = 1980,
    max_excerpts_per_film: int = 2,
    normalize_typo: bool = False,
    bucket: str = "craft_quality",
    kind: str = "prose",
) -> tuple[list[Passage], dict[str, list[JudgePair]]]:
    """Load MovieSum (`year >= 1980`): clean script excerpts + long-context continuity pairs."""
    split_map = {
        "train": cache_paths["moviesum_train"],
        "val": cache_paths["moviesum_val"],
        "calib": cache_paths["moviesum_test"],
    }
    passages: list[Passage] = []
    continuity_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for sp, path in split_map.items():
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                m = re.search(r"_(\d{4})$", str(r.get("movie_name") or ""))
                if (int(m.group(1)) if m else 0) >= min_year:
                    rows.append(r)

        rng.shuffle(rows)
        cont_target = continuity_targets[sp]
        max_passages_sp = 1100 if sp == "train" else 220
        sp_passages = 0

        for r in rows:
            imdb_id = str(r.get("imdb_id") or sha256_short(str(r.get("movie_name"))))
            gid = f"moviesum:{imdb_id}"
            scenes = _parse_moviesum_scenes(r.get("script") or "")
            if len(scenes) < 12:
                continue

            if sp_passages < max_passages_sp:
                rendered_prose = [_render_scene_prose_compatible(sc) for sc in scenes]
                windows: list[str] = []
                cur: list[str] = []
                cur_w = 0
                for rp in rendered_prose:
                    rw = word_count(rp)
                    if rw < 15:
                        continue
                    if 240 <= rw <= 640:
                        windows.append(rp)
                        continue
                    if cur_w + rw > 640:
                        if 240 <= cur_w <= 640:
                            windows.append("\n\n".join(cur))
                        cur, cur_w = ([rp], rw) if rw <= 640 else ([], 0)
                    else:
                        cur.append(rp)
                        cur_w += rw
                        if cur_w >= 340:
                            windows.append("\n\n".join(cur))
                            cur, cur_w = [], 0
                if 240 <= cur_w <= 640:
                    windows.append("\n\n".join(cur))

                rng.shuffle(windows)
                added = 0
                for wi, wtxt in enumerate(windows):
                    if added >= max_excerpts_per_film:
                        break
                    wtxt = strip_leading_headings(wtxt)
                    if not is_clean_prose(wtxt, 220, 650):
                        continue
                    dr, qn = dialogue_stats(wtxt)
                    passages.append(
                        Passage(
                            passage_id=f"moviesum:{imdb_id}:{wi}",
                            text=wtxt,
                            is_human=True,
                            subsource="moviesum",
                            group_id=gid,
                            split=sp,
                            words=word_count(wtxt),
                            dialogue_ratio=dr,
                            quoted_spans=qn,
                        )
                    )
                    added += 1
                    sp_passages += 1

            if len(continuity_pairs[sp]) < cont_target:
                rendered_sc = [_render_scene_screenplay(sc) for sc in scenes]
                sc_words = [word_count(s) for s in rendered_sc]
                cand_ks = [
                    k for k in range(5, len(rendered_sc) - 5) if 260 <= sc_words[k] <= 650 and sum(sc_words[:k]) >= 1500
                ]
                rng.shuffle(cand_ks)
                made_pair = False
                for k in cand_ks[:5]:
                    gold = strip_leading_headings(rendered_sc[k])
                    gw = word_count(gold)
                    if not (250 <= gw <= 660):
                        continue
                    neg_ks = [
                        j
                        for j in range(len(rendered_sc))
                        if abs(j - k) >= 6
                        and 250 <= sc_words[j] <= 660
                        and abs(sc_words[j] - gw) / max(sc_words[j], gw) <= 0.20
                    ]
                    if not neg_ks:
                        continue
                    neg = strip_leading_headings(rendered_sc[rng.choice(neg_ks)])
                    nw = word_count(neg)
                    if neg == gold or abs(nw - gw) / max(nw, gw) > 0.20:
                        continue
                    ctx_parts: list[str] = []
                    ctx_w = 0
                    for p_idx in range(k - 1, -1, -1):
                        pw = sc_words[p_idx]
                        if ctx_w + pw > 2000 and ctx_w >= 1100:
                            break
                        ctx_parts.append(rendered_sc[p_idx])
                        ctx_w += pw
                        if ctx_w >= 1800:
                            break
                    ctx_parts.reverse()
                    ctx_text = "\n\n".join(ctx_parts).strip()
                    if word_count(ctx_text) < 900:
                        continue
                    pair = JudgePair(
                        pair_id=f"moviesum_cont_{sp}_{len(continuity_pairs[sp]):04d}",
                        bucket=bucket,
                        subsource="moviesum:continuity",
                        kind=kind,
                        context=ctx_text,
                        chosen=gold,
                        rejected=neg,
                        chosen_words=gw,
                        rejected_words=nw,
                        chosen_dialogue_ratio=dialogue_stats(gold)[0],
                        rejected_dialogue_ratio=dialogue_stats(neg)[0],
                        group_id=gid,
                        chosen_source="moviesum",
                    )
                    normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
                    if normed is not None:
                        continuity_pairs[sp].append(normed)
                        made_pair = True
                        break
                if made_pair and sp_passages >= max_passages_sp and len(continuity_pairs[sp]) >= cont_target:
                    break

    return passages, continuity_pairs


def load_chapterbreak_ao3(
    cb_path: Path,
    *,
    rng: random.Random,
    continuity_targets: dict[str, int],
    max_passages_per_work: int = 2,
    normalize_typo: bool = False,
    bucket: str = "craft_quality",
    kind: str = "prose",
    fix_title_splits: bool = False,
) -> tuple[list[Passage], dict[str, list[JudgePair]]]:
    """Load ChapterBreak AO3 split (PG-19 skipped): continuity pairs + clean prose chunks."""
    raw = json.loads(cb_path.read_text(encoding="utf-8"))
    ao3: dict[str, list[dict[str, Any]]] = raw.get("ao3") or {}
    work_ids = sorted(ao3.keys())
    rng.shuffle(work_ids)

    passages: list[Passage] = []
    cont_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for wid in work_ids:
        items = ao3[wid]
        if not items:
            continue
        gid = f"cb_ao3:{wid}"
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)

        if len(cont_pairs[sp]) < continuity_targets[sp]:
            rng.shuffle(items)
            for item in items:
                ctx = strip_leading_headings(item.get("ctx") or "")
                pos = strip_leading_headings(item.get("pos") or "")
                negs = item.get("negs") or []
                pw = word_count(pos)
                if not ctx or not pos or not negs or pw < 80:
                    continue
                best_neg: str | None = None
                best_ld = 1e9
                for nraw in negs:
                    nc = strip_leading_headings(nraw or "")
                    nw = word_count(nc)
                    if nw < 80 or nc == pos:
                        continue
                    ld = abs(pw - nw) / max(pw, nw)
                    if ld <= 0.20 and ld < best_ld:
                        best_ld, best_neg = ld, nc
                if best_neg is None:
                    continue
                ctx_words = ctx.split()
                if len(ctx_words) > 1400:
                    ctx = " ".join(ctx_words[-1400:])
                pair = JudgePair(
                    pair_id=f"cb_ao3_{sp}_{len(cont_pairs[sp]):04d}",
                    bucket=bucket,
                    subsource="chapterbreak:ao3",
                    kind=kind,
                    context=ctx,
                    chosen=pos,
                    rejected=best_neg,
                    chosen_words=pw,
                    rejected_words=word_count(best_neg),
                    chosen_dialogue_ratio=dialogue_stats(pos)[0],
                    rejected_dialogue_ratio=dialogue_stats(best_neg)[0],
                    group_id=gid,
                    chosen_source="chapterbreak_ao3",
                )
                normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
                if normed is not None:
                    cont_pairs[sp].append(normed)
                    break

        added = 0
        for ii, item in enumerate(items[:2]):
            if added >= max_passages_per_work:
                break
            ctx_raw = strip_leading_headings(item.get("ctx") or "")
            chunks = chunk_passage(ctx_raw, min_words=220, max_words=640, max_chunks=1, rng=rng)
            if not chunks and word_count(ctx_raw) >= 240:
                sents = (
                    _TITLE_SAFE_SENT_SPLIT_RE.split(ctx_raw)
                    if fix_title_splits
                    else re.split(r"(?<=[.!?\"”])\s+(?=[A-Z\"“])", ctx_raw)
                )
                cur_s: list[str] = []
                cur_w = 0
                sent_chunks: list[str] = []
                for s in sents:
                    sw = word_count(s)
                    if cur_w + sw > 460 and cur_w >= 240:
                        sent_chunks.append("\n\n".join(" ".join(cur_s[k : k + 3]) for k in range(0, len(cur_s), 3)))
                        cur_s, cur_w = [s], sw
                    else:
                        cur_s.append(s)
                        cur_w += sw
                if 240 <= cur_w <= 600:
                    sent_chunks.append("\n\n".join(" ".join(cur_s[k : k + 3]) for k in range(0, len(cur_s), 3)))
                if sent_chunks:
                    chunks = [rng.choice(sent_chunks)]

            for ci, ch in enumerate(chunks):
                ch = strip_leading_headings(ch)
                if not is_clean_prose(ch, 210, 650):
                    continue
                dr, qn = dialogue_stats(ch)
                passages.append(
                    Passage(
                        passage_id=f"cb_ao3:{wid}:{ii}:{ci}",
                        text=ch,
                        is_human=True,
                        subsource="chapterbreak_ao3",
                        group_id=gid,
                        split=sp,
                        words=word_count(ch),
                        dialogue_ratio=dr,
                        quoted_spans=qn,
                    )
                )
                added += 1
                if added >= max_passages_per_work:
                    break

    return passages, cont_pairs


def _clean_html_story(raw: str) -> str:
    if not raw:
        return ""
    s = html.unescape(raw)
    s = re.sub(r"</p>\s*<p[^>]*>", "\n\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return strip_leading_headings(s.strip())


def _ff_word_shingles(text: str, n: int = 6) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z']+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def load_flawed_fictions_pairs(
    short_path: Path,
    long_path: Path,
    *,
    rng: random.Random,
    targets: dict[str, int],
    normalize_typo: bool = False,
    bucket: str = "craft_quality",
    kind: str = "prose",
    strip_end_residue: bool = False,
    split_by_family: bool = False,
    prefer_same_family: bool = False,
) -> dict[str, list[JudgePair]]:
    """Pair clean (`cont_error == 0`) vs human-verified plot-hole (`cont_error == 1`) stories."""
    if not split_by_family and not prefer_same_family:
        clean_by_split: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        flaw_by_split: dict[str, list[tuple[str, str, int]]] = defaultdict(list)

        for path in (short_path, long_path):
            tbl = pq.read_table(path)
            for story, err, eid in zip(tbl["story"].to_pylist(), tbl["cont_error"].to_pylist(), tbl["example_id"].to_pylist()):
                txt = _clean_html_story(story or "")
                if strip_end_residue:
                    txt = strip_flawed_fictions_end_residue(txt)
                wc = word_count(txt)
                if wc < 180 or wc > 1300:
                    continue
                gid = f"ff:{eid}"
                sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
                if str(err).startswith("0"):
                    clean_by_split[sp].append((gid, txt, wc))
                elif str(err).startswith("1"):
                    flaw_by_split[sp].append((gid, txt, wc))

        out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}
        for sp in ("train", "val", "calib"):
            target = targets[sp]
            cleans = list(clean_by_split[sp])
            flaws = list(flaw_by_split[sp])
            rng.shuffle(cleans)
            rng.shuffle(flaws)
            used_flaw: set[str] = set()

            for cgid, ctxt, cw in cleans:
                if len(out[sp]) >= target:
                    break
                best: tuple[str, str, int] | None = None
                best_ld = 1e9
                for fgid, ftxt, fw in flaws:
                    if fgid in used_flaw:
                        continue
                    ld = abs(cw - fw) / max(cw, fw)
                    if ld <= 0.15 and ld < best_ld:
                        best_ld, best = ld, (fgid, ftxt, fw)
                        if ld < 0.04:
                            break
                if best is None:
                    continue
                fgid, ftxt, fw = best
                used_flaw.add(fgid)
                pair = JudgePair(
                    pair_id=f"flawed_fictions_{sp}_{len(out[sp]):04d}",
                    bucket=bucket,
                    subsource="flawed_fictions",
                    kind=kind,
                    context="",
                    chosen=ctxt,
                    rejected=ftxt,
                    chosen_words=cw,
                    rejected_words=fw,
                    chosen_dialogue_ratio=dialogue_stats(ctxt)[0],
                    rejected_dialogue_ratio=dialogue_stats(ftxt)[0],
                    group_id=f"{cgid}__{fgid}",
                    chosen_source="flawed_fictions",
                )
                normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
                if normed is not None:
                    out[sp].append(normed)
        return out

    # v3 path: strip end residue, cluster near-duplicate story families, assign whole family to one split,
    # and prefer clean-vs-flawed minimal pairs from the same story family.
    records: list[dict[str, Any]] = []
    for path in (short_path, long_path):
        tbl = pq.read_table(path)
        for story, err, eid in zip(tbl["story"].to_pylist(), tbl["cont_error"].to_pylist(), tbl["example_id"].to_pylist()):
            txt = _clean_html_story(story or "")
            if strip_end_residue:
                txt = strip_flawed_fictions_end_residue(txt)
            wc = word_count(txt)
            label = 0 if str(err).startswith("0") else (1 if str(err).startswith("1") else -1)
            if label < 0 or wc < 180:
                continue
            records.append(
                {
                    "eid": str(eid),
                    "label": label,
                    "text": txt,
                    "words": wc,
                    "shingles": _ff_word_shingles(txt, n=6),
                }
            )

    parent = list(range(len(records)))

    def _find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        sh_i = records[i]["shingles"]
        if not sh_i:
            continue
        for j in range(i + 1, len(records)):
            sh_j = records[j]["shingles"]
            if not sh_j:
                continue
            ov = len(sh_i & sh_j) / min(len(sh_i), len(sh_j))
            if ov >= 0.30:
                ri, rj = _find(i), _find(j)
                if ri != rj:
                    parent[ri] = rj

    families: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, rec in enumerate(records):
        families[_find(i)].append(rec)

    fam_by_split: dict[str, list[tuple[str, list[dict[str, Any]]]]] = defaultdict(list)
    for members in families.values():
        min_eid = min(m["eid"] for m in members)
        fam_gid = f"ff_fam:{min_eid}"
        sp = assign_split_by_group(fam_gid, train_prob=0.80, val_prob=0.10)
        fam_by_split[sp].append((fam_gid, members))

    out = {"train": [], "val": [], "calib": []}
    for sp in ("train", "val", "calib"):
        target = targets[sp]
        fams = list(fam_by_split[sp])
        rng.shuffle(fams)
        used_eids: set[str] = set()
        rem_cleans: list[tuple[str, dict[str, Any]]] = []
        rem_flaws: list[tuple[str, dict[str, Any]]] = []

        def _make_pair(c_fam: str, c_rec: dict[str, Any], f_fam: str, f_rec: dict[str, Any]) -> JudgePair | None:
            pair = JudgePair(
                pair_id=f"flawed_fictions_{sp}_{len(out[sp]):04d}",
                bucket=bucket,
                subsource="flawed_fictions",
                kind=kind,
                context="",
                chosen=c_rec["text"],
                rejected=f_rec["text"],
                chosen_words=c_rec["words"],
                rejected_words=f_rec["words"],
                chosen_dialogue_ratio=dialogue_stats(c_rec["text"])[0],
                rejected_dialogue_ratio=dialogue_stats(f_rec["text"])[0],
                group_id=c_fam if c_fam == f_fam else f"{c_fam}__{f_fam}",
                chosen_source="flawed_fictions",
            )
            normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
            if normed is None:
                return None
            ld = abs(normed.chosen_words - normed.rejected_words) / max(normed.chosen_words, normed.rejected_words, 1)
            if ld > 0.15:
                return None
            return normed

        # Pass 1: same-family clean-vs-flawed minimal pairs
        if prefer_same_family:
            for fam_gid, members in fams:
                if len(out[sp]) >= target:
                    break
                cs = [m for m in members if m["label"] == 0 and m["words"] <= 1300]
                fs = [m for m in members if m["label"] == 1 and m["words"] <= 1300]
                if not cs or not fs:
                    continue
                best_pair_cand: tuple[float, dict[str, Any], dict[str, Any]] | None = None
                for c_rec in cs:
                    for f_rec in fs:
                        ld = abs(c_rec["words"] - f_rec["words"]) / max(c_rec["words"], f_rec["words"], 1)
                        if ld > 0.15:
                            continue
                        sh_c, sh_f = c_rec["shingles"], f_rec["shingles"]
                        ov = len(sh_c & sh_f) / max(1, min(len(sh_c), len(sh_f))) if sh_c and sh_f else 0.0
                        if best_pair_cand is None or ov > best_pair_cand[0]:
                            best_pair_cand = (ov, c_rec, f_rec)
                if best_pair_cand is not None:
                    _, c_rec, f_rec = best_pair_cand
                    normed = _make_pair(fam_gid, c_rec, fam_gid, f_rec)
                    if normed is not None:
                        out[sp].append(normed)
                        used_eids.add(c_rec["eid"])
                        used_eids.add(f_rec["eid"])

        # Pass 2: cross-family pairs within the same split to fill remaining quota
        for fam_gid, members in fams:
            for m in members:
                if m["eid"] in used_eids or m["words"] > 1300:
                    continue
                if m["label"] == 0:
                    rem_cleans.append((fam_gid, m))
                else:
                    rem_flaws.append((fam_gid, m))

        rng.shuffle(rem_cleans)
        rng.shuffle(rem_flaws)
        used_flaw_fams: set[str] = set()
        used_clean_fams: set[str] = set()
        for c_fam, c_rec in rem_cleans:
            if len(out[sp]) >= target:
                break
            if c_fam in used_clean_fams:
                continue
            best_f: tuple[str, dict[str, Any]] | None = None
            best_ld = 1e9
            for f_fam, f_rec in rem_flaws:
                if f_rec["eid"] in used_eids or f_fam in used_flaw_fams or f_fam == c_fam:
                    continue
                ld = abs(c_rec["words"] - f_rec["words"]) / max(c_rec["words"], f_rec["words"], 1)
                if ld <= 0.15 and ld < best_ld:
                    best_ld, best_f = ld, (f_fam, f_rec)
                    if ld < 0.04:
                        break
            if best_f is None:
                continue
            f_fam, f_rec = best_f
            normed = _make_pair(c_fam, c_rec, f_fam, f_rec)
            if normed is not None:
                out[sp].append(normed)
                used_eids.add(c_rec["eid"])
                used_eids.add(f_rec["eid"])
                used_clean_fams.add(c_fam)
                used_flaw_fams.add(f_fam)
    return out


def load_cached_plot_summaries(
    cache_path: Path,
    *,
    model: str | None = None,
) -> dict[str, str]:
    """Read cached plot summaries from a JSONL file without making any network or GPU calls."""
    cached: dict[str, str] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if model is not None and rec.get("model", DEFAULT_SUMMARIZER_MODEL) != model:
                continue
            if rec.get("story_id") and rec.get("summary"):
                cached[str(rec["story_id"])] = str(rec["summary"])
    return cached


def load_cached_tags(
    cache_paths: Iterable[Path],
    *,
    model: str = DEFAULT_SUMMARIZER_MODEL,
) -> dict[str, dict[str, str]]:
    """Read cached passage tags from one or more JSONL files without writing or calling minibox."""
    cached: dict[str, dict[str, str]] = {}
    for cache_path in cache_paths:
        if not cache_path.exists():
            continue
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if (
                    rec.get("model", DEFAULT_SUMMARIZER_MODEL) == model
                    and rec.get("sha256")
                    and isinstance(rec.get("tags"), dict)
                ):
                    cached.setdefault(str(rec["sha256"]), _normalize_tag_dict(rec["tags"]))
    return cached


# ---------------------------------------------------------------------------
# Plot summarizers & uniform minibox metadata tagger (resumable JSONL caches)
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
    """Run neutral 2-3 sentence plot summarizer via minibox OpenAI endpoint (resumable)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, str] = {}
    if cache_path.exists():
        append_jsonl(cache_path, ())
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("model", DEFAULT_SUMMARIZER_MODEL) == model and rec.get("story_id") and rec.get("summary"):
                        cached[rec["story_id"]] = rec["summary"]
                except json.JSONDecodeError:
                    continue

    todo = [s for s in stories if s["story_id"] not in cached]
    if not todo:
        return cached

    lock = threading.Lock()
    done = failed = 0
    t0 = time.time()

    def _summarize_one(story: dict[str, Any]) -> tuple[str, str | None]:
        clipped = " ".join(story["text"].split()[:max_story_words])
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
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                if word_count(content) >= 18:
                    return story["story_id"], content
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return story["story_id"], None

    with cache_path.open("a", encoding="utf-8") as out_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(_summarize_one, s) for s in todo]):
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
                        rate = done / max(time.time() - t0, 0.1)
                        print(f"  [plot_concept] {done}/{len(todo)} done ({failed} failed, {rate:.1f}/s)", flush=True)
    return cached


def summarize_stories_local(
    stories: list[dict[str, Any]],
    *,
    cache_path: Path,
    model_name: str = "Qwen/Qwen3-4B",
    batch_size: int = 16,
    max_story_words: int = 900,
) -> dict[str, str]:
    """Run neutral 2-3 sentence plot summarizer locally on GPU in batches (resumable)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, str] = {}
    if cache_path.exists():
        append_jsonl(cache_path, ())
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("model") == model_name and rec.get("story_id") and rec.get("summary"):
                        cached[rec["story_id"]] = rec["summary"]
                except json.JSONDecodeError:
                    continue

    todo = [s for s in stories if s["story_id"] not in cached]
    if not todo:
        return cached

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    todo_sorted = sorted(todo, key=lambda s: min(word_count(s["text"]), max_story_words))
    with cache_path.open("a", encoding="utf-8") as out_fh:
        for start in range(0, len(todo_sorted), batch_size):
            batch = todo_sorted[start : start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": PLOT_SUMMARIZER_PROMPT},
                        {"role": "user", "content": " ".join(s["text"].split()[:max_story_words])},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                for s in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
            in_len = enc["input_ids"].shape[1]
            with torch.inference_mode():
                out_ids = model.generate(**enc, max_new_tokens=120, do_sample=False, pad_token_id=tokenizer.pad_token_id)
            decoded = tokenizer.batch_decode(out_ids[:, in_len:], skip_special_tokens=True)
            for s, txt in zip(batch, decoded):
                clean = re.sub(r"<think>.*?</think>", "", txt, flags=re.DOTALL).strip()
                if word_count(clean) >= 18:
                    cached[s["story_id"]] = clean
                    out_fh.write(json.dumps({"model": model_name, "story_id": s["story_id"], "summary": clean}, ensure_ascii=False) + "\n")
            out_fh.flush()

    del model
    torch.cuda.empty_cache()
    return cached


TAGGER_BATCH_SYSTEM_PROMPT = (
    "Classify each numbered fiction/script excerpt. Output ONLY one line per item, no header or extra text:\n"
    "ID|genre|trope(2-4 words)|medium|pov|tone\n"
    "Allowed genre: fantasy,scifi,literary,thriller,romance,horror,historical,comedy,drama,other\n"
    "Allowed medium: prose,screenplay,webserial,short_story\n"
    "Allowed pov: first,third,script,other\n"
    "Allowed tone: dark,light,neutral,melancholic,tense,comedic"
)

TAGGER_SINGLE_SYSTEM_PROMPT = (
    'Classify the excerpt. Reply with compact JSON ONLY, no markdown fences: '
    '{"genre":"fantasy|scifi|literary|thriller|romance|horror|historical|comedy|drama|other",'
    '"trope":"<2-4 word trope>","medium":"prose|screenplay|webserial|short_story",'
    '"pov":"first|third|script|other","tone":"dark|light|neutral|melancholic|tense|comedic"}'
)


def _normalize_tag_dict(raw: dict[str, Any]) -> dict[str, str]:
    genre = str(raw.get("genre") or "other").strip().lower()
    medium = str(raw.get("medium") or "prose").strip().lower()
    pov = str(raw.get("pov") or "other").strip().lower()
    tone = str(raw.get("tone") or "neutral").strip().lower()
    trope = re.sub(r"\s+", " ", str(raw.get("trope") or "general").strip().lower())[:48] or "general"
    return {
        "genre": genre if genre in ALLOWED_GENRES else "other",
        "trope": trope,
        "medium": medium if medium in ALLOWED_MEDIUMS else "prose",
        "pov": pov if pov in ALLOWED_POVS else "other",
        "tone": tone if tone in ALLOWED_TONES else "neutral",
    }


def tag_passages_minibox(
    texts: Iterable[str],
    *,
    cache_path: Path,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    model: str = DEFAULT_SUMMARIZER_MODEL,
    concurrency: int = 4,
    batch_size: int = 10,
) -> dict[str, dict[str, str]]:
    """Tag unique passage texts via minibox (`enable_thinking=False`, resumable JSONL cache)."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, str]] = {}
    if cache_path.exists():
        append_jsonl(cache_path, ())
        with cache_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    if rec.get("model", DEFAULT_SUMMARIZER_MODEL) == model and rec.get("sha256") and isinstance(rec.get("tags"), dict):
                        cached[rec["sha256"]] = _normalize_tag_dict(rec["tags"])
                except json.JSONDecodeError:
                    continue

    todo_map: dict[str, str] = {}
    for txt in texts:
        h = sha256_short(txt, length=64)
        if h not in cached and h not in todo_map:
            todo_map[h] = txt
    todo_items = list(todo_map.items())
    if not todo_items:
        return cached

    batches = [todo_items[i : i + batch_size] for i in range(0, len(todo_items), batch_size)]
    lock = threading.Lock()
    done_passages = failed_passages = 0
    t0 = time.time()

    def _tag_single(h: str, txt: str) -> tuple[str, dict[str, str] | None]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": TAGGER_SINGLE_SYSTEM_PROMPT},
                {"role": "user", "content": " ".join(txt.split()[:140])},
            ],
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                resp = requests.post(minibox_url, json=payload, timeout=60)
                resp.raise_for_status()
                content = re.sub(r"<think>.*?</think>", "", (resp.json()["choices"][0]["message"].get("content") or ""), flags=re.DOTALL).strip()
                m = re.search(r"\{.*\}", content, flags=re.DOTALL)
                if m:
                    return h, _normalize_tag_dict(json.loads(m.group(0)))
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return h, None

    def _tag_batch(batch: list[tuple[str, str]]) -> list[tuple[str, dict[str, str] | None]]:
        body = "\n\n".join(f"[{idx}] {' '.join(txt.split()[:100])}" for idx, (_, txt) in enumerate(batch))
        payload = {
            "model": model,
            "messages": [{"role": "system", "content": TAGGER_BATCH_SYSTEM_PROMPT}, {"role": "user", "content": body}],
            "temperature": 0.0,
            "max_tokens": max(240, 26 * len(batch)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        parsed: dict[int, dict[str, str]] = {}
        for attempt in range(3):
            try:
                resp = requests.post(minibox_url, json=payload, timeout=120)
                resp.raise_for_status()
                content = re.sub(r"<think>.*?</think>", "", (resp.json()["choices"][0]["message"].get("content") or ""), flags=re.DOTALL).strip()
                for ln in content.splitlines():
                    if "|" not in ln:
                        continue
                    parts = [p.strip() for p in ln.split("|")]
                    if len(parts) < 6:
                        continue
                    idx_str = re.sub(r"[^0-9]", "", parts[0])
                    if idx_str and 0 <= int(idx_str) < len(batch):
                        parsed[int(idx_str)] = _normalize_tag_dict(
                            {"genre": parts[1], "trope": parts[2], "medium": parts[3], "pov": parts[4], "tone": parts[5]}
                        )
                if len(parsed) >= max(1, len(batch) - 2):
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        return [(h, parsed[i]) if i in parsed else _tag_single(h, txt) for i, (h, txt) in enumerate(batch)]

    with cache_path.open("a", encoding="utf-8") as out_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            for fut in concurrent.futures.as_completed([ex.submit(_tag_batch, b) for b in batches]):
                batch_res = fut.result()
                with lock:
                    for h, tags in batch_res:
                        done_passages += 1
                        if tags is not None:
                            cached[h] = tags
                            out_fh.write(json.dumps({"model": model, "sha256": h, "tags": tags}, ensure_ascii=False) + "\n")
                        else:
                            failed_passages += 1
                    out_fh.flush()
                    if done_passages % 200 < batch_size or done_passages == len(todo_items):
                        rate = done_passages / max(time.time() - t0, 0.1)
                        print(f"  [tagger] {done_passages}/{len(todo_items)} done ({failed_passages} failed, {rate:.2f}/s)", flush=True)
    return cached
