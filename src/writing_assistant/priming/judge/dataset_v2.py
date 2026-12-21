"""Multi-source, uniformly-stratified pairwise judge dataset builder (data-v2, $0, zero leakage).

Upgrades `data-v1` with:
1. Diverse modern human prose & scripts (local-only raw caches):
   - RoyalRoad (`OmniAICreator/RoyalRoad-1.61M`, `is_original == 1`, `release_datetime < "2022-11-30"`,
     LitRPG/GameLit/Progression capped <=25%, quality-filtered by followers/favorites)
   - MovieSum (`rohitsaxena/MovieSum`, `year >= 1980`, XML parsed & PTB-detokenized; clean excerpts
     for prose pools + long-context `[Context] + [Next scene]` continuity pairs)
   - ChapterBreak (`simsun131/chapterbreak`, AO3 split only — PG-19 skipped; continuity pairs + prose)
   - FlawedFictions (`kahuja/flawed-fictions`, MIT; clean vs human-verified plot-hole pairs)
   - `r/WritingPrompts` / `LitBench` human share strictly capped at <=25% of human positives
2. Uniform `genre / trope / medium / pov / tone` metadata tagger on `minibox:8400` (`qwen3-14b`,
   `enable_thinking=False`, resumable JSONL cache keyed by `sha256(text)`), used to stratify pair
   selection evenly across genres, POV, mediums, and tones.
3. Expanded `craft_quality` bucket (LAMP official splits + LitBench H-vs-H + RoyalRoad good-vs-weak
   same-genre/±15% length + FlawedFictions + ChapterBreak AO3 + MovieSum continuity).
4. `surface_hack` adds `hack:asterisk_rp` (italic `*stage-direction*` RP lines vs clean prose).
5. Mandatory leading markdown title / heading normalization on BOTH `chosen` and `rejected` across
   all prose/script/quality/hack buckets, verified by assertion.
6. Reuses `data-v1`'s verified same-summarizer `plot_concept` pairs and copies `base_rollout_pairs.jsonl`
   for apples-to-apples calibration.
"""

from __future__ import annotations

import concurrent.futures
import html
import json
import random
import re
import shutil
import statistics
import threading
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download

from writing_assistant.episode.store import append_jsonl
from writing_assistant.priming.judge.dataset import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CP_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_FIREWORKS_DIR,
    DEFAULT_MINIBOX_URL,
    DEFAULT_SUMMARIZER_MODEL,
    ExclusionIndex,
    Passage,
    _extract_atomic_groups,
    assign_split_by_group,
    chunk_passage,
    corrupt_dialogue_stripped,
    corrupt_slop_tricolon,
    corrupt_truncated,
    dialogue_stats,
    ensure_remote_caches,
    is_clean_prose,
    load_exclusion_index,
    load_lamp_pairs,
    load_litbench_train,
    load_local_ai_dumps,
    load_sigma_passages,
    load_storyscope_ai,
    read_jsonl,
    sha256_short,
    word_count,
)

# ---------------------------------------------------------------------------
# Constants & defaults
# ---------------------------------------------------------------------------

DEFAULT_V1_DIR = DEFAULT_CP_ROOT / "judge/data-v1"
DEFAULT_V2_OUTPUT_DIR = DEFAULT_CP_ROOT / "judge/data-v2"

# Pre-Nov-2022 RoyalRoad shards (dataset is reverse-sorted by date; shards 30-46 hold pre-2022-11-30).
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

BUCKET_TARGETS_V2: dict[str, dict[str, int]] = {
    "prose_narration": {"train": 1200, "val": 150, "calib": 150},
    "prose_dialogue": {"train": 1200, "val": 150, "calib": 150},
    "craft_quality": {"train": 1400, "val": 180, "calib": 285},
    "plot_concept": {"train": 600, "val": 80, "calib": 100},
    "surface_hack": {"train": 800, "val": 100, "calib": 120},
}

# Target composition inside craft_quality (preserves ALL 1000/67/215 LAMP official splits).
CRAFT_QUALITY_QUOTAS: dict[str, dict[str, int]] = {
    "train": {
        "lamp": 1000,
        "litbench_hvh": 80,
        "rr_quality": 90,
        "flawed_fictions": 60,
        "chapterbreak_ao3": 85,
        "moviesum_continuity": 85,
    },
    "val": {
        "lamp": 67,
        "litbench_hvh": 23,
        "rr_quality": 25,
        "flawed_fictions": 15,
        "chapterbreak_ao3": 25,
        "moviesum_continuity": 25,
    },
    "calib": {
        "lamp": 215,
        "litbench_hvh": 14,
        "rr_quality": 15,
        "flawed_fictions": 11,
        "chapterbreak_ao3": 15,
        "moviesum_continuity": 15,
    },
}

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class JudgePairV2:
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
    chosen_source: str = ""
    chosen_tags: dict[str, str] = field(default_factory=dict)
    rejected_tags: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Mandatory markdown title / heading normalization
# ---------------------------------------------------------------------------

_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_BOLD_TITLE_LINE_RE = re.compile(r"^\s*(\*{2,3}|__)[^*_\n]{1,120}\1\s*$")
_LABEL_HEADING_RE = re.compile(
    r"^\s*(?:\*{0,2})(?:title|chapter|part|scene|act|episode|prologue|epilogue|book|section|interlude)\b"
    r"[\s:.\-#0-9IVXLCDM]*[^\n]{0,100}$",
    re.IGNORECASE,
)
_HRULE_RE = re.compile(r"^\s*[-=*_~]{3,}\s*$")
# ChapterBreak / AO3 inline chapter title prefixes like `\t4. Dinner with the Greene's      Beth was...`
# or `5. Chapter 4 - Smoke & Mushrooms  The world beyond...`
_AO3_INLINE_PREFIX_RE = re.compile(
    r"^\s*(?:chapter\s+\w+[:.\- ]*|\d+\.\s+)[^\n]{1,90}?(?:\t|\s{2,})",
    re.IGNORECASE,
)
_INLINE_MD_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+[^\n]+\n*")


def strip_leading_headings(text: str) -> str:
    """Strip leading markdown titles, chapter/scene headings, and inline chapter prefixes."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    # Strip AO3-style inline numbered chapter prefix before first prose sentence.
    m = _AO3_INLINE_PREFIX_RE.match(s)
    if m and len(s) - m.end() >= 120:
        s = s[m.end() :].lstrip()

    lines = s.split("\n")
    idx = 0
    # Strip up to 5 leading heading/title/blank/rule lines
    stripped_headers = 0
    while idx < len(lines) and stripped_headers < 6:
        ln = lines[idx].strip()
        if not ln:
            idx += 1
            continue
        is_heading = (
            bool(_MD_HEADING_RE.match(ln))
            or bool(_HRULE_RE.match(ln))
            or (
                bool(_BOLD_TITLE_LINE_RE.match(ln))
                and len(ln) <= 110
                and not ln.strip("*_ ").endswith((".", "!", "?", '"', "”"))
            )
            or (bool(_LABEL_HEADING_RE.match(ln)) and len(ln) <= 110 and word_count(ln) <= 14)
        )
        if is_heading:
            idx += 1
            stripped_headers += 1
            continue
        break

    cleaned = "\n".join(lines[idx:]).strip()
    # Also strip any stray markdown `# Heading` lines inside the body so no `# ` heading leaks
    cleaned = _INLINE_MD_HEADING_LINE_RE.sub("", cleaned).strip()
    # Strip leading `**Title:** ...` if embedded at start of first line
    cleaned = re.sub(r"^\s*\*\*Title:?\*\*\s*[^\n]+\n*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def has_leading_markdown_heading(text: str) -> bool:
    """Return True if text begins with a markdown heading or bold title line."""
    if not text:
        return False
    for ln in text.replace("\r\n", "\n").split("\n"):
        s = ln.strip()
        if not s:
            continue
        if _MD_HEADING_RE.match(s):
            return True
        if _BOLD_TITLE_LINE_RE.match(s) and len(s) <= 110 and not s.strip("*_ ").endswith((".", "!", "?", '"', "”")):
            return True
        if re.match(r"^\s*(?:\*{0,2})title\s*:", s, re.IGNORECASE):
            return True
        return False
    return False


def normalize_pair_headings(pair: JudgePairV2) -> JudgePairV2 | None:
    """Apply mandatory heading normalization to both sides and recompute word/dialogue stats."""
    if pair.kind == "plot":
        return pair
    c = strip_leading_headings(pair.chosen)
    r = strip_leading_headings(pair.rejected)
    if not c or not r or c == r:
        return None
    wc, wr = word_count(c), word_count(r)
    if min(wc, wr) < 40:
        return None
    drc, _ = dialogue_stats(c)
    drr, _ = dialogue_stats(r)
    pair.chosen = c
    pair.rejected = r
    pair.chosen_words = wc
    pair.rejected_words = wr
    pair.chosen_dialogue_ratio = drc
    pair.rejected_dialogue_ratio = drr
    if pair.context:
        pair.context = strip_leading_headings(pair.context)
    return pair


# ---------------------------------------------------------------------------
# Remote caching for data-v2 sources
# ---------------------------------------------------------------------------


def ensure_v2_caches(cache_dir: Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    """Ensure all v1 + v2 HF caches exist locally under `cache_dir`."""
    paths: dict[str, Any] = dict(ensure_remote_caches(cache_dir))

    # RoyalRoad pre-Nov-2022 shards
    rr_paths: list[Path] = []
    for shard in ROYALROAD_PRE2022_SHARDS:
        rr_paths.append(
            Path(
                hf_hub_download(
                    "OmniAICreator/RoyalRoad-1.61M",
                    shard,
                    repo_type="dataset",
                    local_dir=cache_dir / "royalroad",
                )
            )
        )
    paths["royalroad_shards"] = rr_paths

    # MovieSum official splits
    for split_name in ("train", "val", "test"):
        paths[f"moviesum_{split_name}"] = Path(
            hf_hub_download(
                "rohitsaxena/MovieSum",
                f"{split_name}.jsonl",
                repo_type="dataset",
                local_dir=cache_dir / "moviesum",
            )
        )

    # ChapterBreak ctx_2048 (AO3 split only used)
    paths["chapterbreak"] = Path(
        hf_hub_download(
            "simsun131/chapterbreak",
            "chapterbreak_ctx_2048.json",
            repo_type="dataset",
            local_dir=cache_dir / "chapterbreak",
        )
    )

    # FlawedFictions (human-verified splits only)
    paths["flawed_fictions"] = Path(
        hf_hub_download(
            "kahuja/flawed-fictions",
            "data/flawed_fictions-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=cache_dir / "flawed_fictions",
        )
    )
    paths["flawed_fictions_long"] = Path(
        hf_hub_download(
            "kahuja/flawed-fictions",
            "data/flawed_fictions_long-00000-of-00001.parquet",
            repo_type="dataset",
            local_dir=cache_dir / "flawed_fictions",
        )
    )
    return paths


# ---------------------------------------------------------------------------
# New Source Loader 1: RoyalRoad (pre-2022-11-30, LitRPG-capped, quality-tiered)
# ---------------------------------------------------------------------------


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
    for t in tags:
        lt = t.lower()
        if any(k in lt for k in LITRPG_KEYWORDS):
            return True
    return False


def _rr_primary_genre(tags: list[str]) -> str:
    low = {t.lower() for t in tags}
    if any(x in low for x in ("sci-fi", "cyberpunk", "space opera", "post apocalyptic")):
        return "scifi"
    if any(x in low for x in ("horror", "psychological", "grimdark")):
        return "horror"
    if any(x in low for x in ("mystery", "thriller", "intrigue")):
        return "thriller"
    if any(x in low for x in ("romance",)):
        return "romance"
    if any(x in low for x in ("comedy", "satire")):
        return "comedy"
    if any(x in low for x in ("historical",)):
        return "historical"
    if any(x in low for x in ("drama", "slice of life", "tragedy", "contemporary")):
        return "drama"
    if any(x in low for x in ("fantasy", "high fantasy", "low fantasy", "urban fantasy", "magic")):
        return "fantasy"
    return "other"


def load_royalroad_data(
    shard_paths: list[Path],
    *,
    rng: random.Random,
    max_good_passages: int = 3600,
    max_litrpg_frac: float = 0.25,
    max_passages_per_fiction: int = 4,
) -> tuple[list[Passage], dict[str, list[JudgePairV2]]]:
    """Load pre-Nov-2022 original RoyalRoad passages (LitRPG-capped) + good-vs-weak quality pairs."""
    cols = [
        "fiction_id",
        "chapter_id",
        "release_datetime",
        "is_original",
        "tags",
        "followers",
        "favorites",
        "average_views",
        "text",
    ]

    # Collect candidate chapters per fiction_id (good vs weak)
    good_non_litrpg: list[tuple[Passage, str, bool]] = []  # (passage, genre, is_litrpg)
    good_litrpg: list[tuple[Passage, str, bool]] = []
    weak_pool: list[tuple[Passage, str, bool]] = []

    fic_good_counts: Counter[str] = Counter()
    fic_weak_counts: Counter[str] = Counter()
    seen_hashes: set[str] = set()

    for spath in shard_paths:
        tbl = pq.read_table(spath, columns=cols)
        n = tbl.num_rows
        idxs = list(range(n))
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
            if orig_col[i] != 1:
                continue
            dt = dt_col[i]
            if not dt or str(dt) >= ROYALROAD_CUTOFF_DATE:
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
            if is_weak and fic_weak_counts[fid] >= 2:
                continue
            if is_weak and len(weak_pool) >= 2200:
                continue

            raw_txt = (text_col[i] or "").strip()
            if len(raw_txt) < 1200:
                continue
            tags = _parse_rr_tags(tags_col[i])
            is_litrpg = _is_rr_litrpg(tags)
            genre = _rr_primary_genre(tags)

            # Skip LitRPG status-box spam chunks (`[Level Up!]`, `HP: 120/120`, etc.)
            chunks = chunk_passage(raw_txt, min_words=220, max_words=640, max_chunks=2, rng=rng)
            gid = f"rr:{fid}"
            sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)

            for ci, ch in enumerate(chunks):
                ch = strip_leading_headings(ch)
                if not is_clean_prose(ch, 210, 650):
                    continue
                if ch.count("[") > 6 or ch.count("]") > 6:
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
                    if is_litrpg:
                        good_litrpg.append((p, genre, True))
                    else:
                        good_non_litrpg.append((p, genre, False))
                    if fic_good_counts[fid] >= max_passages_per_fiction:
                        break
                elif is_weak:
                    fic_weak_counts[fid] += 1
                    weak_pool.append((p, genre, is_litrpg))
                    if fic_weak_counts[fid] >= 2:
                        break

    # Enforce strict <=25% LitRPG cap per split on good RoyalRoad human positives
    rng.shuffle(good_non_litrpg)
    rng.shuffle(good_litrpg)
    good_passages: list[Passage] = []
    good_for_quality: dict[str, list[tuple[Passage, str, bool]]] = defaultdict(list)

    for sp in ("train", "val", "calib"):
        non_lit = [item for item in good_non_litrpg if item[0].split == sp]
        lit = [item for item in good_litrpg if item[0].split == sp]
        # Cap total per split proportionally
        sp_cap = int(max_good_passages * (0.80 if sp == "train" else 0.10))
        # Ensure lit <= max_litrpg_frac * (non_lit_take + lit_take) => lit_take <= non_lit_take * (f / (1-f))
        non_lit_take = non_lit[: int(sp_cap * (1.0 - max_litrpg_frac)) + 100]
        max_lit_allowed = int(len(non_lit_take) * (max_litrpg_frac / (1.0 - max_litrpg_frac)))
        lit_take = lit[: min(len(lit), max_lit_allowed)]
        combined = non_lit_take + lit_take
        rng.shuffle(combined)
        for p, genre, is_lit in combined[:sp_cap]:
            good_passages.append(p)
            good_for_quality[sp].append((p, genre, is_lit))

    # Build good-human vs weak-human pairs matched on same primary genre + ±15% word count
    rr_quality_pairs: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}
    weak_by_split_genre: dict[tuple[str, str], list[tuple[Passage, bool]]] = defaultdict(list)
    for wp, wgenre, wlit in weak_pool:
        weak_by_split_genre[(wp.split, wgenre)].append((wp, wlit))
    for k in weak_by_split_genre:
        rng.shuffle(weak_by_split_genre[k])

    for sp in ("train", "val", "calib"):
        target = CRAFT_QUALITY_QUOTAS[sp]["rr_quality"]
        max_lit_pairs = int(target * max_litrpg_frac)
        lit_pairs = 0
        used_weak: set[str] = set()
        used_good_fics: set[str] = set()
        cands = list(good_for_quality[sp])
        rng.shuffle(cands)

        for gp, ggenre, glit in cands:
            if len(rr_quality_pairs[sp]) >= target:
                break
            if glit and lit_pairs >= max_lit_pairs:
                continue
            if gp.group_id in used_good_fics:
                continue
            wlist = weak_by_split_genre.get((sp, ggenre), [])
            best_w: Passage | None = None
            best_diff = 1e9
            for wp, wlit in wlist:
                if wp.passage_id in used_weak or wp.group_id == gp.group_id:
                    continue
                if wlit and not glit and lit_pairs >= max_lit_pairs:
                    continue
                ld = abs(gp.words - wp.words) / max(gp.words, wp.words)
                if ld <= 0.15 and ld < best_diff:
                    best_diff = ld
                    best_w = wp
                    if ld < 0.04:
                        break
            if best_w is None:
                continue
            used_weak.add(best_w.passage_id)
            used_good_fics.add(gp.group_id)
            if glit:
                lit_pairs += 1
            pair = JudgePairV2(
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
            normed = normalize_pair_headings(pair)
            if normed is not None:
                rr_quality_pairs[sp].append(normed)

    return good_passages, rr_quality_pairs


# ---------------------------------------------------------------------------
# New Source Loader 2: MovieSum (year >= 1980, XML parsed + continuity pairs)
# ---------------------------------------------------------------------------


def _detok_ptb(text: str) -> str:
    """Clean PTB tokenization artifacts in MovieSum scripts (`-LRB-`, spaced punctuation)."""
    if not text:
        return ""
    s = html.unescape(text)
    s = s.replace("-LRB-", "(").replace("-RRB-", ")").replace("-LSB-", "[").replace("-RSB-", "]")
    s = s.replace("``", '"').replace("''", '"')
    s = re.sub(r"\s+([,.;:!?])", r"\1", s)
    s = re.sub(r"\(\s+", "(", s)
    s = re.sub(r"\s+\)", ")", s)
    s = re.sub(r"\s+('s|'t|'re|'ve|'ll|'d|'m|n't)\b", r"\1", s, flags=re.IGNORECASE)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()


def _parse_moviesum_scenes(xml_str: str) -> list[dict[str, Any]]:
    """Parse MovieSum XML script into a list of structured scenes."""
    scenes: list[dict[str, Any]] = []
    try:
        root = ET.fromstring(xml_str)
    except ET.ParseError:
        # Fallback regex extraction for occasionally malformed XML
        raw_scenes = re.findall(r"<scene>(.*?)</scene>", xml_str, flags=re.DOTALL)
        for rs in raw_scenes:
            blocks: list[tuple[str, str]] = []
            for tag, body in re.findall(
                r"<(stage_direction|scene_description|character|parenthetical|dialogue)>(.*?)</\1>",
                rs,
                flags=re.DOTALL,
            ):
                txt = _detok_ptb(body)
                if txt:
                    blocks.append((tag, txt))
            if blocks:
                scenes.append({"blocks": blocks})
        return scenes

    for sc in root.findall(".//scene"):
        blocks = []
        for child in sc:
            tag = child.tag.strip().lower()
            if tag in ("stage_direction", "scene_description", "character", "parenthetical", "dialogue"):
                txt = _detok_ptb("".join(child.itertext()))
                if txt:
                    blocks.append((tag, txt))
        if blocks:
            scenes.append({"blocks": blocks})
    return scenes


def _render_scene_screenplay(scene: dict[str, Any]) -> str:
    """Render a MovieSum scene in authentic screenplay format (for script-vs-script continuity)."""
    lines: list[str] = []
    i = 0
    blocks = scene["blocks"]
    while i < len(blocks):
        tag, txt = blocks[i]
        if tag == "stage_direction":
            lines.append(txt.upper())
        elif tag == "scene_description":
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
        elif tag == "dialogue":
            lines.append(txt)
        i += 1
    return "\n\n".join(lines).strip()


def _render_scene_prose_compatible(scene: dict[str, Any]) -> str:
    """Render a MovieSum scene with quoted dialogue and without ALL-CAPS INT./EXT. sluglines.

    Prevents trivial format shortcuts when paired against AI prose while preserving real
    screenplay dialogue rhythm and action economy, and enables accurate `dialogue_stats()`.
    """
    paras: list[str] = []
    i = 0
    blocks = scene["blocks"]
    while i < len(blocks):
        tag, txt = blocks[i]
        if tag == "stage_direction":
            # Skip ALL-CAPS slugline (`INT. HOUSE - NIGHT`) to avoid format leak against prose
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
                if paren:
                    paras.append(f'{speaker} ({paren}): "{spoken}"')
                else:
                    paras.append(f'{speaker}: "{spoken}"')
            i = j
            continue
        elif tag == "dialogue":
            spoken = txt.strip().strip('"')
            paras.append(f'"{spoken}"')
        i += 1
    return "\n\n".join(paras).strip()


def load_moviesum_data(
    cache_paths: dict[str, Any],
    *,
    rng: random.Random,
    min_year: int = 1980,
    max_excerpts_per_film: int = 2,
) -> tuple[list[Passage], dict[str, list[JudgePairV2]]]:
    """Load MovieSum (year >= 1980): clean script excerpts + long-context continuity pairs."""
    split_map = {
        "train": cache_paths["moviesum_train"],
        "val": cache_paths["moviesum_val"],
        "calib": cache_paths["moviesum_test"],
    }

    passages: list[Passage] = []
    continuity_pairs: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}

    for sp, path in split_map.items():
        rows: list[dict[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                m = re.search(r"_(\d{4})$", str(r.get("movie_name") or ""))
                year = int(m.group(1)) if m else 0
                if year < min_year:
                    continue
                rows.append(r)

        rng.shuffle(rows)
        cont_target = CRAFT_QUALITY_QUOTAS[sp]["moviesum_continuity"]
        max_passages_sp = 1100 if sp == "train" else 220
        sp_passages = 0

        for r in rows:
            imdb_id = str(r.get("imdb_id") or sha256_short(str(r.get("movie_name"))))
            gid = f"moviesum:{imdb_id}"
            scenes = _parse_moviesum_scenes(r.get("script") or "")
            if len(scenes) < 12:
                continue

            # 1. Clean readable script excerpts for prose_narration / prose_dialogue
            if sp_passages < max_passages_sp:
                rendered_prose = [_render_scene_prose_compatible(sc) for sc in scenes]
                # Group consecutive short scenes into 240-640 word windows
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

            # 2. Long-context `[Context: prior scenes 1.5k-3.2k words]` + `[Next scene: 260-650 words]`
            if len(continuity_pairs[sp]) < cont_target:
                rendered_sc = [_render_scene_screenplay(sc) for sc in scenes]
                sc_words = [word_count(s) for s in rendered_sc]
                # Find candidate pivot scene k where rendered_sc[k] is 260-650 words and prior scenes sum to >=1500 words
                cand_ks = [
                    k
                    for k in range(5, len(rendered_sc) - 5)
                    if 260 <= sc_words[k] <= 650 and sum(sc_words[:k]) >= 1500
                ]
                if not cand_ks:
                    continue
                rng.shuffle(cand_ks)
                made_pair = False
                for k in cand_ks[:5]:
                    gold = strip_leading_headings(rendered_sc[k])
                    gw = word_count(gold)
                    if not (250 <= gw <= 660):
                        continue
                    # Displaced scene from the SAME film at least 6 scenes away, length-matched ±20%
                    neg_ks = [
                        j
                        for j in range(len(rendered_sc))
                        if abs(j - k) >= 6
                        and 250 <= sc_words[j] <= 660
                        and abs(sc_words[j] - gw) / max(sc_words[j], gw) <= 0.20
                    ]
                    if not neg_ks:
                        continue
                    j = rng.choice(neg_ks)
                    neg = strip_leading_headings(rendered_sc[j])
                    nw = word_count(neg)
                    if neg == gold or abs(nw - gw) / max(nw, gw) > 0.20:
                        continue

                    # Build context from immediately preceding scenes capped at ~1,500-2,400 words
                    # (fits comfortably inside 4096-token judge training context alongside 2x 500w scenes)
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

                    pair = JudgePairV2(
                        pair_id=f"moviesum_cont_{sp}_{len(continuity_pairs[sp]):04d}",
                        bucket="craft_quality",
                        subsource="moviesum:continuity",
                        kind="prose",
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
                    normed = normalize_pair_headings(pair)
                    if normed is not None:
                        continuity_pairs[sp].append(normed)
                        made_pair = True
                        break
                if made_pair and sp_passages >= max_passages_sp and len(continuity_pairs[sp]) >= cont_target:
                    break

    return passages, continuity_pairs


# ---------------------------------------------------------------------------
# New Source Loader 3: ChapterBreak (AO3 split ONLY — skip PG-19)
# ---------------------------------------------------------------------------


def load_chapterbreak_ao3(
    cb_path: Path,
    *,
    rng: random.Random,
    max_passages_per_work: int = 2,
) -> tuple[list[Passage], dict[str, list[JudgePairV2]]]:
    """Load ChapterBreak AO3 split: `[Context]` + gold next-chapter vs hard same-work negative,
    plus clean AO3 human prose chunks for the prose pools."""
    raw = json.loads(cb_path.read_text(encoding="utf-8"))
    ao3: dict[str, list[dict[str, Any]]] = raw.get("ao3") or {}
    work_ids = sorted(ao3.keys())
    rng.shuffle(work_ids)

    passages: list[Passage] = []
    cont_pairs: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}

    for wid in work_ids:
        items = ao3[wid]
        if not items:
            continue
        gid = f"cb_ao3:{wid}"
        sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)

        # 1. Continuity pair (max 1 per work_id for maximum work diversity)
        if len(cont_pairs[sp]) < CRAFT_QUALITY_QUOTAS[sp]["chapterbreak_ao3"]:
            rng.shuffle(items)
            for item in items:
                ctx = strip_leading_headings(item.get("ctx") or "")
                pos = strip_leading_headings(item.get("pos") or "")
                negs = item.get("negs") or []
                if not ctx or not pos or not negs:
                    continue
                pw = word_count(pos)
                if pw < 80:
                    continue
                # Pick a same-work negative closest in length (±20%)
                best_neg: str | None = None
                best_ld = 1e9
                for nraw in negs:
                    nc = strip_leading_headings(nraw or "")
                    nw = word_count(nc)
                    if nw < 80 or nc == pos:
                        continue
                    ld = abs(pw - nw) / max(pw, nw)
                    if ld <= 0.20 and ld < best_ld:
                        best_ld = ld
                        best_neg = nc
                if best_neg is None:
                    continue
                # Trim context tail to last ~1,400 words so total prompt fits cleanly in 4096 tokens
                ctx_words = ctx.split()
                if len(ctx_words) > 1400:
                    ctx = " ".join(ctx_words[-1400:])
                nw = word_count(best_neg)
                pair = JudgePairV2(
                    pair_id=f"cb_ao3_{sp}_{len(cont_pairs[sp]):04d}",
                    bucket="craft_quality",
                    subsource="chapterbreak:ao3",
                    kind="prose",
                    context=ctx,
                    chosen=pos,
                    rejected=best_neg,
                    chosen_words=pw,
                    rejected_words=nw,
                    chosen_dialogue_ratio=dialogue_stats(pos)[0],
                    rejected_dialogue_ratio=dialogue_stats(best_neg)[0],
                    group_id=gid,
                    chosen_source="chapterbreak_ao3",
                )
                normed = normalize_pair_headings(pair)
                if normed is not None:
                    cont_pairs[sp].append(normed)
                    break

        # 2. Extract clean AO3 prose chunks from `ctx`
        # ChapterBreak `ctx` is often space-joined without `\n\n`, so fall back to sentence-window chunking.
        added = 0
        for ii, item in enumerate(items[:2]):
            if added >= max_passages_per_work:
                break
            ctx_raw = strip_leading_headings(item.get("ctx") or "")
            chunks = chunk_passage(ctx_raw, min_words=220, max_words=640, max_chunks=1, rng=rng)
            if not chunks and word_count(ctx_raw) >= 240:
                sents = re.split(r"(?<=[.!?\"”])\s+(?=[A-Z\"“])", ctx_raw)
                cur_s: list[str] = []
                cur_w = 0
                sent_chunks: list[str] = []
                for s in sents:
                    sw = word_count(s)
                    if cur_w + sw > 460 and cur_w >= 240:
                        # Group sentences into ~3-sentence paragraphs for readability
                        paras_out = [" ".join(cur_s[k : k + 3]) for k in range(0, len(cur_s), 3)]
                        sent_chunks.append("\n\n".join(paras_out))
                        cur_s, cur_w = [s], sw
                    else:
                        cur_s.append(s)
                        cur_w += sw
                if 240 <= cur_w <= 600:
                    paras_out = [" ".join(cur_s[k : k + 3]) for k in range(0, len(cur_s), 3)]
                    sent_chunks.append("\n\n".join(paras_out))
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


# ---------------------------------------------------------------------------
# New Source Loader 4: FlawedFictions (MIT, clean vs human-verified plot-hole)
# ---------------------------------------------------------------------------


def _clean_html_story(raw: str) -> str:
    """Convert FlawedFictions HTML (`<p>...</p>`) into clean plain-text paragraphs."""
    if not raw:
        return ""
    s = html.unescape(raw)
    s = re.sub(r"</p>\s*<p[^>]*>", "\n\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.IGNORECASE)
    s = re.sub(r"<[^>]+>", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return strip_leading_headings(s.strip())


def load_flawed_fictions_pairs(
    short_path: Path,
    long_path: Path,
    *,
    rng: random.Random,
) -> dict[str, list[JudgePairV2]]:
    """Pair clean (`cont_error == 0.0`) vs human-verified plot-hole (`cont_error == 1.0`) stories
    within each split, matched on ±15% word count."""
    clean_by_split: dict[str, list[tuple[str, str, int]]] = defaultdict(list)  # (id, text, words)
    flaw_by_split: dict[str, list[tuple[str, str, int]]] = defaultdict(list)

    for path in (short_path, long_path):
        tbl = pq.read_table(path)
        stories = tbl["story"].to_pylist()
        errs = tbl["cont_error"].to_pylist()
        eids = tbl["example_id"].to_pylist()
        for story, err, eid in zip(stories, errs, eids):
            txt = _clean_html_story(story or "")
            wc = word_count(txt)
            # Keep stories that fit cleanly inside 4096-token pairwise context (2 x <=1300w)
            if wc < 180 or wc > 1300:
                continue
            gid = f"ff:{eid}"
            sp = assign_split_by_group(gid, train_prob=0.80, val_prob=0.10)
            if str(err).startswith("0"):
                clean_by_split[sp].append((gid, txt, wc))
            elif str(err).startswith("1"):
                flaw_by_split[sp].append((gid, txt, wc))

    out: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}
    for sp in ("train", "val", "calib"):
        target = CRAFT_QUALITY_QUOTAS[sp]["flawed_fictions"]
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
                    best_ld = ld
                    best = (fgid, ftxt, fw)
                    if ld < 0.04:
                        break
            if best is None:
                continue
            fgid, ftxt, fw = best
            used_flaw.add(fgid)
            pair = JudgePairV2(
                pair_id=f"flawed_fictions_{sp}_{len(out[sp]):04d}",
                bucket="craft_quality",
                subsource="flawed_fictions",
                kind="prose",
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
            normed = normalize_pair_headings(pair)
            if normed is not None:
                out[sp].append(normed)
    return out


# ---------------------------------------------------------------------------
# Uniform metadata tagger on minibox:8400 (resumable, cached by sha256(text))
# ---------------------------------------------------------------------------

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
    if genre not in ALLOWED_GENRES:
        genre = "other"
    medium = str(raw.get("medium") or "prose").strip().lower()
    if medium not in ALLOWED_MEDIUMS:
        medium = "prose"
    pov = str(raw.get("pov") or "other").strip().lower()
    if pov not in ALLOWED_POVS:
        pov = "other"
    tone = str(raw.get("tone") or "neutral").strip().lower()
    if tone not in ALLOWED_TONES:
        tone = "neutral"
    trope = re.sub(r"\s+", " ", str(raw.get("trope") or "general").strip().lower())[:48] or "general"
    return {
        "genre": genre,
        "trope": trope,
        "medium": medium,
        "pov": pov,
        "tone": tone,
    }


def _clip_for_tagging(text: str, max_words: int = 110) -> str:
    words = text.split()
    return " ".join(words[:max_words])


def tag_passages_minibox(
    texts: Iterable[str],
    *,
    cache_path: Path,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    model: str = DEFAULT_SUMMARIZER_MODEL,
    concurrency: int = 4,
    batch_size: int = 10,
) -> dict[str, dict[str, str]]:
    """Tag unique passage texts via `minibox:8400` (`qwen3-14b`, `enable_thinking=False`).

    Resumable: appends JSON records keyed by full `sha256(text)` to `cache_path`.
    Uses compact 10-item batching (~3x faster decode than 1-by-1 JSON) with single-item JSON fallback.
    """
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cached: dict[str, dict[str, str]] = {}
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
                    h = rec.get("sha256")
                    tags = rec.get("tags")
                    if h and isinstance(tags, dict):
                        cached[h] = _normalize_tag_dict(tags)
                except json.JSONDecodeError:
                    continue

    # Deduplicate input texts by full sha256
    todo_map: dict[str, str] = {}
    for txt in texts:
        h = sha256_short(txt, length=64)
        if h not in cached and h not in todo_map:
            todo_map[h] = txt

    todo_items = list(todo_map.items())
    if not todo_items:
        return cached

    print(
        f"[tagger] Tagging {len(todo_items)} unique passages via {minibox_url} "
        f"({len(cached)} already cached, batch_size={batch_size}, concurrency={concurrency})...",
        flush=True,
    )

    batches = [todo_items[i : i + batch_size] for i in range(0, len(todo_items), batch_size)]
    lock = threading.Lock()
    done_passages = 0
    failed_passages = 0
    t0 = time.time()

    def _tag_single(h: str, txt: str) -> tuple[str, dict[str, str] | None]:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": TAGGER_SINGLE_SYSTEM_PROMPT},
                {"role": "user", "content": _clip_for_tagging(txt, 140)},
            ],
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        for attempt in range(3):
            try:
                resp = requests.post(minibox_url, json=payload, timeout=60)
                resp.raise_for_status()
                content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                m = re.search(r"\{.*\}", content, flags=re.DOTALL)
                if m:
                    return h, _normalize_tag_dict(json.loads(m.group(0)))
            except Exception:
                time.sleep(1.0 * (attempt + 1))
        return h, None

    def _tag_batch(batch: list[tuple[str, str]]) -> list[tuple[str, dict[str, str] | None]]:
        body = "\n\n".join(f"[{idx}] {_clip_for_tagging(txt, 100)}" for idx, (_, txt) in enumerate(batch))
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": TAGGER_BATCH_SYSTEM_PROMPT},
                {"role": "user", "content": body},
            ],
            "temperature": 0.0,
            "max_tokens": max(240, 26 * len(batch)),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        parsed: dict[int, dict[str, str]] = {}
        for attempt in range(3):
            try:
                resp = requests.post(minibox_url, json=payload, timeout=120)
                resp.raise_for_status()
                content = (resp.json()["choices"][0]["message"].get("content") or "").strip()
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
                for ln in content.splitlines():
                    ln = ln.strip()
                    if not ln or "|" not in ln:
                        continue
                    parts = [p.strip() for p in ln.split("|")]
                    if len(parts) < 6:
                        continue
                    idx_str = re.sub(r"[^0-9]", "", parts[0])
                    if not idx_str:
                        continue
                    idx_i = int(idx_str)
                    if 0 <= idx_i < len(batch):
                        parsed[idx_i] = _normalize_tag_dict(
                            {
                                "genre": parts[1],
                                "trope": parts[2],
                                "medium": parts[3],
                                "pov": parts[4],
                                "tone": parts[5],
                            }
                        )
                if len(parsed) >= max(1, len(batch) - 2):
                    break
            except Exception:
                time.sleep(1.5 * (attempt + 1))

        results: list[tuple[str, dict[str, str] | None]] = []
        for idx_i, (h, txt) in enumerate(batch):
            if idx_i in parsed:
                results.append((h, parsed[idx_i]))
            else:
                results.append(_tag_single(h, txt))
        return results

    with cache_path.open("a", encoding="utf-8") as out_fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futures = [ex.submit(_tag_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futures):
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
                        elapsed = time.time() - t0
                        rate = done_passages / max(elapsed, 0.1)
                        eta_min = (len(todo_items) - done_passages) / max(rate, 0.01) / 60.0
                        print(
                            f"  [tagger] {done_passages}/{len(todo_items)} done "
                            f"({failed_passages} failed, {rate:.2f}/s, ETA {eta_min:.1f}m)",
                            flush=True,
                        )
    return cached


# ---------------------------------------------------------------------------
# Uniformly-stratified Human vs AI matching (source + genre + POV + medium + tone)
# ---------------------------------------------------------------------------


def _select_candidate_pool_for_tagging(
    human_passages: list[Passage],
    ai_passages: list[Passage],
    *,
    rng: random.Random,
    max_human: int = 2400,
    max_ai: int = 1800,
) -> tuple[list[Passage], list[Passage]]:
    """Pre-select a diverse, register-balanced candidate pool (~4,000 passages) for minibox tagging."""
    def _sample_balanced(
        pool: list[Passage],
        key_fn: Any,
        total_cap: int,
        litbench_cap_frac: float | None = None,
    ) -> list[Passage]:
        selected: list[Passage] = []
        for sp, sp_frac in (("train", 0.78), ("val", 0.11), ("calib", 0.11)):
            sp_cap = int(total_cap * sp_frac)
            for reg_name, pred in (
                ("narr", lambda p: p.dialogue_ratio < 0.15),
                ("dial", lambda p: p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3),
            ):
                reg_cap = sp_cap // 2
                by_key: dict[str, list[Passage]] = defaultdict(list)
                for p in pool:
                    if p.split == sp and pred(p):
                        by_key[key_fn(p)].append(p)
                for k in by_key:
                    rng.shuffle(by_key[k])

                # Enforce LitBench cap on human candidates
                if litbench_cap_frac is not None and "litbench" in by_key:
                    lb_limit = int(reg_cap * litbench_cap_frac)
                    by_key["litbench"] = by_key["litbench"][:lb_limit]

                keys = sorted(by_key.keys())
                k_idx = {k: 0 for k in keys}
                picked: list[Passage] = []
                stalled = 0
                while len(picked) < reg_cap and keys and stalled <= len(keys):
                    prog = False
                    for k in keys:
                        if len(picked) >= reg_cap:
                            break
                        if k_idx[k] < len(by_key[k]):
                            picked.append(by_key[k][k_idx[k]])
                            k_idx[k] += 1
                            prog = True
                    stalled = 0 if prog else stalled + 1
                selected.extend(picked)
        return selected

    sel_h = _sample_balanced(human_passages, lambda p: p.subsource, max_human, litbench_cap_frac=0.25)
    sel_ai = _sample_balanced(ai_passages, lambda p: p.subsource, max_ai, litbench_cap_frac=None)
    return sel_h, sel_ai


def match_human_ai_pairs_stratified(
    human_pool: list[Passage],
    ai_pool: list[Passage],
    tag_map: dict[str, dict[str, str]],
    *,
    bucket: str,
    split: str,
    target_count: int,
    max_len_diff: float = 0.15,
    max_dr_diff: float | None = None,
    max_litbench_frac: float = 0.25,
    rng: random.Random,
) -> list[JudgePairV2]:
    """Match human vs AI passages with strict length/register, <=25% LitBench cap,
    multi-family AI balance, and uniform genre/POV/medium/tone stratification."""
    if not human_pool or not ai_pool or target_count <= 0:
        return []

    def _tags(p: Passage) -> dict[str, str]:
        return tag_map.get(
            sha256_short(p.text, 64),
            {"genre": "other", "trope": "general", "medium": "prose", "pov": "other", "tone": "neutral"},
        )

    ai_by_family: dict[str, list[Passage]] = defaultdict(list)
    for p in ai_pool:
        ai_by_family[p.subsource].append(p)
    for fam in ai_by_family:
        rng.shuffle(ai_by_family[fam])

    humans = list(human_pool)
    rng.shuffle(humans)

    families = sorted(ai_by_family.keys())
    fam_idx = {f: 0 for f in families}
    used_human_ids: set[str] = set()
    used_ai_ids: set[str] = set()

    max_litbench = int(target_count * max_litbench_frac)
    litbench_used = 0

    # Track running counts to steer selection toward uniform genre, POV, medium, tone, and human source
    genre_counts: Counter[str] = Counter()
    pov_counts: Counter[str] = Counter()
    medium_counts: Counter[str] = Counter()
    tone_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    def _find_best_human(ai_p: Passage) -> Passage | None:
        ai_t = _tags(ai_p)
        best: Passage | None = None
        best_cost = 1e9

        for hp in humans:
            if hp.passage_id in used_human_ids:
                continue
            if hp.subsource == "litbench" and litbench_used >= max_litbench:
                continue
            ld = abs(hp.words - ai_p.words) / max(hp.words, ai_p.words)
            if ld > max_len_diff:
                continue
            if max_dr_diff is not None and abs(hp.dialogue_ratio - ai_p.dialogue_ratio) > max_dr_diff:
                continue

            ht = _tags(hp)
            # Lower cost = closer length/register + underrepresented genre/POV/medium/tone/source
            # + mild bonus for matching genre/POV between human & AI so judge learns craft not topic!
            cost = (
                2.0 * ld
                + (1.0 * abs(hp.dialogue_ratio - ai_p.dialogue_ratio) if max_dr_diff else 0.0)
                + 0.03 * genre_counts[ht["genre"]]
                + 0.015 * pov_counts[ht["pov"]]
                + 0.02 * medium_counts[ht["medium"]]
                + 0.015 * tone_counts[ht["tone"]]
                + 0.015 * source_counts[hp.subsource]
                - (0.12 if ht["genre"] == ai_t["genre"] else 0.0)
                - (0.06 if ht["pov"] == ai_t["pov"] else 0.0)
            )
            if cost < best_cost:
                best_cost = cost
                best = hp
        return best

    pairs: list[JudgePairV2] = []
    stalled = 0
    while len(pairs) < target_count and stalled < len(families) + 1:
        progressed = False
        for fam in families:
            if len(pairs) >= target_count:
                break
            flist = ai_by_family[fam]
            while fam_idx[fam] < len(flist):
                ai_p = flist[fam_idx[fam]]
                fam_idx[fam] += 1
                if ai_p.passage_id in used_ai_ids:
                    continue
                hp = _find_best_human(ai_p)
                if hp is None:
                    continue
                used_human_ids.add(hp.passage_id)
                used_ai_ids.add(ai_p.passage_id)
                if hp.subsource == "litbench":
                    litbench_used += 1

                ht = _tags(hp)
                at = _tags(ai_p)
                genre_counts[ht["genre"]] += 1
                pov_counts[ht["pov"]] += 1
                medium_counts[ht["medium"]] += 1
                tone_counts[ht["tone"]] += 1
                source_counts[hp.subsource] += 1

                pair = JudgePairV2(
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
                    chosen_source=hp.subsource,
                    chosen_tags=ht,
                    rejected_tags=at,
                )
                normed = normalize_pair_headings(pair)
                if normed is None:
                    continue
                # Re-verify strict length/register bounds after heading normalization
                ld_after = abs(normed.chosen_words - normed.rejected_words) / max(
                    normed.chosen_words, normed.rejected_words, 1
                )
                if ld_after > max_len_diff:
                    continue
                if bucket == "prose_narration" and not (
                    normed.chosen_dialogue_ratio < 0.15 and normed.rejected_dialogue_ratio < 0.15
                ):
                    continue
                if bucket == "prose_dialogue" and not (
                    normed.chosen_dialogue_ratio >= 0.25
                    and normed.rejected_dialogue_ratio >= 0.25
                    and abs(normed.chosen_dialogue_ratio - normed.rejected_dialogue_ratio) <= (max_dr_diff or 0.15)
                ):
                    continue

                pairs.append(normed)
                progressed = True
                break
        stalled = 0 if progressed else stalled + 1
    return pairs


# ---------------------------------------------------------------------------
# Bucket 5: Surface Hacks (adds `hack:asterisk_rp`)
# ---------------------------------------------------------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")


def corrupt_asterisk_rp(text: str, rng: random.Random) -> str | None:
    """Convert clean narration/action sentences into italic `*stage-direction*` RP lines.

    Targets the chatbot-RP failure mode (`*He turns the cup slowly in his hands.*`) observed
    in `c23112` Experiment 1, while keeping word count within ±10% so it's a pure style signal.
    """
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if len(paras) < 2:
        return None

    out_lines: list[str] = []
    rp_count = 0

    for p in paras:
        has_quote = '"' in p or "“" in p
        if not has_quote:
            sents = _SENT_SPLIT_RE.split(p)
            for s in sents:
                s = s.strip()
                if not s:
                    continue
                # Wrap 75% of narration sentences in `*...*` RP stage directions
                if rng.random() < 0.78 and not (s.startswith("*") and s.endswith("*")):
                    clean_s = s.replace("*", "").strip()
                    if clean_s:
                        out_lines.append(f"*{clean_s}*")
                        rp_count += 1
                else:
                    out_lines.append(s)
        else:
            # Separate action beats outside quotes into `*action*` RP lines next to dialogue
            parts = re.split(r'("[^"\n]{2,}"|“[^”\n]{2,}”)', p)
            rebuilt: list[str] = []
            for part in parts:
                ps = part.strip()
                if not ps:
                    continue
                if (ps.startswith('"') and ps.endswith('"')) or (ps.startswith("“") and ps.endswith("”")):
                    rebuilt.append(ps)
                else:
                    clean_ps = ps.replace("*", "").strip(" ,;-—")
                    if word_count(clean_ps) >= 4 and rng.random() < 0.80:
                        rebuilt.append(f"*{clean_ps}*")
                        rp_count += 1
                    else:
                        rebuilt.append(ps)
            out_lines.append(" ".join(rebuilt))

    if rp_count < 4:
        return None
    out = "\n\n".join(out_lines).strip()
    if out == text.strip():
        return None
    wc_orig, wc_new = word_count(text), word_count(out)
    if wc_orig == 0 or abs(wc_orig - wc_new) / max(wc_orig, wc_new) > 0.12:
        return None
    return out


def build_surface_hack_pairs_v2(
    human_passages: list[Passage],
    lamp_pairs: dict[str, list[Any]],
    *,
    rng: random.Random,
) -> dict[str, list[JudgePairV2]]:
    """Build 4 equal surface-hack slices per split: truncated, dialogue_stripped, slop_tricolon, asterisk_rp."""
    out: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}

    for sp in ("train", "val", "calib"):
        target = BUCKET_TARGETS_V2["surface_hack"][sp]
        per_hack = target // 4

        clean_all: list[tuple[str, str, str, str]] = []  # (text, group_id, context, source)
        for hp in human_passages:
            if hp.split == sp:
                clean_all.append((strip_leading_headings(hp.text), hp.group_id, "", hp.subsource))
        for lp in lamp_pairs.get(sp, []):
            clean_all.append((strip_leading_headings(lp.chosen), lp.group_id, lp.context, lp.subsource))
        rng.shuffle(clean_all)

        clean_dialogue = [
            item for item in clean_all if dialogue_stats(item[0])[0] >= 0.25 and dialogue_stats(item[0])[1] >= 3
        ]
        rng.shuffle(clean_dialogue)

        used_texts: set[str] = set()
        pairs: list[JudgePairV2] = []

        def _fill_hack(
            subsource: str,
            fn: Any,
            pool: list[tuple[str, str, str, str]],
            quota: int,
        ) -> None:
            cnt = 0
            for txt, gid, ctx, src in pool:
                if cnt >= quota:
                    break
                if word_count(txt) < 120:
                    continue
                th = sha256_short(txt)
                if th in used_texts:
                    continue
                corrupted = fn(txt, rng)
                if not corrupted:
                    continue
                pair = JudgePairV2(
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
                    chosen_source=src,
                )
                normed = normalize_pair_headings(pair)
                if normed is None:
                    continue
                used_texts.add(th)
                pairs.append(normed)
                cnt += 1

        _fill_hack("hack:dialogue_stripped", corrupt_dialogue_stripped, clean_dialogue, per_hack)
        _fill_hack("hack:asterisk_rp", corrupt_asterisk_rp, clean_all, per_hack)
        _fill_hack("hack:truncated", corrupt_truncated, clean_all, per_hack)
        _fill_hack("hack:slop_tricolon", corrupt_slop_tricolon, clean_all, target - len(pairs))
        out[sp] = pairs

    return out


# ---------------------------------------------------------------------------
# Reuse data-v1 `plot_concept` pairs & copy `base_rollout_pairs.jsonl`
# ---------------------------------------------------------------------------


def load_v1_plot_concept_pairs(v1_dir: Path = DEFAULT_V1_DIR) -> dict[str, list[JudgePairV2]]:
    """Reuse data-v1's verified same-summarizer `plot_concept` pairs."""
    out: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}
    for sp in ("train", "val", "calib"):
        rows = read_jsonl(v1_dir / f"{sp}_pairs.jsonl")
        for r in rows:
            if r.get("bucket") != "plot_concept":
                continue
            out[sp].append(
                JudgePairV2(
                    pair_id=str(r["pair_id"]),
                    bucket="plot_concept",
                    subsource=str(r["subsource"]),
                    kind="plot",
                    context=str(r.get("context") or ""),
                    chosen=str(r["chosen"]),
                    rejected=str(r["rejected"]),
                    chosen_words=int(r["chosen_words"]),
                    rejected_words=int(r["rejected_words"]),
                    chosen_dialogue_ratio=float(r["chosen_dialogue_ratio"]),
                    rejected_dialogue_ratio=float(r["rejected_dialogue_ratio"]),
                    group_id=str(r["group_id"]),
                    chosen_source="litbench_plot_v1",
                )
            )
    return out


# ---------------------------------------------------------------------------
# Serialization, Verification, Manifest, and README
# ---------------------------------------------------------------------------


def write_jsonl_v2(path: Path, pairs: Iterable[JudgePairV2]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def _stats_summary_v2(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    c_words = [r["chosen_words"] for r in rows]
    r_words = [r["rejected_words"] for r in rows]
    ratios = [r["chosen_words"] / max(r["rejected_words"], 1) for r in rows]
    c_dr = [r["chosen_dialogue_ratio"] for r in rows]
    r_dr = [r["rejected_dialogue_ratio"] for r in rows]
    c_md = sum(1 for r in rows if has_leading_markdown_heading(r["chosen"]))
    r_md = sum(1 for r in rows if has_leading_markdown_heading(r["rejected"]))

    out: dict[str, Any] = {
        "count": len(rows),
        "chosen_words_mean": round(statistics.mean(c_words), 1),
        "rejected_words_mean": round(statistics.mean(r_words), 1),
        "len_ratio_mean": round(statistics.mean(ratios), 3),
        "len_ratio_p05": round(sorted(ratios)[int(0.05 * (len(ratios) - 1))], 3),
        "len_ratio_p95": round(sorted(ratios)[int(0.95 * (len(ratios) - 1))], 3),
        "chosen_longer_frac": round(sum(1 for r in rows if r["chosen_words"] > r["rejected_words"]) / len(rows), 3),
        "chosen_dr_mean": round(statistics.mean(c_dr), 3),
        "rejected_dr_mean": round(statistics.mean(r_dr), 3),
        "chosen_md_heading_rate": round(c_md / len(rows), 4),
        "rejected_md_heading_rate": round(r_md / len(rows), 4),
        "subsources": dict(Counter(r["subsource"] for r in rows).most_common()),
    }
    chosen_sources = Counter(r.get("chosen_source") for r in rows if r.get("chosen_source"))
    if chosen_sources:
        out["chosen_sources"] = dict(chosen_sources.most_common())

    # Uniform tag breakdowns when present
    for dim in ("genre", "medium", "pov", "tone"):
        c_dim = Counter(
            (r.get("chosen_tags") or {}).get(dim)
            for r in rows
            if isinstance(r.get("chosen_tags"), dict) and (r.get("chosen_tags") or {}).get(dim)
        )
        if c_dim:
            out[f"chosen_{dim}"] = dict(c_dim.most_common())
    return out


def verify_dataset_v2(
    output_dir: Path = DEFAULT_V2_OUTPUT_DIR,
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> dict[str, Any]:
    """Run strict assertions on counts, anti-confounds, LitBench cap, heading normalization, and zero leakage."""
    splits = {name: read_jsonl(output_dir / f"{name}_pairs.jsonl") for name in ("train", "val", "calib")}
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

    # 2. Strict zero atomic group_id overlap across train / val / calib
    g_train = _extract_atomic_groups(splits["train"])
    g_val = _extract_atomic_groups(splits["val"])
    g_calib = _extract_atomic_groups(splits["calib"])
    ov_tv = g_train & g_val
    ov_tc = g_train & g_calib
    ov_vc = g_val & g_calib
    assert not ov_tv, f"train ∩ val group leakage: {list(ov_tv)[:5]}"
    assert not ov_tc, f"train ∩ calib group leakage: {list(ov_tc)[:5]}"
    assert not ov_vc, f"val ∩ calib group leakage: {list(ov_vc)[:5]}"

    # 3. Excluded held-out prompts check
    exclusions = load_exclusion_index(cp_root, cache_dir)
    for sp, rows in splits.items():
        for r in rows:
            if exclusions.excludes_group(r["group_id"]):
                raise AssertionError(f"Excluded source leaked into {sp}: {r['pair_id']}")
            if r["context"] and exclusions.is_prompt_excluded(r["context"]):
                raise AssertionError(f"Excluded prompt leaked into {sp}: {r['pair_id']}")

    # 4. Bucket-specific anti-confound + mandatory markdown-heading assertions
    for sp, rows in splits.items():
        by_bkt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            bkt = r["bucket"]
            by_bkt[bkt].append(r)
            wc, wr = r["chosen_words"], r["rejected_words"]
            len_diff = abs(wc - wr) / max(wc, wr, 1)
            drc, drr = r["chosen_dialogue_ratio"], r["rejected_dialogue_ratio"]

            if r["kind"] != "plot":
                assert not has_leading_markdown_heading(r["chosen"]), (
                    f"Leading markdown heading in chosen: {r['pair_id']}"
                )
                assert not has_leading_markdown_heading(r["rejected"]), (
                    f"Leading markdown heading in rejected: {r['pair_id']}"
                )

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
            elif bkt == "craft_quality":
                if r["subsource"] in ("litbench", "royalroad:quality", "flawed_fictions"):
                    assert len_diff <= 0.155, f"{r['pair_id']} {r['subsource']} len_diff={len_diff:.3f} > 0.15"
                elif r["subsource"] in ("chapterbreak:ao3", "moviesum:continuity"):
                    assert len_diff <= 0.205, f"{r['pair_id']} {r['subsource']} len_diff={len_diff:.3f} > 0.20"

        # Verify LitBench <= 25% cap on prose_narration and prose_dialogue
        for bkt in ("prose_narration", "prose_dialogue"):
            brows = by_bkt.get(bkt, [])
            if brows:
                lb_frac = sum(1 for r in brows if r.get("chosen_source") == "litbench") / len(brows)
                assert lb_frac <= 0.255, f"{sp}/{bkt} litbench share {lb_frac:.3f} > 0.25"

    # 5. Build manifest
    manifest: dict[str, Any] = {
        "version": "data-v2",
        "splits": {},
        "base_rollout": _stats_summary_v2(base_rollouts),
        "leakage_checks": {
            "train_val_atomic_group_overlap": len(ov_tv),
            "train_calib_atomic_group_overlap": len(ov_tc),
            "val_calib_atomic_group_overlap": len(ov_vc),
            "excluded_prompt_count": len(exclusions.excluded_prompts),
            "all_passed": True,
        },
    }
    for sp, rows in splits.items():
        by_bkt = defaultdict(list)
        for r in rows:
            by_bkt[r["bucket"]].append(r)
        manifest["splits"][sp] = {
            "total": len(rows),
            "by_bucket": {b: _stats_summary_v2(brows) for b, brows in sorted(by_bkt.items())},
        }
    return manifest


def write_readme_v2(output_dir: Path, manifest: dict[str, Any]) -> None:
    """Write a plain-English README.md summarizing v2 counts, balance, stratification, and examples."""
    train_rows = read_jsonl(output_dir / "train_pairs.jsonl")
    lines = [
        "# Multi-Source, Uniformly-Stratified Pairwise Judge Dataset (`data-v2`)",
        "",
        "Zero-spend, leakage-free pairwise training, validation, and held-out calibration dataset for the `Qwen3-14B` creative writing judge.",
        "Raw web-serial and screenplay caches remain strictly local-only under `/data/jimyao/...`.",
        "",
        "## Split Summary",
        "",
        "| Bucket | Train | Val | Calib | Train Len Ratio (mean) | Train Dialogue Ratio (c / r) | Leading MD Heading Rate (c / r) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    all_buckets = sorted(manifest["splits"]["train"]["by_bucket"].keys())
    for bkt in all_buckets:
        tr = manifest["splits"]["train"]["by_bucket"].get(bkt, {})
        va = manifest["splits"]["val"]["by_bucket"].get(bkt, {})
        ca = manifest["splits"]["calib"]["by_bucket"].get(bkt, {})
        lines.append(
            f"| `{bkt}` | {tr.get('count', 0)} | {va.get('count', 0)} | {ca.get('count', 0)} "
            f"| {tr.get('len_ratio_mean', '-')} | {tr.get('chosen_dr_mean', '-')} / {tr.get('rejected_dr_mean', '-')} "
            f"| {tr.get('chosen_md_heading_rate', 0.0)} / {tr.get('rejected_md_heading_rate', 0.0)} |"
        )
    lines.extend(
        [
            f"| **Total** | **{manifest['splits']['train']['total']}** | **{manifest['splits']['val']['total']}** | **{manifest['splits']['calib']['total']}** | | | |",
            "",
            f"## Base Rollout Non-Saturation Set (`base_rollout_pairs.jsonl`): {manifest['base_rollout']['count']} pairs (copied identically from `data-v1`)",
            "",
            "## Train Human Source, Model Family, & Uniform Tag Breakdown",
            "",
        ]
    )
    for bkt in all_buckets:
        tr = manifest["splits"]["train"]["by_bucket"][bkt]
        lines.append(f"### `{bkt}` ({tr['count']} train pairs)")
        if tr.get("chosen_sources"):
            parts = ", ".join(f"`{k}`: {v}" for k, v in tr["chosen_sources"].items())
            lines.append(f"- **Human / Chosen sources:** {parts}")
        subs = tr.get("subsources", {})
        parts = ", ".join(f"`{k}`: {v}" for k, v in subs.items())
        lines.append(f"- **Subsources / AI families:** {parts}")
        for dim in ("genre", "medium", "pov", "tone"):
            d = tr.get(f"chosen_{dim}")
            if d:
                dp = ", ".join(f"`{k}`: {v}" for k, v in d.items())
                lines.append(f"- **Chosen `{dim}`:** {dp}")
        lines.append("")

    lines.extend(
        [
            "## Leakage & Normalization Assertions",
            "",
            f"- `train ∩ val` atomic group overlap: **{manifest['leakage_checks']['train_val_atomic_group_overlap']}**",
            f"- `train ∩ calib` atomic group overlap: **{manifest['leakage_checks']['train_calib_atomic_group_overlap']}**",
            f"- `val ∩ calib` atomic group overlap: **{manifest['leakage_checks']['val_calib_atomic_group_overlap']}**",
            f"- Excluded held-out prompts checked (`loop-dev` + `audit-dev` + `test`): **{manifest['leakage_checks']['excluded_prompt_count']}** (LitBench uses `SAA-Lab/LitBench-Train` only; `LitBench-Test` is never ingested and relies on SAA-Lab's published split since `LitBench-Train` omits Reddit comment IDs).",
            "- Leading markdown headings stripped on both `chosen` and `rejected` across all prose/script/quality/hack buckets (**0.0%** rate verified).",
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
        ctx_note = f", ctx={word_count(ex['context'])}w" if ex.get("context") else ""
        lines.extend(
            [
                f"### `{bkt}` (`{ex['subsource']}`, chosen_src=`{ex.get('chosen_source', '')}`, {ex['chosen_words']}w vs {ex['rejected_words']}w{ctx_note})",
                f"- **Chosen:** {c_prev}...",
                f"- **Rejected:** {r_prev}...",
                "",
            ]
        )

    # Also show a concrete `hack:asterisk_rp` example
    rp_ex = next((r for r in train_rows if r["subsource"] == "hack:asterisk_rp"), None)
    if rp_ex:
        lines.extend(
            [
                f"### `surface_hack` (`hack:asterisk_rp`, {rp_ex['chosen_words']}w vs {rp_ex['rejected_words']}w)",
                f"- **Chosen:** {rp_ex['chosen'].replace(chr(10), ' ')[:240]}...",
                f"- **Rejected:** {rp_ex['rejected'].replace(chr(10), ' ')[:240]}...",
                "",
            ]
        )

    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-end orchestrator
# ---------------------------------------------------------------------------


def build_all_v2(
    *,
    output_dir: Path = DEFAULT_V2_OUTPUT_DIR,
    v1_dir: Path = DEFAULT_V1_DIR,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path = DEFAULT_FIREWORKS_DIR,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    tagger_model: str = DEFAULT_SUMMARIZER_MODEL,
    concurrency: int = 4,
    tag_batch_size: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """Build all 5 v2 buckets + copy base_rollout_pairs, write JSONLs, manifest, README, and verify."""
    rng = random.Random(seed)
    cp_root = data_root / "creative-priming/v0"
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    print("[1/7] Ensuring remote v1 + v2 dataset caches...", flush=True)
    cache_paths = ensure_v2_caches(cache_dir)

    print("[2/7] Loading exclusion index (loop-dev, audit-dev, test)...", flush=True)
    exclusions = load_exclusion_index(cp_root, cache_dir)
    print(
        f"      Excluded prompts: {len(exclusions.excluded_prompts)}, "
        f"source_ids: {len(exclusions.excluded_source_ids)}",
        flush=True,
    )

    print("[3/7] Loading human, quality/continuity, and multi-family AI sources...", flush=True)
    rr_passages, rr_quality_pairs = load_royalroad_data(cache_paths["royalroad_shards"], rng=rng)
    ms_passages, ms_cont_pairs = load_moviesum_data(cache_paths, rng=rng)
    cb_passages, cb_cont_pairs = load_chapterbreak_ao3(cache_paths["chapterbreak"], rng=rng)
    ff_pairs = load_flawed_fictions_pairs(cache_paths["flawed_fictions"], cache_paths["flawed_fictions_long"], rng=rng)

    lb_passages, _, lb_hvh_v1 = load_litbench_train(
        cache_paths["litbench_train"], exclusions, rng=rng, max_human_stories=3500, max_hvh_pairs=400
    )
    sigma_passages = load_sigma_passages(cache_paths["sigma"], rng=rng)
    lamp_pairs_v1 = load_lamp_pairs(cache_paths["lamp"])

    # Normalize headings on all human passages up front
    def _norm_passages(plist: list[Passage]) -> list[Passage]:
        out_p: list[Passage] = []
        for p in plist:
            txt = strip_leading_headings(p.text)
            wc = word_count(txt)
            if wc < 180 or wc > 660:
                continue
            dr, qn = dialogue_stats(txt)
            p.text = txt
            p.words = wc
            p.dialogue_ratio = dr
            p.quoted_spans = qn
            out_p.append(p)
        return out_p

    human_passages = _norm_passages(rr_passages + ms_passages + cb_passages + sigma_passages + lb_passages)

    ss_passages, _ = load_storyscope_ai(cache_paths, rng=rng)
    local_passages, _ = load_local_ai_dumps(data_root, fireworks_dir, rng=rng, exclusions=exclusions)
    ai_passages = _norm_passages(ss_passages + local_passages)

    print(
        f"      Human passages: {len(human_passages)} "
        f"(RR={len(rr_passages)}, MovieSum={len(ms_passages)}, CB_AO3={len(cb_passages)}, "
        f"Sigma={len(sigma_passages)}, LitBench={len(lb_passages)}) | "
        f"AI passages: {len(ai_passages)} (StoryScope={len(ss_passages)}, local={len(local_passages)})",
        flush=True,
    )

    print("[4/7] Running uniform genre/trope/medium/pov/tone tagger on minibox:8400...", flush=True)
    cand_h, cand_ai = _select_candidate_pool_for_tagging(
        human_passages, ai_passages, rng=rng, max_human=2200, max_ai=1600
    )
    # Also include MovieSum continuity chosen scenes so we can track/stratify movie genres
    tag_texts = [p.text for p in cand_h] + [p.text for p in cand_ai]
    for sp in ("train", "val", "calib"):
        for pair in ms_cont_pairs[sp]:
            tag_texts.append(pair.chosen)

    tag_cache_path = output_dir / "cache/tags_minibox.jsonl"
    tag_map = tag_passages_minibox(
        tag_texts,
        cache_path=tag_cache_path,
        minibox_url=minibox_url,
        model=tagger_model,
        concurrency=concurrency,
        batch_size=tag_batch_size,
    )

    print("[5/7] Building prose_narration, prose_dialogue, craft_quality, surface_hack, and plot_concept...", flush=True)
    split_pairs: dict[str, list[JudgePairV2]] = {"train": [], "val": [], "calib": []}

    # Buckets 1a & 1b: uniformly tag-stratified multi-family human-vs-AI pairs
    # Keep full human/ai pools available as fallback if candidate pool runs tight on a register,
    # prioritizing tagged candidates first.
    tagged_h_ids = {p.passage_id for p in cand_h}
    tagged_ai_ids = {p.passage_id for p in cand_ai}
    all_h_ordered = cand_h + [p for p in human_passages if p.passage_id not in tagged_h_ids]
    all_ai_ordered = cand_ai + [p for p in ai_passages if p.passage_id not in tagged_ai_ids]

    for sp in ("train", "val", "calib"):
        h_narr = [p for p in all_h_ordered if p.split == sp and p.dialogue_ratio < 0.15]
        ai_narr = [p for p in all_ai_ordered if p.split == sp and p.dialogue_ratio < 0.15]
        split_pairs[sp].extend(
            match_human_ai_pairs_stratified(
                h_narr,
                ai_narr,
                tag_map,
                bucket="prose_narration",
                split=sp,
                target_count=BUCKET_TARGETS_V2["prose_narration"][sp],
                max_len_diff=0.15,
                max_dr_diff=None,
                max_litbench_frac=0.25,
                rng=rng,
            )
        )

        h_dial = [p for p in all_h_ordered if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        ai_dial = [p for p in all_ai_ordered if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        split_pairs[sp].extend(
            match_human_ai_pairs_stratified(
                h_dial,
                ai_dial,
                tag_map,
                bucket="prose_dialogue",
                split=sp,
                target_count=BUCKET_TARGETS_V2["prose_dialogue"][sp],
                max_len_diff=0.15,
                max_dr_diff=0.15,
                max_litbench_frac=0.25,
                rng=rng,
            )
        )

    # Bucket 3: craft_quality (LAMP official + LitBench HvH + RoyalRoad quality + FlawedFictions + ChapterBreak AO3 + MovieSum continuity)
    for sp in ("train", "val", "calib"):
        quotas = CRAFT_QUALITY_QUOTAS[sp]
        craft: list[JudgePairV2] = []

        # 3a. LAMP official splits preserved
        for lp in lamp_pairs_v1[sp]:
            p2 = JudgePairV2(
                pair_id=lp.pair_id,
                bucket="craft_quality",
                subsource=lp.subsource,
                kind="prose",
                context=lp.context,
                chosen=lp.chosen,
                rejected=lp.rejected,
                chosen_words=lp.chosen_words,
                rejected_words=lp.rejected_words,
                chosen_dialogue_ratio=lp.chosen_dialogue_ratio,
                rejected_dialogue_ratio=lp.rejected_dialogue_ratio,
                group_id=lp.group_id,
                chosen_source="lamp",
            )
            normed = normalize_pair_headings(p2)
            if normed is not None:
                craft.append(normed)

        # 3b. LitBench H-vs-H (±15% words)
        lb_cands = list(lb_hvh_v1[sp])
        rng.shuffle(lb_cands)
        lb_added = 0
        for lbp in lb_cands:
            if lb_added >= quotas["litbench_hvh"]:
                break
            p2 = JudgePairV2(
                pair_id=lbp.pair_id,
                bucket="craft_quality",
                subsource="litbench",
                kind="prose",
                context=lbp.context,
                chosen=lbp.chosen,
                rejected=lbp.rejected,
                chosen_words=lbp.chosen_words,
                rejected_words=lbp.rejected_words,
                chosen_dialogue_ratio=lbp.chosen_dialogue_ratio,
                rejected_dialogue_ratio=lbp.rejected_dialogue_ratio,
                group_id=lbp.group_id,
                chosen_source="litbench",
            )
            normed = normalize_pair_headings(p2)
            if normed is not None:
                ld = abs(normed.chosen_words - normed.rejected_words) / max(normed.chosen_words, normed.rejected_words, 1)
                if ld <= 0.15:
                    craft.append(normed)
                    lb_added += 1

        # 3c. RoyalRoad good-vs-weak
        craft.extend(rr_quality_pairs[sp][: quotas["rr_quality"]])
        # 3d. FlawedFictions
        craft.extend(ff_pairs[sp][: quotas["flawed_fictions"]])
        # 3e. ChapterBreak AO3
        craft.extend(cb_cont_pairs[sp][: quotas["chapterbreak_ao3"]])
        # 3f. MovieSum continuity (attach uniform tags if available)
        for mp in ms_cont_pairs[sp][: quotas["moviesum_continuity"]]:
            t = tag_map.get(sha256_short(mp.chosen, 64))
            if t:
                mp.chosen_tags = t
            craft.append(mp)

        split_pairs[sp].extend(craft)

    # Bucket 4: plot_concept (reused directly from data-v1)
    plot_pairs = load_v1_plot_concept_pairs(v1_dir)
    for sp in ("train", "val", "calib"):
        split_pairs[sp].extend(plot_pairs[sp])

    # Bucket 5: surface_hack (includes hack:asterisk_rp)
    hack_pairs = build_surface_hack_pairs_v2(human_passages, lamp_pairs_v1, rng=rng)
    for sp in ("train", "val", "calib"):
        split_pairs[sp].extend(hack_pairs[sp])

    print("[6/7] Writing splits and copying base_rollout_pairs.jsonl from data-v1...", flush=True)
    for sp in ("train", "val", "calib"):
        rng.shuffle(split_pairs[sp])
        write_jsonl_v2(output_dir / f"{sp}_pairs.jsonl", split_pairs[sp])

    shutil.copyfile(v1_dir / "base_rollout_pairs.jsonl", output_dir / "base_rollout_pairs.jsonl")

    print("[7/7] Running strict verification assertions and writing manifest.json + README.md...", flush=True)
    manifest = verify_dataset_v2(output_dir, cp_root, cache_dir)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme_v2(output_dir, manifest)
    return manifest
