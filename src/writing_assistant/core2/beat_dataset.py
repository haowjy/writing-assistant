import hashlib
import json
import logging
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from writing_assistant.evals.judge_audit.style_probe import (
    validate_dialogue_density,
    validate_pov,
    validate_tense,
)
from writing_assistant.judges.layer0_gate import (
    check_layer0_veto,
    ngrams,
    normalize_words,
)

from .constraints import POV_LABELS
from .jsonl_io import open_jsonl, read_jsonl

_DATA = Path(os.getenv("WA_DATA", "/data/jimyao/research/writing-assistant"))
_JUDGE = _DATA / "creative-priming/v0/judge/data-v3.1-deconfounded"
_EXCLUSIONS = (
    Path(__file__).parents[1] / "evals/prompts_v2/prose.jsonl",
    _JUDGE / "val_pairs.jsonl",
    _JUDGE / "calib_pairs.jsonl",
    _JUDGE / "eval_challenges.jsonl",
)
_HUB = Path.home() / ".cache/huggingface/hub"
_FOOTER = re.compile(r"^[ \t>*_\[]*(?:edit\s*\d*\s*:|/?r/\w+)", re.IGNORECASE | re.MULTILINE)
_LOG = logging.getLogger(__name__)


def _snapshot(split: str) -> Path:
    folder = _HUB / f"datasets--SAA-Lab--LitBench-{split}"
    revision = (folder / "refs/main").read_text().strip()
    return folder / "snapshots" / revision / "data/train-00000-of-00001.parquet"


def _rows(path: Path) -> Iterable[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(1024):
            yield from batch.to_pylist()
    else:
        yield from read_jsonl(path)


def _hash(words: list[str]) -> str:
    return hashlib.sha256(" ".join(words).encode()).hexdigest()


def _before_cutoff(value: datetime | str) -> bool:
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if value.tzinfo:
        value = value.astimezone(UTC).replace(tzinfo=None)
    return value < datetime(2022, 1, 1)


def _stratify(groups: dict[tuple, list], rng: random.Random) -> list[dict]:
    # Space each shuffled stratum evenly through the population. Any contiguous
    # slice (train or val) then approximates the source mix, including rare tags.
    ranked = []
    for group in groups.values():
        rng.shuffle(group)
        offset = rng.random()
        ranked.extend(((i + offset) / len(group), row) for i, row in enumerate(group))
    return [row for _, row in sorted(ranked, key=lambda pair: pair[0])]


def build_clean_pre2022_pool(
    train_path: Path | None = None,
    *,
    train_size: int = 1500,
    val_size: int = 100,
    seed: int = 42,
    exclusion_paths: Sequence[Path] = _EXCLUSIONS,
    extra_exclusion_paths: Sequence[Path] = (),
    test_path: Path | None = None,
    manifest_path: Path | None = None,
) -> list[dict]:
    """Exclusions are JSONL or parquet. The cached Test split has IDs, not prose."""
    train_path = train_path or _snapshot("Train")
    test_path = test_path or _snapshot("Test")
    exclusions = [*exclusion_paths, *extra_exclusion_paths, test_path]
    held_grams = set()
    held_hashes = set()
    id_only = 0
    fields = (
        "prompt",
        "context",
        "chosen",
        "rejected",
        "chosen_story",
        "rejected_story",
        "story",
        "text",
        "prose",
    )
    for path in exclusions:
        for row in _rows(path):
            texts = [row[k] for k in fields if row.get(k)]
            if not texts:
                if path == test_path and "chosen_comment_id" in row and "rejected_comment_id" in row:
                    id_only += 1
                    continue
                raise ValueError(f"No exclusion text in {path}")
            for text in texts:
                words = normalize_words(text)
                held_hashes.add(_hash(words))
                held_grams.update(ngrams(words))

    caveat = None
    if id_only:
        caveat = f"LitBench-Test: {id_only} ID-only pairs; no text overlap check from these IDs."
        _LOG.warning(caveat)

    groups = defaultdict(list)
    counts = Counter()
    seen = set()
    for row in _rows(train_path):
        counts["source"] += 1
        timestamp = row["chosen_timestamp"]
        if row["chosen_upvotes"] < 20 or not _before_cutoff(timestamp):
            continue
        prose = _FOOTER.split(row["chosen_story"], maxsplit=1)[0].strip()
        if not 250 <= len(prose.split()) <= 1800:
            continue
        prompt = row["prompt"]
        prompt_words = normalize_words(prompt)
        story_words = normalize_words(prose)
        sid, pid = _hash(story_words), _hash(prompt_words)
        if seen.intersection((sid, pid)):
            continue
        if (
            held_hashes.intersection((sid, pid))
            or not held_grams.isdisjoint(ngrams(prompt_words))
            or not held_grams.isdisjoint(ngrams(story_words))
        ):
            counts["overlap"] += 1
            continue
        if not check_layer0_veto(prose, prompt=prompt)["passed"]:
            counts["veto"] += 1
            continue
        # Do not train on tags the same validators would reject. Pronouns
        # distinguish first from third person, not omniscient from close third.
        pov = next((p for p in ("first_person", "close_third") if validate_pov(prose, p)["ok"]), None)
        tense = next((t for t in ("past", "present") if validate_tense(prose, t)["ok"]), None)
        if not pov or not tense:
            counts["ambiguous"] += 1
            continue
        density = next(d for d in ("low", "high", "mid") if validate_dialogue_density(prose, d)["ok"])
        seen.update((sid, pid))
        groups[pov, tense, density].append(
            {
                "story_hash": sid,
                "prompt_hash": pid,
                "prompt": prompt,
                "prose": prose,
                "chosen_timestamp": str(timestamp),
                "chosen_upvotes": row["chosen_upvotes"],
                "pov": pov,
                "tense": tense,
                "dialogue_density": density,
            }
        )

    ranked = _stratify(groups, random.Random(seed))
    size = train_size + val_size
    if min(train_size, val_size) < 0 or size > len(ranked):
        raise ValueError(f"Requested {train_size} train + {val_size} val; {len(ranked)} eligible")
    pool = [dict(row, split="train" if i < train_size else "val") for i, row in enumerate(ranked[:size])]
    manifest = {
        "source": str(train_path),
        "exclusions": list(map(str, exclusions)),
        "caveat": caveat,
        "seed": seed,
        "counts": counts,
        "eligible": len(ranked),
        "train": train_size,
        "val": val_size,
        "strata": Counter(
            "/".join(r[k] for k in ("split", "pov", "tense", "dialogue_density")) for r in pool
        ),
    }
    _LOG.info("Pool manifest: %s", manifest)
    if manifest_path:
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return pool


_Line = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, pattern=r"^[^\r\n]+$")]


class _Outline(BaseModel):
    model_config = ConfigDict(extra="forbid")
    genre: _Line
    tone: _Line
    beats: list[_Line] = Field(min_length=5, max_length=8)


_INSTRUCTION = (
    "Reverse-outline this story. Return JSON only: genre, tone, beats. "
    "Give 5–8 concise chronological scene beats as strings. Name the characters "
    "and their concrete actions. No commentary or word counts."
)
_TAGS = ("pov", "tense", "dialogue_density")


def reverse_outline_pool(
    pool: Sequence[dict],
    output_path: Path,
    *,
    base_url: str = "http://127.0.0.1:18086/v1",
    model: str = "Qwen4-35B-A3B",
) -> list[dict]:
    """Resume the same ordered pool, preserving deterministic tags from the source."""
    import httpx

    with open_jsonl(output_path) as (completed, append):
        if len(completed) > len(pool) or any(
            saved["model"] != model or any(saved[k] != v for k, v in source.items())
            for saved, source in zip(completed, pool)
        ):
            raise ValueError("Outline file belongs to a different pool or model")
        with httpx.Client(base_url=base_url, timeout=180, trust_env=False) as client:
            for source in pool[len(completed) :]:
                response = client.post(
                    "chat/completions",
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": _INSTRUCTION},
                            {"role": "user", "content": source["prose"]},
                        ],
                        "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "response_format": {"type": "json_object"},
                    },
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                outline = _Outline.model_validate_json(content)
                sheet = {**outline.model_dump(), **{k: source[k] for k in _TAGS}}
                row = {**source, "model": model, "beat_sheet": sheet}
                append(row)
                completed.append(row)
                _LOG.info("Outlined %s (%d/%d)", source["story_hash"], len(completed), len(pool))
    return completed


def format_beat_to_prose_prompt(beat_sheet: dict[str, Any]) -> str:
    pov = beat_sheet["pov"]
    lines = [
        "[BEAT SHEET]",
        f"Genre: {beat_sheet['genre']}",
        f"Tone: {beat_sheet['tone']}",
        f"POV: {POV_LABELS.get(pov, pov)}",
        f"Tense: {beat_sheet['tense']}",
        f"Dialogue density: {beat_sheet['dialogue_density']}",
    ]
    lines.extend(f"{i}. {beat}" for i, beat in enumerate(beat_sheet["beats"], 1))
    return "\n".join([*lines, "[PROSE]", ""])
