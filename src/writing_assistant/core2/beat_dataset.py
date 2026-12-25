import argparse
import hashlib
import json
import logging
import os
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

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
    pool = [
        dict(row, split="train" if i < train_size else "val") for i, row in enumerate(ranked[:size])
    ]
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


class _Beats(BaseModel):
    model_config = ConfigDict(extra="forbid")
    beats: list[_Line] = Field(min_length=5, max_length=8)


class _Outline(_Beats):
    genre: _Line
    tone: _Line


DEFAULT_URL = "http://127.0.0.1:18086/v1"
DEFAULT_MODEL = "Qwen4-35B-A3B"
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
    base_url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    max_workers: int = 1,
) -> list[dict]:
    return _outline(pool, output_path, base_url, model, max_workers, reverse=True)


def plan_test_beats(
    prompts: Sequence[dict],
    output_path: Path,
    *,
    base_url: str = DEFAULT_URL,
    model: str = DEFAULT_MODEL,
    max_workers: int = 1,
) -> list[dict]:
    return _outline(prompts, output_path, base_url, model, max_workers, reverse=False)


def _outline(pool, output_path, base_url, model, max_workers, *, reverse):
    import httpx

    tags = _TAGS if reverse else (*_TAGS, "genre", "tone")
    schema = _Outline if reverse else _Beats
    instruction = (
        _INSTRUCTION
        if reverse
        else (
            'Plan the requested scene. Return JSON only: {"beats":[...]}. '
            "Give 5–8 concrete chronological scene beats as strings. No word counts."
        )
    )

    def request(source):
        fixed = {key: source[key] for key in tags}
        content = source["prose"] if reverse else json.dumps({"prompt": source["prompt"], **fixed})
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
            "top_p": 0.8,
            "chat_template_kwargs": {"enable_thinking": False},
            "response_format": {"type": "json_object"},
        }
        for attempt in range(4):
            try:
                response = client.post("chat/completions", json=payload)
                response.raise_for_status()
                text = response.json()["choices"][0]["message"]["content"]
                if isinstance(text, str):
                    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.IGNORECASE)
                result = schema.model_validate_json(text)
                return {**source, "model": model, "beat_sheet": {**result.model_dump(), **fixed}}
            except (
                httpx.TransportError,
                httpx.HTTPStatusError,
                json.JSONDecodeError,
                ValidationError,
            ) as exc:
                if isinstance(exc, httpx.HTTPStatusError):
                    code = exc.response.status_code
                    if code < 500 and code not in (408, 429):
                        raise
                if attempt == 3:
                    raise
                _LOG.warning(
                    "Retrying %s: %s", source.get("story_hash") or source.get("prompt_id"), exc
                )
                time.sleep(2**attempt)

    with open_jsonl(output_path) as (completed, append):
        if len(completed) > len(pool) or any(
            saved["model"] != model or any(saved[k] != v for k, v in source.items())
            for saved, source in zip(completed, pool)
        ):
            raise ValueError("Outline file belongs to a different pool or model")
        with (
            httpx.Client(base_url=base_url, timeout=180, trust_env=False) as client,
            ThreadPoolExecutor(max_workers) as workers,
        ):
            for row in workers.map(request, pool[len(completed) :]):
                append(row)
                completed.append(row)
                _LOG.info(
                    "Outlined %s (%d/%d)",
                    row.get("story_hash") or row.get("prompt_id"),
                    len(completed),
                    len(pool),
                )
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


def planner_args(parser: argparse.ArgumentParser):
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base-url", default=DEFAULT_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--max-workers", type=int, default=1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    planner_args(parser)
    parser.add_argument("--train-size", type=int, default=1500)
    parser.add_argument("--val-size", type=int, default=100)
    args = parser.parse_args()
    pool = build_clean_pre2022_pool(
        train_size=args.train_size,
        val_size=args.val_size,
        manifest_path=args.out_dir / "pool_manifest.json",
    )
    reverse_outline_pool(
        pool,
        args.out_dir / "beat_prose_pairs.jsonl",
        base_url=args.base_url,
        model=args.model,
        max_workers=args.max_workers,
    )
