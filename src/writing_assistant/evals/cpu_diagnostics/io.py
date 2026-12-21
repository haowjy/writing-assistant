"""JSONL and embedding loaders for paired dev41 and pilot evaluation dumps."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class StoryRecord:
    """One story or prose excerpt loaded from a dev41 or pilot JSONL."""

    pair_key: str
    text: str
    prompt_id: str
    text_field: str
    reported_prose_words: int | None = None
    model: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LoadedCorpus:
    """Collection of stories loaded from one JSONL file."""

    label: str
    source_path: str
    schema: str  # "dev41" | "pilot" | "generic"
    text_field: str
    is_excerpt: bool
    records: list[StoryRecord]
    skipped_empty_count: int = 0


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON object via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _detect_schema_and_text_field(rows: list[dict[str, Any]], override: str | None) -> tuple[str, str, bool]:
    """Detect whether a JSONL follows dev41, pilot, or generic schema."""
    if not rows:
        return "generic", "text", False

    keys_union: set[str] = set()
    for row in rows[:20]:
        keys_union.update(row.keys())

    # Pilot schema: before_generations.jsonl / after_generations.jsonl
    if "prose" in keys_union and ("prompt_id" in keys_union or "generation_key" in keys_union):
        return "pilot", "prose", False

    # dev41 schema: prefers full prose_text if present, falls back to prose_excerpt
    if "prose_text" in keys_union:
        return "dev41", "prose_text", False
    if "prose_excerpt" in keys_union:
        return "dev41", "prose_excerpt", True

    # Generic fallbacks
    for candidate in ("prose", "story", "generated_story", "text", "content"):
        if candidate in keys_union:
            return "generic", candidate, False

    if override:
        return "generic", override, False
    raise ValueError(
        "Could not find a prose text field in JSONL. Expected one of: "
        "prose_text, prose_excerpt, prose, story, generated_story, text, content. "
        f"Found keys: {sorted(keys_union)}"
    )


def _extract_pair_and_prompt_id(
    row: dict[str, Any], schema: str, idx: int, *, id_field: str | None = None
) -> tuple[str, str]:
    """Return (pair_key, prompt_id) for pairing and within-prompt grouping."""
    if id_field is not None:
        raw_id = row.get(id_field)
        sid = str(raw_id if raw_id is not None else f"row:{idx}")
        return sid, sid

    if schema == "dev41":
        tid = row.get("task_id") or row.get("situation_id") or f"row:{idx}"
        return str(tid), str(tid)

    if schema == "pilot":
        pid = row.get("prompt_id")
        sidx = row.get("sample_idx")
        if pid is not None and sidx is not None:
            return f"{pid}::sample={sidx}", str(pid)
        if pid is not None:
            return str(pid), str(pid)
        gkey = row.get("generation_key") or f"row:{idx}"
        return str(gkey), str(pid if pid is not None else gkey)

    pid = (
        row.get("story_id")
        or row.get("prompt_id")
        or row.get("task_id")
        or row.get("id")
        or row.get("generation_key")
        or f"row:{idx}"
    )
    sidx = row.get("sample_idx")
    if sidx is not None:
        return f"{pid}::sample={sidx}", str(pid)
    return str(pid), str(pid)


def load_jsonl_corpus(
    path: str | Path,
    label: str | None = None,
    text_field: str | None = None,
    *,
    id_field: str | None = None,
    skip_empty: bool = False,
) -> LoadedCorpus:
    """Load a dev41, pilot, or generic JSONL into a LoadedCorpus."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {p}:{lineno}: {exc}") from exc

    schema, detected_field, is_excerpt = _detect_schema_and_text_field(rows, text_field)
    chosen_field = text_field or detected_field
    if text_field is not None:
        is_excerpt = chosen_field == "prose_excerpt"

    records: list[StoryRecord] = []
    seen_pair_keys: dict[str, int] = {}
    skipped_empty = 0
    for idx, row in enumerate(rows):
        raw_text = row.get(chosen_field)
        if raw_text is None and chosen_field == "prose_text":
            raw_text = row.get("prose_excerpt")
            is_excerpt = True
        if not isinstance(raw_text, str) or not raw_text.strip():
            if skip_empty:
                skipped_empty += 1
                continue
            raise ValueError(f"Missing or empty {chosen_field} at {p} record {idx + 1}")
        text = raw_text

        pair_key, prompt_id = _extract_pair_and_prompt_id(row, schema, idx, id_field=id_field)
        if pair_key in seen_pair_keys:
            seen_pair_keys[pair_key] += 1
            pair_key = f"{pair_key}#{seen_pair_keys[pair_key]}"
        else:
            seen_pair_keys[pair_key] = 0

        pw = row.get("prose_words")
        reported_pw = int(pw) if isinstance(pw, (int, float)) and not isinstance(pw, bool) else None
        model = str(row["model"]) if row.get("model") else None

        records.append(
            StoryRecord(
                pair_key=pair_key,
                text=text,
                prompt_id=prompt_id,
                text_field=chosen_field,
                reported_prose_words=reported_pw,
                model=model,
                meta={
                    k: row[k]
                    for k in ("world", "kind", "split", "sample_idx", "is_valid")
                    if k in row
                },
            )
        )

    corpus_label = label or p.stem
    return LoadedCorpus(
        label=corpus_label,
        source_path=str(p),
        schema=schema,
        text_field=chosen_field,
        is_excerpt=is_excerpt,
        records=records,
        skipped_empty_count=skipped_empty,
    )


def pair_corpora(
    left: LoadedCorpus,
    right: LoadedCorpus,
) -> tuple[list[tuple[StoryRecord, StoryRecord]], list[str], list[str]]:
    """Pair records between left and right corpora by pair_key.

    Returns (paired_records, left_only_keys, right_only_keys) in input order.
    """
    left_map = {r.pair_key: r for r in left.records}
    right_map = {r.pair_key: r for r in right.records}

    common_keys = [r.pair_key for r in left.records if r.pair_key in right_map]
    left_only = [r.pair_key for r in left.records if r.pair_key not in right_map]
    right_only = [r.pair_key for r in right.records if r.pair_key not in left_map]
    pairs = [(left_map[k], right_map[k]) for k in common_keys]
    return pairs, left_only, right_only


def load_embeddings(
    path: str | Path,
    n_expected: int | None = None,
    npz_key: str | None = None,
) -> np.ndarray:
    """Load a 2D float32 embedding matrix from a .npy or .npz file."""
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
    elif p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as data:
            keys = list(data.keys())
            if not keys:
                raise ValueError(f"Empty .npz archive: {p}")
            if npz_key is not None:
                if npz_key not in data:
                    raise KeyError(f"Key {npz_key!r} not in {p}; available: {keys}")
                arr = data[npz_key]
            else:
                for preferred in ("embeddings", "emb", "matrix", "X", "arr_0"):
                    if preferred in data:
                        arr = data[preferred]
                        break
                else:
                    arr = data[keys[0]]
    else:
        raise ValueError(f"Unsupported embedding file extension for {p}; use .npy or .npz")

    mat = np.asarray(arr, dtype=np.float32)
    if mat.ndim != 2:
        raise ValueError(f"Expected 2D embedding matrix in {p}, got shape {mat.shape}")
    if n_expected is not None and mat.shape[0] != n_expected:
        raise ValueError(
            f"Embedding row count mismatch in {p}: got {mat.shape[0]}, expected {n_expected}"
        )
    return mat
