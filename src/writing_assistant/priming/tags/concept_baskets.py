"""Leak-safe Layer 1/2/3 concept-space basket builders for Track 2 inductive JEPA.

Emits split-isolated ``{work, group, split, tags}`` JSONL.GZ shards plus
``train/vocab.json``, ``loop-dev/vocab.json``, ``descriptions.json`` (strictly
``train ∪ loop-dev``), and ``receipt.json`` directly consumable by
``scripts/priming/pack_track2_v3_bundle.py --extra-source ... --extra-descriptions ...``.

Anti-leakage guarantees:
- Splits are assigned deterministically by group via ``contract.split_by_edges(group, TAG_EDGES)``.
- ``train/vocab.json`` contains only tags observed in ``train``.
- ``loop-dev/vocab.json`` contains only tags observed in ``train ∪ loop-dev`` (never ``audit-dev``).
- Top-level ``descriptions.json`` contains only tags in ``train ∪ loop-dev``; any ``audit-dev``-only
  descriptions are written separately under ``audit-dev/descriptions.json``.
- No source-root ``vocab.json`` is written.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
import csv
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import re
import time
from typing import Any
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

from ..contract import TAG_EDGES, split_by_edges
from .descriptions import DEFAULT_MAX_WORDS, truncate_words

SCHEMA_VERSION = "concept-baskets-v1"
DEFAULT_OPENALEX_API = "https://api.openalex.org/works"
DEFAULT_OPENALEX_FILTER = "topics.id:!null"
DEFAULT_OPENALEX_SELECT = "id,primary_topic,topics"
DEFAULT_WIKIDATA_PROPERTIES = ("P136", "P921", "P135", "P279")

_WS_RE = re.compile(r"\s+")
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_TAG_SPLIT_RE = re.compile(r"[;|,]")
_BINARY_TRUE = frozenset({"1", "true", "t", "yes", "y", "x"})
_BINARY_FALSE = frozenset({"0", "false", "f", "no", "n", ""})


@dataclass(frozen=True)
class BasketRow:
    """One concept basket before deterministic split assignment."""

    work: str
    group: str
    tags: tuple[str, ...]


class _InlineMetadata:
    """For shared tags, use only metadata from the earliest split observing the tag."""

    def __init__(self):
        self._priority: dict[str, int] = {}
        self.labels: dict[str, str] = {}
        self.descriptions: dict[str, str] = {}

    def record(self, group: str, tag: str, label: str = "", description: str = "") -> None:
        priority = TAG_EDGES[split_by_edges(group, TAG_EDGES)][0]
        previous = self._priority.get(tag)
        if previous is not None and previous < priority:
            return
        if previous != priority:
            self._priority[tag] = priority
            self.labels.pop(tag, None)
            self.descriptions.pop(tag, None)
        if label:
            self.labels.setdefault(tag, _clean_text(label))
        if description:
            self.descriptions.setdefault(tag, _clean_text(description))


class _Works:
    def __init__(self):
        self.groups: dict[str, str] = {}
        self.tags: dict[str, set[str]] = defaultdict(set)

    def add(self, work: str, group: str, tags: Iterable[str]) -> None:
        previous = self.groups.setdefault(work, group)
        if previous != group:
            raise ValueError(f"Duplicate work {work!r} assigned to conflicting groups: {previous!r} vs {group!r}")
        self.tags[work].update(tags)

    def rows(self, min_tags: int) -> list[BasketRow]:
        return [
            BasketRow(work, self.groups[work], tuple(sorted(tags)))
            for work, tags in sorted(self.tags.items()) if len(tags) >= min_tags
        ]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _gzip_bytes(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(payload)
    return buf.getvalue()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> bytes:
    data = (json.dumps(payload, indent=indent, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(path, data)
    return data


def _clean_text(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def _slugify(text: str) -> str:
    slug = _SLUG_RE.sub("_", text.casefold()).strip("_")
    return slug or "unnamed"


def _default_label(tag: str) -> str:
    if ":" in tag:
        return tag.rsplit(":", 1)[1]
    if "/" in tag:
        return tag.rsplit("/", 1)[1]
    return tag


def _extract_uri_id(value: str) -> str:
    text = value.strip()
    if "/" in text:
        text = text.rstrip("/").rsplit("/", 1)[-1]
    return text


def _open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _coerce_row(raw: BasketRow | Mapping[str, Any]) -> tuple[str, str, list[str]]:
    if isinstance(raw, BasketRow):
        work, group, tags = raw.work, raw.group, raw.tags
    else:
        work, group, tags = raw.get("work"), raw.get("group"), raw.get("tags", [])
    if not isinstance(tags, (tuple, list)) or not all(isinstance(tag, str) and tag.strip() for tag in tags):
        raise ValueError(f"Invalid tags for work {work!r}")
    return str(work or "").strip(), str(group or "").strip(), [tag.strip() for tag in tags]


def _prepare_split_baskets(
    rows: Iterable[BasketRow | Mapping[str, Any]],
    descriptions: Mapping[str, str],
    *,
    labels: Mapping[str, str] | None = None,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
) -> dict[str, Any]:
    """Validate, deduplicate, filter, and split rows without touching disk."""
    if min_tags < 1:
        raise ValueError(f"min_tags must be >= 1, got {min_tags}")

    label_map = {str(k): _clean_text(str(v)) for k, v in (labels or {}).items() if str(v).strip()}
    desc_map = {
        str(k): truncate_words(str(v), max_words=max_words)
        for k, v in descriptions.items()
        if str(v).strip()
    }
    desc_map = {k: v for k, v in desc_map.items() if v}

    skipped = Counter()
    works = _Works()
    input_rows = 0

    for raw in rows:
        input_rows += 1
        work, group, tags = _coerce_row(raw)
        if not work or not group:
            skipped["missing_id"] += 1
            continue
        works.add(work, group, tags)

    split_rows: dict[str, list[dict[str, Any]]] = {s: [] for s in TAG_EDGES}
    split_groups: dict[str, set[str]] = {s: set() for s in TAG_EDGES}
    split_tags: dict[str, set[str]] = {s: set() for s in TAG_EDGES}
    train_support: Counter[str] = Counter()

    for work, group in sorted(works.groups.items(), key=lambda kv: (kv[1], kv[0])):
        dedup_tags = sorted(works.tags[work])
        if len(dedup_tags) < min_tags:
            skipped["too_few_tags"] += 1
            continue
        split = split_by_edges(group, TAG_EDGES)
        split_rows[split].append({
            "work": work,
            "group": group,
            "split": split,
            "tags": dedup_tags,
        })
        split_groups[split].add(group)
        split_tags[split].update(dedup_tags)
        if split == "train":
            train_support.update(dedup_tags)

    train_tags = sorted(split_tags["train"])
    loop_dev_only_tags = sorted(split_tags["loop-dev"] - split_tags["train"])
    loop_visible_tags = set(train_tags) | set(loop_dev_only_tags)
    audit_only_tags = sorted(split_tags["audit-dev"] - loop_visible_tags)

    train_vocab = {
        tag: {
            "term": label_map.get(tag, _default_label(tag)),
            "train_support": int(train_support[tag]),
            "rarity": "rare" if train_support[tag] < 5 else "common",
        }
        for tag in train_tags
    }
    loop_dev_vocab = dict(train_vocab)
    for tag in loop_dev_only_tags:
        loop_dev_vocab[tag] = {
            "term": label_map.get(tag, _default_label(tag)),
            "train_support": 0,
            "rarity": "unseen",
        }

    loop_descriptions = {tag: desc_map[tag] for tag in sorted(loop_visible_tags) if tag in desc_map}
    audit_descriptions = {tag: desc_map[tag] for tag in audit_only_tags if tag in desc_map}

    train_with_desc = sum(1 for tag in train_tags if tag in loop_descriptions)
    desc_payload = {
        "max_words": max_words,
        "counts": {
            "train_tags": len(train_tags),
            "loop_dev_only_tags": len(loop_dev_only_tags),
            "loop_visible_tags": len(loop_visible_tags),
            "descriptions": len(loop_descriptions),
            "train_with_description": train_with_desc,
            "train_coverage": round(train_with_desc / len(train_tags), 6) if train_tags else 0.0,
        },
        "descriptions": loop_descriptions,
    }
    audit_desc_payload = {
        "max_words": max_words,
        "counts": {
            "audit_only_tags": len(audit_only_tags),
            "descriptions": len(audit_descriptions),
        },
        "descriptions": audit_descriptions,
    }

    counts = {
        "input_rows": input_rows,
        "accepted_works": sum(len(v) for v in split_rows.values()),
        "skipped": dict(sorted(skipped.items())),
        "splits": {
            split: {
                "works": len(split_rows[split]),
                "groups": len(split_groups[split]),
                "unique_tags": len(split_tags[split]),
            }
            for split in TAG_EDGES
        },
        "train_tags": len(train_tags),
        "loop_dev_only_tags": len(loop_dev_only_tags),
        "loop_visible_tags": len(loop_visible_tags),
        "audit_only_tags": len(audit_only_tags),
        "loop_descriptions": len(loop_descriptions),
        "train_with_description": train_with_desc,
        "train_description_coverage": round(train_with_desc / len(train_tags), 6) if train_tags else 0.0,
    }

    return {
        "split_rows": split_rows,
        "train_vocab": train_vocab,
        "loop_dev_vocab": loop_dev_vocab,
        "desc_payload": desc_payload,
        "audit_desc_payload": audit_desc_payload,
        "counts": counts,
    }


def write_split_baskets(
    out_dir: Path,
    source_name: str,
    rows: Iterable[BasketRow | Mapping[str, Any]],
    descriptions: Mapping[str, str],
    *,
    labels: Mapping[str, str] | None = None,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
    metadata: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Write leak-safe split shards, split vocabs, descriptions.json, and receipt.json."""
    if not source_name or "/" in source_name or ":" in source_name:
        raise ValueError(f"Invalid source_name: {source_name!r}")

    prepared = _prepare_split_baskets(
        rows,
        descriptions,
        labels=labels,
        min_tags=min_tags,
        max_words=max_words,
    )
    receipt: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "source_name": source_name,
        "min_tags": min_tags,
        "max_words": max_words,
        "counts": prepared["counts"],
        "files": {},
    }
    if metadata:
        receipt["metadata"] = dict(metadata)

    if dry_run:
        return receipt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files_manifest: dict[str, dict[str, Any]] = {}

    for split in TAG_EDGES:
        jsonl_bytes = "".join(
            json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n"
            for r in prepared["split_rows"][split]
        ).encode("utf-8")
        gz_bytes = _gzip_bytes(jsonl_bytes)
        rel = f"{split}/00000.jsonl.gz"
        _atomic_write_bytes(out_dir / rel, gz_bytes)
        files_manifest[rel] = {"bytes": len(gz_bytes), "sha256": _sha256_bytes(gz_bytes)}

    train_vocab_bytes = _atomic_write_json(out_dir / "train/vocab.json", prepared["train_vocab"], indent=None)
    files_manifest["train/vocab.json"] = {
        "bytes": len(train_vocab_bytes),
        "sha256": _sha256_bytes(train_vocab_bytes),
    }

    dev_vocab_bytes = _atomic_write_json(out_dir / "loop-dev/vocab.json", prepared["loop_dev_vocab"], indent=None)
    files_manifest["loop-dev/vocab.json"] = {
        "bytes": len(dev_vocab_bytes),
        "sha256": _sha256_bytes(dev_vocab_bytes),
    }

    desc_bytes = _atomic_write_json(out_dir / "descriptions.json", prepared["desc_payload"], indent=2)
    files_manifest["descriptions.json"] = {
        "bytes": len(desc_bytes),
        "sha256": _sha256_bytes(desc_bytes),
    }

    if prepared["audit_desc_payload"]["descriptions"]:
        audit_desc_bytes = _atomic_write_json(
            out_dir / "audit-dev/descriptions.json",
            prepared["audit_desc_payload"],
            indent=2,
        )
        files_manifest["audit-dev/descriptions.json"] = {
            "bytes": len(audit_desc_bytes),
            "sha256": _sha256_bytes(audit_desc_bytes),
        }

    receipt["files"] = dict(sorted(files_manifest.items()))
    _atomic_write_json(out_dir / "receipt.json", receipt, indent=2)
    return receipt


# ---------------------------------------------------------------------------
# Layer 3: OpenAlex CC0 work -> topic baskets
# ---------------------------------------------------------------------------


def _load_openalex_registry_glosses(terms_jsonl: Path) -> dict[str, dict[str, Any]]:
    """Index ``nonfiction/openalex/openalex_topics`` rows by short topic ID (e.g. ``T13628``)."""
    out: dict[str, dict[str, Any]] = {}
    with terms_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("source") != "nonfiction/openalex/openalex_topics":
                continue
            term_id = str(row.get("term_id") or "")
            if ":" not in term_id:
                continue
            short_id = term_id.split(":", 1)[1].strip()
            if short_id:
                out[short_id] = row
    return out


def fetch_openalex_works(
    raw_out_path: Path,
    *,
    max_works: int,
    filter_expr: str = DEFAULT_OPENALEX_FILTER,
    select: str = DEFAULT_OPENALEX_SELECT,
    per_page: int = 200,
    mailto: str | None = None,
    api_url: str = DEFAULT_OPENALEX_API,
    sleep_s: float = 0.1,
    max_retries: int = 5,
    state_path: Path | None = None,
    fetch_page: Callable[[str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Fetch OpenAlex works via cursor pagination into a resumable JSONL file."""
    if max_works <= 0:
        raise ValueError(f"max_works must be positive, got {max_works}")
    if not (1 <= per_page <= 200):
        raise ValueError(f"per_page must be in [1, 200], got {per_page}")

    raw_out_path = Path(raw_out_path)
    raw_out_path.parent.mkdir(parents=True, exist_ok=True)
    state_file = Path(state_path) if state_path is not None else raw_out_path.with_suffix(".state.json")

    if state_file == raw_out_path or raw_out_path.suffix == ".gz":
        raise ValueError("Use a plain raw JSONL file distinct from the cursor state")
    query = {"api_url": api_url, "filter": filter_expr, "select": select}
    state: dict[str, Any]
    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        if state.get("query") != query:
            raise ValueError(f"Different OpenAlex query or old checkpoint; choose a new raw path: {state_file}")
    else:
        with raw_out_path.open("ab") as raw:
            if raw.tell():
                raise ValueError(f"Missing cursor state for nonempty {raw_out_path}")
        state = {"query": query, "cursor": "*", "fetched": 0, "pages": 0, "offset": 0}
        _atomic_write_json(state_file, state)

    # Only bytes through the last committed cursor belong to the dataset.
    with raw_out_path.open("r+b") as raw:
        if raw.seek(0, os.SEEK_END) < state["offset"]:
            raise ValueError(f"Raw file shorter than checkpoint: {raw_out_path}")
        raw.truncate(state["offset"])
    if max_works < state["fetched"]:
        raise ValueError("Checkpoint already exceeds max_works; choose a new raw path")

    def _default_fetch(url: str) -> dict[str, Any]:
        if api_url == DEFAULT_OPENALEX_API and (key := os.environ.get("OPENALEX_API_KEY")):
            url += "&" + urllib_parse.urlencode({"api_key": key})
        ua = f"writing-assistant-concept-baskets/0.1 ({f'mailto:{mailto}' if mailto else 'polite'})"
        req = urllib_request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
        delay = max(0.5, sleep_s)
        for attempt in range(max_retries):
            try:
                with urllib_request.urlopen(req, timeout=30) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib_error.URLError, TimeoutError) as exc:
                if isinstance(exc, urllib_error.HTTPError) and exc.code == 401 and api_url == DEFAULT_OPENALEX_API:
                    raise ValueError("OpenAlex cursor paging requires a valid OPENALEX_API_KEY") from exc
                if attempt + 1 == max_retries:
                    raise
                wait = delay
                if isinstance(exc, urllib_error.HTTPError):
                    if exc.code not in (429, 500, 502, 503, 504):
                        raise
                    retry = exc.headers.get("Retry-After")
                    if retry:
                        seconds = float(retry) if retry.isdigit() else parsedate_to_datetime(retry).timestamp() - time.time()
                        wait = max(delay, seconds)
                time.sleep(wait)
                delay = min(delay * 2, 30.0)
        raise RuntimeError("Exhausted OpenAlex retries")

    getter = fetch_page or _default_fetch

    while state["fetched"] < max_works and state["cursor"]:
        remaining = max_works - state["fetched"]
        params = {
            "filter": filter_expr,
            "select": select,
            "per-page": str(min(per_page, remaining)),
            "cursor": str(state["cursor"]),
        }
        if mailto:
            params["mailto"] = mailto
        url = f"{api_url}?{urllib_parse.urlencode(params)}"
        payload = getter(url)
        results = payload["results"]
        if not isinstance(results, list) or len(results) > remaining:
            raise ValueError("Invalid OpenAlex results page")
        next_cursor = payload["meta"]["next_cursor"] if results else None
        with raw_out_path.open("ab") as raw:
            for item in results:
                raw.write((json.dumps(item, separators=(",", ":"), ensure_ascii=False) + "\n").encode())
            state["offset"] = raw.tell()
        state["fetched"] += len(results)
        state["pages"] += bool(results)
        state["cursor"] = next_cursor
        state["complete"] = state["fetched"] >= max_works or not next_cursor
        _atomic_write_json(state_file, state)
        if not state["complete"] and sleep_s > 0:
            time.sleep(sleep_s)

    return state


def _format_openalex_description(
    display_name: str,
    *,
    subfield: str = "",
    field: str = "",
    gloss: str = "",
    max_words: int = DEFAULT_MAX_WORDS,
) -> str:
    ctx_parts = [p for p in (_clean_text(subfield), _clean_text(field)) if p]
    header = _clean_text(display_name)
    if ctx_parts:
        header = f"{header} ({' / '.join(ctx_parts)})" if header else " / ".join(ctx_parts)
    clean_gloss = _clean_text(gloss)
    text = f"{header}: {clean_gloss}" if (header and clean_gloss) else (header or clean_gloss)
    return truncate_words(text, max_words=max_words)


def parse_openalex_works(
    inputs: Iterable[Path | Mapping[str, Any]],
    *,
    min_topic_score: float = 0.3,
    min_tags: int = 2,
    registry_terms_path: Path | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
) -> tuple[list[BasketRow], dict[str, str], dict[str, str]]:
    """Parse OpenAlex works JSONL/JSONL.GZ files or dicts into concept baskets."""
    reg_glosses = (
        _load_openalex_registry_glosses(registry_terms_path)
        if registry_terms_path is not None and Path(registry_terms_path).is_file()
        else {}
    )

    def _iter_works():
        for item in inputs:
            if isinstance(item, Mapping):
                yield item
            else:
                with _open_text(Path(item)) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            yield json.loads(line)

    works = _Works()
    meta = _InlineMetadata()

    for work_obj in _iter_works():
        raw_id = str(work_obj.get("id") or "").strip()
        if not raw_id:
            continue
        work_id = _extract_uri_id(raw_id)
        if not work_id:
            continue

        canonical = f"openalex:{work_id}"
        topic_entries: list[Mapping[str, Any]] = []
        raw_topics = work_obj.get("topics")
        if isinstance(raw_topics, list):
            topic_entries.extend(t for t in raw_topics if isinstance(t, Mapping))
        primary = work_obj.get("primary_topic")
        if isinstance(primary, Mapping) and not any(t.get("id") == primary.get("id") for t in topic_entries):
            topic_entries.append(primary)

        tags: list[str] = []
        seen_tags: set[str] = set()
        for topic in topic_entries:
            raw_tid = str(topic.get("id") or "").strip()
            if not raw_tid:
                continue
            score = topic.get("score")
            if score is not None and float(score) < min_topic_score:
                continue
            tid = _extract_uri_id(raw_tid)
            if not tid or tid in seen_tags:
                continue
            seen_tags.add(tid)
            tags.append(tid)

            display_name = _clean_text(str(topic.get("display_name") or ""))
            subfield = _clean_text(str((topic.get("subfield") or {}).get("display_name") or ""))
            field = _clean_text(str((topic.get("field") or {}).get("display_name") or ""))
            inline_desc = _clean_text(str(topic.get("description") or ""))

            reg = reg_glosses.get(tid)
            if reg is not None:
                if not display_name:
                    display_name = _clean_text(str(reg.get("term") or ""))
                path_parts = reg.get("path") or []
                if not field and len(path_parts) >= 1:
                    field = _clean_text(str(path_parts[0]))
                if not subfield and len(path_parts) >= 2:
                    subfield = _clean_text(str(path_parts[1]))
                if not inline_desc:
                    inline_desc = _clean_text(str(reg.get("gloss") or ""))

            desc = _format_openalex_description(
                display_name or tid, subfield=subfield, field=field, gloss=inline_desc, max_words=max_words,
            )
            meta.record(canonical, tid, display_name, desc)
        works.add(canonical, canonical, tags)

    return works.rows(min_tags), meta.descriptions, meta.labels


def build_openalex_topic_baskets(
    inputs: Iterable[Path | Mapping[str, Any]],
    out_dir: Path,
    *,
    source_name: str = "openalex",
    min_topic_score: float = 0.3,
    min_tags: int = 2,
    registry_terms_path: Path | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build and write leak-safe Layer 3 OpenAlex work -> topic baskets."""
    rows, descriptions, labels = parse_openalex_works(
        inputs,
        min_topic_score=min_topic_score,
        min_tags=min_tags,
        registry_terms_path=registry_terms_path,
        max_words=max_words,
    )
    return write_split_baskets(
        out_dir,
        source_name,
        rows,
        descriptions,
        labels=labels,
        min_tags=min_tags,
        max_words=max_words,
        metadata={"layer": 3, "min_topic_score": min_topic_score},
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------
# Layer 1/3: Wikidata CC0 work/entity -> subject/genre baskets
# ---------------------------------------------------------------------------


def _binding_value(binding: Mapping[str, Any], *keys: str) -> str:
    for key in keys:
        cell = binding.get(key)
        if isinstance(cell, Mapping):
            val = cell.get("value")
            if val is not None and str(val).strip():
                return str(val).strip()
        elif isinstance(cell, str) and cell.strip():
            return cell.strip()
    return ""


def _format_label_description(label: str, description: str, *, max_words: int = DEFAULT_MAX_WORDS) -> str:
    clean_label = _clean_text(label)
    clean_desc = _clean_text(description)
    text = f"{clean_label}: {clean_desc}" if (clean_label and clean_desc) else (clean_label or clean_desc)
    return truncate_words(text, max_words=max_words)


def parse_wikidata_sparql_rows(
    inputs: Iterable[Path | Mapping[str, Any]],
    *,
    properties: Iterable[str] = DEFAULT_WIKIDATA_PROPERTIES,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
) -> tuple[list[BasketRow], dict[str, str], dict[str, str]]:
    """Parse Wikidata SPARQL JSON results or entity JSONL/JSONL.GZ into baskets."""
    prop_set = {str(p).strip() for p in properties if str(p).strip()}
    works = _Works()
    meta = _InlineMetadata()
    entity_meta: dict[str, tuple[str, str]] = {}

    def _ingest_binding(binding: Mapping[str, Any]) -> None:
        work_raw = _binding_value(binding, "work", "item", "entity", "subjectEntity")
        tag_raw = _binding_value(binding, "tag", "concept", "subject", "genre", "value", "object")
        if not work_raw or not tag_raw:
            return
        work_qid = _extract_uri_id(work_raw)
        tag_qid = _extract_uri_id(tag_raw)
        if not work_qid or not tag_qid:
            return
        group_raw = _binding_value(binding, "group", "series", "franchise")
        group_qid = _extract_uri_id(group_raw) if group_raw else work_qid

        work_key = f"wikidata:{work_qid}"
        group_key = f"wikidata:{group_qid}"
        works.add(work_key, group_key, [tag_qid])

        tag_label = _binding_value(binding, "tagLabel", "conceptLabel", "subjectLabel", "genreLabel", "label")
        tag_desc = _binding_value(
            binding, "tagDescription", "conceptDescription", "subjectDescription", "genreDescription", "description"
        )
        meta.record(group_key, tag_qid, tag_label, tag_desc)

    def _ingest_entity(obj: Mapping[str, Any]) -> None:
        # SPARQL JSON root object
        if isinstance(obj.get("results"), Mapping) and isinstance(obj["results"].get("bindings"), list):
            for binding in obj["results"]["bindings"]:
                if isinstance(binding, Mapping):
                    _ingest_binding(binding)
            return

        if not obj.get("id") and not isinstance(obj.get("tags"), list) and "claims" not in obj:
            _ingest_binding(obj)
            return

        raw_id = str(obj.get("id") or obj.get("work") or "").strip()
        if not raw_id:
            return
        qid = _extract_uri_id(raw_id)
        if not qid:
            return

        # Capture entity's own label/description in case it is referenced as a tag by other works
        en_label = ""
        if isinstance(obj.get("labels"), Mapping) and isinstance(obj["labels"].get("en"), Mapping):
            en_label = str(obj["labels"]["en"].get("value") or "")
        elif isinstance(obj.get("label"), str):
            en_label = obj["label"]
        en_desc = ""
        if isinstance(obj.get("descriptions"), Mapping) and isinstance(obj["descriptions"].get("en"), Mapping):
            en_desc = str(obj["descriptions"]["en"].get("value") or "")
        elif isinstance(obj.get("description"), str):
            en_desc = obj["description"]

        work_key = f"wikidata:{qid}"
        raw_group = str(obj.get("group") or "").strip()
        group_key = raw_group if raw_group.startswith("wikidata:") else f"wikidata:{_extract_uri_id(raw_group) if raw_group else qid}"

        found_tags: list[str] = []
        if isinstance(obj.get("tags"), list):
            for entry in obj["tags"]:
                if isinstance(entry, str) and entry.strip():
                    found_tags.append(_extract_uri_id(entry))
                elif isinstance(entry, Mapping):
                    tid = _extract_uri_id(str(entry.get("id") or entry.get("qid") or ""))
                    if tid:
                        found_tags.append(tid)
                        meta.record(group_key, tid, str(entry.get("label") or ""), str(entry.get("description") or ""))
        elif isinstance(obj.get("claims"), Mapping):
            claims = obj["claims"]
            for prop in prop_set:
                for stmt in claims.get(prop) or []:
                    if not isinstance(stmt, Mapping):
                        continue
                    snak = stmt.get("mainsnak") or {}
                    dv = snak.get("datavalue") or {}
                    val = dv.get("value")
                    if isinstance(val, Mapping) and val.get("id"):
                        found_tags.append(str(val["id"]).strip())

        if found_tags:
            if en_label or en_desc:
                meta.record(group_key, qid, en_label, en_desc)
            works.add(work_key, group_key, found_tags)
            for tid in found_tags:
                meta.record(group_key, tid)
        elif en_label or en_desc:
            entity_meta[qid] = (en_label, en_desc)

    for item in inputs:
        if isinstance(item, Mapping):
            _ingest_entity(item)
            continue
        path = Path(item)
        if path.suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, Mapping):
                _ingest_entity(payload)
            elif isinstance(payload, list):
                for entry in payload:
                    if isinstance(entry, Mapping):
                        _ingest_entity(entry)
        else:
            with _open_text(path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        _ingest_entity(json.loads(line))

    rows = works.rows(min_tags)
    labels = {}
    descriptions = {}
    for tid in sorted({t for r in rows for t in r.tags}):
        label, desc = entity_meta.get(tid, ("", ""))
        label = meta.labels.get(tid, label)
        if label:
            labels[tid] = label
        text = _format_label_description(label, meta.descriptions.get(tid, desc), max_words=max_words)
        if text:
            descriptions[tid] = text

    return rows, descriptions, labels


def build_wikidata_entity_baskets(
    inputs: Iterable[Path | Mapping[str, Any]],
    out_dir: Path,
    *,
    source_name: str = "wikidata",
    properties: Iterable[str] = DEFAULT_WIKIDATA_PROPERTIES,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build and write leak-safe Layer 1/3 Wikidata entity -> genre/subject baskets."""
    properties = sorted(set(properties))
    rows, descriptions, labels = parse_wikidata_sparql_rows(
        inputs,
        properties=properties,
        min_tags=min_tags,
        max_words=max_words,
    )
    return write_split_baskets(
        out_dir,
        source_name,
        rows,
        descriptions,
        labels=labels,
        min_tags=min_tags,
        max_words=max_words,
        metadata={"layer": "1/3", "properties": properties},
        dry_run=dry_run,
    )


# ---------------------------------------------------------------------------
# Layer 2: Thompson / ATU registry baskets & folklore table baskets
# ---------------------------------------------------------------------------


def _format_registry_motif_description(row: Mapping[str, Any], *, max_words: int = DEFAULT_MAX_WORDS) -> str:
    """Format a Thompson/ATU/Aarne registry term putting the motif name first."""
    term = _clean_text(str(row.get("term") or ""))
    gloss = _clean_text(str(row.get("gloss") or ""))
    path = [_clean_text(str(p)) for p in (row.get("path") or []) if _clean_text(str(p))]

    # Keep top-level category + immediate heading so verbose middle notes never push out the term.
    ancestors: list[str] = []
    if len(path) >= 2:
        ancestors.append(path[0])
        if len(path) >= 3 and path[-2] != path[0]:
            ancestors.append(path[-2])

    header = term
    if ancestors:
        ctx = " > ".join(ancestors)
        header = f"{term} ({ctx})" if term else ctx
    text = f"{header}: {gloss}" if (header and gloss) else (header or gloss)
    return truncate_words(text, max_words=max_words)


def build_thompson_atu_registry_baskets(
    terms_jsonl_path: Path,
    *,
    include_thompson: bool = True,
    include_atu: bool = True,
    max_basket_size: int = 64,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
) -> tuple[list[BasketRow], dict[str, str], dict[str, str]]:
    """Build Layer 2 motif/tale co-membership baskets directly from ``registry/terms.jsonl``.

    - For ``scholarly/thompson``: groups motifs by immediate decimal-code parent (``A1.2.3`` -> ``A1.2``)
      or explicit ``parent_ids`` / section heading for top-level codes, including the parent motif
      itself when present so branches connect cleanly across hierarchy levels.
    - For ``scholarly/atu``: groups tales by ATU category path, chunking large categories
      deterministically to ``max_basket_size`` so no single hairball dominates splits.
    """
    if max_basket_size < min_tags:
        raise ValueError(f"max_basket_size ({max_basket_size}) must be >= min_tags ({min_tags})")

    thompson_rows: list[dict[str, Any]] = []
    atu_rows: list[dict[str, Any]] = []
    descriptions: dict[str, str] = {}
    labels: dict[str, str] = {}

    with Path(terms_jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            src = str(row.get("source") or "")
            if src == "scholarly/thompson" and include_thompson:
                thompson_rows.append(row)
            elif src == "scholarly/atu" and include_atu:
                atu_rows.append(row)
            else:
                continue
            tid = str(row.get("term_id") or "").strip()
            if not tid:
                continue
            term = _clean_text(str(row.get("term") or ""))
            if term:
                labels[tid] = term
            desc = _format_registry_motif_description(row, max_words=max_words)
            if desc:
                descriptions[tid] = desc

    baskets: list[BasketRow] = []

    if thompson_rows:
        code_to_tid = {
            str(r["term_id"]).split(":", 1)[1]: str(r["term_id"])
            for r in thompson_rows
            if ":" in str(r.get("term_id") or "")
        }
        grouped: dict[str, set[str]] = defaultdict(set)
        for row in thompson_rows:
            tid = str(row["term_id"])
            code = tid.split(":", 1)[1] if ":" in tid else tid
            if "." in code:
                parent_code = code.rsplit(".", 1)[0]
                key = f"thompson:code:{parent_code}"
                grouped[key].add(tid)
                if parent_code in code_to_tid:
                    grouped[key].add(code_to_tid[parent_code])
            else:
                pids = [str(p).strip() for p in (row.get("parent_ids") or []) if str(p).strip()]
                if pids:
                    pid = pids[0]
                    pcode = pid.split(":", 1)[1] if ":" in pid else pid
                    key = f"thompson:parent:{pcode}"
                    grouped[key].add(tid)
                    grouped[key].add(pid)
                else:
                    path = [_clean_text(str(p)) for p in (row.get("path") or []) if _clean_text(str(p))]
                    if len(path) >= 2:
                        key = f"thompson:section:{_slugify(path[0])}:{_slugify(path[-2])}"
                        grouped[key].add(tid)

        for key in sorted(grouped):
            members = sorted(grouped[key])
            if len(members) < min_tags:
                continue
            if len(members) <= max_basket_size:
                baskets.append(BasketRow(work=key, group=key, tags=tuple(members)))
            else:
                for idx in range(0, len(members), max_basket_size):
                    chunk = members[idx : idx + max_basket_size]
                    if len(chunk) >= min_tags:
                        chunk_key = f"{key}:c{idx // max_basket_size:03d}"
                        baskets.append(BasketRow(work=chunk_key, group=chunk_key, tags=tuple(chunk)))

    if atu_rows:
        atu_grouped: dict[str, set[str]] = defaultdict(set)
        for row in atu_rows:
            tid = str(row["term_id"])
            path = [_clean_text(str(p)) for p in (row.get("path") or []) if _clean_text(str(p))]
            category = path[0] if path else "unclassified"
            atu_grouped[_slugify(category)].add(tid)

        for cat_slug in sorted(atu_grouped):
            members = sorted(atu_grouped[cat_slug])
            if len(members) < min_tags:
                continue
            if len(members) <= max_basket_size:
                key = f"atu:{cat_slug}"
                baskets.append(BasketRow(work=key, group=key, tags=tuple(members)))
            else:
                for idx in range(0, len(members), max_basket_size):
                    chunk = members[idx : idx + max_basket_size]
                    if len(chunk) >= min_tags:
                        chunk_key = f"atu:{cat_slug}:c{idx // max_basket_size:03d}"
                        baskets.append(BasketRow(work=chunk_key, group=chunk_key, tags=tuple(chunk)))

    return baskets, descriptions, labels


def _load_folklore_registry_meta(
    terms_jsonl_path: Path | None,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
) -> tuple[dict[str, str], dict[str, str]]:
    """Load motif descriptions and labels keyed by both full ``term_id`` and short code."""
    descriptions: dict[str, str] = {}
    labels: dict[str, str] = {}
    if terms_jsonl_path is None or not Path(terms_jsonl_path).is_file():
        return descriptions, labels

    folklore_sources = {"scholarly/thompson", "scholarly/atu", "scholarly/aarne"}
    with Path(terms_jsonl_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("source") not in folklore_sources:
                continue
            tid = str(row.get("term_id") or "").strip()
            if not tid:
                continue
            short = tid.split(":", 1)[1] if ":" in tid else tid
            term = _clean_text(str(row.get("term") or ""))
            desc = _format_registry_motif_description(row, max_words=max_words)
            for key in (tid, short):
                if term:
                    labels.setdefault(key, term)
                if desc:
                    descriptions.setdefault(key, desc)
    return descriptions, labels


def _detect_delimiter(path: Path, sample_line: str) -> str:
    if path.name.endswith(".tsv") or path.name.endswith(".tsv.gz"):
        return "\t"
    if "\t" in sample_line and "," not in sample_line:
        return "\t"
    return ","


def _find_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {f.strip().casefold(): f for f in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _is_binary_matrix(fieldnames: list[str], rows: list[dict[str, str]]) -> bool:
    if len(fieldnames) < 3 or not rows:
        return False
    motif_cols = fieldnames[1:]
    checked = 0
    for row in rows[:20]:
        for col in motif_cols:
            val = (row.get(col) or "").strip().casefold()
            if val in _BINARY_TRUE or val in _BINARY_FALSE:
                checked += 1
                continue
            try:
                float(val)
                checked += 1
            except ValueError:
                return False
    return checked > 0


def parse_folklore_table(
    path: Path,
    *,
    table_format: str = "auto",
    source_prefix: str = "folklore",
    registry_terms_path: Path | None = None,
    motif_descriptions: Mapping[str, str] | None = None,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
) -> tuple[list[BasketRow], dict[str, str], dict[str, str]]:
    """Parse Hagedorn/ATU CSV/TSV/JSONL folktale tables or Berezkin-style binary motif matrices."""
    path = Path(path)
    if table_format not in {"auto", "long", "binary", "jsonl"}:
        raise ValueError(f"Unsupported table_format: {table_format!r}")

    reg_descs, reg_labels = _load_folklore_registry_meta(registry_terms_path, max_words=max_words)
    extra_descs = {
        str(k).strip(): truncate_words(str(v), max_words=max_words)
        for k, v in (motif_descriptions or {}).items()
        if str(k).strip() and str(v).strip()
    }

    works = _Works()
    meta = _InlineMetadata()

    is_jsonl = table_format == "jsonl" or (
        table_format == "auto" and (path.name.endswith(".jsonl") or path.name.endswith(".jsonl.gz"))
    )

    if is_jsonl:
        with _open_text(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                raw_work = str(obj.get("work") or obj.get("tale_id") or obj.get("id") or "").strip()
                if not raw_work:
                    continue
                raw_group = str(obj.get("group") or obj.get("atu") or obj.get("atu_type") or raw_work).strip()
                work_key = raw_work if ":" in raw_work else f"{source_prefix}:{raw_work}"
                group_key = raw_group if ":" in raw_group else f"{source_prefix}:{raw_group}"
                raw_motifs = obj.get("tags") if obj.get("tags") is not None else obj.get("motifs")
                if isinstance(raw_motifs, str):
                    motifs = [m.strip() for m in _TAG_SPLIT_RE.split(raw_motifs) if m.strip()]
                elif isinstance(raw_motifs, list):
                    motifs = [str(m).strip() for m in raw_motifs if str(m).strip()]
                else:
                    motifs = []
                if motifs:
                    works.add(work_key, group_key, motifs)
    else:
        with _open_text(path) as f:
            header_line = f.readline()
            if not header_line.strip():
                return [], {}, {}
            delim = _detect_delimiter(path, header_line)
            f.seek(0)
            reader = csv.DictReader(f, delimiter=delim)
            fieldnames = list(reader.fieldnames or [])
            table_rows = list(reader)

        motif_col = _find_col(fieldnames, ("motif", "motifs", "motif_id", "motif_ids", "tag", "tags"))
        use_binary = table_format == "binary" or (
            table_format == "auto" and motif_col is None and _is_binary_matrix(fieldnames, table_rows)
        )

        if use_binary:
            id_col = fieldnames[0]
            motif_cols = fieldnames[1:]
            for row in table_rows:
                raw_work = (row.get(id_col) or "").strip()
                if not raw_work:
                    continue
                work_key = raw_work if ":" in raw_work else f"{source_prefix}:{raw_work}"
                for col in motif_cols:
                    val = (row.get(col) or "").strip().casefold()
                    present = False
                    if val in _BINARY_TRUE:
                        present = True
                    elif val not in _BINARY_FALSE:
                        try:
                            present = float(val) > 0.0
                        except ValueError:
                            present = False
                    if present:
                        works.add(work_key, work_key, [col.strip()])
        else:
            work_col = _find_col(fieldnames, ("work", "tale_id", "tale", "id", "story_id", "title"))
            group_col = _find_col(fieldnames, ("group", "atu", "atu_type", "type", "culture", "collection"))
            label_col = _find_col(fieldnames, ("motif_label", "label", "term", "motif_name"))
            desc_col = _find_col(fieldnames, ("motif_description", "description", "gloss"))
            if work_col is None or motif_col is None:
                raise ValueError(
                    f"Could not infer work/motif columns from {path} headers: {fieldnames}"
                )
            for row in table_rows:
                raw_work = (row.get(work_col) or "").strip()
                raw_motif = (row.get(motif_col) or "").strip()
                if not raw_work or not raw_motif:
                    continue
                raw_group = (row.get(group_col) or "").strip() if group_col else raw_work
                work_key = raw_work if ":" in raw_work else f"{source_prefix}:{raw_work}"
                group_key = raw_group if ":" in raw_group else f"{source_prefix}:{raw_group or raw_work}"
                parts = [p.strip() for p in _TAG_SPLIT_RE.split(raw_motif) if p.strip()]
                works.add(work_key, group_key, parts)
                for tag in parts:
                    label = row.get(label_col) if label_col and len(parts) == 1 else ""
                    desc = row.get(desc_col) if desc_col and len(parts) == 1 else ""
                    meta.record(group_key, tag, label or "", desc or "")

    rows = works.rows(min_tags)
    labels: dict[str, str] = {}
    descriptions: dict[str, str] = {}
    all_tags = {t for r in rows for t in r.tags}
    for tag in sorted(all_tags):
        lbl = meta.labels.get(tag) or reg_labels.get(tag)
        if lbl:
            labels[tag] = lbl
        if tag in extra_descs:
            descriptions[tag] = extra_descs[tag]
        elif tag in meta.descriptions:
            descriptions[tag] = _format_label_description(lbl or tag, meta.descriptions[tag], max_words=max_words)
        elif tag in reg_descs:
            descriptions[tag] = reg_descs[tag]
        elif lbl:
            descriptions[tag] = truncate_words(lbl, max_words=max_words)

    return rows, descriptions, labels


def build_folklore_motif_baskets(
    out_dir: Path,
    *,
    terms_jsonl_path: Path | None = None,
    table_path: Path | None = None,
    table_format: str = "auto",
    source_name: str = "folklore",
    include_thompson: bool = True,
    include_atu: bool = True,
    max_basket_size: int = 64,
    motif_descriptions: Mapping[str, str] | None = None,
    min_tags: int = 2,
    max_words: int = DEFAULT_MAX_WORDS,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Build and write leak-safe Layer 2 folklore/motif baskets (from table or registry)."""
    if table_path is not None:
        rows, descriptions, labels = parse_folklore_table(
            table_path,
            table_format=table_format,
            source_prefix=source_name,
            registry_terms_path=terms_jsonl_path,
            motif_descriptions=motif_descriptions,
            min_tags=min_tags,
            max_words=max_words,
        )
        meta: dict[str, Any] = {"layer": 2, "mode": "folklore-table", "table_format": table_format}
    elif terms_jsonl_path is not None:
        rows, descriptions, labels = build_thompson_atu_registry_baskets(
            terms_jsonl_path,
            include_thompson=include_thompson,
            include_atu=include_atu,
            max_basket_size=max_basket_size,
            min_tags=min_tags,
            max_words=max_words,
        )
        meta = {
            "layer": 2,
            "mode": "thompson-registry",
            "include_thompson": include_thompson,
            "include_atu": include_atu,
            "max_basket_size": max_basket_size,
        }
    else:
        raise ValueError("Provide either table_path or terms_jsonl_path")

    return write_split_baskets(
        out_dir,
        source_name,
        rows,
        descriptions,
        labels=labels,
        min_tags=min_tags,
        max_words=max_words,
        metadata=meta,
        dry_run=dry_run,
    )
