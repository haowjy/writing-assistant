"""Schemas, resumable JSONL checkpoint I/O, and fail-closed URL guards for ideation evals."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from writing_assistant.append_log import append_jsonl_record, read_records


def assert_not_fireworks(base_url: str) -> None:
    """Fail-closed guard refusing any Fireworks API endpoint."""
    raw = (base_url or "").strip()
    lowered = raw.lower()
    parsed = urlparse(raw if "://" in raw else "//" + raw)
    host = (parsed.hostname or "").lower().rstrip(".")
    if (
        host == "api.fireworks.ai"
        or host.endswith(".fireworks.ai")
        or host == "fireworks.ai"
        or "api.fireworks.ai" in lowered
    ):
        raise ValueError(
            f"Fireworks endpoints are forbidden in the $0 ideation eval suite: {base_url!r}. "
            "Use local minibox:8400 / minibox:8401 or a mock client."
        )


def compute_config_hash(config: dict[str, Any]) -> str:
    """Return a stable 16-hex-char hash for checkpoint keying."""
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def checkpoint_key(
    record_id: str,
    arm: str,
    sample_idx: int,
    config_hash: str,
) -> tuple[str, str, int, str]:
    """Canonical 4-tuple key for resumable JSONL checkpoints."""
    return (str(record_id), str(arm), int(sample_idx), str(config_hash))


def load_jsonl_checkpoint(
    path: Path,
    *,
    truncate_corrupt_tail: bool = True,
) -> dict[tuple[str, str, int, str], dict[str, Any]]:
    """Load a checkpoint, preparing it for append unless read-only."""
    records: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    for number, row in read_records(path, repair=truncate_corrupt_tail):
        if not isinstance(row, dict):
            raise ValueError(f"Expected JSON object on line {number} in {path}")
        missing = [k for k in ("id", "arm", "sample_idx", "config_hash") if k not in row]
        if missing:
            raise ValueError(f"Missing checkpoint key fields {missing} on line {number} in {path}")
        key = checkpoint_key(row["id"], row["arm"], row["sample_idx"], row["config_hash"])
        records[key] = row
    return records


def append_jsonl_checkpoint(path: Path, row: dict[str, Any]) -> None:
    """Append one checkpoint row and fsync so killed runs resume cleanly."""
    missing = [k for k in ("id", "arm", "sample_idx", "config_hash") if k not in row]
    if missing:
        raise ValueError(f"Checkpoint row missing required key fields: {missing}")

    append_jsonl_record(path, row, sync=True)


def atomic_write_text(path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8")
    os.replace(tmp, path)


@dataclass(frozen=True)
class IdeationPrompt:
    """One story-neutral Phase 1 ideation prompt with explicit constraints."""

    prompt_id: str
    genre_family: str
    seed_text: str
    constraints: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> IdeationPrompt:
        return cls(
            prompt_id=str(data["prompt_id"]),
            genre_family=str(data["genre_family"]),
            seed_text=str(data["seed_text"]),
            constraints=[str(c) for c in data["constraints"]],
        )


@dataclass(frozen=True)
class PremiseCandidate:
    """One generated Phase 1 premise with exact token and latency accounting."""

    prompt_id: str
    arm: str
    sample_idx: int
    config_hash: str
    premise_text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    thinking_chars: int = 0
    raw_meta: dict[str, Any] = field(default_factory=dict)

    def to_checkpoint_row(self) -> dict[str, Any]:
        return {
            "id": self.prompt_id,
            "prompt_id": self.prompt_id,
            "arm": self.arm,
            "sample_idx": self.sample_idx,
            "config_hash": self.config_hash,
            "premise_text": self.premise_text,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": self.latency_s,
            "thinking_chars": self.thinking_chars,
            "raw_meta": self.raw_meta,
        }

    @classmethod
    def from_checkpoint_row(cls, row: dict[str, Any]) -> PremiseCandidate:
        return cls(
            prompt_id=str(row.get("prompt_id") or row["id"]),
            arm=str(row["arm"]),
            sample_idx=int(row["sample_idx"]),
            config_hash=str(row["config_hash"]),
            premise_text=str(row["premise_text"]),
            prompt_tokens=int(row.get("prompt_tokens", 0)),
            completion_tokens=int(row.get("completion_tokens", 0)),
            latency_s=float(row.get("latency_s", 0.0)),
            thinking_chars=int(row.get("thinking_chars", 0)),
            raw_meta=dict(row.get("raw_meta") or {}),
        )


@dataclass(frozen=True)
class Phase2Candidate:
    """One candidate inside a Phase 2 pruning batch."""

    candidate_id: str
    text: str
    role: str
    failure_mode: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Phase2Candidate:
        return cls(
            candidate_id=str(data["candidate_id"]),
            text=str(data["text"]),
            role=str(data["role"]),
            failure_mode=str(data["failure_mode"]) if data.get("failure_mode") is not None else None,
        )


@dataclass(frozen=True)
class Phase2Batch:
    """One Phase 2 convergent-pruning batch of 4 premise candidates."""

    batch_id: str
    batch_type: str  # "mixed_with_gold" | "all_weak_reject_all" | "sunk_cost_unrequested"
    genre_family: str
    prompt_text: str
    constraints: list[str]
    prior_context: str | None
    ground_truth_action: str  # "ACCEPT" | "REJECT_ALL"
    gold_candidate_id: str | None
    candidates: list[Phase2Candidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "batch_id": self.batch_id,
            "batch_type": self.batch_type,
            "genre_family": self.genre_family,
            "prompt_text": self.prompt_text,
            "constraints": list(self.constraints),
            "prior_context": self.prior_context,
            "ground_truth_action": self.ground_truth_action,
            "gold_candidate_id": self.gold_candidate_id,
            "candidates": [c.to_dict() for c in self.candidates],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Phase2Batch:
        return cls(
            batch_id=str(data["batch_id"]),
            batch_type=str(data["batch_type"]),
            genre_family=str(data["genre_family"]),
            prompt_text=str(data["prompt_text"]),
            constraints=[str(c) for c in data["constraints"]],
            prior_context=str(data["prior_context"]) if data.get("prior_context") is not None else None,
            ground_truth_action=str(data["ground_truth_action"]),
            gold_candidate_id=(
                str(data["gold_candidate_id"])
                if data.get("gold_candidate_id") is not None
                else None
            ),
            candidates=[Phase2Candidate.from_dict(c) for c in data["candidates"]],
        )


@dataclass(frozen=True)
class Phase2Verdict:
    """One fresh-context Phase 2 pruner verdict (ACCEPT | REJECT_ALL | ABSTAIN)."""

    batch_id: str
    arm: str
    sample_idx: int
    order: str  # "forward" | "reversed"
    config_hash: str
    action: str  # "ACCEPT" | "REJECT_ALL" | "ABSTAIN"
    selected_candidate_id: str | None
    rationale: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    thinking_chars: int = 0
    normalized_cards: dict[str, str] | None = None

    def to_checkpoint_row(self) -> dict[str, Any]:
        return {
            "id": self.batch_id,
            "batch_id": self.batch_id,
            "arm": self.arm,
            "sample_idx": self.sample_idx,
            "order": self.order,
            "config_hash": self.config_hash,
            "action": self.action,
            "selected_candidate_id": self.selected_candidate_id,
            "rationale": self.rationale,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": self.latency_s,
            "thinking_chars": self.thinking_chars,
            "normalized_cards": self.normalized_cards,
        }

    @classmethod
    def from_checkpoint_row(cls, row: dict[str, Any]) -> Phase2Verdict:
        return cls(
            batch_id=str(row.get("batch_id") or row["id"]),
            arm=str(row["arm"]),
            sample_idx=int(row["sample_idx"]),
            order=str(row.get("order", "forward")),
            config_hash=str(row["config_hash"]),
            action=str(row["action"]),
            selected_candidate_id=(
                str(row["selected_candidate_id"])
                if row.get("selected_candidate_id") is not None
                else None
            ),
            rationale=str(row.get("rationale", "")),
            prompt_tokens=int(row.get("prompt_tokens", 0)),
            completion_tokens=int(row.get("completion_tokens", 0)),
            latency_s=float(row.get("latency_s", 0.0)),
            thinking_chars=int(row.get("thinking_chars", 0)),
            normalized_cards=dict(row["normalized_cards"]) if row.get("normalized_cards") else None,
        )
