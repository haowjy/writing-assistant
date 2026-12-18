"""Append-only generation and score records, and the experiment ledger.

A store is a directory per track: `contract.Generation` lines (keyed by `cache_key`) in one
file per recipe, and `Score` lines (metric and harness versions live there, so a metric fix
rescoring old generations keeps them). Nothing is rewritten; a later score line for the same
row, arm and eval version supersedes.

Two stores, two surfaces: the loop store (`CP/records/`) accepts only train and loop-dev rows;
the auditor's (`CP/audit/records/`) holds its reruns on audit-dev and test. Loops are given the
loop store only.

Writer variants (Tracks 7 and 10, any `not recipe.is_stock`) are recorded like every other
generation and are never returned for `reward` or `train`: the reader enforces it.
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.priming.contract import CP, LOOP_SPLITS, SPLITS, Generation, Recipe
from writing_assistant.priming.harness.tracks import HARNESS_VERSION, TRACKS

Surface = Literal["loop", "audit"]
Purpose = Literal["analysis", "reward", "train"]
ROOTS: dict[Surface, Path] = {"loop": CP / "records", "audit": CP / "audit" / "records"}
SURFACE_SPLITS: dict[Surface, frozenset[str]] = {"loop": LOOP_SPLITS, "audit": frozenset(SPLITS)}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def append_jsonl(path: Path, lines: list[str]) -> None:
    """Append whole lines under an exclusive lock and fsync: concurrent writers interleave by
    line, and a kill leaves at most a torn last line, which `read_jsonl` skips."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write("".join(line + "\n" for line in lines))
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.endswith("\n"):
                yield json.loads(line)


class Score(BaseModel):
    """Scores of one generation (or, with `row_id` a prompt row, of one prompt's set)."""

    model_config = ConfigDict(extra="forbid")

    row_id: str
    track: str
    arm: str
    scores: dict[str, float]
    eval_version: str  # TRACKS[track].eval_version of the code that computed them
    harness_version: str = HARNESS_VERSION
    at: str = Field(default_factory=now)


REFS = "refs"  # stock reference generations: shared by every track, kept beside them


class Records:
    """Generations go in `<track>/<recipe key>.jsonl` (one file per recipe, so a run reads only
    its own recipe's cache); scores in `<track>/scores.jsonl`. `track` is a key of `TRACKS` or
    `REFS`."""

    def __init__(self, surface: Surface, root: Path | None = None) -> None:
        self.surface, self.root = surface, root or ROOTS[surface]

    def _dir(self, track: str) -> Path:
        if track not in TRACKS and track != REFS:
            raise KeyError(f"unknown track {track!r}")
        return self.root / track

    def append(self, gens: list[Generation]) -> None:
        files: dict[Path, list[str]] = {}
        for g in gens:
            if g.row.split not in SURFACE_SPLITS[self.surface]:
                raise PermissionError(f"{g.row.row_id}: a {g.row.split} row cannot go in the {self.surface} store")
            files.setdefault(self._dir(g.track) / f"{g.recipe.key()[:16]}.jsonl", []).append(g.model_dump_json())
        for path, lines in files.items():
            append_jsonl(path, lines)

    def score(self, scores: list[Score]) -> None:
        for track in {s.track for s in scores}:
            append_jsonl(self._dir(track) / "scores.jsonl", [s.model_dump_json() for s in scores if s.track == track])

    def generations(self, track: str, purpose: Purpose, recipe: Recipe | None = None) -> Iterator[Generation]:
        """`reward` and `train` never see a writer variant; `train` sees train rows only (the
        subrole a trainer may fit on is its exporter's check, `contract.allowed_ancestor`)."""
        d = self._dir(track)
        paths = [d / f"{recipe.key()[:16]}.jsonl"] if recipe else sorted(d.glob("*.jsonl"))
        for path in paths:
            if path.name == "scores.jsonl":
                continue
            for line in read_jsonl(path):
                g = Generation.model_validate(line)
                if purpose != "analysis" and not g.recipe.is_stock:
                    continue
                if purpose == "train" and g.row.split != "train":
                    continue
                yield g

    def cached(self, track: str, recipe: Recipe) -> dict[str, Generation]:
        """This recipe's generations by row id (`cache_key`): what a resumed run reuses."""
        return {g.row.row_id: g for g in self.generations(track, "analysis", recipe)}

    def scores(self, track: str, eval_version: str | None = None) -> dict[tuple[str, str], Score]:
        """The latest score line per (row, arm) under one eval version (default: the track's
        current)."""
        eval_version = eval_version or TRACKS[track].eval_version
        out: dict[tuple[str, str], Score] = {}
        for d in read_jsonl(self._dir(track) / "scores.jsonl"):
            if d["eval_version"] == eval_version:
                out[d["row_id"], d["arm"]] = Score.model_validate(d)
        return out


class Experiment(BaseModel):
    """One ledger line: what was tried, what it cost, what it scored, whether it was kept."""

    model_config = ConfigDict(extra="forbid")

    track: str
    commit: str
    change: str  # one line: what the experiment changed
    harness_version: str = HARNESS_VERSION
    eval_version: str  # TRACKS[track].eval_version
    gpu_hours: float = 0.0
    cpu_hours: float = 0.0
    jobs: list[str] = Field(default_factory=list)  # queue job ids
    metric: dict[str, float] = Field(default_factory=dict)  # primary and floors, loop-dev means
    kept: bool = False
    audited: Literal["no", "won", "lost"] = "no"
    at: str = Field(default_factory=now)


LEDGER = CP / "ledger.jsonl"


def log_experiment(exp: Experiment, path: Path = LEDGER) -> None:
    if exp.track not in TRACKS:
        raise KeyError(f"unknown track {exp.track!r}")
    append_jsonl(path, [exp.model_dump_json()])


def ledger(path: Path = LEDGER) -> list[Experiment]:
    return [Experiment.model_validate(d) for d in read_jsonl(path)]

