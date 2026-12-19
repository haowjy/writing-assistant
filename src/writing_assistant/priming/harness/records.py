"""Append-only generation and score records, and the experiment ledger.

A store is a directory per track: `contract.Generation` lines (keyed by `cache_key`) in one
file per recipe, and `Score` lines (metric and harness versions live there, so a metric fix
rescoring old generations keeps them). Nothing is rewritten; a later score line for the same
row, arm, run and eval version supersedes.

Two stores, two surfaces: the loop store (`CP/records/`) accepts only train and loop-dev rows;
the auditor's (`CP/audit/records/`) holds its reruns on audit-dev and test. Loops are given the
loop store only.

Writer variants (Tracks 7 and 10, any `not recipe.is_stock`) are recorded like every other
generation and are never returned for `reward` or `train`: the reader enforces it.

A record carries the split and subrole its prompt had when it was generated, and a later
manifest can drop that prompt or move it. The reader checks every generation against the live
manifest (the surfaces `manifest.surfaces` last wrote) and never returns one whose
manifest-row parent is gone (`dropped`) or now sits in another split or subrole (`moved`):
those lines stay in the file, quarantined by the reader, and a rerun generates the prompt
again under the same cache key with the live labels. `check` counts them.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.episode.store import append_jsonl, read_jsonl
from writing_assistant.priming.contract import CP, LOOP_SPLITS, SPLITS, Generation, Recipe, Split
from writing_assistant.priming.harness.tracks import HARNESS_VERSION, TRACKS

log = logging.getLogger(__name__)

Surface = Literal["loop", "audit"]
Purpose = Literal["analysis", "reward", "train"]
ROOTS: dict[Surface, Path] = {"loop": CP / "records", "audit": CP / "audit" / "records"}
SURFACE_SPLITS: dict[Surface, frozenset[str]] = {"loop": LOOP_SPLITS, "audit": frozenset(SPLITS)}


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def append(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    append_jsonl(path, rows)


class Score(BaseModel):
    """Scores of one prompt's set of generations for one arm, with its experimental identity:
    the run that wrote it (the queue job id), the prompt's split when scored, the arm's
    generation seed and the generations scored (empty for a track that scores no generation).
    The auditor compares only scores it can tie to one run, split and seed per arm
    (`auditor.resolve`). A line without these fields does not validate."""

    model_config = ConfigDict(extra="forbid")

    row_id: str  # the prompt row
    track: str
    arm: str
    scores: dict[str, float]
    eval_version: str  # TRACKS[track].eval_version of the code that computed them
    grader: str  # the quality column's scorer (`scorers.grader`)
    run: str
    split: Split
    seed: int
    generations: list[str]  # row ids (cache keys) of the scored generations
    harness_version: str = HARNESS_VERSION
    at: str = Field(default_factory=now)


REFS = "refs"  # stock reference generations: shared by every track, kept beside them


Live = Mapping[str, tuple[str, str]]  # manifest row id -> (split, subrole)


def live_manifest(surface: Surface) -> dict[str, tuple[str, str]]:
    """The manifest rows a store's generations may descend from: the loop surface for the loop
    store; both surfaces for the auditor's (that read is logged like any audit read)."""
    from writing_assistant.priming import manifest

    rows = manifest.read("loop")
    if surface == "audit":
        rows += manifest.read("audit", auditor=True, purpose="records")
    return {r.row_id: (r.split, r.subrole) for r in rows}


def stale(g: Generation, live: Live) -> str:
    """Why `g` no longer matches the live manifest ("" if it does). Parents named
    `<source>:<id>` are manifest rows; the others are generations, checked when they are read."""
    for p in g.row.parents:
        if ":" not in p:
            continue
        if p not in live:
            return "dropped"
        if live[p] != (g.row.split, g.row.subrole):
            return "moved"
    return ""


class Records:
    """Generations go in `<track>/<recipe key>.jsonl` (one file per recipe, so a run reads only
    its own recipe's cache); scores in `<track>/scores.jsonl`. `track` is a key of `TRACKS` or
    `REFS`. `live` is the manifest generations are checked against (default: the surface's
    rows, loaded on first read)."""

    def __init__(self, surface: Surface, root: Path | None = None, live: Live | None = None) -> None:
        self.surface, self.root, self._live = surface, root or ROOTS[surface], live

    @property
    def live(self) -> Live:
        if self._live is None:
            self._live = live_manifest(self.surface)
        return self._live

    def _dir(self, track: str) -> Path:
        if track not in TRACKS and track != REFS:
            raise KeyError(f"unknown track {track!r}")
        return self.root / track

    def append(self, gens: list[Generation]) -> None:
        files: dict[Path, list[dict[str, Any]]] = {}
        for g in gens:
            if g.row.split not in SURFACE_SPLITS[self.surface]:
                raise PermissionError(f"{g.row.row_id}: a {g.row.split} row cannot go in the {self.surface} store")
            files.setdefault(self._dir(g.track) / f"{g.recipe.key()[:16]}.jsonl", []).append(g.model_dump(mode="json"))
        for path, rows in files.items():
            append(path, rows)

    def score(self, scores: list[Score]) -> None:
        for s in scores:
            if s.split not in SURFACE_SPLITS[self.surface]:
                raise PermissionError(f"{s.row_id}: a {s.split} score cannot go in the {self.surface} store")
        for track in {s.track for s in scores}:
            append(self._dir(track) / "scores.jsonl", [s.model_dump(mode="json") for s in scores if s.track == track])

    def _read(self, track: str, recipe: Recipe | None) -> Iterator[tuple[Generation, str]]:
        d = self._dir(track)
        paths = [d / f"{recipe.key()[:16]}.jsonl"] if recipe else sorted(d.glob("*.jsonl"))
        for path in paths:
            if path.name == "scores.jsonl":
                continue
            for line in read_jsonl(path):
                g = Generation.model_validate(line)
                yield g, stale(g, self.live)

    def generations(self, track: str, purpose: Purpose, recipe: Recipe | None = None) -> Iterator[Generation]:
        """`reward` and `train` never see a writer variant; `train` sees train rows only (the
        subrole a trainer may fit on is its exporter's check, `contract.allowed_ancestor`).
        No purpose sees a generation the live manifest has dropped or moved."""
        quarantined: Counter[str] = Counter()
        for g, why in self._read(track, recipe):
            if why:
                quarantined[why] += 1
                continue
            if purpose != "analysis" and not g.recipe.is_stock:
                continue
            if purpose == "train" and g.row.split != "train":
                continue
            yield g
        if quarantined:
            log.warning("records %s/%s: quarantined %s", self.surface, track, dict(quarantined))

    def check(self, track: str) -> dict[str, dict[str, int]]:
        """Per recipe file: generations that match the live manifest, and those quarantined."""
        out: dict[str, Counter[str]] = {}
        for path in sorted(self._dir(track).glob("*.jsonl")):
            if path.name == "scores.jsonl":
                continue
            c = out.setdefault(path.stem, Counter())
            for line in read_jsonl(path):
                c[stale(Generation.model_validate(line), self.live) or "ok"] += 1
        return {k: dict(v) for k, v in out.items()}

    def cached(self, track: str, recipe: Recipe) -> dict[str, Generation]:
        """This recipe's generations by row id (`cache_key`): what a resumed run reuses."""
        return {g.row.row_id: g for g in self.generations(track, "analysis", recipe)}

    def scores(self, track: str, eval_version: str | None = None) -> list[Score]:
        """Every score line under one eval version (default: the track's current), in order
        written. A later line for the same prompt, arm and run supersedes an earlier one."""
        eval_version = eval_version or TRACKS[track].eval_version
        out: dict[tuple[str, str, str], Score] = {}
        for d in read_jsonl(self._dir(track) / "scores.jsonl"):
            if d["eval_version"] == eval_version:
                s = Score.model_validate(d)
                out[s.row_id, s.arm, s.run] = s
        return list(out.values())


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
    append(path, [exp.model_dump(mode="json")])


def ledger(path: Path = LEDGER) -> list[Experiment]:
    return [Experiment.model_validate(d) for d in read_jsonl(path)]

