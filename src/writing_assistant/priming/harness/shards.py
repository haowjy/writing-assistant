"""Resumable shards: how a queued job keeps its finished work.

A job writes its outputs as shards under its directory: a finished shard is a file renamed
into place, so a restart skips it and redoes only the shard it was killed in. Any other file a
restart trusts because it exists (a .npy or .pt cache) is written through `atomic` likewise.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, BinaryIO

from writing_assistant.episode.store import append_jsonl
from writing_assistant.priming.harness.records import now


@contextmanager
def atomic(path: Path) -> Iterator[BinaryIO]:
    """A binary file that appears at `path` only once fully written: `np.save(f, a)` or
    `torch.save(obj, f)` into it. A writer killed midway leaves no file at `path`."""
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("wb") as f:
        yield f
    os.replace(tmp, path)


class Shards:
    def __init__(self, out: Path) -> None:
        self.dir = Path(out) / "shards"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = Path(out) / "progress.jsonl"

    def done(self, name: str) -> bool:
        return (self.dir / f"{name}.json").exists()

    def write(self, name: str, data: Any) -> None:
        tmp = self.dir / f".{name}.tmp"
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.dir / f"{name}.json")
        append_jsonl(self.log, [{"shard": name, "at": now(), "pid": os.getpid()}])

    def read(self, name: str) -> Any:
        return json.loads((self.dir / f"{name}.json").read_text())

    def run(self, names: list[str], work: Callable[[str], Any]) -> dict[str, int]:
        """Do `work` for every shard not yet written; counts of done and skipped."""
        counts = {"done": 0, "skipped": 0}
        for name in names:
            if self.done(name):
                counts["skipped"] += 1
                continue
            self.write(name, work(name))
            counts["done"] += 1
        return counts
