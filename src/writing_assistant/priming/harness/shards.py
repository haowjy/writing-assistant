"""What a queued job is made of: resumable shards, and the jobs the harness can run.

A job is `python -m writing_assistant.priming.harness job <name> --dir <out> [options]`; the
queue passes `{dir}`. A job writes its outputs as shards under its directory: a finished shard
is a file renamed into place, so a restart skips it and redoes only the shard it was killed in.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from writing_assistant.priming.harness.records import append_jsonl, now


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
        append_jsonl(self.log, [json.dumps({"shard": name, "at": now(), "pid": os.getpid()})])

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


def fake(out: Path, shards: int = 10, seconds: float = 1.0) -> dict[str, int]:
    """A CPU-only stand-in for a GPU job: `shards` steps of `seconds` each. Kill it mid-run and
    run it again to see the queue resume it from the next unwritten shard."""
    def step(name: str) -> dict[str, Any]:
        time.sleep(seconds)
        return {"shard": name, "pid": os.getpid()}

    return Shards(out).run([f"{i:04d}" for i in range(shards)], step)
