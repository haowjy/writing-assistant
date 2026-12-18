"""The canonical term registry: one normalized table under `CP/registry/`.

    uv run python -m writing_assistant.priming.registry fetch      # pinned game vocabularies (network)
    uv run python -m writing_assistant.priming.registry snapshot   # the old sampler still draws as pinned
    uv run python -m writing_assistant.priming.registry pin        # copy its inputs to CP/old-sampler/
    WA_TAXONOMY_ROOT=$CP/old-sampler ...                           # run the old arm from that copy
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from writing_assistant.priming.contract import CP, sha256

REG = CP / "registry"
# A pinned copy of the old arm's inputs: WA_TAXONOMY_ROOT=<this> restores the old arm.
OLD_ROOT = CP / "old-sampler"


SNAPSHOT = Path(__file__).with_name("old_sampler_snapshot.json")
# The last commit that changed makers/taxonomy.py before the repaired arm: the old arm's code.
OLD_ARM_COMMIT = "8bd322279971c7d8f7a5504c82832108989b3009"


def old_arm_snapshot() -> dict:
    """What pins the old sampler: its code commit, every input file's SHA-256 ("absent" when the
    sampler falls back), a digest of each source's paths, and draws for fixed seeds."""
    from writing_assistant.makers import taxonomy as t

    inputs = {s.path: sha256((t.ROOT / s.path).read_bytes()) if (t.ROOT / s.path).is_file() else "absent"
              for s in sorted(t.SOURCES.values(), key=lambda s: s.path)}
    pools = dict(t._ANY_POOLS) | t._ROLL_POOLS
    return {
        "taxonomy_commit": OLD_ARM_COMMIT,
        "inputs": inputs,
        # Every path each source offers (file or fallback): a change no fixed draw happens to hit.
        "paths": {key: sha256(json.dumps(t.paths(key), ensure_ascii=False)) for key in sorted(t.SOURCES)},
        "world_prime": [t.world_prime(seed) for seed in range(6)],
        "sample": {facet: [t.sample(random.Random(f"snapshot:{facet}:{i}"), pool) for i in range(4)]
                   for facet, pool in sorted(pools.items())},
        "draws": list(t.draws(("a", "b"), 4, seed=7)),
    }


def pin_old_inputs(log) -> None:
    """Copy every file the old arm reads to OLD_ROOT (the SSA list included: names are part of
    the arm), checked against the snapshot's hashes. A copy already matching is left alone."""
    pinned = json.loads(SNAPSHOT.read_text())["inputs"]
    from writing_assistant.makers.taxonomy import ROOT
    for rel, digest in pinned.items():
        dest = OLD_ROOT / rel
        if digest == "absent" or (dest.is_file() and sha256(dest.read_bytes()) == digest):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(ROOT / rel, tmp)
        if sha256(tmp.read_bytes()) != digest:
            tmp.unlink()
            raise ValueError(f"{ROOT / rel} no longer matches the snapshot: the old arm has moved")
        tmp.replace(dest)
        log(f"pinned {rel}")
    (OLD_ROOT / "inputs.json").write_text(json.dumps(pinned, indent=1) + "\n")
    log(f"old-sampler: {sum(d != 'absent' for d in pinned.values())} files, "
        f"{sum(d == 'absent' for d in pinned.values())} absent")


def old_arm_moved() -> list[str]:
    """What of the pinned snapshot the old sampler no longer reproduces; empty when it holds."""
    # Through JSON so tuples compare as the lists the file holds.
    pinned, now = json.loads(SNAPSHOT.read_text()), json.loads(json.dumps(old_arm_snapshot()))
    moved = [f"inputs:{f}" for f in pinned["inputs"] if pinned["inputs"][f] != now["inputs"].get(f)]
    return moved + [k for k in pinned if k != "inputs" and pinned[k] != now[k]]


@cache
def commit() -> str:
    """This checkout's HEAD, `+dirty` when the working tree differs from it."""
    repo = Path(__file__).resolve().parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                           capture_output=True, text=True, check=True).stdout.strip()
    return head + ("+dirty" if dirty else "")


def _logger(name: str):
    REG.mkdir(parents=True, exist_ok=True)
    path = REG / f"{name}.log"

    def log(msg: str) -> None:
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m writing_assistant.priming.registry")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="fetch and pin the game vocabularies (skips what has a receipt)")
    snap = sub.add_parser("snapshot", help="compare the old sampler with its pinned snapshot")
    snap.add_argument("--write", action="store_true", help="record the snapshot instead (only before a repair)")
    sub.add_parser("pin", help=f"copy the old arm's inputs to {OLD_ROOT}")
    args = p.parse_args(argv)
    if args.cmd == "snapshot":
        if args.write:
            SNAPSHOT.write_text(json.dumps(old_arm_snapshot(), indent=1, ensure_ascii=False) + "\n")
            print(f"wrote {SNAPSHOT}")
            return 0
        moved = old_arm_moved()
        print(f"old arm moved: {', '.join(moved)}" if moved else "old arm: ok")
        return 1 if moved else 0
    if args.cmd == "pin":
        pin_old_inputs(_logger("pin"))
    if args.cmd == "fetch":
        from writing_assistant.priming import games
        games.fetch(_logger("fetch"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
