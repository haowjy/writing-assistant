"""bench-v0 world tasks: only the old `dev` rows, by whole template family: families in rank
order go to loop-dev until it holds at least 10 tasks, then to audit-dev likewise. The bench's
own split and hash are untouched; dev families left over are not imported."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from writing_assistant.episode.store import TASKS_DIR
from writing_assistant.priming.contract import Receipt, rank, sha256
from writing_assistant.priming.sources import Item, importer, local_file

FILE = TASKS_DIR / "1a.jsonl"
MIN_TASKS = {"loop-dev": 10, "audit-dev": 10}


def family(row: dict) -> str:
    # A row without a template is its own family (its scenario id).
    return row["payload"].get("template") or row["task_id"].rsplit(":", 1)[-1]


def allocate(rows: list[dict]) -> tuple[list[Item], dict[str, int]]:
    dev = [r for r in rows if r["split"] == "dev"]
    by_family: dict[str, list[dict]] = defaultdict(list)
    for r in dev:
        by_family[family(r)].append(r)
    order = sorted(by_family, key=lambda f: rank(f"bench-1a:{f}"))
    items, counts = [], {"input": len(rows), "input:dev": len(dev), "families:dev": len(order)}
    at = 0
    for split, least in MIN_TASKS.items():
        n = 0
        while n < least and at < len(order):
            fam = order[at]
            for r in by_family[fam]:
                canon = json.dumps(r, sort_keys=True, ensure_ascii=False)
                items.append(Item(
                    source="bench-1a", source_id=r["task_id"], upstream=f"bench-1a:{fam}",
                    raw_sha256=sha256(canon), norm_sha256=sha256(canon), split=split,
                    meta={"kind": r["kind"], "template": fam, "world_seed": r["payload"].get("world_seed")},
                ))
            n += len(by_family[fam])
            at += 1
    counts["skipped:family-not-drawn"] = sum(len(by_family[f]) for f in order[at:])
    counts["accepted"] = len(items)
    return items, counts


def load(root: Path, path: Path = FILE) -> tuple[Receipt, list[Item]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    items, counts = allocate(rows)
    f = local_file(path)
    return Receipt(
        source="bench-1a", url=str(path), revision=f["sha256"][:12], fetched_at=f["mtime"],
        files={path.name: {"bytes": f["bytes"], "sha256": f["sha256"]}},
        licence="project-made task rows; mounted corpus works keep their own licences",
        importer=importer(__name__), counts=counts, purpose={"eval": True, "train": False, "release": False, "local": False},
        notes="old dev rows only, whole template families",
    ), items
