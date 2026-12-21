from __future__ import annotations

from collections import Counter
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
from itertools import count, islice
import json
from pathlib import Path
import subprocess
from typing import Iterable, NamedTuple

from ..contract import CP, Receipt, TAG_EDGES, sha256, split_by_edges

SHARD = 100_000
LEGACY_MATRIX_ROOT = CP / "tags"


class Work(NamedTuple):
    id: str
    group: str
    tags: list[str]
    votes: dict[str, int] | None = None
    metadata: dict[str, list[str]] | None = None


def file_stamp(path: Path) -> dict:
    with path.open("rb") as f:
        return {"bytes": path.stat().st_size, "sha256": hashlib.file_digest(f, "sha256").hexdigest()}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, value) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def log(out: Path, **values) -> None:
    line = json.dumps(values)
    with (out / "build.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def read_rows(out: Path, split: str):
    for shard in sorted((out / split).glob("*.jsonl.gz")):
        with gzip.open(shard, "rt", encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def _write_group_sizes(out: Path) -> dict:
    groups: Counter = Counter()
    for split in TAG_EDGES:
        for r in read_rows(out, split):
            groups[r["group"]] += 1
    total = groups.total()
    sizes = sorted(groups.values())
    def q(p: float) -> int:
        return sizes[min(len(sizes) - 1, int(p * len(sizes)))] if sizes else 0
    summary = {
        "works": total,
        "groups": len(groups),
        "multi_work_groups": sum(n > 1 for n in sizes),
        "works_in_multi_work_groups": sum(n for n in sizes if n > 1),
        "size_quantiles": {"p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "p999": q(0.999), "max": sizes[-1] if sizes else 0},
        "largest": [
            {"group": g, "works": n, "share": round(n / total, 6) if total else 0.0,
             "split": split_by_edges(g, TAG_EDGES)}
            for g, n in groups.most_common(20)
        ],
    }
    write_json(out / "group-sizes.json", summary)
    return summary


def publish(out: Path, receipt: Receipt, records: Iterable[Work | str], labels: dict[str, str],
            train_group_support: dict[str, int] | None = None) -> None:
    counts: Counter = Counter()
    train: Counter = Counter()
    vocab = set()
    checkpoints = out / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    for split in TAG_EDGES:
        (out / split).mkdir(exist_ok=True)
    with (out / "build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity = {k: getattr(receipt, k) for k in ("source", "revision", "files", "schema_version")}
        identity_path = out / "input.json"
        if identity_path.exists() and identity != json.loads(identity_path.read_text()):
            raise ValueError(f"inputs changed: {out}")
        write_json(identity_path, identity)
        if (out / "receipt.json").exists():
            log(out, status="complete")
            return
        records = iter(records)
        for i in count():
            stamp = checkpoints / f"{i:05}.json"
            batch = islice(records, SHARD)
            if stamp.exists():
                with stamp.open() as f:
                    info = json.load(f)
                # A compressed source must replay input to seek; completed outputs are not rewritten.
                for _ in batch:
                    pass
                log(out, resumed=i, **info["counts"])
            else:
                info = _write_shard(out, i, batch)
                if not info["counts"]:
                    break
                write_json(stamp, info)
                log(out, shard=i, **info["counts"])
            counts.update(info["counts"])
            train.update(info["train"])
            vocab.update(info["vocab"])
        # The loop never needs an inventory containing audit-only definitions. The auditor
        # gets its own vocabulary; train support is computed before either vocabulary is written.
        seen = set(train)
        loop = {tag for r in read_rows(out, "loop-dev") for tag in r["tags"]}
        for directory, terms in [(out, vocab), (out / "train", seen), (out / "loop-dev", seen | loop)]:
            write_json(directory / "vocab.json", {
                tag: {"term": labels.get(tag, tag), "train_support": train[tag],
                      **({"train_group_support": train_group_support[tag]} if train_group_support is not None else {}),
                      "rarity": ("unseen" if not train[tag] else "rare" if train[tag] < 5 else "common")}
                for tag in sorted(terms)
            })
        _write_group_sizes(out)
        receipt.counts = dict(counts)
        write_json(out / "receipt.json", receipt.model_dump(mode="json"))
        log(out, status="finished", tags=len(vocab), **counts)


def _write_shard(out, i, batch):
    counts: Counter = Counter()
    train: Counter = Counter()
    vocab = set()
    with ExitStack() as stack:
        shards = {s: out / s / f"{i:05}.jsonl.gz" for s in TAG_EDGES}
        writers = {s: stack.enter_context(gzip.open(p.with_suffix(".tmp"), "wt", encoding="utf-8", compresslevel=1))
                   for s, p in shards.items()}
        for work in batch:
            counts["input"] += 1
            if isinstance(work, str):
                counts[f"skipped:{work}"] += 1
                continue
            tags = sorted(set(work.tags))
            if not tags:
                if work.metadata is None or not any(work.metadata.values()):
                    counts["skipped:no_tags"] += 1
                    continue
                counts["metadata_only"] += 1
            split = split_by_edges(work.group, TAG_EDGES)
            counts["accepted"] += 1
            counts[split] += 1
            if split == "train":
                train.update(tags)
            vocab.update(tags)
            record = {"work": work.id, "group": work.group, "split": split, "tags": tags,
                      "tag_sha256": sha256(json.dumps(tags))}
            if work.votes is not None:
                record["votes"] = work.votes
            if work.metadata is not None:
                record["archive_metadata"] = work.metadata
            writers[split].write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
    for path in shards.values():
        if counts["input"]:
            path.with_suffix(".tmp").replace(path)
        else:
            path.with_suffix(".tmp").unlink()
    return {"counts": counts, "train": train, "vocab": sorted(vocab)}


def importer() -> str:
    return "writing_assistant.priming.tags@" + subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip()
