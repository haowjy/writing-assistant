"""Frozen Track 2 loop-dev protocol. Predictors receive only the visible tags."""

from collections import Counter
import hashlib
import heapq
import json
from pathlib import Path

from ..contract import sha256
from .matrix import read_rows

VERSION = "tag-reconstruction-v0"
K = (5, 10, 20)
MAX_GROUPS = 5_000


def evaluate(matrix, predictors):
    vocabulary = set(json.loads((matrix / "train/vocab.json").read_text()))
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())

    def describe(tags):
        return [{"id": tag, "name": labels[tag]["term"]} for tag in tags]
    trial = {}
    for row in read_rows(matrix, "loop-dev"):
        if len(row["tags"]) < 2:
            continue
        group = row["group"]
        rank = sha256(f"{VERSION}:example:{row['work']}")
        if group not in trial or rank < trial[group][0]:
            trial[group] = rank, row["tags"]
    groups = heapq.nsmallest(MAX_GROUPS, trial, key=lambda g: sha256(f"{VERSION}:group:{g}"))
    totals: Counter = Counter()
    hits = {name: {split: Counter() for split in ("seen", "unseen")} for name in predictors}
    examples = []
    for group in groups:
        _, tags = trial[group]
        order = sorted(tags, key=lambda tag: sha256(f"{VERSION}:mask:{group}:{tag}"))
        n = max(1, len(order) // 3)
        masked = {"seen": set(), "unseen": set()}
        for tag in order[:n]:
            masked["seen" if tag in vocabulary else "unseen"].add(tag)
        for cohort, targets in masked.items():
            totals[cohort] += len(targets)
        visible = tuple(sorted(order[n:]))
        example = None
        if len(examples) < 3:
            example = {"group": group, "visible": describe(visible), "masked": describe(order[:n]), "top10": {}}
        for name, predict in predictors.items():
            ranking = list(predict(visible, max(K)))
            if len(set(ranking)) != len(ranking) or set(visible).intersection(ranking):
                raise ValueError(f"{name} returned duplicate or visible tags")
            if example is not None:
                example["top10"][name] = describe(ranking[:10])
            for k in K:
                for cohort, targets in masked.items():
                    hits[name][cohort][k] += len(targets.intersection(ranking[:k]))
        if example is not None:
            examples.append(example)
    return {
        "protocol": VERSION,
        "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split": "loop-dev",
        "groups": len(groups),
        "target_counts": dict(totals),
        "examples": examples,
        "recall": {name: {cohort: {str(k): h[k] / totals[cohort] if totals[cohort] else None for k in K}
                          for cohort, h in by_cohort.items()} for name, by_cohort in hits.items()},
    }
