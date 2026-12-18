from argparse import ArgumentParser
from collections import Counter
import gzip
import heapq
import json
import math
from pathlib import Path

import numpy as np
import torch

from ..contract import CP, sha256
from . import eval as evaluation
from .baseline import MIN_COUNT
from .jepa import EVALUATOR, JEPA, _predictor
from .jepa_scale import _conditional
from .matrix import file_stamp, read_rows, write_json


def _mask_metadata(matrix):
    # The frozen evaluator does not export masks beyond its first three examples.
    # Recover metadata separately; replay below checks the order and all hit totals.
    version = evaluation.VERSION
    best = {}
    for row in read_rows(matrix, "loop-dev"):
        if len(row["tags"]) < 2:
            continue
        group = row["group"]
        rank = sha256(f"{version}:example:{row['work']}")
        if group not in best or rank < best[group][0]:
            best[group] = rank, row["tags"]
    groups = heapq.nsmallest(evaluation.MAX_GROUPS, best, key=lambda g: sha256(f"{version}:group:{g}"))
    trials = []
    for group in groups:
        ordered = sorted(best[group][1], key=lambda tag: sha256(f"{version}:mask:{group}:{tag}"))
        cut = max(1, len(ordered) // 3)
        trials.append({"group": group, "visible": sorted(ordered[cut:]), "masked": ordered[:cut], "top10": {}})
    return trials


def _export(matrix, out, output):
    trials = _mask_metadata(matrix)
    with np.load(out / "seed-17/sample.npz") as data:
        ids = data["ids"]
        support = data["support"]
        predictors = {"conditional": _conditional(ids, data["baskets"], support)}
    n = int(np.count_nonzero(support >= MIN_COUNT))
    for seed in (17, 29):
        state = torch.load(out / f"seed-{seed}/checkpoint.pt", weights_only=True)
        model = JEPA(n).eval()
        model.load_state_dict(state["model"])
        vectors = state["teacher"]["weight"][1:]
        predictors[f"jepa-{seed}"] = _predictor(ids[:n], model, vectors)

    calls = Counter()

    def record(name, predict):
        def wrapped(visible, k):
            row = trials[calls[name]]
            if tuple(row["visible"]) != visible:
                raise ValueError("mask replay differs from frozen evaluator")
            ranking = predict(visible, k)
            row["top10"][name] = ranking[:10]
            calls[name] += 1
            return ranking

        return wrapped

    replay = evaluation.evaluate(matrix, {name: record(name, fn) for name, fn in predictors.items()})
    if any(calls[name] != len(trials) for name in predictors):
        raise ValueError("evaluation group counts differ")
    for seed in (17, 29):
        original = json.loads((out / f"seed-{seed}/loop-dev.json").read_text())
        for model, key in [("conditional", "conditional"), (f"jepa-{seed}", "jepa")]:
            if replay["recall"][model] != original["recall"][key]:
                raise ValueError(f"rank replay disagrees with saved {model} scores")
    tmp = output.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in trials:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output)
    return replay


def run(groups):
    torch.set_num_threads(2)
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    matrix = CP / "surface/loop/tags/ao3"
    out = CP / "tracks/t2/jepa/ao3-scale-v1" / f"groups-{groups}"
    ranks = out / "rankings.jsonl.gz"
    replay = _export(matrix, out, ranks)
    train = json.loads((matrix / "train/vocab.json").read_text())
    ordered = sorted(train, key=lambda t: (-train[t]["train_support"], t))
    head = math.ceil(len(ordered) * 0.01)
    torso = math.ceil(len(ordered) * 0.10)
    band = {tag: ("head" if i < head else "torso" if i < torso else "tail") for i, tag in enumerate(ordered)}
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    names = ("conditional", "jepa-17", "jepa-29")
    counts = {b: Counter(targets=0, **dict.fromkeys(names, 0)) for b in ("head", "torso", "tail", "unseen")}
    examples = {name: [] for name in names[1:]}
    with gzip.open(ranks, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            tops = {name: set(row["top10"][name]) for name in names}
            for tag in row["masked"]:
                b = band.get(tag, "unseen")
                counts[b]["targets"] += 1
                for name in names:
                    counts[b][name] += tag in tops[name]
                for name in names[1:]:
                    if tag in tops[name] and tag not in tops["conditional"] and len(examples[name]) < 3:
                        examples[name].append({
                            "group": row["group"], "band": b, "hidden_hit": labels[tag]["term"],
                            "visible": [labels[t]["term"] for t in row["visible"]],
                            "rank": row["top10"][name].index(tag) + 1,
                            "conditional_top10": [labels[t]["term"] for t in row["top10"]["conditional"]],
                        })
    seen = ("head", "torso", "tail")
    assert sum(counts[b]["targets"] for b in seen) == replay["target_counts"]["seen"]
    assert counts["unseen"]["targets"] == replay["target_counts"]["unseen"]
    for name in names:
        assert sum(counts[b][name] for b in seen) / replay["target_counts"]["seen"] == replay["recall"][name]["seen"]["10"]
        assert counts["unseen"][name] / replay["target_counts"]["unseen"] == replay["recall"][name]["unseen"]["10"]
    write_json(out / "frequency-bands.json", {"counts": counts, "train_tag_counts": {
        "head": head, "torso": torso - head, "tail": len(ordered) - torso}, "examples": examples})
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("groups", type=int, choices=(20_000, 200_000, 2_000_000))
    run(parser.parse_args().groups)
