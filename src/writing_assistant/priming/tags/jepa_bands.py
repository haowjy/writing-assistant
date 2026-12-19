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
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, read_rows, write_json


def _mask_metadata(matrix, split="loop-dev", *, include=lambda group: True, limit=evaluation.MAX_GROUPS):
    # The frozen evaluator does not export masks beyond its first three examples.
    # Recover metadata separately; replay below checks the order and all hit totals.
    version = evaluation.VERSION
    best = {}
    for row in read_rows(matrix, split):
        if len(row["tags"]) < 2:
            continue
        group = row["group"]
        if not include(group):
            continue
        rank = sha256(f"{version}:example:{row['work']}")
        if group not in best or rank < best[group][0]:
            best[group] = rank, row["tags"]
    groups = heapq.nsmallest(limit, best, key=lambda g: sha256(f"{version}:group:{g}"))
    trials = []
    for group in groups:
        ordered = sorted(best[group][1], key=lambda tag: sha256(f"{version}:mask:{group}:{tag}"))
        cut = max(1, len(ordered) // 3)
        trials.append({"group": group, "visible": sorted(ordered[cut:]), "masked": ordered[:cut], "top10": {}})
    return trials


def _predictors(out, contrast):
    sample = out / ("sample.npz" if contrast else "seed-17/sample.npz")
    with np.load(sample) as data:
        ids, support = data["ids"], data["support"]
        conditional = _conditional(ids, data["baskets"], support)
    predictors = {"conditional": conditional}
    expected = {}
    n = int(np.count_nonzero(support >= MIN_COUNT))
    for seed in (17, 29):
        seed_dir = out / f"seed-{seed}"
        state = torch.load(seed_dir / "checkpoint.pt", weights_only=True)
        if contrast:
            from .jepa_contrast import ContrastiveSet, with_latent

            model = ContrastiveSet(n).eval()
            model.load_state_dict(state["model"])
            members = with_latent(conditional, ids, support, model)
        else:
            model = JEPA(n).eval()
            model.load_state_dict(state["model"])
            members = {"conditional": conditional,
                       "jepa": _predictor(ids[:n], model, state["teacher"]["weight"][1:])}
        saved = json.loads((seed_dir / "loop-dev.json").read_text())["recall"]
        for name, predict in members.items():
            key = name if name == "conditional" else f"{name}-{seed}"
            if key in expected and saved[name] != expected[key]:
                raise ValueError(f"seeds disagree on {key} scores")
            predictors[key] = predict
            expected[key] = saved[name]
    return predictors, expected


def _export(matrix, predictors, expected, output):
    trials = _mask_metadata(matrix)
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
    if replay["recall"] != expected:
        raise ValueError("rank replay disagrees with saved scores")
    tmp = output.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in trials:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(output)
    return replay


def run(groups, contrast=False, *, matrix_root=LEGACY_MATRIX_ROOT, run_dir=None):
    torch.set_num_threads(2)
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    if contrast:
        from .jepa_contrast import OUT, location

        matrix, out = location("ao3", groups, matrix_root=matrix_root, run_dir=run_dir or OUT)
    else:
        matrix = matrix_root / "ao3"
        out = (run_dir or CP / "tracks/t2/jepa/ao3-scale-v1") / f"groups-{groups}"
    ranks = out / "rankings.jsonl.gz"
    predictors, expected = _predictors(out, contrast)
    replay = _export(matrix, predictors, expected, ranks)
    train = json.loads((matrix / "train/vocab.json").read_text())
    ordered = sorted(train, key=lambda t: (-train[t]["train_support"], t))
    head = math.ceil(len(ordered) * 0.01)
    torso = math.ceil(len(ordered) * 0.10)
    band = {tag: ("head" if i < head else "torso" if i < torso else "tail") for i, tag in enumerate(ordered)}
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    names = tuple(predictors)
    counts = {b: Counter(targets=0, **dict.fromkeys(names, 0)) for b in ("head", "torso", "tail", "unseen")}
    examples = {name: ({b: [] for b in counts} if contrast else []) for name in names[1:]}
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
                    wins = examples[name][b] if contrast else examples[name]
                    if tag in tops[name] and tag not in tops["conditional"] and len(wins) < 3:
                        wins.append({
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
        unseen = replay["target_counts"]["unseen"]
        assert (counts["unseen"][name] / unseen if unseen else None) == replay["recall"][name]["unseen"]["10"]
    write_json(out / "frequency-bands.json", {"counts": counts, "train_tag_counts": {
        "head": head, "torso": torso - head, "tail": len(ordered) - torso}, "examples": examples})
    print(json.dumps(counts))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("groups", type=int, choices=(20_000, 200_000, 2_000_000))
    parser.add_argument("--contrast", action="store_true")
    parser.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
    parser.add_argument("--run-dir", type=Path)
    args = parser.parse_args()
    if args.matrix_root != LEGACY_MATRIX_ROOT and args.run_dir is None:
        parser.error("a different matrix root needs its matching --run-dir")
    run(args.groups, args.contrast, matrix_root=args.matrix_root, run_dir=args.run_dir)
