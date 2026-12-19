"""Train-only selection and band reporting for the Track 2 review."""
from collections import Counter
import fcntl
import gzip
import json
import math
from pathlib import Path

from ..contract import CP, sha256
from . import eval as evaluation
from .jepa import EVALUATOR, SOURCES, _pin
from .jepa_bands import _mask_metadata
from .jepa_scale import _sample
from .matrix import file_stamp

OUT = CP / "tracks/t2/review-v1"
MATRIX_ROOT = CP / "surface/loop/tags"
BANDS = ("head", "torso", "tail", "unseen")


def held_out(group):
    return int(sha256(f"track2-validation-v1:{group}")[:8], 16) % 10 == 0


def add_paths(parser):
    parser.add_argument("--matrix-root", type=Path, default=MATRIX_ROOT)
    parser.add_argument("--run-dir", type=Path, default=OUT)


def paths(parser, args):
    if args.matrix_root != MATRIX_ROOT and args.run_dir == OUT:
        parser.error("a different matrix root needs a fresh --run-dir")
    return {"matrix_root": args.matrix_root, "run_dir": args.run_dir}


def prepare(source, groups, *, matrix_root=MATRIX_ROOT, run_dir=OUT):
    matrix, out = matrix_root / SOURCES[source], run_dir / source / str(groups)
    out.mkdir(parents=True, exist_ok=True)
    assert file_stamp(Path(evaluation.__file__))["sha256"] == EVALUATOR
    with (out / "inputs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _pin(out / "data.json", {"evaluator": EVALUATOR, "fit_limit": groups,
                                 "partition": "track2-validation-v1", "validation_limit": 1000,
                                 "surface": {str(p.relative_to(matrix)): [p.stat().st_size, p.stat().st_mtime_ns]
                                             for p in (matrix / "train").iterdir() if p.is_file()}})
        fit = _sample(matrix, out, groups, exclude=held_out)
        path = out / "validation.json.gz"
        if not path.exists():
            rows = _mask_metadata(matrix, "train", include=held_out, limit=1000)
            with gzip.open(path.with_suffix(".tmp"), "wt") as f:
                json.dump(rows, f)
            path.with_suffix(".tmp").replace(path)
    with gzip.open(path, "rt") as f:
        return matrix, out, fit, json.load(f)


def vocabulary(matrix):
    return json.loads((matrix / "train/vocab.json").read_text())


def bands(support):
    ordered = sorted(support, key=lambda t: (-support[t], t))
    head, torso = math.ceil(len(ordered) * .01), math.ceil(len(ordered) * .10)
    return {t: "head" if i < head else "torso" if i < torso else "tail"
            for i, t in enumerate(ordered)}


def tally(rows, band, rankings):
    counts = {b: Counter(targets=0, **dict.fromkeys(rankings, 0)) for b in BANDS}
    for i, row in enumerate(rows):
        tops = {name: set(ranks[i][:10]) for name, ranks in rankings.items()}
        for tag in row["masked"]:
            b = band.get(tag, "unseen")
            counts[b]["targets"] += 1
            for name, top in tops.items():
                counts[b][name] += tag in top
    return counts


def select(counts, names):
    return {b: max(names, key=lambda n: sum(counts[c][n] for c in cohort))
            for b, cohort in [("seen", BANDS[:3]), *((b, (b,)) for b in BANDS[:3])]}


def weighted_recall(rows, rankings, vocab, k=10):
    """Seen recall with inverse-square-root full-train support per target."""
    weights = {t: v["train_support"] ** -0.5 for t, v in vocab.items()}
    targets = [{t: weights[t] for t in r["masked"] if t in weights} for r in rows]
    total = sum(sum(row.values()) for row in targets)
    return {name: (sum(target.get(t, 0.) for ranking, target in zip(ranks, targets, strict=True)
                       for t in ranking[:k]) / total if total else None)
            for name, ranks in rankings.items()}


def loop_report(matrix, rows, rankings, *, examples=None):
    calls = Counter()

    def predictor(name):
        def predict(visible, k):
            i = calls[name]
            if visible != tuple(rows[i]["visible"]):
                raise ValueError("mask replay differs from frozen evaluator")
            calls[name] += 1
            return rankings[name][i][:k]
        return predict

    result = evaluation.evaluate(matrix, {n: predictor(n) for n in rankings})
    assert all(calls[n] == len(rows) for n in rankings)
    vocab = vocabulary(matrix)
    band = bands({t: v["train_support"] for t, v in vocab.items()})
    counts = tally(rows, band, rankings)
    for name in rankings:
        for cohort, bs in (("seen", BANDS[:3]), ("unseen", BANDS[3:])):
            total = sum(counts[b]["targets"] for b in bs)
            hits = sum(counts[b][name] for b in bs)
            assert (hits / total if total else None) == result["recall"][name][cohort]["10"]
    result["bands"] = counts
    result["weighted_seen_recall@10"] = weighted_recall(rows, rankings, vocab)
    if examples:
        labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
        result["wins"] = wins(rows, band, rankings, labels, examples)
    return result


def wins(rows, band, rankings, labels, comparisons):
    result = {}
    for name, bar in comparisons:
        found = result[f"{name} vs {bar}"] = {}
        for row, chosen, baseline in zip(rows, rankings[name], rankings[bar], strict=True):
            for tag in row["masked"]:
                b = band.get(tag, "unseen")
                if b not in found and tag in chosen[:10] and tag not in baseline[:10]:
                    found[b] = {"group": row["group"], "target": labels[tag]["term"],
                                "rank": chosen.index(tag) + 1,
                                "visible": [labels[t]["term"] for t in row["visible"]]}
    return result
