from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import monotonic

import numpy as np
import torch

from ..contract import CP, Receipt
from . import eval as evaluation
from .baseline import MAX_TAGS, MIN_COUNT, sample_train_groups, top_indices
from .jepa import EVALUATOR, _fit, _pin, _predictor
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, log, write_json

OUT = CP / "tracks/t2/jepa/ao3-scale-v1"
SIZES = (20_000, 200_000, 2_000_000, 6_000_000)


def _sample(matrix, out, limit, **selection):
    path = out / "sample.npz"
    if not path.exists():
        started = monotonic()
        log(out, status="sampling", limit=limit)
        groups = sample_train_groups(matrix, limit, **selection)
        counts = Counter(tag for tags in groups for tag in tags)
        ids = sorted(counts, key=lambda t: (-counts[t], t))
        index = {tag: i for i, tag in enumerate(ids, 1)}
        # Flatten once; keep singleton rows and tags for conditional's denominators.
        baskets = np.zeros((len(groups), MAX_TAGS), dtype=np.int32)
        for i, tags in enumerate(groups):
            baskets[i, :len(tags)] = [index[tag] for tag in tags]
        support = np.array([counts[tag] for tag in ids])
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, ids=ids, baskets=baskets, support=support)
        tmp.replace(path)
        log(out, status="sampled", groups=len(groups), tags=len(ids),
            seconds=round(monotonic() - started, 3))
    with np.load(path) as data:
        return data["ids"], data["baskets"], data["support"]


def conditional_scores(ids, baskets, support):
    """Train-only conditional co-occurrence: visible tags -> (score per tag, observed indices).

    A train-only inverted index represents the exact pair counts. Cache only
    queried edges instead of materializing the full vocabulary squared."""
    flat = baskets.ravel()
    nonzero = np.flatnonzero(flat)
    posting_rows = (nonzero[np.argsort(flat[nonzero], kind="stable")] // baskets.shape[1]).astype(np.int32)
    offsets = np.concatenate(([0], support.cumsum()))
    index = {tag: i for i, tag in enumerate(ids)}
    edges = {}

    def score(visible):
        observed = [index[tag] for tag in visible if tag in index]
        total = np.zeros(len(ids))
        for o in observed:
            if o not in edges:
                rows = posting_rows[offsets[o]:offsets[o + 1]]
                counts = np.bincount(baskets[rows].ravel(), minlength=len(ids) + 1)[1:]
                col = np.flatnonzero(counts)
                edges[o] = col, (counts[col].astype(np.float32) / np.float32(support[o]))
            col, probability = edges[o]
            total[col] += probability
        return total, observed

    return score


def _conditional(ids, baskets, support):
    score = conditional_scores(ids, baskets, support)

    def predict(visible, k):
        total, observed = score(visible)
        return [ids[i] for i in top_indices(total, observed, k)]

    return predict


def run(limit, seed, epochs, threads, *, matrix_root=LEGACY_MATRIX_ROOT, run_dir=OUT):
    started = monotonic()
    torch.set_num_threads(threads)
    matrix = matrix_root / "ao3"
    receipt_path = matrix / "receipt.json"
    receipt = Receipt.model_validate_json(receipt_path.read_text())
    if not all(receipt.purpose.get(purpose) for purpose in ("train", "eval")):
        raise ValueError("AO3 is not enabled for fit and evaluation")
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    out = run_dir / f"groups-{limit}" / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(out / "config.json", {"limit": limit, "seed": seed, "epochs": epochs,
                                  "torch": str(torch.__version__), "threads": threads,
                                  "receipt": file_stamp(receipt_path), "evaluator_sha256": EVALUATOR,
                                  "code": {p.name: file_stamp(p)["sha256"] for p in
                                           (Path(__file__), Path(__file__).with_name("jepa.py"),
                                            Path(__file__).with_name("baseline.py"))},
                                  "surface": {str(p.relative_to(matrix)): [p.stat().st_size, p.stat().st_mtime_ns]
                                              for split in ("train", "loop-dev")
                                              for p in (matrix / split).glob("*") if p.is_file()}})
        report = out / "loop-dev.json"
        if report.exists():
            log(out, status="complete")
            return
        ids, baskets, support = _sample(matrix, out, limit)
        n = np.count_nonzero(support >= MIN_COUNT)
        kept = np.where(baskets <= n, baskets, 0)
        usable = kept[(kept != 0).sum(axis=1) >= 2]
        del kept
        log(out, status="fitting", groups=len(baskets), usable_groups=len(usable), tags=int(n))
        model, vectors = _fit({"ids": ids[:n], "works": usable}, out, {"seed": seed, "epochs": epochs})
        del usable
        result = evaluation.evaluate(matrix, {"jepa": _predictor(ids[:n], model, vectors),
                                             "conditional": _conditional(ids, baskets, support)})
        write_json(report, result)
        log(out, status="finished", seconds=round(monotonic() - started, 3),
            peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, recall=result["recall"],
            groups=result["groups"], target_counts=result["target_counts"])


def main():
    parser = ArgumentParser()
    parser.add_argument("groups", type=int, choices=SIZES)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.matrix_root != LEGACY_MATRIX_ROOT and args.run_dir == OUT:
        parser.error("a different matrix root needs a fresh --run-dir")
    if args.seed < 0 or args.epochs < 1 or args.threads < 1:
        parser.error("nonnegative seed and positive epochs and threads required")
    run(args.groups, args.seed, args.epochs, args.threads, matrix_root=args.matrix_root, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
