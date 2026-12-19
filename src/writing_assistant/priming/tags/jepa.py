from argparse import ArgumentParser
from collections import Counter
from copy import deepcopy
import fcntl
import json
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..contract import CP, Receipt
from . import eval as evaluation
from .baseline import FIT_GROUPS, MAX_TAGS, MIN_COUNT, sample_train_groups, top_indices
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, log, write_json

EVALUATOR = "663c5cb5bc58809c451e3800e35d441e2a130257d80424cd024267c5906fd673"
SOURCES = {"ifdb": "games/ifdb", "wikidata": "games/wikidata",
           **{name: name for name in ("ao3", "goodreads", "tvtropes")}}
DIM = 32
HIDDEN = 64
BATCH = 256
EPOCHS = 40
EMA = 0.99
LR = 0.003
THREADS = 2


class JEPA(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.tags = nn.Embedding(n + 1, DIM, padding_idx=0)
        nn.init.normal_(self.tags.weight[1:], std=0.5)
        self.predict = nn.Sequential(nn.Linear(DIM, HIDDEN), nn.GELU(), nn.Linear(HIDDEN, DIM))

    def forward(self, visible):
        size = (visible != 0).sum(dim=1, keepdim=True)
        return self.predict(self.tags(visible).sum(dim=1) / size)


def _mask(works, rng):
    valid = works != 0
    order = np.argsort(rng.random(works.shape) + ~valid, axis=1)
    shuffled = np.take_along_axis(works, order, axis=1)
    hidden = np.arange(works.shape[1]) < np.maximum(1, valid.sum(axis=1, keepdims=True) // 3)
    return np.where(hidden, 0, shuffled), np.where(hidden, shuffled, 0)


def _guard(vectors):
    centered = vectors - vectors.mean(dim=0)
    cov = centered.T @ centered / (len(centered) - 1)
    var = cov.diagonal()
    std = (var + 1e-4).sqrt()
    offdiag = cov - var.diag()
    return F.relu(1 - std).mean(), offdiag.square().sum() / DIM, std.mean()


def _fit(sample, out, config):
    seed = config["seed"]
    torch.manual_seed(seed)
    n = len(sample["ids"])
    works = sample["works"]
    model = JEPA(n)
    teacher = deepcopy(model.tags).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    checkpoint = out / "checkpoint.pt"
    state = None
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(state["model"])
        teacher.load_state_dict(state["teacher"])
        opt.load_state_dict(state["optimizer"])
        log(out, status="resumed", epoch=state["epoch"])
    for epoch in range(1 if state is None else state["epoch"] + 1, config["epochs"] + 1):
        start = monotonic()
        rng = np.random.default_rng([seed, epoch])
        metrics = torch.zeros(4)
        batches = 0
        for rows in np.array_split(rng.permutation(len(works)), (len(works) + BATCH - 1) // BATCH):
            visible, hidden = map(torch.from_numpy, _mask(works[rows], rng))
            pred = model(visible)
            goal = teacher(hidden).sum(dim=1) / (hidden != 0).sum(dim=1, keepdim=True)
            prediction = F.mse_loss(pred, goal)
            # Regularize the actual retrieval geometry rather than a discarded projection.
            # Uniform tag samples keep ubiquitous labels from dominating this guard.
            sample_ids = torch.from_numpy(rng.integers(1, n + 1, size=BATCH))
            variance, covariance, std = _guard(model.tags(sample_ids))
            loss = prediction + variance + 0.04 * covariance
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                teacher.weight.lerp_(model.tags.weight, 1 - EMA)
                metrics += torch.stack((prediction, variance, covariance, std))
            batches += 1
        if not torch.isfinite(metrics).all():
            raise FloatingPointError("nonfinite JEPA fit")
        tmp = out / "checkpoint.tmp"
        torch.save({"epoch": epoch, "model": model.state_dict(), "teacher": teacher.state_dict(),
                    "optimizer": opt.state_dict()}, tmp)
        tmp.replace(checkpoint)
        log(out, epoch=epoch, seconds=round(monotonic() - start, 3),
            **dict(zip(("mse", "variance_penalty", "covariance_penalty", "tag_std"),
                       (metrics / batches).tolist())))
    return model.eval(), teacher.weight.detach()[1:]


def _train_sample(matrix, out, source):
    path = out / "sample.npz"
    if not path.exists():
        log(out, status="sampling", source=source, limit=FIT_GROUPS)
        groups = sample_train_groups(matrix)
        counts = Counter(tag for tags in groups for tag in tags)
        ids = sorted((t for t in counts if counts[t] >= MIN_COUNT), key=lambda t: (-counts[t], t))
        index = {tag: i for i, tag in enumerate(ids, 1)}
        works = []
        for group in groups:
            tags = [index[tag] for tag in group if tag in index]
            if len(tags) >= 2:
                works.append(tags + [0] * (MAX_TAGS - len(tags)))
        if not works:
            raise ValueError(f"{source}: no train groups with two supported tags")
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez(f, ids=ids, works=np.array(works, dtype=np.int32))
        tmp.replace(path)
        log(out, status="sampled", groups=len(groups), usable_groups=len(works), tags=len(ids),
            skipped_lt_two=len(groups) - len(works))
    with np.load(path) as arrays:
        return dict(arrays)


def _predictor(ids, model, vectors):
    index = {tag: i for i, tag in enumerate(ids)}
    candidates = F.normalize(vectors).numpy()

    @torch.inference_mode()
    def predict(visible, k):
        observed = [index[tag] for tag in visible if tag in index]
        if not observed:
            return []
        query = F.normalize(model(torch.tensor([observed]) + 1))[0].numpy()
        return [ids[i] for i in top_indices(candidates @ query, observed, k)]

    return predict


def _blend(matrix, baseline, ids, vectors):
    fit = json.loads((baseline / "fit.json").read_text())
    with np.load(baseline / "models.npz") as arrays:
        center = torch.from_numpy(arrays["center"])
    item_ids = fit["tags"][:len(center)]
    if ids.tolist() != item_ids:
        raise ValueError("item2vec and JEPA sampled vocabularies differ")
    spaces = {"jepa": F.normalize(vectors).numpy(), "item2vec": F.normalize(center).numpy()}
    # Keep endpoints interpretable and use the same pairs: both cosines must be in
    # their own lowest quartile among common-tag pairs.
    a, b = np.triu_indices(min(500, len(ids)), 1)
    cosines = {name: (v[a] * v[b]).sum(axis=1) for name, v in spaces.items()}
    eligible = np.flatnonzero(np.logical_and.reduce([
        cos <= np.quantile(cos, 0.25) for cos in cosines.values()]))
    labels = json.loads((matrix / "train/vocab.json").read_text())

    def tag(i):
        return {"id": str(ids[i]), "name": labels[ids[i]]["term"]}

    pairs = []
    used = set()
    for i in np.random.default_rng(20261218).permutation(eligible):
        x, y = int(a[i]), int(b[i])
        if x in used or y in used:
            continue
        used.update((x, y))
        pairs.append({"endpoints": [tag(x), tag(y)],
                      "cosine": {name: float(cos[i]) for name, cos in cosines.items()},
                      "nearest": {name: [tag(j) for j in top_indices(v @ ((v[x] + v[y]) / 2), [x, y], 5)]
                                  for name, v in spaces.items()}})
        if len(pairs) == 20:
            break
    return pairs


def _pin(path, config):
    if path.exists():
        if json.loads(path.read_text()) != config:
            raise ValueError(f"run config changed: {path}")
    else:
        write_json(path, config)


def run(source, name, seed, *, matrix_root=LEGACY_MATRIX_ROOT):
    started = monotonic()
    torch.set_num_threads(THREADS)
    matrix = matrix_root / SOURCES[source]
    baseline = matrix / "baseline-v2"
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    receipt_path = matrix / "receipt.json"
    receipt = Receipt.model_validate_json(receipt_path.read_text())
    if not all(receipt.purpose.get(purpose) for purpose in ("train", "eval")):
        raise ValueError(f"{source} is not enabled for both fit and evaluation")
    # Pin the concrete split-local inputs as well as the operator receipt.
    shards = sorted(p for split in ("train", "loop-dev") for p in (matrix / split).iterdir()
                    if p.name == "vocab.json" or p.name.endswith(".jsonl.gz"))
    stamp = {str(p.relative_to(matrix)): [p.stat().st_size, p.stat().st_mtime_ns] for p in shards}
    bar = json.loads((baseline / "loop-dev.json").read_text())
    receipt_stamp = file_stamp(receipt_path)
    if bar["fit"]["matrix"] != receipt_stamp:
        raise ValueError("baseline-v2 matrix receipt differs")
    source_out = CP / "tracks/t2/jepa" / name / source
    out = source_out / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (source_out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(source_out / "inputs.json", {"matrix": receipt_stamp, "surface": stamp,
                                        "fit_groups": FIT_GROUPS, "max_tags": MAX_TAGS,
                                        "min_count": MIN_COUNT,
                                        "baseline": {name: file_stamp(baseline / name) for name in
                                                     ("fit.json", "models.npz", "loop-dev.json")}})
        config = {"code_sha256": file_stamp(Path(__file__))["sha256"], "seed": seed, "epochs": EPOCHS, "dim": DIM, "hidden": HIDDEN,
                  "batch": BATCH, "ema": EMA, "learning_rate": LR, "device": "cpu", "threads": THREADS,
                  "torch": str(torch.__version__), "evaluator_sha256": EVALUATOR,
                  "variance_weight": 1.0, "covariance_weight": 0.04}
        _pin(out / "config.json", config)
        if (out / "loop-dev.json").exists() and (out / "blend.json").exists():
            log(out, status="complete")
            return
        log(out, status="started", source=source, seed=seed)
        sample = _train_sample(matrix, source_out, source)
        model, vectors = _fit(sample, out, config)
        ids = sample["ids"]
        result = _score(matrix, bar, ids, model, vectors)
        write_json(out / "loop-dev.json", result)
        write_json(out / "blend.json", _blend(matrix, baseline, ids, vectors))
        log(out, status="finished", seconds=round(monotonic() - started, 3),
            peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, recall=result["recall"],
            groups=result["groups"], target_counts=result["target_counts"])


def _score(matrix, bar, ids, model, vectors):
    result = evaluation.evaluate(matrix, {"jepa": _predictor(ids, model, vectors)})
    if any(result[key] != bar[key] for key in ("evaluator_sha256", "groups", "target_counts")):
        raise ValueError("baseline-v2 used different evaluation inputs")
    keys = ("group", "visible", "masked")
    expected = [[row[key] for key in keys] for row in bar["examples"]]
    if [[row[key] for key in keys] for row in result["examples"]] != expected:
        raise ValueError("baseline-v2 evaluation examples differ")
    for row, reference in zip(result["examples"], bar["examples"]):
        row["top10"]["conditional"] = reference["top10"]["conditional"]
    result["recall"]["conditional"] = bar["recall"]["conditional"]
    return result


def main():
    args = ArgumentParser()
    args.add_argument("source", choices=SOURCES)
    args.add_argument("--run", required=True)
    args.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
    args.add_argument("--seed", required=True, type=int)
    opts = args.parse_args()
    if Path(opts.run).name != opts.run or opts.run in ("", "..", ".") or opts.seed < 0:
        args.error("expected a run basename and nonnegative seed")
    run(opts.source, opts.run, opts.seed, matrix_root=opts.matrix_root)


if __name__ == "__main__":
    main()
