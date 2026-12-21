from collections import Counter
import fcntl
import heapq
from itertools import combinations
import json
import sys

import numpy as np

from ..contract import sha256
from .eval import evaluate
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, importer, log, read_rows, write_json

FIT_GROUPS = 20_000
MAX_TAGS = 32
SEED = 20261218
EMBED = 32
ALPHA = 0.75
EPOCHS = 5
MIN_COUNT = 2


def sample_train_groups(path, limit=FIT_GROUPS, *, exclude=lambda group: False):
    # Maintain a bottom-k hash sample of groups, unioning edition tags. The acceptance
    # threshold only decreases, so every finally selected group has all its rows.
    selected = {}
    largest = []
    for row in read_rows(path, "train"):
        if not row["tags"]:
            continue
        group = row["group"]
        if exclude(group):
            continue
        if group in selected:
            selected[group].update(map(sys.intern, row["tags"]))
            continue
        rank = int(sha256(f"track2-fit-v0:{group}")[:16], 16)
        if len(selected) == limit:
            if rank >= -largest[0][0]:
                continue
            _, evicted = heapq.heappop(largest)
            del selected[evicted]
        heapq.heappush(largest, (-rank, group))
        selected[group] = set(map(sys.intern, row["tags"]))
    return [
        sorted(tags if len(tags) <= MAX_TAGS else
               sorted(tags, key=lambda t: sha256(f"track2-fit-v0:{group}:{t}"))[:MAX_TAGS])
        for group, tags in sorted(selected.items())
    ]


def top_indices(scores, excluded, k):
    scores[excluded] = -np.inf
    n = min(k, len(scores) - len(excluded))
    if n <= 0:
        return []
    # Equal scores resolve by input order, including at the cutoff.
    cutoff = np.partition(scores, -n)[-n]
    above = np.flatnonzero(scores > cutoff)
    ties = np.flatnonzero(scores == cutoff)[:n - len(above)]
    return sorted(np.concatenate((above, ties)), key=lambda i: (-scores[i], i))


def _cooccurrence(works, index):
    pairs = Counter(tuple(sorted(pair)) for tags in works for pair in combinations((index[t] for t in tags), 2))
    left = np.fromiter((p[0] for p in pairs), dtype=np.int32, count=len(pairs))
    right = np.fromiter((p[1] for p in pairs), dtype=np.int32, count=len(pairs))
    row = np.concatenate((left, right))
    col = np.concatenate((right, left))
    values = np.tile(np.fromiter(pairs.values(), dtype=np.float32), 2)
    order = np.argsort(row, kind="stable")
    offsets = np.concatenate(([0], np.cumsum(np.bincount(row, minlength=len(index)))))
    return offsets, col[order], values[order]


def _item2vec(works, weights):
    rng = np.random.default_rng(SEED)
    n = len(weights)
    target = rng.normal(0, 0.5 / EMBED, size=(n, EMBED)).astype(np.float32)
    context = np.zeros_like(target)
    weights = weights.astype(np.float64) ** 0.75
    cdf = np.cumsum(weights) / weights.sum()
    for epoch in range(EPOCHS):
        pairs = []
        for i in rng.permutation(len(works)):
            tags = works[i]
            if len(tags) < 2:
                continue
            for j, t in enumerate(tags):
                others = rng.choice(len(tags) - 1, size=min(4, len(tags) - 1), replace=False)
                pairs.extend((t, tags[o + (o >= j)]) for o in others)
        lr = 0.035 / (1 + epoch / 2)
        for i in range(0, len(pairs), 1024):
            pos = np.array(pairs[i:i + 1024], dtype=np.int32)
            x, y = pos.T
            negatives = np.searchsorted(cdf, rng.random((len(x), 5)))
            outputs = np.column_stack((y, negatives))
            a, b = target[x], context[outputs]
            err = -1 / (1 + np.exp(-np.clip(np.einsum("bd,bkd->bk", a, b), -15, 15)))
            err[:, 0] += 1
            err[:, 1:] *= negatives != y[:, None]
            # A frequent tag can repeat hundreds of times against the same stale
            # vectors in one batch. Apply one mean gradient per updated item.
            _, xi, xn = np.unique(x, return_inverse=True, return_counts=True)
            _, yi, yn = np.unique(outputs.ravel(), return_inverse=True, return_counts=True)
            np.add.at(target, x, lr * np.einsum("bk,bkd->bd", err, b) / xn[xi, None])
            np.add.at(context, outputs, lr * err[:, :, None] * a[:, None, :] / yn[yi].reshape(outputs.shape)[..., None])
    if not np.isfinite(target).all() or not np.isfinite(context).all():
        raise FloatingPointError("nonfinite item2vec vectors")
    return target, context


def baseline(source, *, matrix_root=LEGACY_MATRIX_ROOT):
    relative = f"games/{source}" if source in {"wikidata", "ifdb", "steam", "bgg"} else source
    path = matrix_root / relative
    receipt = json.loads((path / "receipt.json").read_text())
    if not receipt["purpose"].get("train") or not receipt["purpose"].get("eval"):
        raise ValueError(f"{source} is not enabled for both fit and evaluation")
    out = path / "baseline-v2"
    out.mkdir(exist_ok=True)
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _fit_and_score(path, out)


def _fit_and_score(path, out):
    model = out / "fit.json"
    matrix_stamp = file_stamp(path / "receipt.json")
    if model.exists():
        fit = json.loads(model.read_text())
        if fit["matrix"] != matrix_stamp:
            raise ValueError(f"matrix changed: {path}")
        ids = fit["tags"]
        with np.load(out / "models.npz") as arrays:
            support, offsets, cols, counts, center, context = (arrays[k] for k in (
                "support", "offsets", "cols", "counts", "center", "context"))
    else:
        works = sample_train_groups(path)
        if not works:
            raise ValueError(f"no train works: {path}")
        support_counts = Counter(t for tags in works for t in tags)
        ids = sorted(support_counts, key=lambda t: (-support_counts[t], t))
        index = {tag: i for i, tag in enumerate(ids)}
        support = np.array([support_counts[t] for t in ids], dtype=np.int32)
        offsets, cols, counts = _cooccurrence(works, index)
        n_model = np.count_nonzero(support >= MIN_COUNT)
        center, context = _item2vec([[index[t] for t in tags if index[t] < n_model] for tags in works],
                                    support[:n_model]) if n_model else (np.empty((0, EMBED)), np.empty((0, EMBED)))
        with (out / "models.tmp").open("wb") as f:
            np.savez(f, support=support, offsets=offsets, cols=cols, counts=counts, center=center, context=context)
        (out / "models.tmp").replace(out / "models.npz")
        fit = {"matrix": matrix_stamp, "importer": importer(), "train_groups": len(works),
               "train_tags": len(ids), "seed": SEED, "epochs": EPOCHS, "item2vec_min_count": MIN_COUNT,
               "item2vec_tags": int(n_model), "tags": ids}
        write_json(model, fit)
        log(out, status="fit", train_groups=len(works), train_tags=len(ids))
    index = {tag: i for i, tag in enumerate(ids)}
    prior = np.log(support / fit["train_groups"])
    smoothed = support.astype(np.float64) ** ALPHA
    smoothed /= smoothed.sum()

    def top(score, observed, k):
        return [ids[i] for i in top_indices(score, observed, k)]

    def observed_ids(visible):
        return [index[t] for t in visible if t in index]

    def popular(visible, k):
        return top(prior.copy(), observed_ids(visible), k)

    def conditional(visible, k):
        observed = observed_ids(visible)
        score = np.zeros(len(ids))
        for o in observed:
            edge = slice(offsets[o], offsets[o + 1])
            score[cols[edge]] += counts[edge] / support[o]
        return top(score, observed, k)

    def pmi(visible, k):
        observed = observed_ids(visible)
        score = prior.copy()
        for o in observed:
            edge = slice(offsets[o], offsets[o + 1])
            col = cols[edge]
            score[col] += np.maximum(0, np.log(counts[edge] / support[o] / smoothed[col])) / len(observed)
        return top(score, observed, k)

    def item2vec(visible, k):
        observed = observed_ids(visible)
        observed_model = [o for o in observed if o < len(center)]
        score = prior.copy()
        if observed_model:
            score[:len(context)] += context @ center[observed_model].mean(axis=0)
        return top(score, observed, k)

    result = evaluate(path, {"popular": popular, "conditional": conditional, "pmi": pmi, "item2vec": item2vec})
    result["fit"] = {k: v for k, v in fit.items() if k != "tags"}
    write_json(out / "loop-dev.json", result)
    log(out, **{k: v for k, v in result.items() if k != "examples"})
