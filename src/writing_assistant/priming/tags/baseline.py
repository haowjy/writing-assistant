from collections import Counter, defaultdict
import heapq
from itertools import combinations
import json
from math import log as ln

import numpy as np

from ..contract import CP, sha256
from .eval import evaluate
from .matrix import file_stamp, importer, log, read_rows, write_json

FIT_GROUPS = 20_000
MAX_TAGS = 32
SEED = 20261218
EMBED = 32


def _sample(path):
    # Maintain a bottom-k hash sample of groups, unioning edition tags. The acceptance
    # threshold only decreases, so every finally selected group has all its rows.
    selected = {}
    largest = []
    for row in read_rows(path, "train"):
        group = row["group"]
        if group in selected:
            selected[group].update(row["tags"])
            continue
        rank = int(sha256(f"track2-fit-v0:{group}")[:16], 16)
        if len(selected) == FIT_GROUPS:
            if rank >= -largest[0][0]:
                continue
            _, evicted = heapq.heappop(largest)
            del selected[evicted]
        heapq.heappush(largest, (-rank, group))
        selected[group] = set(row["tags"])
    return [
        sorted(sorted(tags, key=lambda t: sha256(f"track2-fit-v0:{group}:{t}"))[:MAX_TAGS])
        for group, tags in sorted(selected.items())
    ]


def _pmi(works, counts):
    pairs = Counter(pair for tags in works for pair in combinations(tags, 2))
    neighbours = defaultdict(dict)
    for (a, b), n in pairs.items():
        score = ln(n * len(works) / (counts[a] * counts[b]))
        if score > 0:
            neighbours[a][b] = neighbours[b][a] = score
    return neighbours


def _item2vec(works, weights):
    rng = np.random.default_rng(SEED)
    n = len(weights)
    target = rng.normal(0, 0.5 / EMBED, size=(n, EMBED)).astype(np.float32)
    context = np.zeros_like(target)
    weights = weights.astype(np.float64) ** 0.75
    cdf = np.cumsum(weights) / weights.sum()
    for epoch in range(3):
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
            np.add.at(target, x, lr * np.einsum("bk,bkd->bd", err, b))
            np.add.at(context, outputs, lr * err[:, :, None] * a[:, None, :])
    embeddings = target + context
    norm = np.linalg.norm(embeddings, axis=1, keepdims=True)
    return embeddings / np.maximum(norm, 1e-8)


def baseline(source):
    path = CP / "tags" / source
    if source in {"wikidata", "ifdb", "steam", "bgg"}:
        path = CP / "tags/games" / source
    receipt = json.loads((path / "receipt.json").read_text())
    if not receipt["purpose"].get("train") or not receipt["purpose"].get("eval"):
        raise ValueError(f"{source} is not enabled for both fit and evaluation")
    out = path / "baseline"
    out.mkdir(exist_ok=True)
    model = out / "fit.json"
    if model.exists():
        fit = json.loads(model.read_text())
        if fit["matrix"] != file_stamp(path / "receipt.json"):
            raise ValueError(f"matrix changed: {path}")
        ids = fit["tags"]
        neighbours = {tag: coeff for tag, coeff in fit["pmi"].items()}
        vectors = np.load(out / "item2vec.npy")
    else:
        works = _sample(path)
        if not works:
            raise ValueError(f"no train works: {source}")
        counts = Counter(t for tags in works for t in tags)
        ids = sorted(counts, key=lambda t: (-counts[t], t))
        neighbours = _pmi(works, counts)
        index = {tag: i for i, tag in enumerate(ids)}
        vectors = _item2vec([[index[t] for t in tags] for tags in works], np.array([counts[t] for t in ids]))
        with (out / "item2vec.tmp").open("wb") as f:
            np.save(f, vectors)
        (out / "item2vec.tmp").replace(out / "item2vec.npy")
        fit = {"matrix": file_stamp(path / "receipt.json"), "importer": importer(),
               "train_groups": len(works), "train_tags": len(ids), "seed": SEED,
               "tags": ids, "pmi": neighbours}
        write_json(model, fit)
        log(out, status="fit", train_groups=len(works), train_tags=len(ids))
    index = {tag: i for i, tag in enumerate(ids)}

    def popular(visible, k):
        return heapq.nsmallest(k, set(ids[:k + len(visible)]) - set(visible), key=index.__getitem__)

    def pmi(visible, k):
        scores = Counter()
        for tag in visible:
            scores.update(neighbours.get(tag, {}))
        candidates = scores.keys() - set(visible)
        ranked = heapq.nsmallest(k, candidates, key=lambda t: (-scores[t], index[t]))
        return (ranked + popular((*visible, *ranked), k - len(ranked)))[:k]

    def item2vec(visible, k):
        context = [index[t] for t in visible if t in index]
        if not context:
            return popular(visible, k)
        score = vectors @ vectors[context].mean(axis=0)
        score[context] = -np.inf
        n = min(len(ids) - len(context), k)
        if n <= 0:
            return []
        top = np.argpartition(-score, n - 1)[:n]
        return [ids[i] for i in sorted(top, key=lambda i: (-score[i], i))]

    result = evaluate(path, {"popular": popular, "pmi": pmi, "item2vec": item2vec})
    result["fit"] = {k: fit[k] for k in ("matrix", "importer", "train_groups", "train_tags", "seed")}
    write_json(out / "loop-dev.json", result)
    log(out, **result)
