"""Full-vocabulary item baselines and a bounded EASE fit."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import chain
import json

import numpy as np

from .baseline import top_indices
from .baskets import Baskets
from .jepa import SOURCES, _pin
from .jepa_bands import _mask_metadata
from .matrix import write_json
from .review_protocol import add_paths, bands, loop_report, paths, prepare, select, tally, vocabulary, weighted_recall

BETAS = (0., .125, .25, .375, .5, .625, .75, .875, 1.)
ALPHAS = (0., .05, .1, .2, .35, .5, 1.)
LAMBDAS = (10, 50, 200, 1000)
EASE_LIMIT = 4096


class Counts:
    def __init__(self, ids, baskets, support):
        self.ids, self.support = ids, support
        self.baskets = Baskets.padded(baskets) if isinstance(baskets, np.ndarray) else baskets
        self.index = {t: i for i, t in enumerate(ids)}
        length = self.baskets.lengths
        rows = np.repeat(np.arange(len(baskets), dtype=np.int32), length)
        self.postings = rows[np.argsort(self.baskets.values, kind="stable")]
        self.offsets = np.r_[0, support.cumsum()]
        self.idf = np.log1p((len(baskets) - support + .5) / (support + .5))
        self.bm_weight = 2.2 / (1 + 1.2 * (.25 + .75 * length / length.mean()))

    def observed(self, visible):
        return [self.index[t] for t in visible if t in self.index]

    def posting(self, o):
        return self.postings[self.offsets[o]:self.offsets[o + 1]]

    @lru_cache(maxsize=8192)
    def edge(self, o, bm=False):
        rows = self.posting(o)
        pos, sizes = self.baskets.locations(rows)
        weights = np.repeat(self.bm_weight[rows], sizes) if bm else None
        freq = np.bincount(self.baskets.values[pos], weights=weights, minlength=len(self.ids) + 1)[1:]
        col = np.flatnonzero(freq)
        return col, freq[col]

    def score(self, observed, beta=0., *, bm=False):
        scores = np.zeros(len(self.ids))
        for o in observed:
            col, values = self.edge(o, bm)
            weighted = values / self.support[o] ** (1 - beta)
            scores[col] += weighted * (self.idf[o] if bm else 1.)
        return scores

    def ease_gram(self, limit=EASE_LIMIT):
        n = min(limit, len(self.ids))
        gram = np.empty((n, n), dtype=np.float64)
        for o in range(n):
            col, values = self.edge(o)
            keep = col < n
            gram[o].fill(0)
            gram[o, col[keep]] = values[keep]
        return gram

    def rank(self, rows, names, k=20):
        rankings = {name: [] for name in names}
        ease, sparse = {}, {}
        gram = None
        for name in rankings:
            method, _, arg = name.partition(":")
            if method == "ease":
                if gram is None:
                    gram = self.ease_gram()
                lam = int(arg)
                gram.flat[::len(gram) + 1] += lam
                precision = np.linalg.inv(gram)
                gram.flat[::len(gram) + 1] -= lam
                weights = -precision / precision.diagonal()
                np.fill_diagonal(weights, 0)
                ease[name] = weights
            else:
                beta = float(arg) if method == "knn" else 0.
                power = float(arg) if method in ("knn", "popularity") else 0.
                sparse[name] = ((beta, method == "bm25"), self.support.astype(float) ** power)

        for row in rows:
            obs = self.observed(row["visible"])
            base = {}
            for name, ((beta, bm), normalizer) in sparse.items():
                key = beta, bm
                if key not in base:
                    base[key] = self.score(obs, beta, bm=bm)
                inds = top_indices(base[key] / normalizer, obs, k)
                rankings[name].append(self.ids[inds].tolist())
            for name, weights in ease.items():
                seen = [o for o in obs if o < len(weights)]
                inds = top_indices(weights[seen].sum(axis=0), seen, k)
                rankings[name].append(self.ids[inds].tolist())
        return rankings


FAMILIES = {
    "conditional": ["conditional"],
    "knn": [f"knn:{x}" for x in BETAS],
    "bm25": ["bm25"],
    "popularity": [f"popularity:{x}" for x in ALPHAS],
    "ease": [f"ease:{x}" for x in LAMBDAS],
}


def run(source, groups, *, weighted_replay=False, **inputs):
    matrix, out, fit, val = prepare(source, groups, **inputs)
    if (out / "baseline-loop-dev.json").exists():
        if weighted_replay:
            selection = json.loads((out / "baseline-selected.json").read_text())["families"]
            names = dict.fromkeys(n for variants in selection.values() for n in variants.values())
            rows = _mask_metadata(matrix)
            ranks = Counts(*fit).rank(rows, names, k=10)
            write_json(out / "baseline-weighted.json", weighted_recall(rows, ranks, vocabulary(matrix)))
        return
    counts = Counts(*fit)
    fit_band = bands(dict(zip(counts.ids.tolist(), counts.support.tolist())))
    names = list(chain.from_iterable(FAMILIES.values()))
    cv = tally(val, fit_band, counts.rank(val, names))
    family = {name: select(cv, variants) for name, variants in FAMILIES.items()}
    bar = select(cv, names)
    _pin(out / "baseline-selected.json", {"bar": bar, "families": family})
    write_json(out / "baseline-validation.json", cv)
    rows = _mask_metadata(matrix)
    selected = list(dict.fromkeys(n for selection in family.values() for n in selection.values()))
    ranks = counts.rank(rows, selected)
    comparisons = [(name, "conditional") for name in selected if name != "conditional"]
    write_json(out / "baseline-loop-dev.json", loop_report(matrix, rows, ranks, examples=comparisons))


def main():
    p = ArgumentParser()
    p.add_argument("source", choices=SOURCES)
    p.add_argument("groups", type=int)
    p.add_argument("--weighted-replay", action="store_true")
    add_paths(p)
    a = p.parse_args()
    run(a.source, a.groups, weighted_replay=a.weighted_replay, **paths(p, a))


if __name__ == "__main__":
    main()
