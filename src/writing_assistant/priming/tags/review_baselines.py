"""Full-vocabulary item baselines and a bounded EASE fit."""
from argparse import ArgumentParser
from functools import lru_cache
from itertools import chain
import json

import numpy as np

from .baseline import top_indices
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
        self.ids, self.baskets, self.support = ids, baskets, support
        self.index = {t: i for i, t in enumerate(ids)}
        nnz = np.flatnonzero(baskets)
        self.postings = (nnz[np.argsort(baskets.ravel()[nnz], kind="stable")] // baskets.shape[1]).astype(np.int32)
        self.offsets = np.r_[0, support.cumsum()]
        self.idf = np.log1p((len(baskets) - support + .5) / (support + .5))
        length = np.count_nonzero(baskets, axis=1)
        self.bm_weight = 2.2 / (1 + 1.2 * (.25 + .75 * length / length.mean()))

    def observed(self, visible):
        return [self.index[t] for t in visible if t in self.index]

    def posting(self, o):
        return self.postings[self.offsets[o]:self.offsets[o + 1]]

    @lru_cache(maxsize=8192)
    def edge(self, o, bm=False):
        rows = self.posting(o)
        flat = self.baskets[rows].ravel()
        weights = np.repeat(self.bm_weight[rows], self.baskets.shape[1]) if bm else None
        freq = np.bincount(flat, weights=weights, minlength=len(self.ids) + 1)[1:]
        col = np.flatnonzero(freq)
        return col, freq[col]

    def score(self, observed, beta=0., *, bm=False):
        scores = np.zeros(len(self.ids))
        for o in observed:
            col, values = self.edge(o, bm)
            weighted = values / self.support[o] ** (1 - beta)
            scores[col] += weighted * (self.idf[o] if bm else 1.)
        return scores

    def ease_gram(self):
        n = min(EASE_LIMIT, len(self.ids))
        gram = np.empty((n, n), dtype=np.float64)
        for o in range(n):
            col, values = self.edge(o)
            keep = col < n
            gram[o].fill(0)
            gram[o, col[keep]] = values[keep]
        return gram

    def methods(self, names):
        gram = None
        for name in names:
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
                yield name, lambda obs: weights[[o for o in obs if o < len(weights)]].sum(axis=0)
            else:
                beta = float(arg) if method == "knn" else 0.
                power = float(arg) if method in ("knn", "popularity") else 0.
                normalizer = self.support.astype(float) ** power
                yield name, lambda obs: self.score(obs, beta, bm=(method == "bm25")) / normalizer

    def rank(self, rows, names, k=20):
        observed = [self.observed(r["visible"]) for r in rows]
        rankings = {}
        for name, score in self.methods(names):
            rankings[name] = []
            for obs in observed:
                values = score(obs)
                ranking = top_indices(values, [o for o in obs if o < len(values)], k)
                rankings[name].append(self.ids[ranking].tolist())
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
