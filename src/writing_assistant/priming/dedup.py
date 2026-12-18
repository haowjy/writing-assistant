"""Near-duplicate components over normalized texts (data plan, "Split and lineage contract" 2).

Exact duplicates share a `norm_sha256`. Near duplicates are found by seeded MinHash/LSH and
kept only when verified:

- both texts of `SHORT` tokens or more: token 5-shingle Jaccard >= 0.80, or containment
  >= 0.90 with length ratio >= 0.5;
- otherwise: normalized edit similarity >= 0.90 (candidates from character 4-grams).

Every persisted hash is SHA-256/BLAKE2 of the text or seeded, never Python's `hash()`.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

RULES = {
    "version": "dedup-v0",
    "shingle": 5,
    "short_tokens": 10,
    "jaccard": 0.80,
    "containment": 0.90,
    "length_ratio": 0.5,
    "edit_similarity": 0.90,
    "char_gram": 4,
    "minhash_seed": 20261218,
    "bands": 20,
    "rows": 5,
}
SHORT = RULES["short_tokens"]
_P = (1 << 31) - 1
_WORD = re.compile(r"\w+")


def tokens(norm: str) -> list[str]:
    return _WORD.findall(norm)


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest(), "little")


def word_shingles(toks: Sequence[str], n: int = RULES["shingle"]) -> frozenset[int]:
    return frozenset(_h(" ".join(toks[i : i + n])) for i in range(len(toks) - n + 1))


def char_grams(norm: str, n: int = RULES["char_gram"]) -> frozenset[int]:
    return frozenset(_h(norm[i : i + n]) for i in range(max(1, len(norm) - n + 1)))


def edit_similarity(a: str, b: str) -> float:
    """1 - Levenshtein(a, b) / max(len)."""
    if a == b:
        return 1.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return 1 - prev[-1] / len(a)


def _signatures(sets: list[frozenset[int]]) -> np.ndarray:
    k = RULES["bands"] * RULES["rows"]
    rng = np.random.default_rng(RULES["minhash_seed"])
    a = rng.integers(1, _P, size=k, dtype=np.uint64)
    b = rng.integers(0, _P, size=k, dtype=np.uint64)
    lens = np.fromiter((len(s) for s in sets), dtype=np.int64, count=len(sets))
    flat = np.fromiter((x & _P for s in sets for x in s), dtype=np.uint64, count=int(lens.sum()))
    starts = np.concatenate(([0], np.cumsum(lens)[:-1]))
    sig = np.empty((len(sets), k), dtype=np.uint64)
    for i in range(k):
        sig[:, i] = np.minimum.reduceat((a[i] * flat + b[i]) % _P, starts)
    return sig


def _candidates(sets: list[frozenset[int]]) -> set[tuple[int, int]]:
    """Index pairs sharing an LSH band. Empty sets are never candidates."""
    keep = [i for i, s in enumerate(sets) if s]
    if len(keep) < 2:
        return set()
    sig = _signatures([sets[i] for i in keep])
    idx = np.asarray(keep)
    rows = RULES["rows"]
    mult = np.random.default_rng(RULES["minhash_seed"] + 1).integers(1, 1 << 62, size=rows, dtype=np.uint64)
    pairs: set[tuple[int, int]] = set()
    with np.errstate(over="ignore"):
        for band in range(RULES["bands"]):
            key = (sig[:, band * rows : (band + 1) * rows] * mult).sum(axis=1)
            order = np.argsort(key, kind="stable")
            sk = key[order]
            cuts = np.flatnonzero(np.diff(sk)) + 1
            for grp in np.split(order, cuts):
                if len(grp) > 1:
                    members = sorted(idx[grp].tolist())
                    pairs.update((members[x], members[y]) for x in range(len(members)) for y in range(x + 1, len(members)))
    return pairs


@dataclass(frozen=True)
class Edge:
    a: str
    b: str
    rule: str  # exact | jaccard | containment | edit
    score: float


def near_duplicates(texts: dict[str, str]) -> list[Edge]:
    """Verified near-duplicate edges between distinct normalized texts, keyed by any id.

    `texts` holds one text per key and no two equal texts (collapse exact duplicates first).
    """
    keys = sorted(texts)
    toks = [tokens(texts[k]) for k in keys]
    edges: list[Edge] = []

    long_ix = [i for i, t in enumerate(toks) if len(t) >= SHORT]
    long_sets = [word_shingles(toks[i]) for i in long_ix]
    for x, y in sorted(_candidates(long_sets)):
        sa, sb = long_sets[x], long_sets[y]
        inter = len(sa & sb)
        jac = inter / len(sa | sb)
        if jac >= RULES["jaccard"]:
            edges.append(Edge(keys[long_ix[x]], keys[long_ix[y]], "jaccard", round(jac, 4)))
            continue
        lo, hi = sorted((len(sa), len(sb)))
        cont = inter / lo
        if cont >= RULES["containment"] and lo / hi >= RULES["length_ratio"]:
            edges.append(Edge(keys[long_ix[x]], keys[long_ix[y]], "containment", round(cont, 4)))

    # A short text may near-duplicate one a little over the line, so the pool reaches past it.
    short_ix = [i for i, t in enumerate(toks) if len(t) < SHORT + 3]
    short_sets = [char_grams(texts[keys[i]]) for i in short_ix]
    for x, y in sorted(_candidates(short_sets)):
        i, j = short_ix[x], short_ix[y]
        if min(len(toks[i]), len(toks[j])) >= SHORT:
            continue
        a, b = texts[keys[i]], texts[keys[j]]
        if min(len(a), len(b)) / max(len(a), len(b)) < RULES["edit_similarity"]:
            continue
        sim = edit_similarity(a, b)
        if sim >= RULES["edit_similarity"]:
            edges.append(Edge(keys[i], keys[j], "edit", round(sim, 4)))
    return edges


class Components:
    """Union-find whose root is always the smallest member, so ids are stable."""

    def __init__(self, items: Iterable[str] = ()):
        self.parent: dict[str, str] = {x: x for x in items}

    def find(self, x: str) -> str:
        p = self.parent.setdefault(x, x)
        while p != self.parent[p]:
            self.parent[p] = self.parent[self.parent[p]]
            p = self.parent[p]
        self.parent[x] = p
        return p

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            lo, hi = sorted((ra, rb))
            self.parent[hi] = lo

    def groups(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = defaultdict(list)
        for x in sorted(self.parent):
            out[self.find(x)].append(x)
        return dict(out)
