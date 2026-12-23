"""Near-duplicate components over normalized texts (data plan, "Split and lineage contract" 2).

Exact duplicates share a `norm_sha256`. Near duplicates are found by seeded MinHash/LSH (plus
exact inverted-index checks for WildChat template families and every held-out prompt against
train) and kept only when verified:

- both texts of `SHORT` tokens or more: token 5-shingle Jaccard >= 0.80, or containment
  >= 0.90 with length ratio >= 0.5;
- short texts (< `SHORT` tokens): normalized edit similarity >= 0.90;
- any length >= 5 tokens: token-set Jaccard >= 0.85 (or >= 0.80 with SequenceMatcher >= 0.70);
- any length (length ratio >= 0.70): SequenceMatcher ratio >= 0.85 (catches 1-2 word edits/typos);
- WildChat same-user template families (>= 8 tokens, length ratio >= 0.70): SequenceMatcher >= 0.80.

Every persisted hash is SHA-256/BLAKE2 of the text or seeded, never Python's `hash()`.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

RULES = {
    "version": "dedup-v1",
    "shingle": 5,
    "short_tokens": 10,
    "jaccard": 0.80,
    "containment": 0.90,
    "length_ratio": 0.5,
    "tok_jaccard": 0.80,
    "tok_jaccard_unconditional": 0.85,
    "tok_jaccard_min_seq": 0.70,
    "seq_similarity": 0.85,
    "seq_length_ratio": 0.70,
    "wildchat_template_seq": 0.80,
    "wildchat_template_min_tokens": 8,
    "edit_similarity": 0.90,
    "char_gram": 4,
    "minhash_seed": 20261218,
    "bands": 20,
    "rows": 5,
    "tok_bands": 20,
    "tok_rows": 6,
    "max_lsh_bucket": 200,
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


def _signatures(sets: list[frozenset[int]], k: int) -> np.ndarray:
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


def _candidates(sets: list[frozenset[int]], bands: int = RULES["bands"], rows: int = RULES["rows"]) -> set[tuple[int, int]]:
    """Index pairs sharing an LSH band. Empty sets are never candidates."""
    keep = [i for i, s in enumerate(sets) if s]
    if len(keep) < 2:
        return set()
    sig = _signatures([sets[i] for i in keep], bands * rows)
    idx = np.asarray(keep)
    mult = np.random.default_rng(RULES["minhash_seed"] + 1).integers(1, 1 << 62, size=rows, dtype=np.uint64)
    pairs: set[tuple[int, int]] = set()
    with np.errstate(over="ignore"):
        for band in range(bands):
            key = (sig[:, band * rows : (band + 1) * rows] * mult).sum(axis=1)
            order = np.argsort(key, kind="stable")
            sk = key[order]
            cuts = np.flatnonzero(np.diff(sk)) + 1
            for grp in np.split(order, cuts):
                n = len(grp)
                if n > 1:
                    members = sorted(idx[grp].tolist())
                    if n <= RULES["max_lsh_bucket"]:
                        pairs.update((members[x], members[y]) for x in range(n) for y in range(x + 1, n))
                    else:
                        for x in range(n - 1):
                            pairs.add((members[x], members[x + 1]))
    return pairs


@dataclass(frozen=True, order=True)
class Edge:
    a: str
    b: str
    rule: str  # exact | jaccard | containment | edit | tok_jaccard | seq | wildchat_template
    score: float


def verify_pair(a: str, b: str, ta: Sequence[str], tb: Sequence[str], *,
                sa5: frozenset[int] | None = None, sb5: frozenset[int] | None = None,
                wildchat: bool = False) -> tuple[str, float] | None:
    """Return `(rule, score)` if normalized texts `(a, b)` satisfy any dedup rule, else None."""
    if len(ta) >= SHORT and len(tb) >= SHORT:
        s5a = sa5 if sa5 is not None else word_shingles(ta)
        s5b = sb5 if sb5 is not None else word_shingles(tb)
        if s5a and s5b:
            inter = len(s5a & s5b)
            if inter:
                jac = inter / len(s5a | s5b)
                if jac >= RULES["jaccard"]:
                    return "jaccard", round(jac, 4)
                lo, hi = (len(s5a), len(s5b)) if len(s5a) <= len(s5b) else (len(s5b), len(s5a))
                cont = inter / lo
                if cont >= RULES["containment"] and lo / hi >= RULES["length_ratio"]:
                    return "containment", round(cont, 4)
    elif a and b and min(len(a), len(b)) / max(len(a), len(b)) >= RULES["edit_similarity"]:
        if SequenceMatcher(None, a, b).quick_ratio() >= RULES["edit_similarity"]:
            sim = edit_similarity(a, b)
            if sim >= RULES["edit_similarity"]:
                return "edit", round(sim, 4)

    if len(ta) >= 5 and len(tb) >= 5:
        set_a, set_b = set(ta), set(tb)
        tj = len(set_a & set_b) / len(set_a | set_b)
        if tj >= RULES["tok_jaccard_unconditional"]:
            return "tok_jaccard", round(tj, 4)
        if tj >= RULES["tok_jaccard"]:
            sm = SequenceMatcher(None, a, b)
            if sm.quick_ratio() >= RULES["tok_jaccard_min_seq"] and sm.ratio() >= RULES["tok_jaccard_min_seq"]:
                return "tok_jaccard", round(tj, 4)

    if a and b and min(len(a), len(b)) / max(len(a), len(b)) >= RULES["seq_length_ratio"]:
        wc_eligible = wildchat and min(len(ta), len(tb)) >= RULES["wildchat_template_min_tokens"]
        thresh = RULES["wildchat_template_seq"] if wc_eligible else RULES["seq_similarity"]
        sm = SequenceMatcher(None, a, b)
        if sm.quick_ratio() >= thresh:
            ratio = sm.ratio()
            if ratio >= RULES["seq_similarity"]:
                return "seq", round(ratio, 4)
            if wc_eligible and ratio >= RULES["wildchat_template_seq"]:
                return "wildchat_template", round(ratio, 4)
    return None


def near_duplicates(texts: dict[str, str]) -> list[Edge]:
    """Verified near-duplicate edges between distinct normalized texts, keyed by any id.

    `texts` holds one text per key and no two equal texts (collapse exact duplicates first).
    """
    keys = sorted(texts)
    toks = [tokens(texts[k]) for k in keys]
    cand_pairs: set[tuple[int, int]] = set()

    # 1. 5-shingle LSH (long texts)
    long_ix = [i for i, t in enumerate(toks) if len(t) >= SHORT]
    long_sets = [word_shingles(toks[i]) for i in long_ix]
    s5_by_idx = {long_ix[x]: long_sets[x] for x in range(len(long_ix))}
    for x, y in _candidates(long_sets):
        i, j = long_ix[x], long_ix[y]
        cand_pairs.add((i, j) if i < j else (j, i))

    # 2. Token-set LSH (>= 5 tokens) to catch 1-2 word edits and typos
    tok_ix = [i for i, t in enumerate(toks) if len(t) >= 5]
    tok_sets = [frozenset(_h(w) for w in toks[i]) for i in tok_ix]
    for x, y in _candidates(tok_sets, bands=RULES["tok_bands"], rows=RULES["tok_rows"]):
        i, j = tok_ix[x], tok_ix[y]
        cand_pairs.add((i, j) if i < j else (j, i))

    # 3. Char 4-gram LSH (short texts and medium typo-prone texts)
    short_ix = [i for i, t in enumerate(toks) if len(t) < SHORT + 3]
    short_sets = [char_grams(texts[keys[i]]) for i in short_ix]
    for x, y in _candidates(short_sets):
        i, j = short_ix[x], short_ix[y]
        cand_pairs.add((i, j) if i < j else (j, i))

    edges: list[Edge] = []
    for i, j in sorted(cand_pairs):
        hit = verify_pair(texts[keys[i]], texts[keys[j]], toks[i], toks[j],
                          sa5=s5_by_idx.get(i), sb5=s5_by_idx.get(j))
        if hit is not None:
            edges.append(Edge(keys[i], keys[j], hit[0], hit[1]))
    return edges


def wildchat_template_edges(texts: dict[str, str]) -> list[Edge]:
    """Exact inverted-index clustering of WildChat same-user template families (seq >= 0.80).

    Runs only on WildChat-origin prompts (~22k unique texts), so exact 3-shingle indexing is fast.
    Buckets larger than 200 chain adjacent lexicographically sorted prompts to stay O(n).
    """
    keys = sorted(texts)
    toks = [tokens(texts[k]) for k in keys]
    inv3: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    min_tok = RULES["wildchat_template_min_tokens"]
    for i, t in enumerate(toks):
        if len(t) >= min_tok:
            for j in range(len(t) - 2):
                inv3[(t[j], t[j + 1], t[j + 2])].append(i)
    pairs: set[tuple[int, int]] = set()
    for idxs in inv3.values():
        n = len(idxs)
        if n < 2:
            continue
        if n <= 200:
            for a in range(n):
                ia = idxs[a]
                for b in range(a + 1, n):
                    ib = idxs[b]
                    pairs.add((ia, ib) if ia < ib else (ib, ia))
        else:
            ordered = sorted(idxs, key=lambda idx: texts[keys[idx]])
            for a in range(n):
                ia = ordered[a]
                for step in (1, 2, 3):
                    if a + step < n:
                        ib = ordered[a + step]
                        pairs.add((ia, ib) if ia < ib else (ib, ia))
    edges: list[Edge] = []
    for i, j in sorted(pairs):
        hit = verify_pair(texts[keys[i]], texts[keys[j]], toks[i], toks[j], wildchat=True)
        if hit is not None:
            edges.append(Edge(keys[i], keys[j], hit[0], hit[1]))
    return edges


def exact_heldout_edges(heldout: dict[str, str], train: dict[str, str],
                        wildchat_keys: frozenset[str] = frozenset()) -> list[Edge]:
    """Exact inverted-index verification of every held-out prompt against train (no LSH).

    Indexes train by word 3-shingles, rare tokens (df <= 2000), and char 4-grams (for short
    texts), then runs `verify_pair` on every candidate pair.
    """
    if not heldout or not train:
        return []
    tr_keys = sorted(train)
    tr_texts = [train[k] for k in tr_keys]
    tr_toks = [tokens(t) for t in tr_texts]
    tr_sets = [set(t) for t in tr_toks]
    df: Counter[str] = Counter()
    for s in tr_sets:
        df.update(s)

    inv3: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    inv_tok: dict[str, list[int]] = defaultdict(list)
    inv_cg: dict[int, list[int]] = defaultdict(list)
    for idx, t in enumerate(tr_toks):
        if len(t) >= 3:
            for j in range(len(t) - 2):
                inv3[(t[j], t[j + 1], t[j + 2])].append(idx)
        for w in tr_sets[idx]:
            if df[w] <= 2000:
                inv_tok[w].append(idx)
        if len(t) < SHORT + 3:
            for cg in char_grams(tr_texts[idx]):
                inv_cg[cg].append(idx)
    # Drop ultra-common char 4-grams so short-text lookup stays fast.
    inv_cg = {cg: idxs for cg, idxs in inv_cg.items() if len(idxs) <= 1000}

    edges: list[Edge] = []
    for hk in sorted(heldout):
        htext = heldout[hk]
        htoks = tokens(htext)
        hset = set(htoks)
        hlen = len(htoks)
        cands: set[int] = set()
        if hlen >= 3:
            for j in range(hlen - 2):
                idxs = inv3.get((htoks[j], htoks[j + 1], htoks[j + 2]))
                if idxs and len(idxs) <= 5000:
                    cands.update(idxs)
        for w in hset:
            if df[w] <= 2000:
                cands.update(inv_tok.get(w, ()))
        if hlen < SHORT + 3:
            for cg in char_grams(htext):
                if idxs := inv_cg.get(cg):
                    cands.update(idxs)
        h_wc = hk in wildchat_keys
        for idx in sorted(cands):
            tk = tr_keys[idx]
            if tk == hk:
                continue
            ttoks = tr_toks[idx]
            tlen = len(ttoks)
            if hlen and tlen:
                lo_t, hi_t = (hlen, tlen) if hlen <= tlen else (tlen, hlen)
                if lo_t / hi_t < 0.45:
                    continue
                if lo_t >= SHORT and len(hset & tr_sets[idx]) / max(len(hset), len(tr_sets[idx])) < 0.40:
                    continue
                if lo_t < SHORT:
                    ttext = tr_texts[idx]
                    if htext and ttext and min(len(htext), len(ttext)) / max(len(htext), len(ttext)) < 0.70:
                        continue
            hit = verify_pair(htext, tr_texts[idx], htoks, ttoks,
                              wildchat=(h_wc and tk in wildchat_keys))
            if hit is not None:
                a, b = (hk, tk) if hk < tk else (tk, hk)
                edges.append(Edge(a, b, hit[0], hit[1]))
    return sorted(set(edges))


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
