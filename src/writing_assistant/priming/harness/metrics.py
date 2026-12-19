"""The paper's metrics over one prompt's responses, as pure functions of embeddings and scores.

Definitions from Creative Priming (arXiv:2611.11740, Section 4 and Appendix C):

- d(a, b) = min(1, 1 - cos(phi(a), phi(b))), clipped below at 0.
- Response diversity: mean pairwise d within a response set (Eq. 9). The paper reports it x100.
- Deviation (evaluation): each response's distance to its *closest* reference response
  (the training reward uses the mean instead). x100 in the paper's tables.
- Vendi: exp of the Shannon entropy of the eigenvalues of K/n, K_ij = 1 - d(a_i, a_j).
- Distinct clusters: NoveltyBench's greedy partition (`partition`) with the DeBERTa
  equivalence classifier; the count of classes.
- Filtered distinct clusters / filtered Vendi: keep the responses whose quality exceeds the
  prompt's threshold (the mean quality of the direct-generation reference set) and whose
  deviation exceeds 0.2, then count classes / Vendi over the survivors (0 when none survive).

The partition follows NoveltyBench `src/partition.py` at commit
64a23be6b18ec1dacc298830aab276061b6e143c (`partition_pairwise` with the classifier check):
each response joins the first class whose *head* (first member) it is equivalent to, exact
string equality counting as equivalent.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

DEVIATION_THRESHOLD = 0.2


def _unit(e: np.ndarray) -> np.ndarray:
    e = np.asarray(e, dtype=np.float64)
    return e / np.clip(np.linalg.norm(e, axis=1, keepdims=True), 1e-12, None)


def distances(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """d between every row of `a` and every row of `b`."""
    return np.clip(1.0 - _unit(a) @ _unit(b).T, 0.0, 1.0)


def diversity(e: np.ndarray) -> float:
    """Mean pairwise d among the rows of `e` (0 for fewer than two)."""
    n = len(e)
    if n < 2:
        return 0.0
    return float(distances(e, e)[np.triu_indices(n, 1)].mean())


def deviation(e: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """Each response's distance to its nearest reference (evaluation form)."""
    return distances(e, refs).min(axis=1)


def vendi(e: np.ndarray) -> float:
    n = len(e)
    if n == 0:
        return 0.0
    w = np.linalg.eigvalsh((1.0 - distances(e, e)) / n)
    w = w[w > 1e-12]
    return float(np.exp(-(w * np.log(w)).sum()))


Equivalent = Callable[[str, Sequence[str]], list[bool]]
"""(response, heads) -> whether the response is equivalent to each head. Batched so a model
scores all heads at once; the greedy result is the same as checking them in order."""


def partition(responses: Sequence[str], equivalent: Equivalent) -> list[int]:
    heads: list[str] = []
    labels: list[int] = []
    for r in responses:
        exact = [r == h for h in heads]
        match = exact if any(exact) else (equivalent(r, heads) if heads else [])
        c = next((i for i, m in enumerate(match) if m), None)
        if c is None:
            c = len(heads)
            heads.append(r)
        labels.append(c)
    return labels


def prompt_table(
    responses: Sequence[str],
    emb: np.ndarray,
    quality: Sequence[float],
    refs_emb: np.ndarray,
    refs_quality: Sequence[float],
    equivalent: Equivalent,
) -> dict[str, float]:
    """Every metric of one prompt's response set, on the paper's scales (x100 where it uses them).

    `refs_*` are the direct-generation reference set of the stock writer for this prompt. When
    the responses *are* that set (the reference row), deviation is 0 by construction and the
    filtered columns are 0, as in Table 1.
    """
    q = np.asarray(quality, dtype=np.float64)
    dev = deviation(emb, refs_emb)
    keep = (q > float(np.mean(refs_quality))) & (dev > DEVIATION_THRESHOLD)
    labels = partition(responses, equivalent)
    survivors = [r for r, k in zip(responses, keep) if k]
    return {
        "n": float(len(responses)),
        "diversity": 100 * diversity(emb),
        "quality": float(q.mean()),
        "deviation": 100 * float(dev.mean()),
        "vendi": vendi(emb),
        "distinct": float(len(set(labels))),
        "survivors": float(keep.sum()),
        "filtered_vendi": vendi(emb[keep]),
        "filtered_distinct": float(len(set(partition(survivors, equivalent)))),
    }


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """Mean and 95% half-width (normal) across prompts, the form of Table 1's cells."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()) if len(v) else 0.0, 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
