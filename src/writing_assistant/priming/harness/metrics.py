"""The paper's metrics over one prompt's responses, as pure functions of embeddings and scores.

Definitions from Creative Priming (arXiv:2611.11740, Section 4 and Appendix C):

- d(a, b) = min(1, 1 - cos(phi(a), phi(b))), clipped below at 0.
- Response diversity: mean pairwise d within a response set (Eq. 9). The paper reports it x100.
- Deviation (evaluation): the paper takes each response's distance to its *closest* of 64
  reference responses (the training reward uses the mean instead). The minimum over n
  references falls as n grows, so the same responses pass the 0.2 threshold more often when a
  prompt has fewer valid references (empty references are dropped, leaving 4..8 here). We use
  the expected distance to the closest of a fixed `DEVIATION_REFS` references drawn at random
  from the valid ones, computed exactly from all of them: the paper's nearest-neighbour
  measure, at one reference count for every prompt (a local adaptation; n=64 in the paper).
  x100 in the paper's tables.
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

import logging
from collections.abc import Callable, Sequence
from math import comb

import numpy as np

DEVIATION_THRESHOLD = 0.2
DEVIATION_REFS = 4  # references per nearest-neighbour comparison, for every prompt
MIN_VALID_REFS = DEVIATION_REFS
log = logging.getLogger(__name__)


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


def deviation(e: np.ndarray, refs: np.ndarray, n: int = DEVIATION_REFS) -> np.ndarray:
    """Each response's expected distance to the nearest of `n` references drawn without
    replacement from `refs`: with its m distances sorted, the i-th smallest (1-based) is the
    nearest with probability C(m-i, n-1) / C(m, n). n = m is the plain minimum, n = 1 the mean."""
    d = np.sort(distances(e, refs), axis=1)
    m = d.shape[1]
    if m < n:
        raise ValueError(f"deviation over {n} references needs at least {n}, got {m}")
    return d @ (np.array([comb(m - i, n - 1) for i in range(1, m + 1)], dtype=np.float64) / comb(m, n))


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
    refs: Sequence[str],
    refs_emb: np.ndarray,
    refs_quality: Sequence[float],
    equivalent: Equivalent,
) -> dict[str, float]:
    """Every metric of one prompt's response set, on the paper's scales (x100 where it uses them).

    `refs*` are the direct-generation reference set of the stock writer for this prompt. Empty
    references (e.g. a cap hit inside thinking) are excluded before computing the quality bar,
    reference SD and deviation; prompts with fewer than `min_valid_refs` non-empty references
    are flagged with `refs_insufficient = 1.0` and get no deviation or filtered columns. When the
    responses *are* the reference set (the reference row), deviation is 0 by definition and the
    filtered columns are 0, as in Table 1.
    """
    q = np.asarray(quality, dtype=np.float64)
    valid = [i for i, r in enumerate(refs) if r.strip()]
    refs_valid = len(valid)
    refs_excluded = len(refs) - refs_valid
    insufficient = refs_valid < MIN_VALID_REFS
    if refs_excluded or insufficient:
        log.warning("prompt_table: excluded %d/%d empty refs (%d valid, min=%d)",
                    refs_excluded, len(refs), refs_valid, MIN_VALID_REFS)

    labels = partition(responses, equivalent)
    if not insufficient:
        r_emb = np.asarray(refs_emb)[valid]
        r_q = np.asarray(refs_quality, dtype=np.float64)[valid]
        dev = np.zeros(len(responses)) if list(responses) == list(refs) else deviation(emb, r_emb)
        keep = (q > float(r_q.mean())) & (dev > DEVIATION_THRESHOLD)
        survivors = [r for r, k in zip(responses, keep) if k]
        dev_mean = 100 * float(dev.mean())
        surv_count = float(keep.sum())
        filt_vendi = vendi(emb[keep])
        filt_distinct = float(len(set(partition(survivors, equivalent))))
        refs_q_sd = float(r_q.std(ddof=1)) if refs_valid >= 2 else 0.0
    else:
        dev_mean = 0.0
        surv_count = 0.0
        filt_vendi = 0.0
        filt_distinct = 0.0
        refs_q_sd = 0.0

    return {
        "n": float(len(responses)),
        "diversity": 100 * diversity(emb),
        "quality": float(q.mean()),
        "deviation": dev_mean,
        "vendi": vendi(emb),
        "distinct": float(len(set(labels))),
        "survivors": surv_count,
        "filtered_vendi": filt_vendi,
        "filtered_distinct": filt_distinct,
        "refs_valid": float(refs_valid),
        "refs_excluded": float(refs_excluded),
        "refs_insufficient": 1.0 if insufficient else 0.0,
        "refs_quality_sd": refs_q_sd,
    }


def mean_ci(values: Sequence[float]) -> tuple[float, float]:
    """Mean and 95% half-width (normal) across prompts, the form of Table 1's cells."""
    v = np.asarray(values, dtype=np.float64)
    if len(v) < 2:
        return float(v.mean()) if len(v) else 0.0, 0.0
    return float(v.mean()), float(1.96 * v.std(ddof=1) / np.sqrt(len(v)))
