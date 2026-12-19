"""Track 2 topic structure comparison under the revised work-basket protocol (`protocol-fix`).

Fixes all confounds identified in the assumptions review (p24068) and matches `cp-t2-round3`:
  - Per-work uncapped baskets (`Baskets(values, offsets)` — no franchise union, no 32-tag cap).
  - Metadata-projected matrices (`protocol-fix/{tvtropes,ifdb}/20000/matrix`).
  - 5,000-group validation fold scored on full-train frequency bands (`cohorts(vocab)`).
  - Oracle-normalized recall@10 alongside raw recall@10 and inverse-sqrt-support weighted recall.
  - Matched `POST` log-support post-scaling (`score + a * log(1 + support)`) swept per target
    (`seen`, `head`, `torso`, `tail`, `weighted`) on validation for EVERY method (curated trees,
    curated DAGs, induced trees, co-occurrence graphs, Lorentz, Box, and HiT).
  - Full-catalog flat bars (`ease8192` on TV Tropes, `ease:50` on IFDB) instead of 4,096-only.

Curated registry structures (TV Tropes index DAG/tree, plus Thompson, Getty, LCSH audit) are
evaluated first, before any induced or learned structure.

Known defects (review p24093, 2026-12-19); the study is finished and these were not rerun:
  - Learned scores (Lorentz, Box) fill unsupported candidates with -1e4 before
    `_apply_post_and_rank` / `_zscore_rows` normalise over every finite entry, so any POST
    scaling or blend of them ranks by popularity alone. Their scaled and blended rows are
    withdrawn. Before reuse: keep an eligibility mask through normalisation, blending and
    ranking. `fit_ease` scores fill unsupported entries with 0 likewise.
  - The curated tree runs at propagation 0.3 and `curated_dag_full` at 0; compare the tree with
    `curated_dag_full_2hop` (0.3), the only common setting.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from writing_assistant.priming.contract import CP
from writing_assistant.priming.harness.shards import atomic
from writing_assistant.priming.tags.baseline import MIN_COUNT, top_indices
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import log, write_json
from writing_assistant.priming.tags.review_protocol import BANDS, bands, loop_report, vocabulary, weighted_recall
from topics_latent import HIT_REV, HIT_REPO, BoxSet, LorentzSet, _poincare_dist_matrix
from topics_structure import (
    REGISTRY_TERMS,
    load_given_dag,
    project_dag_to_tree,
)

PROTOCOL_FIX = CP / "tracks/t2/protocol-fix"
OUT_ROOT = CP / "tracks/t2/topics-v2"
TARGETS = ("seen", "head", "torso", "tail", "weighted")
POST_GRID = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5)
SEED = 17


# --- Compact variable-length per-work baskets (matching cp-t2-round3/baskets.py) -------------

class WorkBaskets:
    """Compact CSR per-work baskets: 1-based tag IDs in `values`, row spans in `offsets`."""

    def __init__(self, values: np.ndarray, offsets: np.ndarray):
        self.values = values.astype(np.int32, copy=False)
        self.offsets = offsets.astype(np.int64, copy=False)
        self.lengths = np.diff(self.offsets)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def to_sparse_indicator(self, n_tags: int) -> torch.Tensor:
        """(n_works, n_tags) float32 sparse CSR binary incidence matrix."""
        cols = torch.from_numpy((self.values - 1).astype(np.int64))
        crow = torch.from_numpy(self.offsets)
        vals = torch.ones(len(cols), dtype=torch.float32)
        return torch.sparse_csr_tensor(crow, cols, vals, size=(len(self), n_tags))

    def sample_batch_padded(self, rows: np.ndarray) -> np.ndarray:
        starts = self.offsets[rows]
        sizes = self.offsets[rows + 1] - starts
        max_len = int(sizes.max(initial=0))
        out = np.zeros((len(rows), max_len), dtype=np.int64)
        for i, (s, sz) in enumerate(zip(starts, sizes)):
            if sz:
                out[i, :sz] = self.values[s:s + sz]
        return out


def load_protocol_fix(source: str, groups: int = 20_000, *,
                      protocol_root: Path = PROTOCOL_FIX) -> tuple[Path, np.ndarray, WorkBaskets, np.ndarray, list[dict]]:
    """Load the exact projected matrix, per-work baskets, and 5,000-group validation fold."""
    base = protocol_root / source / str(groups)
    matrix = base / "matrix"
    if not (matrix / "train/vocab.json").exists():
        raise FileNotFoundError(f"missing protocol-fix matrix at {matrix}")
    with np.load(base / "sample.npz", allow_pickle=False) as d:
        ids = d["ids"]
        baskets = WorkBaskets(d["values"], d["offsets"])
        support = d["support"].astype(np.int64)
    with gzip.open(base / "validation.json.gz", "rt") as f:
        val = json.load(f)
    return matrix, ids, baskets, support, val


# --- Exact full-train-band + oracle-normalized evaluation (matching fair_review.py) ----------

def exact_metrics(rows: list[dict], ranked: dict[str, list[list[str]]], vocab: dict) -> dict:
    """Raw recall@10, oracle-normalized recall@10, and weighted recall@10 on full-train bands."""
    band = bands({t: v["train_support"] for t, v in vocab.items()})
    totals, ceiling = Counter(), Counter()
    matched = {k: Counter() for k in ranked}
    for i, row in enumerate(rows):
        trial = Counter(band.get(t, "unseen") for t in row["masked"])
        trial["seen"] = sum(trial[b] for b in BANDS[:3])
        trial["overall"] = len(row["masked"])
        totals.update(trial)
        ceiling.update({b: min(10, n) for b, n in trial.items()})
        for name, rank in ranked.items():
            top = set(rank[i][:10])
            hit = Counter(band.get(t, "unseen") for t in row["masked"] if t in top)
            hit["seen"] = sum(hit[b] for b in BANDS[:3])
            hit["overall"] = hit["seen"] + hit["unseen"]
            matched[name].update(hit)
    weights = weighted_recall(rows, ranked, vocab)
    results = {}
    for name, hits in matched.items():
        stats = {
            b: {
                "targets": totals[b],
                "hits": hits[b],
                "oracle_hits": ceiling[b],
                "recall": hits[b] / totals[b] if totals[b] else None,
                "oracle_normalized": hits[b] / ceiling[b] if ceiling[b] else None,
            }
            for b in (*BANDS, "seen", "overall")
        }
        stats["weighted"] = {"recall": weights[name]}
        results[name] = stats
    return results


def select_by_target(scores: dict[str, dict], names: list[str]) -> dict[str, str]:
    return {t: max(names, key=lambda n: scores[n][t]["recall"] or 0.0) for t in TARGETS}


# --- Vectorized scoring helpers --------------------------------------------------------------

def _rows_indicator(obs_list: list[list[int]], n_tags: int) -> torch.Tensor:
    """(R, n_tags) sparse CSR indicator matrix for visible tag sets."""
    crow = [0]
    cols = []
    for obs in obs_list:
        cols.extend(obs)
        crow.append(len(cols))
    vals = torch.ones(len(cols), dtype=torch.float32)
    return torch.sparse_csr_tensor(
        torch.tensor(crow, dtype=torch.int64),
        torch.tensor(cols, dtype=torch.int64),
        vals,
        size=(len(obs_list), n_tags),
    )


def _rank_matrix(scores: np.ndarray, obs_list: list[list[int]], ids: np.ndarray, k: int = 10) -> list[list[str]]:
    out = []
    n = scores.shape[1]
    for i, obs in enumerate(obs_list):
        s = scores[i].copy()
        excl = [o for o in obs if o < n]
        idx = top_indices(s, excl, k)
        out.append(ids[idx].tolist())
    return out


def _apply_post_and_rank(scores: np.ndarray, obs_list: list[list[int]], ids: np.ndarray,
                         log_sup: np.ndarray, a: float, k: int = 10) -> list[list[str]]:
    """Apply matched popularity post-scaling `score + a * log(1 + support)` (additive in z-score units)."""
    if a == 0.0:
        return _rank_matrix(scores, obs_list, ids, k)
    # Normalize non-zero/finite scores per row so `a` has consistent scale across families
    adj = scores.copy()
    for i in range(len(adj)):
        row = adj[i]
        finite = row[np.isfinite(row)]
        if len(finite) == 0:
            continue
        sd = float(np.std(finite))
        if sd > 1e-8:
            adj[i] = (row - float(np.mean(finite))) / sd + a * log_sup
        else:
            adj[i] = row + a * log_sup
    return _rank_matrix(adj, obs_list, ids, k)


def _zscore_rows(mat: np.ndarray) -> np.ndarray:
    out = np.zeros_like(mat, dtype=np.float32)
    for i in range(len(mat)):
        row = mat[i]
        finite = row[np.isfinite(row)]
        if len(finite) == 0:
            continue
        sd = float(np.std(finite))
        if sd > 1e-8:
            z = (row - float(np.mean(finite))) / sd
            out[i] = np.where(np.isfinite(z), z, 0.0)
    return out


# --- Fast EASE (4096 / 8192) on WorkBaskets --------------------------------------------------

def fit_ease(baskets: WorkBaskets, n_tags: int, limit: int, lam: float) -> np.ndarray:
    """Closed-form EASE weight matrix W of shape (K, K) where K = min(limit, n_tags)."""
    K = min(limit, n_tags)
    # Build (n_works, K) sparse CSR indicator restricted to tags < K
    mask = baskets.values <= K
    spans = np.repeat(np.arange(len(baskets), dtype=np.int64), baskets.lengths)
    kept_rows = spans[mask]
    kept_cols = (baskets.values[mask] - 1).astype(np.int64)
    # Accumulate Gram = X^T X in float64 chunks for exactness and low memory
    gram = np.zeros((K, K), dtype=np.float64)
    # Use torch sparse mm on chunks of works (super fast!)
    n_works = len(baskets)
    # Build CSR offsets for kept entries
    counts = np.bincount(kept_rows, minlength=n_works)
    offsets = np.r_[0, counts.cumsum()]
    chunk = 4096
    for w0 in range(0, n_works, chunk):
        w1 = min(w0 + chunk, n_works)
        e0, e1 = offsets[w0], offsets[w1]
        if e0 == e1:
            continue
        sub_off = torch.from_numpy(offsets[w0:w1 + 1] - e0)
        sub_col = torch.from_numpy(kept_cols[e0:e1])
        X = torch.sparse_csr_tensor(sub_off, sub_col, torch.ones(e1 - e0, dtype=torch.float32),
                                    size=(w1 - w0, K)).to_dense()
        gram += (X.T @ X).numpy().astype(np.float64)
    gram.flat[::K + 1] += lam
    prec = np.linalg.inv(gram)
    w = (-prec / prec.diagonal()).astype(np.float32)
    np.fill_diagonal(w, 0.0)
    return w


def score_ease(W: np.ndarray, obs_list: list[list[int]], n_tags: int) -> np.ndarray:
    K = W.shape[0]
    out = np.zeros((len(obs_list), n_tags), dtype=np.float32)
    for i, obs in enumerate(obs_list):
        valid = [o for o in obs if o < K]
        if valid:
            out[i, :K] = W[valid].sum(axis=0)
    return out


# --- Fast Sparse Hierarchy (Curated Tree / Curated DAG / Induced Tree) Scorer ----------------

def load_registry_tvtropes_dag(ids: np.ndarray, vocab: dict[str, dict]) -> dict:
    """Load the filtered 58,797-edge TV Tropes subset directly from CP/registry/terms.jsonl."""
    term_to_idxs: dict[str, list[int]] = defaultdict(list)
    for i, tid in enumerate(ids.tolist()):
        if tid in vocab:
            term_to_idxs[vocab[tid]["term"]].append(i)
    tag_parents: dict[int, set[str]] = defaultdict(set)
    all_nodes: set[str] = set()
    raw_edges = 0
    with REGISTRY_TERMS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] != "tvtropes/tvtropes_index_edges":
                continue
            p = r.get("path", [])
            if len(p) < 2:
                continue
            idx_name, member = p[0], p[-1]
            raw_edges += 1
            all_nodes.add(idx_name)
            for i in term_to_idxs.get(member, ()):
                tag_parents[i].add(idx_name)
    return {
        "source": "registry/terms.jsonl:tvtropes/tvtropes_index_edges",
        "tag_parents": {i: sorted(ps) for i, ps in tag_parents.items()},
        "node_parents": {},
        "node_labels": {n: n for n in all_nodes},
        "stats": {
            "raw_edges": raw_edges,
            "fitted_tags": len(ids),
            "covered_tags": len(tag_parents),
            "coverage": len(tag_parents) / len(ids) if len(ids) else 0.0,
            "mean_parents_per_covered_tag": (
                sum(len(v) for v in tag_parents.values()) / len(tag_parents) if tag_parents else 0.0
            ),
            "internal_nodes": len(all_nodes),
        },
    }


class FastHierarchyScorer:
    """Vectorized sparse-matrix propagation over any tree or multi-parent DAG."""

    def __init__(self, n_tags: int, hier: dict):
        self.n_tags = n_tags
        nodes = sorted(set(hier["node_labels"]) | set(hier["node_parents"]) |
                       {p for ps in hier["tag_parents"].values() for p in ps} |
                       {p for ps in hier["node_parents"].values() for p in ps})
        self.n_nodes = len(nodes)
        node_idx = {name: i for i, name in enumerate(nodes)}

        # Build sparse tag -> node matrix M (n_tags, n_nodes) with row-deg^(-0.5) weights
        rows_m, cols_m, vals_m = [], [], []
        node_deg = np.zeros(self.n_nodes, dtype=np.float32)
        for ti, ps in hier["tag_parents"].items():
            if 0 <= ti < n_tags:
                p_idxs = [node_idx[p] for p in ps if p in node_idx]
                if p_idxs:
                    w = 1.0 / math.sqrt(len(p_idxs))
                    for pi in p_idxs:
                        rows_m.append(ti)
                        cols_m.append(pi)
                        vals_m.append(w)
                        node_deg[pi] += 1.0
        self.M = torch.sparse_coo_tensor(
            torch.tensor([rows_m, cols_m], dtype=torch.int64),
            torch.tensor(vals_m, dtype=torch.float32),
            size=(n_tags, self.n_nodes),
        ).coalesce()
        self.M_bin = torch.sparse_coo_tensor(
            torch.tensor([rows_m, cols_m], dtype=torch.int64),
            torch.ones(len(rows_m), dtype=torch.float32),
            size=(n_tags, self.n_nodes),
        ).coalesce()

        # Build sparse node -> parent node matrix H (n_nodes, n_nodes)
        hr, hc, hv = [], [], []
        for ch, ps in hier["node_parents"].items():
            if ch not in node_idx:
                continue
            ci = node_idx[ch]
            p_idxs = [node_idx[p] for p in ps if p in node_idx and p != ch]
            if p_idxs:
                w = 1.0 / math.sqrt(len(p_idxs))
                for pi in p_idxs:
                    hr.append(ci)
                    hc.append(pi)
                    hv.append(w)
        self.H = torch.sparse_coo_tensor(
            torch.tensor([hr, hc], dtype=torch.int64) if hr else torch.zeros((2, 0), dtype=torch.int64),
            torch.tensor(hv, dtype=torch.float32),
            size=(self.n_nodes, self.n_nodes),
        ).coalesce()
        self.node_sizes = np.maximum(node_deg, 1.0)

    def score_batch(self, obs_list: list[list[int]], *, alpha: float = 0.0, size_power: float = 0.5) -> np.ndarray:
        """Compute (R, n_tags) scores via sparse matmul in < 1 second."""
        if self.n_nodes == 0:
            return np.zeros((len(obs_list), self.n_tags), dtype=np.float32)
        V = _rows_indicator(obs_list, self.n_tags)  # (R, n_tags) sparse
        # Activate parent nodes: A0 = V @ M -> (R, n_nodes) dense
        A0 = torch.sparse.mm(V, self.M.to_dense())  # (R, n_nodes)
        A = A0
        if alpha > 0 and self.H._nnz() > 0:
            H_t = self.H.transpose(0, 1)  # (n_nodes, n_nodes)
            A1 = torch.sparse.mm(H_t, A0.T).T
            A2 = torch.sparse.mm(H_t, A1.T).T
            A = A0 + alpha * A1 + (alpha * alpha) * A2
        spec = torch.from_numpy(self.node_sizes ** (-size_power)).unsqueeze(0)
        W = A * spec
        if alpha > 0 and self.H._nnz() > 0:
            W = W + alpha * torch.sparse.mm(self.H, W.T).T
        # Project back to tags: S = (M_bin @ W.T).T -> (R, n_tags)
        S = torch.sparse.mm(self.M_bin, W.T).T
        return S.numpy()


# --- Fast Induced Tree & Co-occurrence Graph on WorkBaskets ----------------------------------

def induce_tree_from_work_baskets(baskets: WorkBaskets, support: np.ndarray, ids: np.ndarray,
                                  *, dim: int = 32, min_leaf: int = 16, max_depth: int = 10) -> dict:
    """Randomized SVD of normalized per-work co-occurrence + recursive spherical 2-means tree."""
    n = len(ids)
    X = baskets.to_sparse_indicator(n)  # (W, N)
    Xt = X.transpose(0, 1).coalesce() if X.layout == torch.sparse_coo else X.to_sparse_coo().transpose(0, 1).coalesce()
    inv_sqrt = torch.from_numpy(1.0 / np.sqrt(np.maximum(support, 1).astype(np.float32))).unsqueeze(1)
    sup_t = torch.from_numpy(support.astype(np.float32)).unsqueeze(1)

    def matmul(Z: torch.Tensor) -> torch.Tensor:
        Zs = Z * inv_sqrt
        Y = torch.sparse.mm(Xt, torch.sparse.mm(X, Zs)) - sup_t * Zs
        return Y * inv_sqrt

    rng = np.random.default_rng(SEED)
    oversample = min(dim + 12, n)
    omega = torch.from_numpy(rng.standard_normal((n, oversample)).astype(np.float32))
    Q, _ = torch.linalg.qr(matmul(omega))
    for _ in range(2):
        Q, _ = torch.linalg.qr(matmul(Q))
    B = Q.T @ matmul(Q)
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = torch.linalg.eigh(B)
    order = torch.argsort(eigvals, descending=True)[:dim]
    U = (Q @ eigvecs[:, order] * torch.sqrt(eigvals[order].clamp(min=0.0)).unsqueeze(0)).numpy()
    U = U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-8)

    tag_parents: dict[int, list[str]] = {}
    node_parents: dict[str, list[str]] = {}
    node_members: dict[str, int] = {}

    def split(indices: np.ndarray, node_id: str, depth: int) -> None:
        node_members[node_id] = len(indices)
        if len(indices) <= min_leaf or depth >= max_depth:
            for i in indices.tolist():
                tag_parents[i] = [node_id]
            return
        vecs = U[indices]
        a = int(rng.integers(len(indices)))
        b = int(np.argmin(vecs @ vecs[a]))
        c0, c1 = vecs[a].copy(), vecs[b].copy()
        labels = np.zeros(len(indices), dtype=np.int8)
        for _ in range(8):
            new_labels = ((vecs @ c1) > (vecs @ c0)).astype(np.int8)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            m0 = labels == 0
            if not m0.any() or m0.all():
                break
            c0 = vecs[m0].mean(axis=0); c0 /= max(float(np.linalg.norm(c0)), 1e-8)
            c1 = vecs[~m0].mean(axis=0); c1 /= max(float(np.linalg.norm(c1)), 1e-8)
        left, right = indices[labels == 0], indices[labels == 1]
        if len(left) == 0 or len(right) == 0:
            for i in indices.tolist():
                tag_parents[i] = [node_id]
            return
        lid, rid = f"{node_id}.0", f"{node_id}.1"
        node_parents[lid] = [node_id]
        node_parents[rid] = [node_id]
        split(left, lid, depth + 1)
        split(right, rid, depth + 1)

    split(np.arange(n, dtype=np.int32), "R", 0)
    return {
        "source": "induced_work_tree",
        "tag_parents": tag_parents,
        "node_parents": node_parents,
        "node_labels": {k: k for k in node_members},
        "stats": {"fitted_tags": n, "nodes": len(node_members), "leaves": len({ps[0] for ps in tag_parents.values()})},
    }


class FastCoocGraph:
    """Sparse top-M cosine co-occurrence graph with batched 2-hop / 3-hop RWR via torch.sparse.mm."""

    def __init__(self, baskets: WorkBaskets, support: np.ndarray, top_m: int = 100):
        self.n = len(support)
        # Build postings for fast sparse co-occurrence
        spans = np.repeat(np.arange(len(baskets), dtype=np.int32), baskets.lengths)
        order = np.argsort(baskets.values, kind="stable")
        postings = spans[order]
        offsets = np.r_[0, support.cumsum()]
        sqrt_sup = np.sqrt(np.maximum(support, 1).astype(np.float32))

        rows_g, cols_g, vals_g = [], [], []
        for o in range(self.n):
            ws = postings[offsets[o]:offsets[o + 1]]
            if len(ws) == 0:
                continue
            # Gather all tags in works containing o
            starts = baskets.offsets[ws]
            ends = baskets.offsets[ws + 1]
            # Vectorized slice gather
            sizes = ends - starts
            total = int(sizes.sum())
            if total <= len(ws):
                continue
            lower = np.repeat(np.r_[0, sizes.cumsum()[:-1]], sizes)
            pos = np.repeat(starts, sizes) + np.arange(total) - lower
            tags = baskets.values[pos] - 1
            col, cnt = np.unique(tags, return_counts=True)
            keep = col != o
            col, cnt = col[keep], cnt[keep]
            if len(col) == 0:
                continue
            sim = cnt.astype(np.float32) / (sqrt_sup[o] * sqrt_sup[col])
            if len(col) > top_m:
                top = np.argpartition(sim, -top_m)[-top_m:]
                col, sim = col[top], sim[top]
            s_sum = float(sim.sum())
            if s_sum > 0:
                sim /= s_sum
            rows_g.append(np.full(len(col), o, dtype=np.int64))
            cols_g.append(col.astype(np.int64))
            vals_g.append(sim)

        r_all = np.concatenate(rows_g) if rows_g else np.empty(0, dtype=np.int64)
        c_all = np.concatenate(cols_g) if cols_g else np.empty(0, dtype=np.int64)
        v_all = np.concatenate(vals_g) if vals_g else np.empty(0, dtype=np.float32)
        # P^T so P^T @ v propagates from source o to neighbours
        self.Pt = torch.sparse_coo_tensor(
            torch.tensor([c_all, r_all], dtype=torch.int64),
            torch.from_numpy(v_all),
            size=(self.n, self.n),
        ).coalesce()

    def hop_matrices(self, obs_list: list[list[int]], max_hops: int = 3) -> list[np.ndarray]:
        """Compute [S1, S2, S3] each of shape (R, n) via batched sparse mm."""
        R = len(obs_list)
        # Normalized indicator V: (n, R) dense in batches of 512 rows to keep memory tiny
        out = [np.zeros((R, self.n), dtype=np.float32) for _ in range(max_hops)]
        bs = 512
        for r0 in range(0, R, bs):
            r1 = min(r0 + bs, R)
            V = torch.zeros((self.n, r1 - r0), dtype=torch.float32)
            for j, obs in enumerate(obs_list[r0:r1]):
                if obs:
                    V[obs, j] = 1.0 / len(obs)
            cur = V
            for h in range(max_hops):
                cur = torch.sparse.mm(self.Pt, cur)
                out[h][r0:r1] = cur.T.numpy()
        return out

    @staticmethod
    def combine(hops: list[np.ndarray], *, alpha: float, n_hops: int) -> np.ndarray:
        res = (1.0 - alpha) * hops[0]
        w = alpha
        for h in range(1, n_hops):
            res = res + w * (1.0 - alpha) * hops[h]
            w *= alpha
        return res


# --- Fast Latent Training on Uncapped WorkBaskets --------------------------------------------

def fit_latent_on_works(kind: str, source: str, matrix: Path, ids: np.ndarray, baskets: WorkBaskets,
                        support: np.ndarray, val: list[dict], out_dir: Path, *,
                        dim: int = 64, use_hier: bool = False, epochs: int = 35) -> Path:
    """Train a Lorentz or Box model on per-work uncapped baskets for a fixed `epochs`, saving
    only the end (no validation or early stopping: `val` is unused; not resumable midway)."""
    out = out_dir / f"{kind}-{'hier' if use_hier else 'cooc'}-{dim}"
    out.mkdir(parents=True, exist_ok=True)
    best_path = out / "selected.pt"
    if best_path.exists():
        return out

    vocab = vocabulary(matrix)
    n = int(np.count_nonzero(support >= MIN_COUNT))
    # Optional hierarchy edges
    n_internal, hier_edges = 0, np.empty((0, 2), dtype=np.int64)
    if use_hier:
        dag = load_given_dag(source, ids[:n], vocab)
        if dag is not None:
            nodes = sorted(set(dag["node_labels"]) | set(dag["node_parents"]) |
                           {p for ps in dag["tag_parents"].values() for p in ps} |
                           {p for ps in dag["node_parents"].values() for p in ps})
            node_id = {name: n + 1 + i for i, name in enumerate(nodes)}
            edges = []
            for ti, ps in dag["tag_parents"].items():
                if 0 <= ti < n:
                    for p in ps:
                        if p in node_id:
                            edges.append((ti + 1, node_id[p]))
            for ch, ps in dag["node_parents"].items():
                if ch in node_id:
                    for p in ps:
                        if p in node_id and p != ch:
                            edges.append((node_id[ch], node_id[p]))
            n_internal = len(nodes)
            hier_edges = np.array(edges, dtype=np.int64) if edges else np.empty((0, 2), dtype=np.int64)

    # Filter works with >= 2 fitted tags (no truncation!)
    spans = np.repeat(np.arange(len(baskets), dtype=np.int64), baskets.lengths)
    keep = baskets.values <= n
    kept_counts = np.bincount(spans[keep], minlength=len(baskets))
    keep &= kept_counts[spans] >= 2
    valid_lens = kept_counts[kept_counts >= 2]
    wb = WorkBaskets(baskets.values[keep], np.r_[0, valid_lens.cumsum()])

    torch.manual_seed(SEED)
    model = (LorentzSet(n, dim=dim, n_internal=n_internal) if kind == "lorentz"
             else BoxSet(n, dim=dim, n_internal=n_internal))
    opt = torch.optim.Adam(model.parameters(), lr=0.015)

    cdf = np.cumsum(np.sqrt(support[:n]))
    hier_t = torch.from_numpy(hier_edges) if len(hier_edges) else None
    total_nodes = n + n_internal
    batch_size = 512

    for epoch in range(1, epochs + 1):
        t0 = monotonic()
        model.train()
        rng = np.random.default_rng([SEED, epoch])
        perm = rng.permutation(len(wb))
        loss_sum = 0.0
        batches = 0
        for rows in np.array_split(perm, max(1, (len(wb) + batch_size - 1) // batch_size)):
            # Sample up to 32 visible + 8 hidden per work per epoch (full work eligible, no fixed 32-tag drop!)
            vis_rows, pos_rows, pos_tags = [], [], []
            src_pairs, dst_pairs = [], []
            for bi, r_idx in enumerate(rows):
                s, e = wb.offsets[r_idx], wb.offsets[r_idx + 1]
                tags = wb.values[s:e]
                L = len(tags)
                if L < 2:
                    continue
                if kind == "lorentz":
                    # Random 2/3 visible, 1/3 hidden (subsampled to at most 24 vis / 8 pos per step for speed)
                    shuf = rng.permutation(L)
                    n_hid = max(1, min(8, L // 3))
                    hid = tags[shuf[:n_hid]]
                    vis = tags[shuf[n_hid:n_hid + 24]]
                    vis_rows.append(vis)
                    for h in hid:
                        pos_rows.append(len(vis_rows) - 1)
                        pos_tags.append(int(h))
                else:
                    for _ in range(3):
                        i1 = int(rng.integers(L))
                        i2 = int(rng.integers(L - 1))
                        if i2 >= i1:
                            i2 += 1
                        src_pairs.append(int(tags[i1]))
                        dst_pairs.append(int(tags[i2]))

            if kind == "lorentz":
                if not vis_rows:
                    continue
                ml = max(len(v) for v in vis_rows)
                vis_np = np.zeros((len(vis_rows), ml), dtype=np.int64)
                for i, v in enumerate(vis_rows):
                    vis_np[i, :len(v)] = v
                sampled = np.searchsorted(cdf, rng.random(192) * cdf[-1]) + 1
                neg_u, freq = np.unique(sampled, return_counts=True)
                q = model.query(torch.from_numpy(vis_np))
                tau = model.log_tau.exp().clamp(min=0.05, max=5.0)
                pos_t = torch.tensor(pos_tags, dtype=torch.long)
                row_t = torch.tensor(pos_rows, dtype=torch.long)
                pos_x = model.embed(pos_t)
                pos_score = -model.lorentz_dist(q[row_t], pos_x) / tau + model.bias[pos_t]
                neg_t = torch.from_numpy(neg_u)
                neg_x = model.embed(neg_t)
                neg_dist = torch.acosh(torch.clamp(q[:, :1] * neg_x[:, :1].T - q[:, 1:] @ neg_x[:, 1:].T, min=1.0 + 1e-5))
                neg_score = -neg_dist / tau + model.bias[neg_t].unsqueeze(0)
                loss = F.softplus(-pos_score).mean() + (F.softplus(neg_score) @ torch.from_numpy(freq.astype(np.float32))).mean() / 192.0
                if hier_t is not None:
                    ei = torch.randint(0, len(hier_t), (min(512, len(hier_t)),))
                    ch, pa = hier_t[ei, 0], hier_t[ei, 1]
                    np_t = torch.randint(1, total_nodes + 1, (len(ei),))
                    cx, px, nx = model.embed(ch), model.embed(pa), model.embed(np_t)
                    loss = loss + 0.5 * (F.relu(model.lorentz_dist(cx, px) - model.lorentz_dist(cx, nx) + 0.5).mean()
                                         + 0.5 * F.relu(px[:, 0] - cx[:, 0] + 0.15).mean())
            else:
                if not src_pairs:
                    continue
                src_t = torch.tensor(src_pairs, dtype=torch.long)
                dst_t = torch.tensor(dst_pairs, dtype=torch.long)
                neg_np = np.searchsorted(cdf, rng.random((len(src_pairs), 16)) * cdf[-1]) + 1
                neg_t = torch.from_numpy(neg_np)
                o_lo, o_hi = model.boxes(src_t)
                t_lo, t_hi = model.boxes(dst_t)
                n_lo, n_hi = model.boxes(neg_t)
                sc = model.scale.clamp(0.1, 10.0)
                pos_l = sc * model.log_cond_prob(o_lo, o_hi, t_lo, t_hi) + model.offset
                neg_l = sc * model.log_cond_prob(o_lo.unsqueeze(1), o_hi.unsqueeze(1), n_lo, n_hi) + model.offset
                loss = F.softplus(-pos_l).mean() + F.softplus(neg_l).mean()
                if hier_t is not None:
                    ei = torch.randint(0, len(hier_t), (min(512, len(hier_t)),))
                    ch, pa = hier_t[ei, 0], hier_t[ei, 1]
                    np_t = torch.randint(1, total_nodes + 1, (len(ei),))
                    c_lo, c_hi = model.boxes(ch)
                    p_lo, p_hi = model.boxes(pa)
                    np_lo, np_hi = model.boxes(np_t)
                    loss = loss + 0.5 * ((-model.log_cond_prob(c_lo, c_hi, p_lo, p_hi)).mean()
                                         + 0.5 * F.relu(model.log_vol(c_lo, c_hi) - model.log_vol(p_lo, p_hi) + 0.5).mean()
                                         + 0.5 * F.relu(model.log_cond_prob(c_lo, c_hi, np_lo, np_hi) + 3.0).mean())

            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss.item())
            batches += 1
        if epoch % 10 == 0 or epoch == epochs:
            log(out, epoch=epoch, loss=round(loss_sum / max(batches, 1), 4), sec=round(monotonic() - t0, 2))

    with atomic(best_path) as f:
        torch.save({"epoch": epochs, "n": n, "n_internal": n_internal, "dim": dim,
                    "kind": kind, "model": model.state_dict()}, f)
    return out


# --- Curated Registry Hierarchies Audit (TV Tropes, Thompson, Getty, LCSH; 250k+ edges) ------

def audit_curated_registry_hierarchies(out_root: Path) -> dict:
    """Audit curated hierarchies in CP/registry/terms.jsonl + zero-shot HiT probe on Thompson/Getty/LCSH."""
    out_path = out_root / "curated-registry-audit.json"
    if out_path.exists():
        return json.loads(out_path.read_text())

    by_src: dict[str, list[dict]] = defaultdict(list)
    with REGISTRY_TERMS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] in ("scholarly/thompson", "scholarly/getty", "scholarly/lcsh",
                               "scholarly/iconclass", "scholarly/glottolog", "scholarly/afs",
                               "tvtropes/tvtropes_index_edges", "wikidata/vg_genre"):
                by_src[r["source"]].append(r)

    summary = {}
    for src, rows in sorted(by_src.items()):
        with_p = sum(1 for r in rows if r.get("parent_ids"))
        total_p = sum(len(r.get("parent_ids", [])) for r in rows)
        multi_p = sum(1 for r in rows if len(r.get("parent_ids", [])) > 1)
        depths = [len(r.get("path", [])) for r in rows]
        summary[src] = {
            "terms": len(rows),
            "with_parent_ids": with_p,
            "parent_edges": total_p,
            "multi_parent_terms": multi_p,
            "max_path_depth": max(depths) if depths else 0,
            "mean_path_depth": round(float(np.mean(depths)), 2) if depths else 0.0,
        }

    # Zero-shot HiT probe across Thompson, Getty AAT, and LCSH (500 edges each)
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(HIT_REPO, revision=HIT_REV)
    mod = AutoModel.from_pretrained(HIT_REPO, revision=HIT_REV).eval()
    rng = np.random.default_rng(SEED)
    hit_probes = {}
    for src in ("scholarly/thompson", "scholarly/getty", "scholarly/lcsh"):
        rows = by_src[src]
        by_id = {r["term_id"]: r for r in rows}
        edges = [(r["term_id"], p) for r in rows for p in r.get("parent_ids", []) if p in by_id]
        idx = rng.choice(len(edges), size=min(500, len(edges)), replace=False)
        sample_edges = [edges[i] for i in idx]
        distractors = [rows[i]["term_id"] for i in rng.choice(len(rows), size=500, replace=False)]
        needed = sorted({c for c, _ in sample_edges} | {p for _, p in sample_edges} | set(distractors))
        terms = [by_id[t]["term"] for t in needed]
        vecs = []
        with torch.no_grad():
            for i in range(0, len(terms), 256):
                enc = tok(terms[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt")
                h = mod(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(((h * m).sum(1) / m.sum(1).clamp(min=1.0)).numpy().astype(np.float32))
        mat = np.concatenate(vecs, axis=0)
        imap = {t: i for i, t in enumerate(needed)}
        norms = np.linalg.norm(mat, axis=1)
        deeper = 0
        closer = 0
        diffs = []
        for c, p in sample_edges:
            ci, pi = imap[c], imap[p]
            ri = imap[distractors[int(rng.integers(len(distractors)))]]
            nd = float(norms[ci] - norms[pi])
            diffs.append(nd)
            deeper += int(nd > 0)
            d_cp = float(_poincare_dist_matrix(mat[ci:ci + 1], mat[pi:pi + 1])[0, 0])
            d_cr = float(_poincare_dist_matrix(mat[ci:ci + 1], mat[ri:ri + 1])[0, 0])
            closer += int(d_cp < d_cr)
        hit_probes[src] = {
            "total_edges": len(edges),
            "sampled_edges": len(sample_edges),
            "parent_closer_than_random": round(closer / len(sample_edges), 4),
            "child_norm_gt_parent": round(deeper / len(sample_edges), 4),
            "mean_norm_diff": round(float(np.mean(diffs)), 4),
        }

    result = {"registry_trees": summary, "hit_zeroshot_probes": hit_probes}
    write_json(out_path, result)
    return result


# --- Main protocol-fixed comparison runner ---------------------------------------------------

def run_source(source: str, groups: int = 20_000, *, out_root: Path = OUT_ROOT, force: bool = False) -> dict:
    out = out_root / source / str(groups)
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / "fair-topics-loop-dev.json"
    if report_path.exists() and not force:
        return json.loads(report_path.read_text())

    t0 = monotonic()
    matrix, ids, baskets, support, val = load_protocol_fix(source, groups)
    vocab = vocabulary(matrix)
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    loop_rows = _mask_metadata(matrix)
    id_to_idx = {t: i for i, t in enumerate(ids.tolist())}
    val_obs = [[id_to_idx[t] for t in r["visible"] if t in id_to_idx] for r in val]
    loop_obs = [[id_to_idx[t] for t in r["visible"] if t in id_to_idx] for r in loop_rows]
    log_sup = np.log1p(support.astype(np.float32))
    n_tags = len(ids)

    # 1. Fit flat reference bar (EASE 8192 on TV Tropes, EASE 4096 on IFDB) with POST sweep!
    ease_limit = 8192 if source == "tvtropes" else 4096
    ease_lam = 200.0 if source == "tvtropes" else 50.0
    W_ease = fit_ease(baskets, n_tags, ease_limit, ease_lam)
    val_ease = score_ease(W_ease, val_obs, n_tags)
    loop_ease = score_ease(W_ease, loop_obs, n_tags)
    val_ease_z = _zscore_rows(val_ease)
    loop_ease_z = _zscore_rows(loop_ease)
    flat_name = f"ease{min(ease_limit, n_tags)}:{int(ease_lam)}"
    log(out, step="flat_ease", name=flat_name, sec=round(monotonic() - t0, 1))

    # Helper: given raw val_scores and loop_scores for a family, sweep POST_GRID on val (standalone)
    # AND blend with flat_ease on val, select best per target on 5,000-group full-train-band val,
    # and evaluate selected winners ONCE on loop-dev!
    all_loop_ranks: dict[str, list[list[str]]] = {}
    family_selections: dict[str, dict] = {}

    # Also register flat bar + its POST sweep
    flat_val_ranks = {f"{flat_name}/a={a}": _apply_post_and_rank(val_ease, val_obs, ids, log_sup, a)
                      for a in POST_GRID}
    flat_val_scores = exact_metrics(val, flat_val_ranks, vocab)
    flat_sel = select_by_target(flat_val_scores, list(flat_val_ranks))
    family_selections["flat_ease"] = flat_sel
    all_loop_ranks[f"{flat_name}/a=0.0"] = _rank_matrix(loop_ease, loop_obs, ids)
    for cname in dict.fromkeys(flat_sel.values()):
        a = float(cname.split("a=")[1])
        all_loop_ranks[cname] = _apply_post_and_rank(loop_ease, loop_obs, ids, log_sup, a)

    def evaluate_family(fam: str, val_s: np.ndarray, loop_s: np.ndarray, *,
                        blend_weights: tuple[float, ...] = (0.05, 0.15, 0.3, 0.6)) -> None:
        # Standalone with full matched POST log-support sweep!
        v_ranks = {f"{fam}/a={a}": _apply_post_and_rank(val_s, val_obs, ids, log_sup, a)
                   for a in POST_GRID}
        v_scores = exact_metrics(val, v_ranks, vocab)
        sel = select_by_target(v_scores, list(v_ranks))
        family_selections[fam] = sel
        for cname in dict.fromkeys(sel.values()):
            a = float(cname.split("a=")[1])
            all_loop_ranks[cname] = _apply_post_and_rank(loop_s, loop_obs, ids, log_sup, a)

        # Blend with flat_ease (using z-scored both sides + optional POST on blend)
        vs_z = _zscore_rows(val_s)
        ls_z = _zscore_rows(loop_s)
        b_ranks = {}
        b_params = {}
        for w in blend_weights:
            comb_v = val_ease_z + w * vs_z
            for a in (-0.25, 0.0, 0.25):
                bname = f"{fam}+flat/w={w},a={a}"
                b_ranks[bname] = _apply_post_and_rank(comb_v, val_obs, ids, log_sup, a)
                b_params[bname] = (w, a)
        b_scores = exact_metrics(val, b_ranks, vocab)
        b_sel = select_by_target(b_scores, list(b_ranks))
        family_selections[f"{fam}+flat"] = b_sel
        for bname in dict.fromkeys(b_sel.values()):
            w, a = b_params[bname]
            all_loop_ranks[bname] = _apply_post_and_rank(loop_ease_z + w * ls_z, loop_obs, ids, log_sup, a)
        log(out, step="evaluated", family=fam, seen_sel=sel["seen"], blend_seen=b_sel["seen"],
            sec=round(monotonic() - t0, 1))

    # 2. CURATED REGISTRY STRUCTURES FIRST (TV Tropes full DAG, registry DAG, strict tree)
    if source == "tvtropes":
        given_dag = load_given_dag("tvtropes", ids, vocab)
        given_tree = project_dag_to_tree(given_dag)
        reg_dag = load_registry_tvtropes_dag(ids, vocab)

        for fam, hier, alpha in (
            ("curated_tree", given_tree, 0.3),
            ("curated_dag_full", given_dag, 0.0),
            ("curated_dag_full_2hop", given_dag, 0.3),
            ("curated_dag_registry", reg_dag, 0.0),
        ):
            sc = FastHierarchyScorer(n_tags, hier)
            evaluate_family(fam, sc.score_batch(val_obs, alpha=alpha, size_power=0.5),
                            sc.score_batch(loop_obs, alpha=alpha, size_power=0.5))

    # 3. INDUCED CO-OCCURRENCE TREE & MULTI-HOP CO-OCCURRENCE GRAPH (from uncapped work baskets)
    ind_tree = induce_tree_from_work_baskets(baskets, support, ids, dim=32, min_leaf=16, max_depth=10)
    ind_sc = FastHierarchyScorer(n_tags, ind_tree)
    evaluate_family("tree_induced", ind_sc.score_batch(val_obs, alpha=0.3, size_power=0.5),
                    ind_sc.score_batch(loop_obs, alpha=0.3, size_power=0.5))

    cooc = FastCoocGraph(baskets, support, top_m=100)
    val_hops = cooc.hop_matrices(val_obs, max_hops=3)
    loop_hops = cooc.hop_matrices(loop_obs, max_hops=3)
    evaluate_family("graph_cooc",
                    cooc.combine(val_hops, alpha=0.35, n_hops=2),
                    cooc.combine(loop_hops, alpha=0.35, n_hops=2))

    # 4. HIERARCHY-SHAPED LATENT MODELS (Lorentz & Box on uncapped work baskets, + matched POST)
    latent_configs = [("lorentz", False), ("box", False)]
    if source == "tvtropes":
        latent_configs += [("lorentz", True), ("box", True)]

    for kind, use_hier in latent_configs:
        mdir = fit_latent_on_works(kind, source, matrix, ids, baskets, support, val, out,
                                   dim=64, use_hier=use_hier, epochs=35)
        st = torch.load(mdir / "selected.pt", map_location="cpu", weights_only=True)
        n_m = st["n"]
        if kind == "lorentz":
            m = LorentzSet(n_m, dim=st["dim"], n_internal=st["n_internal"]).eval()
            m.load_state_dict(st["model"])

            def _score_l(obs_l):
                out_s = np.full((len(obs_l), n_tags), -1e4, dtype=np.float32)
                with torch.no_grad():
                    for r0 in range(0, len(obs_l), 256):
                        sub = obs_l[r0:r0 + 256]
                        obs_m = [[o for o in x if o < n_m] for x in sub]
                        ml = max((len(x) for x in obs_m), default=1)
                        vis = np.zeros((len(sub), max(ml, 1)), dtype=np.int64)
                        for i, x in enumerate(obs_m):
                            if x:
                                vis[i, :len(x)] = [v + 1 for v in x]
                        sc = m.score_all(torch.from_numpy(vis), use_bias=False).numpy()
                        for i, x in enumerate(obs_m):
                            if x:
                                out_s[r0 + i, :n_m] = sc[i]
                return out_s

            vs, ls = _score_l(val_obs), _score_l(loop_obs)
        else:
            m = BoxSet(n_m, dim=st["dim"], n_internal=st["n_internal"]).eval()
            m.load_state_dict(st["model"])
            v_obs_m = [[o for o in x if o < n_m] for x in val_obs]
            l_obs_m = [[o for o in x if o < n_m] for x in loop_obs]
            vs = np.full((len(val_obs), n_tags), -1e4, dtype=np.float32)
            ls = np.full((len(loop_obs), n_tags), -1e4, dtype=np.float32)
            vs[:, :n_m] = m.score_batch_from_obs(v_obs_m, torch.device("cpu"))
            ls[:, :n_m] = m.score_batch_from_obs(l_obs_m, torch.device("cpu"))

        fam = f"{kind}_{'hier' if use_hier else 'cooc'}_64"
        evaluate_family(fam, vs, ls)

    # 5. ZERO-SHOT HiT (reuse cached embeddings from topics-v1 if present, else encode)
    hit_cache = CP / "tracks/t2/topics-v1" / source / str(groups) / "hit/embeddings.npz"
    if hit_cache.exists():
        hd = np.load(hit_cache, allow_pickle=False)
        h_map = {t: i for i, t in enumerate(hd["ids"].tolist())}
        if all(t in h_map for t in ids.tolist()):
            h_emb = hd["embeddings"]
            fit_h = h_emb[np.array([h_map[t] for t in ids.tolist()], dtype=np.int32)]

            def _score_hit(rows_l):
                Q = np.zeros((len(rows_l), h_emb.shape[1]), dtype=np.float32)
                for i, r in enumerate(rows_l):
                    vi = [h_map[t] for t in r["visible"] if t in h_map]
                    if vi:
                        Q[i] = h_emb[vi].mean(axis=0)
                S = np.zeros((len(rows_l), len(fit_h)), dtype=np.float32)
                for r0 in range(0, len(rows_l), 256):
                    S[r0:r0 + 256] = -_poincare_dist_matrix(Q[r0:r0 + 256], fit_h)
                return S

            evaluate_family("hit_zeroshot", _score_hit(val), _score_hit(loop_rows))

    # 6. Verify all rankings through the frozen evaluator & save exact oracle-normalized report
    frozen = loop_report(matrix, loop_rows, all_loop_ranks)
    metrics = exact_metrics(loop_rows, all_loop_ranks, vocab)
    for name, by_t in metrics.items():
        if abs((by_t["seen"]["recall"] or 0.0) - (frozen["recall"][name]["seen"]["10"] or 0.0)) > 1e-12:
            raise ValueError(f"frozen evaluator mismatch on {name}")

    result = {
        "source": source,
        "groups": groups,
        "flat_bar": flat_name,
        "selected": family_selections,
        "metrics": metrics,
    }
    write_json(report_path, result)
    log(out, step="done", source=source, sec=round(monotonic() - t0, 1))
    return result


def main() -> None:
    p = ArgumentParser(description="Track 2 topic structure study under protocol-fix")
    p.add_argument("cmd", choices=("audit", "tvtropes", "ifdb"))
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    if a.cmd == "audit":
        res = audit_curated_registry_hierarchies(OUT_ROOT)
        for src, pr in res["hit_zeroshot_probes"].items():
            print(f"{src:22s}: edges={pr['total_edges']:6d} closer_than_rand={pr['parent_closer_than_random']:.3f} child_deeper={pr['child_norm_gt_parent']:.3f}")
    else:
        res = run_source(a.cmd, force=a.force)
        print(f"=== {a.cmd} (protocol-fix, flat_bar={res['flat_bar']}) ===")
        for fam, sel in res["selected"].items():
            s = sel["seen"]
            t_sel = sel["tail"]
            w_sel = sel["weighted"]
            m_s = res["metrics"][s]
            m_t = res["metrics"][t_sel]
            m_w = res["metrics"][w_sel]
            print(f"  {fam:28s} | seen({s.split('/')[-1]:10s})={m_s['seen']['hits']:4d} ({m_s['seen']['recall']:.4f}, or={m_s['seen']['oracle_normalized']:.4f}) "
                  f"| torso={res['metrics'][sel['torso']]['torso']['hits']:4d} "
                  f"| tail({t_sel.split('/')[-1]:10s})={m_t['tail']['hits']:4d} "
                  f"| w({w_sel.split('/')[-1]:10s})={m_w['weighted']['recall']:.4f}")


if __name__ == "__main__":
    main()
