"""Track 2 topic structure study: Tree (given & induced) vs Graph (given DAG & co-occurrence).

Evaluates every structure on the frozen evaluator (`eval.py`) with strict train-fold selection
(`review_protocol.prepare`), comparing directly against the flat baselines from `review-v2`.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
from time import monotonic

import numpy as np

from writing_assistant.episode.store import DATA
from writing_assistant.priming.contract import CP
from writing_assistant.priming.tags.baseline import top_indices
from writing_assistant.priming.tags.jepa import SOURCES, _pin
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import log, write_json
from writing_assistant.priming.tags.review_baselines import Counts
from writing_assistant.priming.tags.review_protocol import (
    BANDS,
    bands,
    loop_report,
    prepare,
    select,
    tally,
    vocabulary,
)

DEFAULT_MATRIX_ROOT = CP / "tags-v2"
DEFAULT_RUN_DIR = CP / "tracks/t2/topics-v1"
TVTROPES_EDGES = DATA / "taxonomy/tvtropes/tvtropes_index_edges.csv"
REGISTRY_TERMS = CP / "registry/terms.jsonl"

# IFDB meta/event/tool tag patterns (everything else is treated as a story/game idea tag).
_IFDB_META_RE = re.compile(
    r"(?:^|\b)(?:"
    r"(?:19|20)\d\d|"
    r"ifcomp|spring thing|ectocomp|introcomp|shufflecomp|parsercomp|talp|speed-?if|"
    r"inform\s*\d*|twine|harlowe|sugarcube|chapbook|snowman|tads\s*\d*|adrift|quest|alan|"
    r"choicescript|ink|ren'?py|rpg\s*maker|bitsy|pico-?8|pulp|adventuron|hugo|z-?code|glulx|"
    r"web-?based|browser|parser|choice-?based|hypertext|cyoa|gamebook|point-?and-?click|"
    r"jam|comp|competition|contest|festival|award|xyzz?y|nominee|winner|entry|demo|beta|wip|"
    r"short|long|one-?room|limited parser|single-?choice|timed|free|commercial|"
    r"spanish|french|german|italian|russian|polish|portuguese|chinese|japanese|english|"
    r"ectocomp|petite mort|grand guignol|seedcomp|single choice|neo-?twiny|bare-?bones|"
    r"back garden|main festival|smoochie|narra|ifdb|clubfloyd|if\s*art\s*show"
    r")(?:\b|$)",
    re.I,
)


def is_idea_tag(source: str, term: str) -> bool:
    """Whether a tag represents a portable story/game idea rather than a meta/event/tool label."""
    if source in ("tvtropes", "wikidata"):
        return True
    if source == "ifdb":
        return not bool(_IFDB_META_RE.search(term))
    return True


def idea_metrics(source: str, rows: list[dict], rankings: dict[str, list[list[str]]],
                 vocab: dict[str, dict], labels: dict[str, dict], k: int = 10) -> dict:
    """Recall@k and inverse-sqrt-support weighted recall@k restricted to idea tags."""
    weights = {t: v["train_support"] ** -0.5 for t, v in vocab.items() if is_idea_tag(source, v["term"])}
    targets = [{t: weights[t] for t in r["masked"] if t in weights} for r in rows]
    total_cnt = sum(len(x) for x in targets)
    total_wt = sum(sum(x.values()) for x in targets)
    band = bands({t: v["train_support"] for t, v in vocab.items()})
    out = {"idea_targets": total_cnt, "methods": {}}
    for name, ranks in rankings.items():
        hits = 0
        wt_hits = 0.0
        by_band = Counter()
        for ranking, target in zip(ranks, targets, strict=True):
            for t in ranking[:k]:
                if t in target:
                    hits += 1
                    wt_hits += target[t]
                    by_band[band.get(t, "unseen")] += 1
        out["methods"][name] = {
            "idea_recall@10": hits / total_cnt if total_cnt else None,
            "idea_weighted_recall@10": wt_hits / total_wt if total_wt else None,
            "idea_hits": hits,
            "by_band": {b: by_band[b] for b in BANDS[:3]},
        }
    return out


# --- Given structure loaders (TV Tropes & Wikidata) ------------------------------------------

def load_given_dag(source: str, ids: np.ndarray, vocab: dict[str, dict]) -> dict | None:
    """Load the given multi-parent hierarchy over fitted tag IDs.

    Returns dict with:
      - `tag_parents`: dict[int, list[str]] mapping tag idx -> parent node names
      - `node_parents`: dict[str, list[str]] mapping internal node name -> parent node names
      - `node_labels`: dict[str, str] human-readable label for each internal node
      - `stats`: summary counts
    """
    id_to_idx = {tid: i for i, tid in enumerate(ids.tolist())}
    if source == "tvtropes":
        if not TVTROPES_EDGES.exists():
            return None
        term_to_indices: dict[str, list[int]] = defaultdict(list)
        for tid, i in id_to_idx.items():
            if tid in vocab:
                term_to_indices[vocab[tid]["term"]].append(i)
        parents_of_name: dict[str, set[str]] = defaultdict(set)
        all_indexes: set[str] = set()
        raw_edges = 0
        with TVTROPES_EDGES.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                idx_name = row["index"].strip()
                member = row["member"].strip()
                if not idx_name or not member or idx_name == member:
                    continue
                raw_edges += 1
                parents_of_name[member].add(idx_name)
                all_indexes.add(idx_name)
        tag_parents: dict[int, list[str]] = {}
        for term, idxs in term_to_indices.items():
            ps = sorted(parents_of_name.get(term, ()))
            if ps:
                for i in idxs:
                    tag_parents[i] = ps
        node_parents: dict[str, list[str]] = {}
        for idx_name in sorted(all_indexes):
            ps = sorted(p for p in parents_of_name.get(idx_name, ()) if p in all_indexes and p != idx_name)
            if ps:
                node_parents[idx_name] = ps
        return {
            "source": "tvtropes_index_edges.csv",
            "tag_parents": tag_parents,
            "node_parents": node_parents,
            "node_labels": {n: n for n in all_indexes},
            "stats": {
                "raw_edges": raw_edges,
                "fitted_tags": len(ids),
                "covered_tags": len(tag_parents),
                "coverage": len(tag_parents) / len(ids) if len(ids) else 0.0,
                "mean_parents_per_covered_tag": (
                    sum(len(v) for v in tag_parents.values()) / len(tag_parents) if tag_parents else 0.0
                ),
                "internal_nodes": len(all_indexes),
                "internal_nodes_with_parents": len(node_parents),
            },
        }

    if source == "wikidata":
        if not REGISTRY_TERMS.exists():
            return None
        qid_to_row: dict[str, dict] = {}
        with REGISTRY_TERMS.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if r["source"].startswith("wikidata/"):
                    qid = r["term_id"].split(":")[-1]
                    qid_to_row[qid] = r
        tag_parents = {}
        node_parents = {}
        node_labels = {}
        for tid, i in id_to_idx.items():
            r = qid_to_row.get(tid)
            if not r:
                continue
            ps = [p.split(":")[-1] for p in r.get("parent_ids", [])]
            ps = sorted({p for p in ps if p != tid})
            if ps:
                tag_parents[i] = ps
                for p in ps:
                    node_labels[p] = qid_to_row[p]["term"] if p in qid_to_row else p
        for qid in list(node_labels):
            r = qid_to_row.get(qid)
            if r:
                ps = [p.split(":")[-1] for p in r.get("parent_ids", [])]
                ps = sorted({p for p in ps if p != qid})
                if ps:
                    node_parents[qid] = ps
                    for p in ps:
                        node_labels.setdefault(p, qid_to_row[p]["term"] if p in qid_to_row else p)
        return {
            "source": "registry/terms.jsonl:wikidata/*",
            "tag_parents": tag_parents,
            "node_parents": node_parents,
            "node_labels": node_labels,
            "stats": {
                "fitted_tags": len(ids),
                "covered_tags": len(tag_parents),
                "coverage": len(tag_parents) / len(ids) if len(ids) else 0.0,
                "mean_parents_per_covered_tag": (
                    sum(len(v) for v in tag_parents.values()) / len(tag_parents) if tag_parents else 0.0
                ),
                "internal_nodes": len(node_labels),
                "internal_nodes_with_parents": len(node_parents),
            },
        }

    return None


def project_dag_to_tree(dag: dict) -> dict:
    """Deterministically project a multi-parent DAG to a strict single-parent tree/forest.

    Each tag keeps only its single most-specific (smallest-member-count) parent node, and each
    internal node keeps at most one parent (preferring larger-member-count / broader parent,
    rejecting cycles) so every node has <= 1 parent.
    """
    node_size: Counter = Counter()
    for ps in dag["tag_parents"].values():
        for p in ps:
            node_size[p] += 1

    tag_parent: dict[int, str] = {}
    for idx, ps in dag["tag_parents"].items():
        # Pick the most specific (smallest) parent index; tie-break lexicographically.
        best = min(ps, key=lambda p: (node_size[p], p))
        tag_parent[idx] = best

    # Internal node parent: pick smallest parent that is strictly broader (or tie-break) without cycles.
    node_parent: dict[str, str] = {}

    def creates_cycle(child: str, parent: str) -> bool:
        cur = parent
        seen = {child}
        while cur is not None:
            if cur in seen:
                return True
            seen.add(cur)
            cur = node_parent.get(cur)
        return False

    for node in sorted(dag["node_parents"]):
        candidates = sorted(
            dag["node_parents"][node],
            key=lambda p: (0 if node_size[p] >= node_size[node] else 1, node_size[p], p),
        )
        for p in candidates:
            if not creates_cycle(node, p):
                node_parent[node] = p
                break

    return {
        "tag_parents": {idx: [p] for idx, p in tag_parent.items()},
        "node_parents": {n: [p] for n, p in node_parent.items()},
        "node_labels": dag["node_labels"],
        "stats": {
            "covered_tags": len(tag_parent),
            "internal_nodes_with_parent": len(node_parent),
            "mean_parents_per_covered_tag": 1.0 if tag_parent else 0.0,
        },
    }


# --- Induced tree from co-occurrence ---------------------------------------------------------

def _randomized_svd_ppmi(counts: Counts, dim: int = 32, seed: int = 17) -> np.ndarray:
    """Fast randomized SVD of the smoothed PPMI co-occurrence operator, pure numpy."""
    n = len(counts.ids)
    rng = np.random.default_rng(seed)
    total_baskets = float(len(counts.baskets))
    # Build sparse edge lists once for all tags with support >= 2 (cap for speed)
    # Use log1p(cooc) / sqrt(sup_i * sup_j) (cosine-PPMI) via direct matmul on random sketch.
    # For n <= 30k, computing Y = A @ Omega via postings is fast!
    oversample = min(dim + 12, n)
    omega = rng.standard_normal((n, oversample)).astype(np.float32)
    inv_sqrt_sup = (1.0 / np.sqrt(np.maximum(counts.support, 1).astype(np.float32)))

    def matmul(X: np.ndarray) -> np.ndarray:
        """Compute Y = (D^{-1/2} (B^T B - diag) D^{-1/2}) @ X without forming n x n."""
        # Scale rows by D^{-1/2}
        Xs = X * inv_sqrt_sup[:, None]
        # Accumulate per basket: Z[b] = sum_{i in basket b} Xs[i]
        baskets = counts.baskets
        # baskets has 1-based tag indices, 0 = padding
        Z = np.zeros((len(baskets), X.shape[1]), dtype=np.float32)
        for col in range(baskets.shape[1]):
            t = baskets[:, col]
            mask = t > 0
            if mask.any():
                Z[mask] += Xs[t[mask] - 1]
        # Project back: Y[i] = sum_{b containing i} Z[b]
        Y = np.zeros_like(Xs)
        for col in range(baskets.shape[1]):
            t = baskets[:, col]
            mask = t > 0
            if mask.any():
                np.add.at(Y, t[mask] - 1, Z[mask])
        # Subtract diagonal (self co-occurrence = support[i] * Xs[i])
        Y -= counts.support[:, None].astype(np.float32) * Xs
        Y *= inv_sqrt_sup[:, None]
        return Y

    # Two power iterations for sharp singular subspace
    Y = matmul(omega)
    Q, _ = np.linalg.qr(Y)
    for _ in range(2):
        Y = matmul(Q)
        Q, _ = np.linalg.qr(Y)
    B = Q.T @ matmul(Q)
    B = 0.5 * (B + B.T)
    eigvals, eigvecs = np.linalg.eigh(B)
    order = np.argsort(eigvals)[::-1][:dim]
    vals = np.maximum(eigvals[order], 0.0)
    U = Q @ eigvecs[:, order] * np.sqrt(vals)[None, :]
    norms = np.linalg.norm(U, axis=1, keepdims=True)
    return U / np.maximum(norms, 1e-8)


def induce_cooc_tree(counts: Counts, *, dim: int = 32, min_leaf: int = 16,
                     max_depth: int = 10, seed: int = 17) -> dict:
    """Induce a multi-level hierarchical topic tree from train-fold co-occurrence.

    Uses randomized SVD of the normalized co-occurrence operator followed by recursive
    spherical 2-means splitting. Every internal node is named by its top-3 highest-support
    member tags.
    """
    emb = _randomized_svd_ppmi(counts, dim=dim, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(counts.ids)
    tag_parents: dict[int, list[str]] = {}
    node_parents: dict[str, list[str]] = {}
    node_labels: dict[str, str] = {}
    node_members: dict[str, list[int]] = {}

    def split(indices: np.ndarray, node_id: str, depth: int) -> None:
        node_members[node_id] = indices.tolist()
        if len(indices) <= min_leaf or depth >= max_depth:
            for i in indices.tolist():
                tag_parents[i] = [node_id]
            return
        vecs = emb[indices]
        # Initialize two centroids via farthest-point from a random anchor
        a = int(rng.integers(len(indices)))
        d1 = vecs @ vecs[a]
        b = int(np.argmin(d1))
        c0 = vecs[a].copy()
        c1 = vecs[b].copy()
        labels = np.zeros(len(indices), dtype=np.int8)
        for _ in range(8):
            s0 = vecs @ c0
            s1 = vecs @ c1
            new_labels = (s1 > s0).astype(np.int8)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            m0 = labels == 0
            m1 = ~m0
            if not m0.any() or not m1.any():
                break
            c0 = vecs[m0].mean(axis=0)
            c0 /= max(float(np.linalg.norm(c0)), 1e-8)
            c1 = vecs[m1].mean(axis=0)
            c1 /= max(float(np.linalg.norm(c1)), 1e-8)
        left = indices[labels == 0]
        right = indices[labels == 1]
        if len(left) == 0 or len(right) == 0:
            for i in indices.tolist():
                tag_parents[i] = [node_id]
            return
        left_id, right_id = f"{node_id}.0", f"{node_id}.1"
        node_parents[left_id] = [node_id]
        node_parents[right_id] = [node_id]
        split(left, left_id, depth + 1)
        split(right, right_id, depth + 1)

    split(np.arange(n, dtype=np.int32), "R", 0)
    return {
        "source": "induced_cooc_tree",
        "tag_parents": tag_parents,
        "node_parents": node_parents,
        "node_labels": {k: k for k in node_members},
        "node_members": node_members,
        "stats": {
            "fitted_tags": n,
            "nodes": len(node_members),
            "leaves": len({ps[0] for ps in tag_parents.values()}),
            "max_depth": max(k.count(".") for k in node_members),
        },
    }


# --- Hierarchy (Tree / DAG) propagation scorer -----------------------------------------------

class HierarchyScorer:
    """Scores candidate tags by propagating activation through a tree or multi-parent DAG.

    Given visible tags O:
      1. Activate each visible tag's direct parent nodes (normalized by tag out-degree^0.5).
      2. Propagate upward along `node_parents` for up to `max_hops` with decay `alpha`.
      3. Weight each active node by `1 / (node_tag_count ** size_power)` so specific topics
         outweigh giant catch-all categories.
      4. Project node activations back down to member tags (direct + optionally 1-hop child nodes).
    """

    def __init__(self, n_tags: int, hier: dict):
        self.n_tags = n_tags
        nodes = sorted(set(hier["node_labels"]) | set(hier["node_parents"]) |
                       {p for ps in hier["tag_parents"].values() for p in ps} |
                       {p for ps in hier["node_parents"].values() for p in ps})
        self.nodes = nodes
        self.node_idx = {name: i for i, name in enumerate(nodes)}
        self.n_nodes = len(nodes)

        # Tag -> direct parent node indices
        self.tag_to_nodes: list[np.ndarray] = [np.empty(0, dtype=np.int32) for _ in range(n_tags)]
        node_tags: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for t_idx, ps in hier["tag_parents"].items():
            if 0 <= t_idx < n_tags:
                p_idxs = [self.node_idx[p] for p in ps if p in self.node_idx]
                if p_idxs:
                    self.tag_to_nodes[t_idx] = np.array(p_idxs, dtype=np.int32)
                    for pi in p_idxs:
                        node_tags[pi].append(t_idx)
        self.node_to_tags = [np.array(ts, dtype=np.int32) for ts in node_tags]

        # Node -> parent node indices & child node indices
        node_to_parents: list[list[int]] = [[] for _ in range(self.n_nodes)]
        node_to_children: list[list[int]] = [[] for _ in range(self.n_nodes)]
        for child, ps in hier["node_parents"].items():
            if child not in self.node_idx:
                continue
            ci = self.node_idx[child]
            for p in ps:
                if p in self.node_idx:
                    pi = self.node_idx[p]
                    node_to_parents[ci].append(pi)
                    node_to_children[pi].append(ci)
        self.node_to_parents = [np.array(x, dtype=np.int32) for x in node_to_parents]
        self.node_to_children = [np.array(x, dtype=np.int32) for x in node_to_children]

        # Compute effective descendant size for each node (direct tags + child nodes' direct tags)
        direct_sizes = np.array([len(ts) for ts in self.node_to_tags], dtype=np.float64)
        self.node_sizes = direct_sizes.copy()
        # Propagate sizes upward in reverse BFS/topological passes (safe even if DAG has cycles)
        for _ in range(4):
            added = np.zeros(self.n_nodes, dtype=np.float64)
            for ni, children in enumerate(self.node_to_children):
                if len(children):
                    added[ni] = direct_sizes[children].sum()
            self.node_sizes = np.maximum(self.node_sizes, direct_sizes + added)
        self.node_sizes = np.maximum(self.node_sizes, 1.0)

    def score(self, observed: list[int], *, alpha: float = 0.3, size_power: float = 0.75,
              hops: int = 2, support_power: float = 0.0, support: np.ndarray | None = None) -> np.ndarray:
        if not observed or self.n_nodes == 0:
            return np.zeros(self.n_tags, dtype=np.float64)
        act = np.zeros(self.n_nodes, dtype=np.float64)
        for o in observed:
            ps = self.tag_to_nodes[o]
            if len(ps):
                act[ps] += 1.0 / (len(ps) ** 0.5)
        if not act.any():
            return np.zeros(self.n_tags, dtype=np.float64)

        # Upward propagation along parent edges
        total_act = act.copy()
        cur = act
        for h in range(1, hops + 1):
            if alpha <= 0:
                break
            nxt = np.zeros(self.n_nodes, dtype=np.float64)
            active = np.flatnonzero(cur)
            for ni in active:
                ps = self.node_to_parents[ni]
                if len(ps):
                    nxt[ps] += cur[ni] * (alpha / (len(ps) ** 0.5))
            if not nxt.any():
                break
            total_act += nxt
            cur = nxt

        # Weight by node specificity
        weighted = total_act / (self.node_sizes ** size_power)

        # Project back down: direct member tags + 1-hop child nodes' member tags (if alpha > 0)
        if alpha > 0:
            down = weighted.copy()
            for ni in np.flatnonzero(weighted):
                ch = self.node_to_children[ni]
                if len(ch):
                    down[ch] += weighted[ni] * (alpha / (len(ch) ** 0.5))
            weighted = down

        scores = np.zeros(self.n_tags, dtype=np.float64)
        for ni in np.flatnonzero(weighted):
            ts = self.node_to_tags[ni]
            if len(ts):
                scores[ts] += weighted[ni]
        if support_power > 0 and support is not None:
            scores /= (np.maximum(support, 1.0) ** support_power)
        return scores


# --- Co-occurrence Graph (multi-hop RWR / Personalized PageRank) -----------------------------

class CoocGraph:
    """Sparse top-M co-occurrence graph with multi-hop Personalized PageRank propagation."""

    def __init__(self, counts: Counts, top_m: int = 100):
        self.n = len(counts.ids)
        self.support = counts.support.astype(np.float64)
        # Build sparse adjacency lists: for each tag o, top_m neighbours by cosine co-occurrence
        self.nbr_idx: list[np.ndarray] = []
        self.nbr_wt: list[np.ndarray] = []
        sqrt_sup = np.sqrt(np.maximum(self.support, 1.0))
        for o in range(self.n):
            col, val = counts.edge(o)
            keep = col != o
            col, val = col[keep], val[keep]
            if len(col) == 0:
                self.nbr_idx.append(np.empty(0, dtype=np.int32))
                self.nbr_wt.append(np.empty(0, dtype=np.float32))
                continue
            sim = val / (sqrt_sup[o] * sqrt_sup[col])
            if len(col) > top_m:
                top = np.argpartition(sim, -top_m)[-top_m:]
                col, sim = col[top], sim[top]
            order = np.argsort(sim)[::-1]
            col, sim = col[order], sim[order]
            sim_sum = float(sim.sum())
            self.nbr_idx.append(col.astype(np.int32))
            self.nbr_wt.append((sim / sim_sum if sim_sum > 0 else sim).astype(np.float32))

    def _step(self, vec: np.ndarray) -> np.ndarray:
        out = np.zeros(self.n, dtype=np.float64)
        for o in np.flatnonzero(vec):
            nbrs = self.nbr_idx[o]
            if len(nbrs):
                out[nbrs] += vec[o] * self.nbr_wt[o]
        return out

    def hop_vectors(self, observed: list[int], max_hops: int = 3) -> list[np.ndarray]:
        if not observed:
            return [np.zeros(self.n, dtype=np.float64) for _ in range(max_hops)]
        v = np.zeros(self.n, dtype=np.float64)
        v[observed] = 1.0 / len(observed)
        hops = []
        cur = v
        for _ in range(max_hops):
            cur = self._step(cur)
            hops.append(cur)
        return hops

    def combine(self, hop_vecs: list[np.ndarray], *, alpha: float = 0.3, hops: int = 2,
                pop_power: float = 0.0) -> np.ndarray:
        total = (1.0 - alpha) * hop_vecs[0]
        weight = alpha
        for h in range(1, hops):
            total = total + weight * (1.0 - alpha) * hop_vecs[h]
            weight *= alpha
        if pop_power > 0:
            total = total / (np.maximum(self.support, 1.0) ** pop_power)
        return total

    def score(self, observed: list[int], *, alpha: float = 0.3, hops: int = 2,
              pop_power: float = 0.0) -> np.ndarray:
        return self.combine(self.hop_vectors(observed, max_hops=hops),
                            alpha=alpha, hops=hops, pop_power=pop_power)


# --- Blending helper -------------------------------------------------------------------------

def _zscore_positive(x: np.ndarray) -> np.ndarray:
    """Scale a non-negative score vector by its positive std (or max) for stable blending."""
    pos = x[x > 0]
    if len(pos) == 0:
        return np.zeros_like(x)
    scale = float(np.std(pos))
    if scale < 1e-12:
        scale = float(np.max(pos))
    return x / max(scale, 1e-12)


def _rank_scores(ids: np.ndarray, score_fn, observed_list: list[list[int]], k: int = 20) -> list[list[str]]:
    out = []
    for obs in observed_list:
        vals = score_fn(obs)
        idx = top_indices(vals, [o for o in obs if o < len(vals)], k)
        out.append(ids[idx].tolist())
    return out


# --- Main runner -----------------------------------------------------------------------------

def run(source: str, groups: int = 20_000, *, matrix_root: Path = DEFAULT_MATRIX_ROOT,
        run_dir: Path = DEFAULT_RUN_DIR, force: bool = False) -> dict:
    matrix, out, fit, val = prepare(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    report_path = out / "structure-loop-dev.json"
    if report_path.exists() and not force:
        return json.loads(report_path.read_text())

    t0 = monotonic()
    ids, baskets, support = fit
    counts = Counts(ids, baskets, support)
    vocab = vocabulary(matrix)
    fit_band = bands(dict(zip(ids.tolist(), support.tolist())))
    val_obs = [counts.observed(r["visible"]) for r in val]

    # 1. Select flat reference bar on the train validation fold (same candidates as review_baselines).
    # Note: Counts.methods() yields closures over loop-local variables, so consume via Counts.rank()
    # or single-element counts.methods([name]) rather than dict(counts.methods(...)).
    flat_names = ["conditional", "ease:10", "ease:50", "ease:200", "ease:1000", "knn:0.5", "knn:0.75"]
    val_flat_ranks = counts.rank(val, flat_names, k=20)
    val_flat_cv = tally(val, fit_band, val_flat_ranks)
    flat_bar_name = select(val_flat_cv, flat_names)["seen"]
    _, flat_bar_fn = next(counts.methods([flat_bar_name]))
    log(out, step="flat_bar", selected=flat_bar_name, sec=round(monotonic() - t0, 1))

    # Precompute flat bar scores on validation fold for fast blend sweeps
    val_flat_scores = [_zscore_positive(flat_bar_fn(obs)) for obs in val_obs]

    def pad_to_vocab(s: np.ndarray) -> np.ndarray:
        if len(s) == len(ids):
            return s
        full = np.zeros(len(ids), dtype=np.float64)
        full[:len(s)] = s
        return full

    val_flat_scores = [pad_to_vocab(s) for s in val_flat_scores]

    # 2. Build all structures
    structures: dict[str, dict] = {}
    scorers: dict[str, tuple[str, object]] = {}

    given_dag = load_given_dag(source, ids, vocab)
    if given_dag is not None:
        given_tree = project_dag_to_tree(given_dag)
        structures["given_dag"] = given_dag["stats"]
        structures["given_tree"] = given_tree["stats"]
        scorers["tree_given"] = ("hier", HierarchyScorer(len(ids), given_tree))
        scorers["graph_given_dag"] = ("hier", HierarchyScorer(len(ids), given_dag))
        # Save compact given tree & DAG for inspection
        write_json(out / "given-dag-stats.json", given_dag["stats"])
        write_json(out / "given-tree-stats.json", given_tree["stats"])
        log(out, step="given_loaded", covered=given_dag["stats"]["covered_tags"], sec=round(monotonic() - t0, 1))

    induced_tree = induce_cooc_tree(counts, dim=32, min_leaf=16, max_depth=10, seed=17)
    structures["induced_tree"] = induced_tree["stats"]
    scorers["tree_induced"] = ("hier", HierarchyScorer(len(ids), induced_tree))
    # Persist induced tree for inspection (compact: node_parents + tag_parents)
    write_json(out / "induced-tree.json", {
        "stats": induced_tree["stats"],
        "node_parents": induced_tree["node_parents"],
        "tag_parents": {ids[i]: ps[0] for i, ps in induced_tree["tag_parents"].items()},
    })
    log(out, step="induced_tree", nodes=induced_tree["stats"]["nodes"], sec=round(monotonic() - t0, 1))

    cooc_graph = CoocGraph(counts, top_m=100)
    structures["cooc_graph"] = {"fitted_tags": len(ids), "top_m": 100}
    scorers["graph_cooc"] = ("cooc", cooc_graph)
    log(out, step="cooc_graph", sec=round(monotonic() - t0, 1))

    # 3. Sweep hyperparameters on the train validation fold (both standalone and blended with flat_bar)
    all_val_rankings: dict[str, list[list[str]]] = {}
    family_candidates: dict[str, list[str]] = {}
    score_builders: dict[str, object] = {}

    for fam, (kind, obj) in scorers.items():
        standalone_names = []
        blend_names = []
        best_standalone_scores = None
        best_standalone_name = None

        if kind == "hier":
            grid = [(a, sp, pp) for a in (0.0, 0.3, 0.6) for sp in (0.5, 0.75, 1.0) for pp in (0.0, 0.25)]
            for a, sp, pp in grid:
                cname = f"{fam}:a={a},sp={sp},pp={pp}"
                standalone_names.append(cname)
                fn = (lambda obs, _o=obj, _a=a, _sp=sp, _pp=pp:
                      _o.score(obs, alpha=_a, size_power=_sp, support_power=_pp, support=support))
                score_builders[cname] = fn
                all_val_rankings[cname] = _rank_scores(ids, fn, val_obs, 20)
        else:
            val_hops = [obj.hop_vectors(obs, max_hops=3) for obs in val_obs]
            grid = [(a, h, pp) for a in (0.15, 0.35, 0.55) for h in (2, 3) for pp in (0.0, 0.25, 0.5)]
            for a, h, pp in grid:
                cname = f"{fam}:a={a},h={h},pp={pp}"
                standalone_names.append(cname)
                fn = (lambda obs, _o=obj, _a=a, _h=h, _pp=pp:
                      _o.score(obs, alpha=_a, hops=_h, pop_power=_pp))
                score_builders[cname] = fn
                ranks_c = []
                for obs, hv in zip(val_obs, val_hops, strict=True):
                    vals = obj.combine(hv, alpha=a, hops=h, pop_power=pp)
                    idx = top_indices(vals, obs, 20)
                    ranks_c.append(ids[idx].tolist())
                all_val_rankings[cname] = ranks_c

        family_candidates[fam] = standalone_names
        # Pick best standalone on seen validation recall to test blends with flat_bar
        cv_fam = tally(val, fit_band, {n: all_val_rankings[n] for n in standalone_names})
        best_standalone_name = select(cv_fam, standalone_names)["seen"]
        best_fn = score_builders[best_standalone_name]
        best_val_scores = [_zscore_positive(best_fn(obs)) for obs in val_obs]

        for w in (0.05, 0.15, 0.3, 0.6, 1.0):
            bname = f"{fam}+flat:w={w}"
            blend_names.append(bname)
            ranks_b = []
            for obs, sf, ss in zip(val_obs, val_flat_scores, best_val_scores, strict=True):
                vals = sf + w * ss
                idx = top_indices(vals, obs, 20)
                ranks_b.append(ids[idx].tolist())
            all_val_rankings[bname] = ranks_b
            score_builders[bname] = (
                lambda obs, _bf=best_fn, _w=w:
                pad_to_vocab(_zscore_positive(flat_bar_fn(obs))) + _w * _zscore_positive(_bf(obs))
            )
        family_candidates[f"{fam}+flat"] = blend_names
        log(out, step="swept", family=fam, best_standalone=best_standalone_name, sec=round(monotonic() - t0, 1))

    # 4. Select best per family & band on validation fold
    val_cv = tally(val, fit_band, all_val_rankings)
    selected_by_family = {fam: select(val_cv, cands) for fam, cands in family_candidates.items()}
    _pin(out / "structure-selected.json", {
        "flat_bar": flat_bar_name,
        "structures": structures,
        "families": selected_by_family,
    })
    write_json(out / "structure-validation.json", val_cv)

    # 5. Score selected configurations ONCE on frozen loop-dev
    loop_rows = _mask_metadata(matrix)
    loop_obs = [counts.observed(r["visible"]) for r in loop_rows]
    # Include flat_bar + selected seen/torso/tail winners from every family
    to_eval: list[str] = [flat_bar_name]
    for fam, sel in selected_by_family.items():
        for b in ("seen", "head", "torso", "tail"):
            if sel[b] not in to_eval:
                to_eval.append(sel[b])

    loop_rankings: dict[str, list[list[str]]] = {}
    for name in to_eval:
        if name == flat_bar_name:
            loop_rankings[name] = _rank_scores(ids, flat_bar_fn, loop_obs, 20)
        else:
            loop_rankings[name] = _rank_scores(ids, score_builders[name], loop_obs, 20)

    comparisons = [(n, flat_bar_name) for n in to_eval if n != flat_bar_name]
    result = loop_report(matrix, loop_rows, loop_rankings, examples=comparisons)
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    result["flat_bar"] = flat_bar_name
    result["structures"] = structures
    result["selected"] = selected_by_family
    result["idea_metrics"] = idea_metrics(source, loop_rows, loop_rankings, vocab, labels, k=10)
    write_json(report_path, result)
    log(out, step="done", source=source, sec=round(monotonic() - t0, 1))
    return result


def main() -> None:
    p = ArgumentParser(description="Track 2 Tree vs Graph structure evaluation")
    p.add_argument("source", choices=SOURCES)
    p.add_argument("--groups", type=int, default=20_000)
    p.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    res = run(a.source, a.groups, matrix_root=a.matrix_root, run_dir=a.run_dir, force=a.force)
    bar = res["flat_bar"]
    print(f"{a.source}/{a.groups} flat_bar={bar} seen@10={res['recall'][bar]['seen']['10']:.4f} "
          f"w@10={res['weighted_seen_recall@10'][bar]:.4f}")
    for fam, sel in res["selected"].items():
        s = sel["seen"]
        print(f"  {fam:22s} ({s}): seen@10={res['recall'][s]['seen']['10']:.4f} "
              f"w@10={res['weighted_seen_recall@10'][s]:.4f} "
              f"h={res['bands']['head'][s]} t={res['bands']['torso'][s]} tail={res['bands']['tail'][s]}")


if __name__ == "__main__":
    main()
