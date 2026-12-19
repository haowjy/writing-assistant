"""Track 2 hierarchy-shaped latent spaces: Lorentz hyperbolic, Box embeddings, and HiT.

All models are trained/selected strictly on the train fold (`review_protocol.prepare`) and
evaluated once on the frozen `loop-dev` protocol (`eval.py`), directly comparable to `review-v2`.
"""

from __future__ import annotations

from argparse import ArgumentParser
import fcntl
import json
import math
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from writing_assistant.priming.harness.shards import atomic
from writing_assistant.priming.tags.baseline import MIN_COUNT, top_indices
from writing_assistant.priming.tags.jepa import SOURCES, _mask, _pin
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import log, write_json
from writing_assistant.priming.tags.review_baselines import Counts
from writing_assistant.priming.tags.review_protocol import (
    bands,
    loop_report,
    prepare,
    select,
    tally,
    vocabulary,
)
from topics_structure import (
    DEFAULT_MATRIX_ROOT,
    DEFAULT_RUN_DIR,
    _zscore_positive,
    idea_metrics,
    load_given_dag,
)

BATCH = 512
NEGATIVES = 192
CHECK_EVERY = 5
PATIENCE = 3
SEED = 17

HIT_REPO = "Hierarchy-Transformers/HiT-MiniLM-L12-WordNetNoun"
HIT_REV = "b170cbfa5bb770f144c69f75f826ccbd6e0c7b53"


# --- Lorentz Hyperbolic Model ----------------------------------------------------------------

class LorentzSet(nn.Module):
    """Tags (and optional hierarchy internal nodes) on the Lorentz hyperboloid H^d (c=1).

    Each item i has a tangent vector u_i in R^d (clamped to ||u_i|| <= 6.0) mapped to
    x_i = (sqrt(1 + ||u_i||^2), u_i) in H^d. A visible tag set O maps to its Lorentzian
    centroid q = m / sqrt(-<m, m>_L), where m = sum_{o in O} x_o.
    Score(O, t) = -d_L(q, x_t) / tau + b_t.
    """

    def __init__(self, n_tags: int, dim: int = 32, n_internal: int = 0):
        super().__init__()
        self.n_tags = n_tags
        self.n_internal = n_internal
        self.dim = dim
        total = n_tags + n_internal
        self.tangent = nn.Embedding(total + 1, dim, padding_idx=0)
        nn.init.normal_(self.tangent.weight[1:], std=0.1)
        self.bias = nn.Parameter(torch.zeros(total + 1))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.5)))

    @staticmethod
    def _to_lorentz(u: torch.Tensor) -> torch.Tensor:
        norm = u.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = torch.clamp(6.0 / norm, max=1.0)
        u = u * scale
        x0 = torch.sqrt(1.0 + (u * u).sum(dim=-1, keepdim=True))
        return torch.cat((x0, u), dim=-1)

    def embed(self, idx: torch.Tensor) -> torch.Tensor:
        return self._to_lorentz(self.tangent(idx))

    @staticmethod
    def lorentz_dist(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # x, y: (..., d+1) -> (...)
        inner = -x[..., 0] * y[..., 0] + (x[..., 1:] * y[..., 1:]).sum(dim=-1)
        return torch.acosh(torch.clamp(-inner, min=1.0 + 1e-5))

    def query(self, visible: torch.Tensor) -> torch.Tensor:
        # visible: (B, L) 1-based tag indices, 0 = pad
        valid = (visible != 0).unsqueeze(-1).float()
        x = self.embed(visible) * valid
        m = x.sum(dim=1)  # (B, d+1)
        sq = (m[:, 0] * m[:, 0] - (m[:, 1:] * m[:, 1:]).sum(dim=-1)).clamp(min=1e-6)
        return m / torch.sqrt(sq).unsqueeze(-1)

    def score_all(self, visible: torch.Tensor, *, use_bias: bool = True) -> torch.Tensor:
        q = self.query(visible)  # (B, d+1)
        all_idx = torch.arange(1, self.n_tags + 1, device=visible.device)
        all_x = self.embed(all_idx)  # (N, d+1)
        # -<q, x>_L = q0 * x0 - q_s @ x_s^T
        neg_inner = q[:, :1] * all_x[:, :1].T - q[:, 1:] @ all_x[:, 1:].T
        dist = torch.acosh(torch.clamp(neg_inner, min=1.0 + 1e-5))
        tau = self.log_tau.exp().clamp(min=0.05, max=5.0)
        scores = -dist / tau
        if use_bias:
            scores = scores + self.bias[1:self.n_tags + 1].unsqueeze(0)
        return scores


# --- Box Embeddings Model --------------------------------------------------------------------

class BoxSet(nn.Module):
    """Axis-aligned softplus box embeddings for tags (and optional hierarchy internal nodes).

    Each item i is a box [c_i - delta_i, c_i + delta_i] where delta_i = softplus(w_i) + 1e-3.
    Conditional log-probability: log P(t | o) = log_vol(Box(o) ∩ Box(t)) - log_vol(Box(o)) <= 0.
    For a visible set O, score(O, t) = mean_{o in O} log P(t | o).
    """

    def __init__(self, n_tags: int, dim: int = 32, n_internal: int = 0, beta: float = 0.2):
        super().__init__()
        self.n_tags = n_tags
        self.n_internal = n_internal
        self.dim = dim
        self.beta = beta
        total = n_tags + n_internal
        self.center = nn.Embedding(total + 1, dim, padding_idx=0)
        self.width = nn.Embedding(total + 1, dim, padding_idx=0)
        nn.init.normal_(self.center.weight[1:], std=0.2)
        nn.init.constant_(self.width.weight[1:], -0.5)
        self.width.weight.data[0].zero_()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.offset = nn.Parameter(torch.tensor(2.0))

    def boxes(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        c = self.center(idx).clamp(-4.0, 4.0)
        d = (F.softplus(self.width(idx)) + 1e-3).clamp(max=3.0)
        return c - d, c + d

    def log_vol(self, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
        side = F.softplus((hi - lo) / self.beta) * self.beta
        return torch.log(side + 1e-6).sum(dim=-1)

    def log_cond_prob(self, lo_a: torch.Tensor, hi_a: torch.Tensor,
                      lo_b: torch.Tensor, hi_b: torch.Tensor) -> torch.Tensor:
        """log P(b | a) = log Vol(a ∩ b) - log Vol(a) <= 0."""
        inter_lo = torch.maximum(lo_a, lo_b)
        inter_hi = torch.minimum(hi_a, hi_b)
        return (self.log_vol(inter_lo, inter_hi) - self.log_vol(lo_a, hi_a)).clamp(max=0.0)

    def score_batch_from_obs(self, obs_list: list[list[int]], device: torch.device,
                             chunk_size: int = 4096) -> np.ndarray:
        """Compute (len(obs_list), n_tags) log P(t | query_box(O)) scores in chunks.

        For a visible set O, query_box(O) is the mean box (mean lo, mean hi) of the visible
        tags (exact single-tag box when |O| == 1), matching the centroid query of LorentzSet.
        """
        all_idx = torch.arange(1, self.n_tags + 1, device=device)
        all_lo, all_hi = self.boxes(all_idx)  # (N, D)
        out = np.zeros((len(obs_list), self.n_tags), dtype=np.float32)
        with torch.no_grad():
            q_lo_list, q_hi_list, valid_rows = [], [], []
            for row_i, obs in enumerate(obs_list):
                if not obs:
                    continue
                o_idx = torch.tensor([o + 1 for o in obs], dtype=torch.long, device=device)
                o_lo, o_hi = self.boxes(o_idx)
                q_lo_list.append(o_lo.mean(dim=0))
                q_hi_list.append(o_hi.mean(dim=0))
                valid_rows.append(row_i)
            if not valid_rows:
                return out
            Q_lo = torch.stack(q_lo_list, dim=0)  # (R, D)
            Q_hi = torch.stack(q_hi_list, dim=0)
            Q_vol = self.log_vol(Q_lo, Q_hi)  # (R,)
            row_bs = 64
            for r0 in range(0, len(valid_rows), row_bs):
                r1 = min(r0 + row_bs, len(valid_rows))
                ql = Q_lo[r0:r1].unsqueeze(1)  # (B, 1, D)
                qh = Q_hi[r0:r1].unsqueeze(1)
                qv = Q_vol[r0:r1].unsqueeze(1)  # (B, 1)
                acc = torch.empty((r1 - r0, self.n_tags), device=device)
                for c0 in range(0, self.n_tags, chunk_size):
                    c1 = min(c0 + chunk_size, self.n_tags)
                    inter_lo = torch.maximum(ql, all_lo[c0:c1].unsqueeze(0))
                    inter_hi = torch.minimum(qh, all_hi[c0:c1].unsqueeze(0))
                    acc[:, c0:c1] = (self.log_vol(inter_lo, inter_hi) - qv).clamp(max=0.0)
                out[valid_rows[r0:r1]] = acc.cpu().numpy()
        return out


# --- Hierarchy edge builder for joint training -----------------------------------------------

def _hierarchy_edges(source: str, ids: np.ndarray, n: int, vocab: dict) -> tuple[int, np.ndarray]:
    """Return (n_internal, edges_array[E, 2]) of 1-based (child, parent) pairs over fitted tags + internal nodes."""
    dag = load_given_dag(source, ids[:n], vocab)
    if dag is None:
        return 0, np.empty((0, 2), dtype=np.int64)
    nodes = sorted(set(dag["node_labels"]) | set(dag["node_parents"]) |
                   {p for ps in dag["tag_parents"].values() for p in ps} |
                   {p for ps in dag["node_parents"].values() for p in ps})
    node_id = {name: n + 1 + i for i, name in enumerate(nodes)}
    edges = []
    for t_idx, ps in dag["tag_parents"].items():
        if 0 <= t_idx < n:
            for p in ps:
                if p in node_id:
                    edges.append((t_idx + 1, node_id[p]))
    for child, ps in dag["node_parents"].items():
        if child in node_id:
            for p in ps:
                if p in node_id and p != child:
                    edges.append((node_id[child], node_id[p]))
    return len(nodes), np.array(edges, dtype=np.int64) if edges else np.empty((0, 2), dtype=np.int64)


# --- Training loops --------------------------------------------------------------------------

def _eval_lorentz(model: LorentzSet, ids: np.ndarray, rows: list[dict], index: dict[str, int],
                  device: torch.device, *, use_bias: bool = True, k: int = 20) -> tuple[list[list[str]], list[np.ndarray]]:
    model.eval()
    rankings = []
    raw_scores = []
    with torch.no_grad():
        for start in range(0, len(rows), 256):
            batch_rows = rows[start:start + 256]
            obs_lists = [[index[t] for t in r["visible"] if t in index] for r in batch_rows]
            max_len = max((len(o) for o in obs_lists), default=1)
            max_len = max(max_len, 1)
            vis = np.zeros((len(batch_rows), max_len), dtype=np.int64)
            for i, o in enumerate(obs_lists):
                if o:
                    vis[i, :len(o)] = [x + 1 for x in o]
            scores = model.score_all(torch.from_numpy(vis).to(device), use_bias=use_bias).cpu().numpy()
            for i, o in enumerate(obs_lists):
                if not o:
                    rankings.append([])
                    raw_scores.append(np.zeros(len(ids), dtype=np.float32))
                else:
                    s = scores[i]
                    raw_scores.append(s.copy())
                    idx = top_indices(s.copy(), o, k)
                    rankings.append(ids[idx].tolist())
    return rankings, raw_scores


def fit_lorentz(source: str, groups: int = 20_000, *, dim: int = 32, use_hier: bool = False,
                epochs: int = 60, device_str: str = "auto",
                matrix_root: Path = DEFAULT_MATRIX_ROOT, run_dir: Path = DEFAULT_RUN_DIR) -> Path:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    matrix, root, (ids, baskets, support), val = prepare(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    vocab = vocabulary(matrix)
    tag = f"lorentz-{'hier' if use_hier else 'cooc'}-{dim}"
    out = root / tag
    out.mkdir(parents=True, exist_ok=True)
    n = int(np.count_nonzero(support >= MIN_COUNT))
    n_internal, hier_edges = _hierarchy_edges(source, ids, n, vocab) if use_hier else (0, np.empty((0, 2), dtype=np.int64))
    if use_hier and len(hier_edges) == 0:
        raise ValueError(f"{source}: no given hierarchy edges for --hier")

    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(out / "config.json", {"model": "lorentz", "dim": dim, "use_hier": use_hier,
                                   "n_tags": n, "n_internal": n_internal, "n_edges": len(hier_edges),
                                   "epochs": epochs, "seed": SEED})
        fit_band = bands(dict(zip(ids.tolist(), support.tolist())))
        index = {t: i for i, t in enumerate(ids[:n].tolist())}
        kept = np.where(baskets <= n, baskets, 0)
        usable = kept[np.count_nonzero(kept, axis=1) >= 2]
        usable.sort(axis=1)
        works = np.ascontiguousarray(usable[:, ::-1])

        torch.manual_seed(SEED)
        model = LorentzSet(n, dim=dim, n_internal=n_internal).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.015)

        ckpt = out / "checkpoint.pt"
        val_path = out / "validation.json"
        best_path = out / "selected.pt"
        history = json.loads(val_path.read_text()) if val_path.exists() else {}
        start_epoch = 1
        if ckpt.exists():
            st = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            start_epoch = st["epoch"] + 1

        def best_epoch() -> int:
            return max(sorted(map(int, history)),
                       key=lambda ep: sum(history[str(ep)][b][str(ep)] for b in ("head", "torso", "tail")))

        if history and (max(map(int, history)) >= epochs or max(map(int, history)) - best_epoch() >= CHECK_EVERY * PATIENCE):
            return out

        cdf = np.cumsum(np.sqrt(support[:n]))
        panels = np.full(n + 1, -1, dtype=np.int64)
        hier_t = torch.from_numpy(hier_edges).to(device) if len(hier_edges) else None
        total_nodes = n + n_internal

        for epoch in range(start_epoch, epochs + 1):
            t0 = monotonic()
            model.train()
            rng = np.random.default_rng([SEED, epoch])
            loss_sum = 0.0
            hloss_sum = 0.0
            batches = 0
            for rows in np.array_split(rng.permutation(len(works)), max(1, (len(works) + BATCH - 1) // BATCH)):
                batch = works[rows]
                batch = batch[:, :np.count_nonzero(batch, axis=1).max()]
                visible, hidden = _mask(batch, rng)
                row, col = np.nonzero(hidden)
                positive = hidden[row, col]
                sampled = np.searchsorted(cdf, rng.random(NEGATIVES) * cdf[-1]) + 1
                negative, frequency = np.unique(sampled, return_counts=True)
                panels[negative] = np.arange(len(negative))
                overlap = panels[batch]
                ignore_row, ignore_col = np.nonzero(overlap >= 0)

                vis_t = torch.from_numpy(visible).to(device)
                pos_t = torch.from_numpy(positive).to(device)
                neg_t = torch.from_numpy(negative).to(device)
                freq_t = torch.from_numpy(frequency.astype(np.float32)).to(device)
                row_t = torch.from_numpy(row).to(device)

                q = model.query(vis_t)  # (B, d+1)
                tau = model.log_tau.exp().clamp(min=0.05, max=5.0)
                pos_x = model.embed(pos_t)
                pos_score = -model.lorentz_dist(q[row_t], pos_x) / tau + model.bias[pos_t]

                neg_x = model.embed(neg_t)  # (K, d+1)
                neg_inner = q[:, :1] * neg_x[:, :1].T - q[:, 1:] @ neg_x[:, 1:].T
                neg_dist = torch.acosh(torch.clamp(neg_inner, min=1.0 + 1e-5))
                neg_score = -neg_dist / tau + model.bias[neg_t].unsqueeze(0)
                neg_score[torch.from_numpy(ignore_row).to(device),
                          torch.from_numpy(overlap[ignore_row, ignore_col]).to(device)] = -1e4

                panels[negative] = -1
                loss = F.softplus(-pos_score).mean() + (F.softplus(neg_score) @ freq_t).mean() / NEGATIVES

                if hier_t is not None:
                    e_idx = torch.randint(0, len(hier_t), (min(512, len(hier_t)),), device=device)
                    ch = hier_t[e_idx, 0]
                    pa = hier_t[e_idx, 1]
                    neg_p = torch.randint(1, total_nodes + 1, (len(e_idx),), device=device)
                    cx, px, nx = model.embed(ch), model.embed(pa), model.embed(neg_p)
                    d_pos = model.lorentz_dist(cx, px)
                    d_neg = model.lorentz_dist(cx, nx)
                    cluster_loss = F.relu(d_pos - d_neg + 0.5).mean()
                    # Centripetal: parent x0 smaller (closer to origin) than child x0
                    centri_loss = F.relu(px[:, 0] - cx[:, 0] + 0.15).mean()
                    hloss = cluster_loss + 0.5 * centri_loss
                    loss = loss + 0.5 * hloss
                    hloss_sum += float(hloss.item())

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                loss_sum += float(loss.item())
                batches += 1

            tmp = ckpt.with_suffix(".tmp")
            torch.save({"epoch": epoch, "n": n, "n_internal": n_internal,
                        "model": model.state_dict(), "opt": opt.state_dict()}, tmp)
            tmp.replace(ckpt)
            log(out, epoch=epoch, loss=round(loss_sum / max(batches, 1), 4),
                hloss=round(hloss_sum / max(batches, 1), 4), sec=round(monotonic() - t0, 2))

            if epoch % CHECK_EVERY == 0:
                key = str(epoch)
                preds, _ = _eval_lorentz(model, ids[:n], val, index, device)
                history[key] = tally(val, fit_band, {key: preds})
                if best_epoch() == epoch:
                    btmp = best_path.with_suffix(".tmp")
                    torch.save({"epoch": epoch, "n": n, "n_internal": n_internal,
                                "model": model.state_dict()}, btmp)
                    btmp.replace(best_path)
                write_json(val_path, history)
                if epoch - best_epoch() >= CHECK_EVERY * PATIENCE:
                    break
    return out


def fit_box(source: str, groups: int = 20_000, *, dim: int = 32, use_hier: bool = False,
            epochs: int = 60, device_str: str = "auto",
            matrix_root: Path = DEFAULT_MATRIX_ROOT, run_dir: Path = DEFAULT_RUN_DIR) -> Path:
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    matrix, root, (ids, baskets, support), val = prepare(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    vocab = vocabulary(matrix)
    tag = f"box-{'hier' if use_hier else 'cooc'}-{dim}"
    out = root / tag
    out.mkdir(parents=True, exist_ok=True)
    n = int(np.count_nonzero(support >= MIN_COUNT))
    n_internal, hier_edges = _hierarchy_edges(source, ids, n, vocab) if use_hier else (0, np.empty((0, 2), dtype=np.int64))
    if use_hier and len(hier_edges) == 0:
        raise ValueError(f"{source}: no given hierarchy edges for --hier")

    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(out / "config.json", {"model": "box", "dim": dim, "use_hier": use_hier,
                                   "n_tags": n, "n_internal": n_internal, "n_edges": len(hier_edges),
                                   "epochs": epochs, "seed": SEED})
        fit_band = bands(dict(zip(ids.tolist(), support.tolist())))
        index = {t: i for i, t in enumerate(ids[:n].tolist())}
        val_obs = [[index[t] for t in r["visible"] if t in index] for r in val]
        kept = np.where(baskets <= n, baskets, 0)
        usable = kept[np.count_nonzero(kept, axis=1) >= 2]
        usable.sort(axis=1)
        works = np.ascontiguousarray(usable[:, ::-1])

        torch.manual_seed(SEED)
        model = BoxSet(n, dim=dim, n_internal=n_internal).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=0.015)

        ckpt = out / "checkpoint.pt"
        val_path = out / "validation.json"
        best_path = out / "selected.pt"
        history = json.loads(val_path.read_text()) if val_path.exists() else {}
        start_epoch = 1
        if ckpt.exists():
            st = torch.load(ckpt, map_location=device, weights_only=True)
            model.load_state_dict(st["model"])
            opt.load_state_dict(st["opt"])
            start_epoch = st["epoch"] + 1

        def best_epoch() -> int:
            return max(sorted(map(int, history)),
                       key=lambda ep: sum(history[str(ep)][b][str(ep)] for b in ("head", "torso", "tail")))

        if history and (max(map(int, history)) >= epochs or max(map(int, history)) - best_epoch() >= CHECK_EVERY * PATIENCE):
            return out

        cdf = np.cumsum(np.sqrt(support[:n]))
        hier_t = torch.from_numpy(hier_edges).to(device) if len(hier_edges) else None
        total_nodes = n + n_internal
        n_neg_per_pair = 16

        for epoch in range(start_epoch, epochs + 1):
            t0 = monotonic()
            model.train()
            rng = np.random.default_rng([SEED, epoch])
            loss_sum = 0.0
            hloss_sum = 0.0
            batches = 0
            for rows in np.array_split(rng.permutation(len(works)), max(1, (len(works) + BATCH - 1) // BATCH)):
                batch = works[rows]
                lengths = np.count_nonzero(batch, axis=1)
                # Sample 2 random pairs (o, t) per basket for fast O(B * n_neg * D) box training
                src_list, dst_list = [], []
                for bi in range(len(batch)):
                    L = lengths[bi]
                    if L < 2:
                        continue
                    for _ in range(2):
                        i1 = int(rng.integers(L))
                        i2 = int(rng.integers(L - 1))
                        if i2 >= i1:
                            i2 += 1
                        src_list.append(batch[bi, i1])
                        dst_list.append(batch[bi, i2])
                if not src_list:
                    continue
                src_t = torch.tensor(src_list, dtype=torch.long, device=device)
                dst_t = torch.tensor(dst_list, dtype=torch.long, device=device)
                neg_np = np.searchsorted(cdf, rng.random((len(src_list), n_neg_per_pair)) * cdf[-1]) + 1
                neg_t = torch.from_numpy(neg_np).to(device)

                o_lo, o_hi = model.boxes(src_t)
                t_lo, t_hi = model.boxes(dst_t)
                n_lo, n_hi = model.boxes(neg_t)

                pos_lp = model.log_cond_prob(o_lo, o_hi, t_lo, t_hi)
                neg_lp = model.log_cond_prob(o_lo.unsqueeze(1), o_hi.unsqueeze(1), n_lo, n_hi)
                sc = model.scale.clamp(0.1, 10.0)
                pos_logit = sc * pos_lp + model.offset
                neg_logit = sc * neg_lp + model.offset
                loss = F.softplus(-pos_logit).mean() + F.softplus(neg_logit).mean()

                if hier_t is not None:
                    e_idx = torch.randint(0, len(hier_t), (min(512, len(hier_t)),), device=device)
                    ch, pa = hier_t[e_idx, 0], hier_t[e_idx, 1]
                    neg_p = torch.randint(1, total_nodes + 1, (len(e_idx),), device=device)
                    c_lo, c_hi = model.boxes(ch)
                    p_lo, p_hi = model.boxes(pa)
                    np_lo, np_hi = model.boxes(neg_p)
                    # Child contained in parent: log P(parent | child) -> 0
                    contain_loss = (-model.log_cond_prob(c_lo, c_hi, p_lo, p_hi)).mean()
                    # Parent volume > child volume
                    vol_loss = F.relu(model.log_vol(c_lo, c_hi) - model.log_vol(p_lo, p_hi) + 0.5).mean()
                    # Negative non-containment
                    neg_c = F.relu(model.log_cond_prob(c_lo, c_hi, np_lo, np_hi) + 3.0).mean()
                    hloss = contain_loss + 0.5 * vol_loss + 0.5 * neg_c
                    loss = loss + 0.5 * hloss
                    hloss_sum += float(hloss.item())

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                loss_sum += float(loss.item())
                batches += 1

            tmp = ckpt.with_suffix(".tmp")
            torch.save({"epoch": epoch, "n": n, "n_internal": n_internal,
                        "model": model.state_dict(), "opt": opt.state_dict()}, tmp)
            tmp.replace(ckpt)
            log(out, epoch=epoch, loss=round(loss_sum / max(batches, 1), 4),
                hloss=round(hloss_sum / max(batches, 1), 4), sec=round(monotonic() - t0, 2))

            if epoch % CHECK_EVERY == 0:
                key = str(epoch)
                scores = model.score_batch_from_obs(val_obs, device)
                preds = [ids[top_indices(scores[i], o, 20)].tolist() if o else [] for i, o in enumerate(val_obs)]
                history[key] = tally(val, fit_band, {key: preds})
                if best_epoch() == epoch:
                    btmp = best_path.with_suffix(".tmp")
                    torch.save({"epoch": epoch, "n": n, "n_internal": n_internal,
                                "model": model.state_dict()}, btmp)
                    btmp.replace(best_path)
                write_json(val_path, history)
                if epoch - best_epoch() >= CHECK_EVERY * PATIENCE:
                    break
    return out


# --- HiT Zero-Shot Encoder on Tag Names ------------------------------------------------------

def _poincare_dist_matrix(q: np.ndarray, x: np.ndarray, c: float = 1.0 / 384.0) -> np.ndarray:
    """Poincaré ball distance with curvature c (ball radius 1/sqrt(c))."""
    s = math.sqrt(c)
    qu = q * s
    xu = x * s
    # Clamp strictly inside unit ball
    qn = np.linalg.norm(qu, axis=-1, keepdims=True)
    qu = np.where(qn >= 0.999, qu * (0.999 / np.maximum(qn, 1e-8)), qu)
    xn = np.linalg.norm(xu, axis=-1, keepdims=True)
    xu = np.where(xn >= 0.999, xu * (0.999 / np.maximum(xn, 1e-8)), xu)
    q2 = (qu * qu).sum(axis=-1, keepdims=True)  # (B, 1)
    x2 = (xu * xu).sum(axis=-1, keepdims=True).T  # (1, N)
    sq_diff = np.maximum(q2 + x2 - 2.0 * (qu @ xu.T), 0.0)
    denom = np.maximum((1.0 - q2) * (1.0 - x2), 1e-7)
    arg = 1.0 + 2.0 * sq_diff / denom
    return np.arccosh(np.maximum(arg, 1.0)) / s


def encode_hit(source: str, groups: int = 20_000, *, device_str: str = "auto",
               matrix_root: Path = DEFAULT_MATRIX_ROOT, run_dir: Path = DEFAULT_RUN_DIR) -> Path:
    """Encode all train + loop-dev tag names with pretrained HiT-MiniLM-L12-WordNetNoun."""
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    matrix, root, (ids, baskets, support), val = prepare(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    out = root / "hit"
    out.mkdir(parents=True, exist_ok=True)
    emb_path = out / "embeddings.npz"
    if emb_path.exists():
        return out

    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    train_vocab = vocabulary(matrix)
    all_ids = sorted(set(train_vocab) | set(labels))
    terms = [(labels[t]["term"] if t in labels else train_vocab[t]["term"]) for t in all_ids]

    tok = AutoTokenizer.from_pretrained(HIT_REPO, revision=HIT_REV)
    mod = AutoModel.from_pretrained(HIT_REPO, revision=HIT_REV).to(device).eval()

    vecs = []
    bs = 256
    with torch.no_grad():
        for i in range(0, len(terms), bs):
            enc = tok(terms[i:i + bs], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
            hidden = mod(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1.0)
            vecs.append(pooled.cpu().numpy().astype(np.float32))
    mat = np.concatenate(vecs, axis=0)
    with atomic(emb_path) as f:
        np.savez_compressed(f, ids=np.array(all_ids), embeddings=mat)
    _pin(out / "config.json", {"repo": HIT_REPO, "rev": HIT_REV, "count": len(all_ids), "dim": int(mat.shape[1])})
    log(out, step="encoded_hit", count=len(all_ids), device=str(device))
    return out


# --- Unified Latent Evaluation Report --------------------------------------------------------

def evaluate_all_latent(source: str, groups: int = 20_000, *, device_str: str = "auto",
                        matrix_root: Path = DEFAULT_MATRIX_ROOT, run_dir: Path = DEFAULT_RUN_DIR,
                        force: bool = False) -> dict:
    """Select latent models + blends on train validation fold and score ONCE on loop-dev."""
    device = torch.device("cuda" if (device_str == "auto" and torch.cuda.is_available()) else
                          ("cpu" if device_str == "auto" else device_str))
    matrix, out, (ids, baskets, support), val = prepare(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    report_path = out / "latent-loop-dev.json"
    if report_path.exists() and not force:
        return json.loads(report_path.read_text())

    counts = Counts(ids, baskets, support)
    vocab = vocabulary(matrix)
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    fit_band = bands(dict(zip(ids.tolist(), support.tolist())))
    val_obs = [counts.observed(r["visible"]) for r in val]
    loop_rows = _mask_metadata(matrix)
    loop_obs = [counts.observed(r["visible"]) for r in loop_rows]

    # Select flat reference bar on train validation fold
    flat_names = ["conditional", "ease:10", "ease:50", "ease:200", "ease:1000", "knn:0.5", "knn:0.75"]
    val_flat_cv = tally(val, fit_band, counts.rank(val, flat_names, k=20))
    flat_bar_name = select(val_flat_cv, flat_names)["seen"]
    _, flat_bar_fn = next(counts.methods([flat_bar_name]))

    def pad_to_vocab(s: np.ndarray) -> np.ndarray:
        if len(s) == len(ids):
            return s
        full = np.zeros(len(ids), dtype=np.float64)
        full[:len(s)] = s
        return full

    val_flat_scores = [pad_to_vocab(_zscore_positive(flat_bar_fn(obs))) for obs in val_obs]
    loop_flat_scores = [pad_to_vocab(_zscore_positive(flat_bar_fn(obs))) for obs in loop_obs]

    def _pad_n(s: np.ndarray) -> np.ndarray:
        if len(s) == len(ids):
            return s
        full = np.full(len(ids), float(np.min(s)) - 1.0 if len(s) else 0.0, dtype=np.float64)
        full[:len(s)] = s
        return full

    def _zscore_any(s: np.ndarray) -> np.ndarray:
        finite = s[np.isfinite(s)]
        if len(finite) == 0:
            return np.zeros_like(s)
        mu = float(np.mean(finite))
        sd = float(np.std(finite))
        out = (s - mu) / max(sd, 1e-8)
        return np.where(np.isfinite(out), out, 0.0)

    # Collect all available trained latent models + HiT
    loop_rankings: dict[str, list[list[str]]] = {
        flat_bar_name: [ids[top_indices(pad_to_vocab(flat_bar_fn(obs)), obs, 20)].tolist()
                        for obs in loop_obs]
    }
    selected_meta: dict[str, dict] = {"flat_bar": flat_bar_name}

    # 1. Lorentz models (cooc & hier)
    for mode in ("cooc", "hier"):
        cand_dirs = [out / f"lorentz-{mode}-{d}" for d in (32, 64) if (out / f"lorentz-{mode}-{d}/selected.pt").exists()]
        if not cand_dirs:
            continue
        val_preds = {}
        val_raws = {}
        models_loaded = {}
        for dpath in cand_dirs:
            st = torch.load(dpath / "selected.pt", map_location=device, weights_only=True)
            cfg = json.loads((dpath / "config.json").read_text())
            m = LorentzSet(st["n"], dim=cfg["dim"], n_internal=st["n_internal"]).to(device).eval()
            m.load_state_dict(st["model"])
            idx_map = {t: i for i, t in enumerate(ids[:st["n"]].tolist())}
            for bias_flag, btag in ((True, ""), (False, "-nobias")):
                cname = f"{dpath.name}{btag}"
                preds, raws = _eval_lorentz(m, ids[:st["n"]], val, idx_map, device, use_bias=bias_flag)
                val_preds[cname] = preds
                val_raws[cname] = raws
                models_loaded[cname] = (m, st["n"], idx_map, bias_flag)
        cv = tally(val, fit_band, val_preds)
        sel = select(cv, list(val_preds))
        selected_meta[f"lorentz-{mode}"] = sel
        best_seen = sel["seen"]
        # Evaluate selected standalone variants on loop-dev
        for cname in dict.fromkeys(sel.values()):
            m, n_m, idx_map, bflag = models_loaded[cname]
            lp, _ = _eval_lorentz(m, ids[:n_m], loop_rows, idx_map, device, use_bias=bflag)
            loop_rankings[cname] = lp
        # Also sweep blend of best_seen with flat_bar on validation fold
        blend_cands = {}
        for w in (0.05, 0.15, 0.3, 0.6):
            bname = f"lorentz-{mode}+flat:w={w}"
            branks = []
            for obs, sf, sl in zip(val_obs, val_flat_scores, val_raws[best_seen], strict=True):
                comb = sf + w * _zscore_any(_pad_n(sl))
                branks.append(ids[top_indices(comb, obs, 20)].tolist())
            blend_cands[bname] = branks
        b_sel = select(tally(val, fit_band, blend_cands), list(blend_cands))["seen"]
        best_w = float(b_sel.split("w=")[1])
        selected_meta[f"lorentz-{mode}+flat"] = {"base": best_seen, "selected": b_sel}
        m, n_m, idx_map, bflag = models_loaded[best_seen]
        _, loop_raws = _eval_lorentz(m, ids[:n_m], loop_rows, idx_map, device, use_bias=bflag)
        loop_rankings[b_sel] = [
            ids[top_indices(sf + best_w * _zscore_any(_pad_n(sl)), obs, 20)].tolist()
            for obs, sf, sl in zip(loop_obs, loop_flat_scores, loop_raws, strict=True)
        ]

    # 2. Box models (cooc & hier)
    for mode in ("cooc", "hier"):
        cand_dirs = [out / f"box-{mode}-{d}" for d in (32, 64) if (out / f"box-{mode}-{d}/selected.pt").exists()]
        if not cand_dirs:
            continue
        val_preds = {}
        val_raws = {}
        models_loaded = {}
        for dpath in cand_dirs:
            st = torch.load(dpath / "selected.pt", map_location=device, weights_only=True)
            cfg = json.loads((dpath / "config.json").read_text())
            m = BoxSet(st["n"], dim=cfg["dim"], n_internal=st["n_internal"]).to(device).eval()
            m.load_state_dict(st["model"])
            idx_map = {t: i for i, t in enumerate(ids[:st["n"]].tolist())}
            v_obs_m = [[idx_map[t] for t in r["visible"] if t in idx_map] for r in val]
            scores = m.score_batch_from_obs(v_obs_m, device)
            cname = dpath.name
            val_preds[cname] = [ids[top_indices(scores[i].copy(), o, 20)].tolist() if o else [] for i, o in enumerate(v_obs_m)]
            val_raws[cname] = [scores[i].copy() for i in range(len(val))]
            models_loaded[cname] = (m, st["n"], idx_map)
        cv = tally(val, fit_band, val_preds)
        sel = select(cv, list(val_preds))
        selected_meta[f"box-{mode}"] = sel
        best_seen = sel["seen"]
        for cname in dict.fromkeys(sel.values()):
            m, n_m, idx_map = models_loaded[cname]
            l_obs_m = [[idx_map[t] for t in r["visible"] if t in idx_map] for r in loop_rows]
            lscores = m.score_batch_from_obs(l_obs_m, device)
            loop_rankings[cname] = [ids[top_indices(lscores[i], o, 20)].tolist() if o else [] for i, o in enumerate(l_obs_m)]
        # Blend with flat_bar
        blend_cands = {}
        for w in (0.05, 0.15, 0.3, 0.6):
            bname = f"box-{mode}+flat:w={w}"
            branks = []
            for obs, sf, sl in zip(val_obs, val_flat_scores, val_raws[best_seen], strict=True):
                comb = sf + w * _zscore_any(_pad_n(sl))
                branks.append(ids[top_indices(comb, obs, 20)].tolist())
            blend_cands[bname] = branks
        b_sel = select(tally(val, fit_band, blend_cands), list(blend_cands))["seen"]
        best_w = float(b_sel.split("w=")[1])
        selected_meta[f"box-{mode}+flat"] = {"base": best_seen, "selected": b_sel}
        m, n_m, idx_map = models_loaded[best_seen]
        l_obs_m = [[idx_map[t] for t in r["visible"] if t in idx_map] for r in loop_rows]
        lscores = m.score_batch_from_obs(l_obs_m, device)
        loop_rankings[b_sel] = [
            ids[top_indices(sf + best_w * _zscore_any(_pad_n(lscores[i])), obs, 20)].tolist()
            for i, (obs, sf) in enumerate(zip(loop_obs, loop_flat_scores, strict=True))
        ]

    # 3. HiT zero-shot on tag names (also scores UNSEEN loop-dev tags!)
    hit_emb_path = out / "hit/embeddings.npz"
    if hit_emb_path.exists():
        data = np.load(hit_emb_path, allow_pickle=False)
        h_ids = data["ids"]
        h_emb = data["embeddings"]  # (M, 384)
        h_idx = {t: i for i, t in enumerate(h_ids.tolist())}
        # Candidate pool for train-seen validation: train fitted ids; for loop-dev: all loop-dev vocab (incl. unseen!)
        fit_h_idx = np.array([h_idx[t] for t in ids.tolist()], dtype=np.int32)
        fit_h_emb = h_emb[fit_h_idx]  # (V_fit, 384)
        all_dev_ids = np.array(sorted(labels))
        dev_h_idx = np.array([h_idx[t] for t in all_dev_ids.tolist()], dtype=np.int32)
        dev_h_emb = h_emb[dev_h_idx]
        dev_id_to_pos = {t: i for i, t in enumerate(all_dev_ids.tolist())}

        def _hit_scores(rows_list: list[dict], cand_emb: np.ndarray) -> np.ndarray:
            # Query = mean Poincaré vector of visible tags; score = -d_P(q, cand)
            q_list = []
            has_q = []
            for r in rows_list:
                v_idxs = [h_idx[t] for t in r["visible"] if t in h_idx]
                if v_idxs:
                    q_list.append(h_emb[v_idxs].mean(axis=0))
                    has_q.append(True)
                else:
                    q_list.append(np.zeros(h_emb.shape[1], dtype=np.float32))
                    has_q.append(False)
            Q = np.stack(q_list, axis=0)
            # Chunked Poincaré distance
            scores = np.zeros((len(rows_list), len(cand_emb)), dtype=np.float32)
            for start in range(0, len(rows_list), 256):
                end = min(start + 256, len(rows_list))
                scores[start:end] = -_poincare_dist_matrix(Q[start:end], cand_emb)
            return scores

        val_hit = _hit_scores(val, fit_h_emb)
        # Standalone HiT on loop-dev (over ALL dev_ids, including unseen tags!)
        loop_hit_all = _hit_scores(loop_rows, dev_h_emb)
        loop_rankings["hit-zeroshot"] = [
            all_dev_ids[top_indices(loop_hit_all[i],
                                    [dev_id_to_pos[t] for t in r["visible"] if t in dev_id_to_pos], 20)].tolist()
            for i, r in enumerate(loop_rows)
        ]
        # Blend HiT with flat_bar (select weight on validation fold over fitted vocab)
        blend_cands = {}
        for w in (0.05, 0.15, 0.3, 0.6):
            bname = f"hit+flat:w={w}"
            branks = []
            for i, (obs, sf) in enumerate(zip(val_obs, val_flat_scores, strict=True)):
                comb = sf + w * _zscore_any(val_hit[i])
                branks.append(ids[top_indices(comb, obs, 20)].tolist())
            blend_cands[bname] = branks
        b_sel = select(tally(val, fit_band, blend_cands), list(blend_cands))["seen"]
        best_w = float(b_sel.split("w=")[1])
        selected_meta["hit+flat"] = {"selected": b_sel}
        loop_hit_fit = _hit_scores(loop_rows, fit_h_emb)
        loop_rankings[b_sel] = [
            ids[top_indices(sf + best_w * _zscore_any(loop_hit_fit[i]), obs, 20)].tolist()
            for i, (obs, sf) in enumerate(zip(loop_obs, loop_flat_scores, strict=True))
        ]

    comparisons = [(n, flat_bar_name) for n in loop_rankings if n != flat_bar_name]
    result = loop_report(matrix, loop_rows, loop_rankings, examples=comparisons)
    result["selected"] = selected_meta
    result["idea_metrics"] = idea_metrics(source, loop_rows, loop_rankings, vocab, labels, k=10)
    write_json(report_path, result)
    return result


def main() -> None:
    p = ArgumentParser(description="Track 2 hierarchy-shaped latent models (Lorentz, Box, HiT)")
    sub = p.add_subparsers(dest="cmd", required=True)

    for name in ("lorentz", "box"):
        sp = sub.add_parser(name)
        sp.add_argument("source", choices=SOURCES)
        sp.add_argument("--groups", type=int, default=20_000)
        sp.add_argument("--dim", type=int, choices=(32, 64), default=32)
        sp.add_argument("--hier", action="store_true")
        sp.add_argument("--epochs", type=int, default=60)
        sp.add_argument("--device", default="auto")
        sp.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
        sp.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)

    hp = sub.add_parser("hit")
    hp.add_argument("source", choices=SOURCES)
    hp.add_argument("--groups", type=int, default=20_000)
    hp.add_argument("--device", default="auto")
    hp.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    hp.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)

    ep = sub.add_parser("eval")
    ep.add_argument("source", choices=SOURCES)
    ep.add_argument("--groups", type=int, default=20_000)
    ep.add_argument("--device", default="auto")
    ep.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    ep.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    ep.add_argument("--force", action="store_true")

    a = p.parse_args()
    if a.cmd == "lorentz":
        fit_lorentz(a.source, a.groups, dim=a.dim, use_hier=a.hier, epochs=a.epochs,
                    device_str=a.device, matrix_root=a.matrix_root, run_dir=a.run_dir)
    elif a.cmd == "box":
        fit_box(a.source, a.groups, dim=a.dim, use_hier=a.hier, epochs=a.epochs,
                device_str=a.device, matrix_root=a.matrix_root, run_dir=a.run_dir)
    elif a.cmd == "hit":
        encode_hit(a.source, a.groups, device_str=a.device, matrix_root=a.matrix_root, run_dir=a.run_dir)
    elif a.cmd == "eval":
        res = evaluate_all_latent(a.source, a.groups, device_str=a.device,
                                  matrix_root=a.matrix_root, run_dir=a.run_dir, force=a.force)
        bar = res["selected"]["flat_bar"]
        print(f"{a.source}/{a.groups} flat_bar={bar} seen@10={res['recall'][bar]['seen']['10']:.4f} "
              f"w@10={res['weighted_seen_recall@10'][bar]:.4f}")
        for k, v in res["recall"].items():
            if k == bar:
                continue
            print(f"  {k:28s}: seen@10={v['seen']['10']:.4f}  unseen@10={v['unseen']['10'] or 0:.4f}  "
                  f"w@10={res['weighted_seen_recall@10'][k]:.4f}  "
                  f"h={res['bands']['head'][k]} t={res['bands']['torso'][k]} tail={res['bands']['tail'][k]}")


if __name__ == "__main__":
    main()
