"""CPU-side CSLS hubness-suppressed steering and concept-bundle evolution for Track 2 JEPA."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .baskets import Baskets
from .jepa_metadata import validate_jepa_metadata, validate_stage0

_SQRT_2 = math.sqrt(2.0)


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, eps)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(norms, eps)


def _layer_norm(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * weight + bias


def _gelu(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    flat = arr.ravel()
    erf_vals = np.fromiter((math.erf(float(v) / _SQRT_2) for v in flat), dtype=np.float32, count=flat.size)
    return (0.5 * arr * (1.0 + erf_vals.reshape(arr.shape))).astype(np.float32, copy=False)


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=axis, keepdims=True)


def _run_sequential(x: np.ndarray, state_dict: Mapping[str, np.ndarray], prefix: str) -> np.ndarray:
    """Run a PyTorch nn.Sequential block stored in state_dict under `<prefix>.<idx>.*`.

    Supports Linear (2D weight + optional bias) and LayerNorm (1D weight + bias).
    When numeric indices skip an activation layer (e.g. Linear(0) -> LayerNorm(1) -> GELU(2) -> Linear(3)),
    applies exact GELU at the gap so both v2 and multi-layer v3 inductive projectors work without hardcoding.
    """
    full_prefix = f"{prefix}."
    indices: set[int] = set()
    for key in state_dict:
        if key.startswith(full_prefix):
            rest = key[len(full_prefix) :]
            head = rest.split(".", 1)[0]
            if head.isdigit():
                indices.add(int(head))
    if not indices:
        raise KeyError(f"No sequential layers found under prefix {prefix!r}")

    ordered = sorted(indices)
    out = x
    prev_idx: int | None = None
    for idx in ordered:
        if prev_idx is not None and idx - prev_idx > 1:
            out = _gelu(out)
        w = np.asarray(state_dict[f"{full_prefix}{idx}.weight"], dtype=np.float32)
        b_key = f"{full_prefix}{idx}.bias"
        b = np.asarray(state_dict[b_key], dtype=np.float32) if b_key in state_dict else None
        if w.ndim == 2:
            out = out @ w.T
            if b is not None:
                out = out + b
        elif w.ndim == 1:
            bias = b if b is not None else np.zeros_like(w)
            out = _layer_norm(out, w, bias)
        else:
            raise ValueError(f"Unsupported weight rank {w.ndim} for {full_prefix}{idx}.weight")
        prev_idx = idx
    return out


def _attention(query: np.ndarray, keys: np.ndarray, sd: Mapping[str, np.ndarray],
               prefix: str, heads: int) -> np.ndarray:
    d = query.shape[-1]
    weights = np.split(sd[f"{prefix}.in_proj_weight"], 3)
    biases = np.split(sd[f"{prefix}.in_proj_bias"], 3)
    q, k, v = [
        (x @ w.T + b).reshape(len(x), heads, d // heads).transpose(1, 0, 2)
        for x, w, b in zip((query, keys, keys), weights, biases)
    ]
    probs = _softmax((q @ k.transpose(0, 2, 1)) / math.sqrt(d // heads))
    context = (probs @ v).transpose(1, 0, 2).reshape(len(query), d)
    return context @ sd[f"{prefix}.out_proj.weight"].T + sd[f"{prefix}.out_proj.bias"]


def load_descriptions_json(path: Path) -> dict[str, str]:
    """Load tag descriptions from description-input-16384/tvtropes.json or a flat {tag: text} JSON."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("descriptions"), dict):
        return {str(k): str(v) for k, v in payload["descriptions"].items()}
    if isinstance(payload, dict):
        return {str(k): str(v) for k, v in payload.items() if isinstance(v, str)}
    raise ValueError(f"Unrecognized descriptions JSON schema in {path}")


def load_idea_panel_labels(labels_path: Path, design_path: Path | None = None) -> dict[str, str]:
    """Load idea-panel labels mapping tag_id -> label ('idea', 'not-idea', 'unclear')."""
    if design_path is None:
        candidate = labels_path.parent / "design.json"
        if candidate.is_file():
            design_path = candidate
    id_map = json.loads(design_path.read_text())["ids"] if design_path is not None else None
    labels: dict[str, str] = {}
    with labels_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw_id = row["id"]
            tag_id = id_map[raw_id] if id_map is not None else raw_id
            labels[tag_id] = row["label"]
    if id_map is not None and set(labels) != set(id_map.values()):
        raise ValueError("Incomplete idea-panel labels")
    if not set(labels.values()) <= {"idea", "not-idea", "unclear"}:
        raise ValueError("Invalid idea-panel labels")
    return labels


def load_description_vectors(
    vectors_path: Path,
    tag_to_idx_1based: Mapping[str, int],
    vocab_size: int,
    *,
    ids_path: Path | None = None,
    sample_npz_path: Path | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and align row-0-padded description vectors to 1-based catalog indices."""
    raw_vecs = np.load(vectors_path, mmap_mode="r")
    if raw_vecs.ndim != 2 or np.any(raw_vecs[0]):
        raise ValueError(f"Expected 2D vectors.npy with zero padding at row 0: {vectors_path}")
    n_items = int(raw_vecs.shape[0]) - 1
    desc_dim = int(raw_vecs.shape[1])

    if ids_path is None:
        cand = vectors_path.with_suffix(".ids.json")
        if not cand.is_file():
            cand = vectors_path.parent / "ids.json"
        if cand.is_file():
            ids_path = cand
    if ids_path is not None:
        vec_tag_ids = [str(x) for x in json.loads(ids_path.read_text(encoding="utf-8"))]
    elif sample_npz_path is not None and sample_npz_path.is_file():
        with np.load(sample_npz_path) as npz:
            vec_tag_ids = [str(x) for x in npz["ids"][:n_items]]
    else:
        raise FileNotFoundError(
            f"Need ids.json beside {vectors_path} or sample_npz_path to align description vectors"
        )

    if len(vec_tag_ids) != n_items or len(set(vec_tag_ids)) != n_items:
        raise ValueError(f"Expected {n_items} distinct tag IDs for {vectors_path}, got {len(vec_tag_ids)}")

    desc_matrix = np.zeros((vocab_size + 1, desc_dim), dtype=np.float32)
    desc_mask = np.zeros((vocab_size + 1,), dtype=np.float32)

    vectors = np.asarray(raw_vecs[1:], dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1)
    unit_vecs = vectors / np.maximum(norms[:, None], 1e-8)
    valid = norms > 1e-8

    rows = [tag_to_idx_1based[tag] for tag in vec_tag_ids]
    desc_matrix[rows] = unit_vecs
    desc_mask[rows] = valid
    return desc_matrix, desc_mask


@dataclass(frozen=True)
class CooccurrenceIndex:
    """Compact inverted index mapping catalog tag indices (0..V-1) to train work IDs."""

    n_works: int
    n_tags: int
    offsets: np.ndarray  # (V + 1,) int64
    work_ids: np.ndarray  # (nnz,) int32, sorted per tag

    @classmethod
    def from_baskets(
        cls,
        baskets: Baskets,
        basket_ids: Sequence[str],
        tag_to_index: Mapping[str, int],
    ) -> "CooccurrenceIndex":
        """Build inverted index from 1-based Baskets + basket_ids mapped into catalog 0..V-1."""
        n_works = len(baskets)
        n_tags = len(tag_to_index)
        # Map 1-based basket value -> 0-based catalog index (-1 if not in catalog)
        remap = np.full(len(basket_ids) + 1, -1, dtype=np.int32)
        for i, tag_id in enumerate(basket_ids, start=1):
            cat_i = tag_to_index.get(str(tag_id))
            if cat_i is not None:
                remap[i] = cat_i

        mapped_tags = remap[baskets.values]
        work_spans = np.repeat(np.arange(n_works, dtype=np.int32), baskets.lengths)
        keep = mapped_tags >= 0
        tags_kept = mapped_tags[keep]
        works_kept = work_spans[keep]

        # Sort by (tag, work) and deduplicate any repeated (tag, work) pairs
        order = np.lexsort((works_kept, tags_kept))
        tags_sorted = tags_kept[order]
        works_sorted = works_kept[order]
        if len(tags_sorted) > 1:
            unique_mask = np.ones(len(tags_sorted), dtype=bool)
            unique_mask[1:] = (tags_sorted[1:] != tags_sorted[:-1]) | (works_sorted[1:] != works_sorted[:-1])
            tags_sorted = tags_sorted[unique_mask]
            works_sorted = works_sorted[unique_mask]

        counts = np.bincount(tags_sorted, minlength=n_tags)
        offsets = np.zeros(n_tags + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        return cls(n_works=n_works, n_tags=n_tags, offsets=offsets, work_ids=works_sorted.astype(np.int32, copy=False))

    @classmethod
    def from_sample_npz(cls, sample_npz_path: Path, tag_to_index: Mapping[str, int]) -> "CooccurrenceIndex":
        with np.load(sample_npz_path) as npz:
            baskets = Baskets(npz["values"], npz["offsets"])
            ids = [str(x) for x in npz["ids"]]
        return cls.from_baskets(baskets, ids, tag_to_index)

    def pool_cooccurrence(self, pool_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (jaccard_rate_matrix, raw_count_matrix) of shape (M, M) for catalog pool_indices."""
        pool = np.asarray(pool_indices, dtype=np.int64)
        m = len(pool)
        if m == 0 or self.n_works == 0:
            zeros = np.zeros((m, m), dtype=np.float32)
            return zeros, zeros

        indicator = np.zeros((self.n_works, m), dtype=np.float32)
        tag_counts = np.zeros(m, dtype=np.float32)
        for col_i, tag_idx in enumerate(pool):
            start = int(self.offsets[tag_idx])
            end = int(self.offsets[tag_idx + 1])
            if end > start:
                w = self.work_ids[start:end]
                indicator[w, col_i] = 1.0
                tag_counts[col_i] = float(end - start)

        counts = indicator.T @ indicator  # (M, M) float32
        union = tag_counts[:, None] + tag_counts[None, :] - counts
        rate = np.where(union > 0.0, counts / np.maximum(union, 1.0), 0.0).astype(np.float32)
        np.fill_diagonal(rate, 1.0)
        return rate, counts


class JEPACatalog:
    """CPU-side Track 2 JEPA model and tag catalog for steering and bundle evolution."""

    def __init__(
        self,
        *,
        state_dict: Mapping[str, np.ndarray],
        tag_ids: Sequence[str],
        terms: Sequence[str],
        support: np.ndarray,
        desc_matrix: np.ndarray | None = None,
        desc_mask: np.ndarray | None = None,
        descriptions: Mapping[str, str] | None = None,
        not_idea_mask: np.ndarray | None = None,
        num_heads: int = 4,
        epoch: int | None = None,
    ) -> None:
        self.state_dict = {k: np.asarray(v, dtype=np.float32) for k, v in state_dict.items()}
        self.tag_ids = list(tag_ids)
        self.terms = list(terms)
        self.vocab_size = len(self.tag_ids)
        self.tag_to_index = {tag: i for i, tag in enumerate(self.tag_ids)}
        self.support = np.asarray(support, dtype=np.int64)
        self.descriptions = dict(descriptions) if descriptions is not None else {}
        self.not_idea_mask = (
            np.asarray(not_idea_mask, dtype=bool)
            if not_idea_mask is not None
            else np.zeros(self.vocab_size, dtype=bool)
        )
        self.num_heads = int(num_heads)
        self.epoch = epoch

        # Head = top ceil(1%) tags by train support (matches notebooks/track2_jepa.ipynb)
        head_cut = max(1, math.ceil(0.01 * self.vocab_size)) if self.vocab_size else 0
        rank_order = sorted(range(self.vocab_size), key=lambda i: (-int(self.support[i]), self.tag_ids[i]))
        self.head_mask = np.zeros(self.vocab_size, dtype=bool)
        if head_cut > 0:
            self.head_mask[rank_order[:head_cut]] = True

        self.raw_embeddings = self._compute_raw_tag_embeddings(desc_matrix, desc_mask)  # (V + 1, D)
        self.embed_dim = int(self.raw_embeddings.shape[1])
        self.tag_vecs = _l2_normalize(self.raw_embeddings[1:])  # (V, D)

    def _compute_raw_tag_embeddings(
        self,
        desc_matrix: np.ndarray | None,
        desc_mask: np.ndarray | None,
    ) -> np.ndarray:
        sd = self.state_dict
        if any(k.startswith("tag_emb.desc_proj.") for k in sd):
            if desc_matrix is None or desc_mask is None:
                raise ValueError("This checkpoint requires aligned description vectors and mask")
            projected = _run_sequential(desc_matrix, sd, "tag_emb.desc_proj")
            out = projected * desc_mask.reshape(-1, 1) * sd.get("tag_emb.desc_scale", 1.0)
        else:
            out = None

        if "tag_emb.id_emb.weight" in sd:
            ids = sd["tag_emb.id_emb.weight"]
            out = ids.copy() if out is None else out + ids
        elif "tag_emb.id_residual.weight" in sd and out is not None:
            out += sd["tag_emb.residual_scale"] * sd["tag_emb.id_residual.weight"]
        if out is None or out.shape[0] != self.vocab_size + 1:
            raise ValueError("Expected one tag embedding per train tag plus padding")
        out[0] = 0.0
        return out

    def encode_context(self, visible_tags: Sequence[str | int], *, normalize: bool = True) -> np.ndarray:
        """Compute exact JEPA query vector q = predictor(context_encoder(visible_tags))."""
        idxs_1based: list[int] = []
        for item in visible_tags:
            if isinstance(item, (int, np.integer)):
                cat_i = int(item)
                if 0 <= cat_i < self.vocab_size:
                    idxs_1based.append(cat_i + 1)
            else:
                cat_i_opt = self.tag_to_index.get(str(item))
                if cat_i_opt is not None:
                    idxs_1based.append(cat_i_opt + 1)

        # Drop padding before attention. v3 unmasks a single zero key for empty inputs.
        x = self.raw_embeddings[idxs_1based or [0]]
        sd = self.state_dict
        heads = self.num_heads
        if self.embed_dim % heads:
            raise ValueError(f"embed_dim={self.embed_dim} is not divisible by num_heads={heads}")

        layer = 0
        while f"context_encoder.blocks.{layer}.norm1.weight" in sd:
            block = f"context_encoder.blocks.{layer}"
            y = _layer_norm(x, sd[f"{block}.norm1.weight"], sd[f"{block}.norm1.bias"])
            x = x + _attention(y, y, sd, f"{block}.self_attn", heads)
            y = _layer_norm(x, sd[f"{block}.norm2.weight"], sd[f"{block}.norm2.bias"])
            y = _gelu(y @ sd[f"{block}.linear1.weight"].T + sd[f"{block}.linear1.bias"])
            x = x + (y @ sd[f"{block}.linear2.weight"].T + sd[f"{block}.linear2.bias"])
            layer += 1

        seed_q = sd["context_encoder.seed_query"].reshape(1, self.embed_dim)
        if idxs_1based or "tag_emb.id_residual.weight" in sd:
            attn_out = _attention(seed_q, x, sd, "context_encoder.attn", heads)
        else:
            # v2 SDPA returns zero before the output projection, not after it.
            attn_out = sd["context_encoder.attn.out_proj.bias"]

        h = _layer_norm(
            seed_q + attn_out,
            sd["context_encoder.norm1.weight"],
            sd["context_encoder.norm1.bias"],
        ).reshape(self.embed_dim)

        mean_pool = x.mean(axis=0) if idxs_1based else 0.0
        ffn_out = _run_sequential(h, sd, "context_encoder.ffn")
        h = _layer_norm(
            h + mean_pool + ffn_out,
            sd["context_encoder.norm2.weight"],
            sd["context_encoder.norm2.bias"],
        )

        pred_delta = _run_sequential(h, sd, "predictor.net")
        raw_q = (h + pred_delta).astype(np.float32, copy=False)
        return _l2_normalize(raw_q) if normalize else raw_q

    def tag_vector(self, tag: str | int) -> np.ndarray:
        idx = int(tag) if isinstance(tag, (int, np.integer)) else self.tag_to_index[str(tag)]
        return self.tag_vecs[idx]

    def build_exclude_mask(
        self,
        *,
        visible_tags: Sequence[str | int] = (),
        exclude_head: bool = False,
        exclude_not_idea: bool = False,
    ) -> np.ndarray:
        mask = np.zeros(self.vocab_size, dtype=bool)
        if exclude_head:
            mask |= self.head_mask
        if exclude_not_idea:
            mask |= self.not_idea_mask
        for item in visible_tags:
            if isinstance(item, (int, np.integer)):
                i = int(item)
                if 0 <= i < self.vocab_size:
                    mask[i] = True
            else:
                i_opt = self.tag_to_index.get(str(item))
                if i_opt is not None:
                    mask[i_opt] = True
        return mask


def load_jepa_checkpoint(
    checkpoint_path: Path,
    train_vocab_path: Path,
    *,
    vectors_path: Path | None = None,
    ids_path: Path | None = None,
    sample_npz_path: Path | None = None,
    descriptions_path: Path | None = None,
    idea_panel_labels_path: Path | None = None,
    idea_panel_design_path: Path | None = None,
    num_heads: int | None = None,
) -> JEPACatalog:
    """Load a PyTorch Track 2 JEPA checkpoint and catalog metadata for CPU inference."""
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to load .pt checkpoints. Run with a torch-enabled Python "
            "(e.g. `uv sync --extra train`)."
        ) from exc

    meta = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = {k: v.float().numpy() for k, v in meta["model"].items()
                  if not k.startswith("target_tag_emb.")}

    train_vocab = json.loads(train_vocab_path.read_text(encoding="utf-8"))
    metadata = meta.get("inference_metadata")
    prefix = ""
    desc_matrix = desc_mask = None
    if metadata is not None:
        if vectors_path is None:
            raise ValueError("Inductive JEPA requires Stage 0 vectors")
        sidecar = vectors_path.with_suffix(".ids.json")
        if ids_path is None:
            ids_path = sidecar if sidecar.is_file() else vectors_path.parent / "ids.json"
        ranked_tags = json.loads(ids_path.read_text())
        resolved_heads = validate_jepa_metadata(metadata, state_dict, ranked_tags, train_vocab)
        if num_heads is not None and num_heads != resolved_heads:
            raise ValueError("num_heads conflicts with JEPA architecture")
        prefix = metadata["source_mapping"]["tvtropes"]
        ids = json.loads(sidecar.read_text()) if sidecar != ids_path and sidecar.is_file() else ranked_tags
        desc_matrix = np.load(vectors_path, mmap_mode="r")
        validate_stage0(metadata, ranked_tags, ids, desc_matrix)
        desc_mask = (np.linalg.norm(desc_matrix, axis=1) > 1e-8).astype(np.float32)
    else:
        # Frozen v2 orders the full catalog by support and aligns sparse description IDs.
        if "tag_emb.id_emb.weight" not in state_dict:
            raise ValueError("Inductive JEPA checkpoint missing inference_metadata")
        cfg = meta.get("config") or {}
        resolved_heads = int(num_heads if num_heads is not None else cfg.get("NUM_HEADS", 4))
        ranked_tags = sorted(train_vocab, key=lambda tag: (-int(train_vocab[tag]["train_support"]), tag))
        if vectors_path is not None:
            desc_matrix, desc_mask = load_description_vectors(
                vectors_path,
                {tag: i + 1 for i, tag in enumerate(ranked_tags)},
                len(ranked_tags),
                ids_path=ids_path,
                sample_npz_path=sample_npz_path,
            )

    terms = [str(train_vocab[t].get("term", t)) for t in ranked_tags]
    support = np.array([int(train_vocab[t]["train_support"]) for t in ranked_tags], dtype=np.int64)
    descriptions: dict[str, str] | None = None
    if descriptions_path is not None:
        descriptions = load_descriptions_json(descriptions_path)

    not_idea_mask = np.zeros(len(ranked_tags), dtype=bool)
    if idea_panel_labels_path is not None:
        panel_labels = load_idea_panel_labels(idea_panel_labels_path, design_path=idea_panel_design_path)
        excluded = {prefix + tag for tag, label in panel_labels.items() if label == "not-idea"}
        if metadata is not None and (missing := excluded - train_vocab.keys()):
            raise ValueError(f"Unmapped not-idea panel tags: {sorted(missing)}")
        not_idea_mask = np.array([tag in excluded for tag in ranked_tags], dtype=bool)

    epoch = int(meta["epoch"]) if "epoch" in meta and meta["epoch"] is not None else None

    return JEPACatalog(
        state_dict=state_dict,
        tag_ids=ranked_tags,
        terms=terms,
        support=support,
        desc_matrix=desc_matrix,
        desc_mask=desc_mask,
        descriptions=descriptions,
        not_idea_mask=not_idea_mask,
        num_heads=resolved_heads,
        epoch=epoch,
    )


def compute_csls_neighborhood_means(
    tag_vecs: np.ndarray,
    k: int = 10,
    chunk_size: int = 2048,
    *,
    reference_vecs: np.ndarray | None = None,
) -> np.ndarray:
    """Mean top-k cosine to other tags, or to a separate set of reference queries."""
    z = _l2_normalize(tag_vecs)
    n = len(z)
    refs = z if reference_vecs is None else _l2_normalize(reference_vecs)
    valid = np.any(refs, axis=1)
    eff_k = min(max(1, int(k)), int(valid.sum()) - int(reference_vecs is None))
    if eff_k <= 0:
        return np.zeros(n, dtype=np.float32)
    step = max(1, int(chunk_size))
    r_k = np.empty(n, dtype=np.float32)
    refs_t = np.ascontiguousarray(refs.T)
    for start in range(0, n, step):
        end = min(start + step, n)
        sims = z[start:end] @ refs_t
        sims[:, ~valid] = -np.inf
        if reference_vecs is None:
            sims[np.arange(end - start), np.arange(start, end)] = -np.inf
        sims.partition(-eff_k, axis=1)
        r_k[start:end] = sims[:, -eff_k:].mean(axis=1)
    return r_k


def score_candidates(
    query_vec: np.ndarray,
    tag_vecs: np.ndarray,
    *,
    mode: str = "csls",
    r_k_tags: np.ndarray | None = None,
    k: int = 10,
    support: np.ndarray | None = None,
    support_penalty: float = 0.0,
    exclude_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Score catalog tags against query_vec using raw_cosine, csls, or csls_inv_support."""
    q = _l2_normalize(query_vec)
    z = _l2_normalize(tag_vecs)
    cos = (z @ q).astype(np.float32, copy=False)

    # Exclusions filter results, not the reference catalog for r_k(q).
    valid = np.any(z, axis=1)
    if mode == "raw_cosine":
        scores = cos
    elif mode in ("csls", "csls_inv_support"):
        if r_k_tags is None:
            r_k_tags = compute_csls_neighborhood_means(z, k=k)
        else:
            r_k_tags = np.asarray(r_k_tags, dtype=np.float32)
        eff_k = min(max(1, int(k)), int(valid.sum()))
        r_k_q = float(np.partition(cos[valid], -eff_k)[-eff_k:].mean()) if eff_k > 0 else 0.0
        scores = (2.0 * cos - r_k_q - r_k_tags).astype(np.float32, copy=False)
        if mode == "csls_inv_support":
            if support is None:
                raise ValueError("support array is required for mode='csls_inv_support'")
            pen = float(support_penalty)
            if pen != 0.0:
                log_sup = np.log1p(np.maximum(np.asarray(support, dtype=np.float32), 0.0))
                scores = (scores - pen * log_sup).astype(np.float32, copy=False)
    else:
        raise ValueError(f"Unsupported scoring mode: {mode!r}")

    scores[~valid] = -np.inf
    if exclude_mask is not None:
        scores[np.asarray(exclude_mask, dtype=bool)] = -np.inf
    return scores


def rank_candidates(scores: np.ndarray, top_k: int = 10) -> list[int]:
    """Return up to top_k finite-scored candidate indices sorted by (-score, index)."""
    s = np.asarray(scores, dtype=np.float32)
    finite = np.isfinite(s)
    valid_count = int(finite.sum())
    s = np.where(finite, s, -np.inf)
    n = min(int(top_k), valid_count)
    if n <= 0:
        return []
    cutoff = float(np.partition(s, -n)[-n])
    above = np.flatnonzero(s > cutoff)
    ties = np.flatnonzero(s == cutoff)[: n - len(above)]
    chosen = np.concatenate((above, ties))
    return sorted((int(i) for i in chosen), key=lambda i: (-float(s[i]), i))


def slerp(u: np.ndarray, v: np.ndarray, alpha: float) -> np.ndarray:
    """Spherical linear interpolation between unit vectors u and v at alpha in [0, 1]."""
    u0 = _l2_normalize(u).astype(np.float64)
    v0 = _l2_normalize(v).astype(np.float64)
    a = float(alpha)
    dot = float(np.clip(np.dot(u0, v0), -1.0, 1.0))

    if 1.0 - dot < 1e-6:
        out = (1.0 - a) * u0 + a * v0
        return _l2_normalize(out)

    if 1.0 + dot < 1e-6:
        # Antiparallel: pick deterministic orthogonal unit vector along least-aligned coordinate axis
        basis_idx = int(np.argmin(np.abs(u0)))
        orth = np.zeros_like(u0)
        orth[basis_idx] = 1.0
        orth = orth - np.dot(orth, u0) * u0
        orth = orth / max(float(np.linalg.norm(orth)), 1e-12)
        theta = a * math.pi
        out = math.cos(theta) * u0 + math.sin(theta) * orth
        return _l2_normalize(out)

    omega = math.acos(dot)
    sin_omega = math.sin(omega)
    out = (math.sin((1.0 - a) * omega) * u0 + math.sin(a * omega) * v0) / sin_omega
    return _l2_normalize(out)


def _unpack_weighted(item: tuple[float, np.ndarray] | np.ndarray) -> tuple[float, np.ndarray]:
    if isinstance(item, tuple) and len(item) == 2:
        return float(item[0]), np.asarray(item[1], dtype=np.float32)
    return 1.0, np.asarray(item, dtype=np.float32)


def concept_arithmetic(
    q: np.ndarray,
    add_vecs: Sequence[tuple[float, np.ndarray] | np.ndarray] = (),
    sub_vecs: Sequence[tuple[float, np.ndarray] | np.ndarray] = (),
) -> np.ndarray:
    """Weighted vector arithmetic in unit-sphere concept space: normalize(q + sum w*v - sum w*u)."""
    out = _l2_normalize(q).astype(np.float64)
    for item in add_vecs:
        weight, vec = _unpack_weighted(item)
        out = out + weight * _l2_normalize(vec).astype(np.float64)
    for item in sub_vecs:
        weight, vec = _unpack_weighted(item)
        out = out - weight * _l2_normalize(vec).astype(np.float64)
    return _l2_normalize(out)


def orthonormal_tangent_basis(
    q: np.ndarray,
    n_dirs: int,
    *,
    seed: int = 17,
    remote_vecs: np.ndarray | None = None,
) -> np.ndarray:
    """Construct n_dirs mutually orthonormal tangent vectors orthogonal to unit vector q."""
    q0 = _l2_normalize(q).astype(np.float64)
    d = q0.shape[0]
    if n_dirs < 0 or n_dirs >= d:
        raise ValueError(f"n_dirs must be in [0, {d - 1}], got {n_dirs}")
    if n_dirs == 0:
        return np.zeros((0, d), dtype=np.float32)

    rng = np.random.default_rng(seed)
    candidates: list[np.ndarray] = []
    if remote_vecs is not None:
        rv = np.asarray(remote_vecs, dtype=np.float64)
        if rv.ndim != 2 or rv.shape[1] != d:
            raise ValueError(f"remote_vecs must have shape (M, {d}), got {rv.shape}")
        for row in rv:
            candidates.append(row)

    basis: list[np.ndarray] = []
    cand_idx = 0
    while len(basis) < n_dirs:
        if cand_idx < len(candidates):
            v = candidates[cand_idx].copy()
            cand_idx += 1
        else:
            v = rng.standard_normal(d)
        # Modified Gram-Schmidt twice for numerical orthogonality (< 1e-7 in float32)
        for _ in range(2):
            v = v - np.dot(v, q0) * q0
            for b in basis:
                v = v - np.dot(v, b) * b
        norm = float(np.linalg.norm(v))
        if norm > 1e-8:
            basis.append(v / norm)
    return np.asarray(basis, dtype=np.float32)


def orthogonal_tangent_spread(
    q: np.ndarray,
    n_dirs: int,
    alpha: float,
    *,
    seed: int = 17,
    remote_vecs: np.ndarray | None = None,
) -> np.ndarray:
    """Move from unit vector q along n_dirs orthonormal tangent directions via geodesic step.

    theta = alpha * (pi / 2), so alpha=0 returns q and alpha=1 steps 90 degrees onto the tangent vector.
    """
    q0 = _l2_normalize(q).astype(np.float64)
    basis = orthonormal_tangent_basis(q0, n_dirs, seed=seed, remote_vecs=remote_vecs).astype(np.float64)
    theta = float(alpha) * (math.pi / 2.0)
    shifted = math.cos(theta) * q0[None, :] + math.sin(theta) * basis
    return _l2_normalize(shifted)


def evolve_concept_bundles(
    query_vec: np.ndarray,
    tag_vecs: np.ndarray,
    r_k_tags: np.ndarray | None = None,
    *,
    cooc_index: CooccurrenceIndex | None = None,
    support: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    tag_ids: Sequence[str] | None = None,
    terms: Sequence[str] | None = None,
    descriptions: Mapping[str, str] | None = None,
    n_bundles: int = 6,
    bundle_size: int = 4,
    pool_size: int = 384,
    csls_k: int = 10,
    support_penalty: float = 0.0,
    cooc_weight: float = 1.5,
    hub_weight: float = 0.5,
    overlap_weight: float = 0.6,
    query_weight: float = 0.55,
    n_generations: int = 40,
    pop_size: int = 48,
    seed: int = 17,
) -> list[dict[str, Any]]:
    """CPU-side evolutionary search for coherent, low-co-occurrence, low-hubness concept bundles.

    Optimizes:
        jepa_coherence - cooc_weight * mean_raw_cooccurrence_rate
                       - hub_weight * mean_r_k
                       - overlap_weight * inter_bundle_similarity
    """
    if bundle_size < 2:
        raise ValueError(f"bundle_size must be >= 2, got {bundle_size}")
    if n_bundles < 1:
        return []

    q = _l2_normalize(query_vec)
    z = _l2_normalize(tag_vecs)
    n_vocab = z.shape[0]
    if r_k_tags is None:
        r_k = compute_csls_neighborhood_means(z, k=csls_k)
    else:
        r_k = np.asarray(r_k_tags, dtype=np.float32)

    score_mode = "csls_inv_support" if (support is not None and support_penalty > 0.0) else "csls"

    # Build a diverse candidate pool from the seed query + orthogonal tangent shifts
    base_scores = score_candidates(
        q,
        z,
        mode=score_mode,
        r_k_tags=r_k,
        k=csls_k,
        support=support,
        support_penalty=support_penalty,
        exclude_mask=exclude_mask,
    )
    available = int(np.isfinite(base_scores).sum())
    if available < bundle_size:
        raise ValueError(f"Not enough available candidates ({available}) for bundle_size={bundle_size}")

    eff_pool = min(int(pool_size), available)
    if math.comb(eff_pool, bundle_size) < n_bundles:
        raise ValueError(f"Cannot form {n_bundles} distinct bundles of {bundle_size} from {eff_pool} tags")
    if pop_size < 1:
        raise ValueError("pop_size must be positive")
    seed_take = min(eff_pool, max(bundle_size * 4, eff_pool // 2))
    pool_list: list[int] = rank_candidates(base_scores, top_k=seed_take)
    seen_pool = set(pool_list)

    if len(pool_list) < eff_pool and z.shape[1] > 2:
        n_shifts = min(max(4, n_bundles), z.shape[1] - 1)
        shifts = orthogonal_tangent_spread(q, n_shifts, alpha=0.45, seed=seed)
        per_shift = max(bundle_size * 2, (eff_pool - len(pool_list)) // n_shifts + 8)
        for s_vec in shifts:
            s_scores = score_candidates(
                s_vec,
                z,
                mode=score_mode,
                r_k_tags=r_k,
                k=csls_k,
                support=support,
                support_penalty=support_penalty,
                exclude_mask=exclude_mask,
            )
            for idx in rank_candidates(s_scores, top_k=per_shift):
                if idx not in seen_pool:
                    seen_pool.add(idx)
                    pool_list.append(idx)
                    if len(pool_list) >= eff_pool:
                        break
            if len(pool_list) >= eff_pool:
                break

    # Fill any remainder from base_scores
    if len(pool_list) < eff_pool:
        for idx in rank_candidates(base_scores, top_k=eff_pool):
            if idx not in seen_pool:
                seen_pool.add(idx)
                pool_list.append(idx)
                if len(pool_list) >= eff_pool:
                    break

    pool_idx = np.asarray(pool_list, dtype=np.int64)
    m = len(pool_idx)
    z_pool = z[pool_idx]  # (M, D)
    sim_pool = (z_pool @ z_pool.T).astype(np.float32)
    q_sim_pool = (z_pool @ q).astype(np.float32)
    r_k_pool = r_k[pool_idx].astype(np.float32)

    if cooc_index is not None:
        cooc_rate_pool, cooc_count_pool = cooc_index.pool_cooccurrence(pool_idx)
    else:
        cooc_rate_pool = np.zeros((m, m), dtype=np.float32)
        cooc_count_pool = np.zeros((m, m), dtype=np.float32)

    pair_i, pair_j = np.triu_indices(bundle_size, k=1)
    n_pairs = len(pair_i)
    rng = np.random.default_rng(seed)

    # Pre-rank pool tags by individual desirability for guided mutation
    indiv_score = query_weight * q_sim_pool - hub_weight * r_k_pool

    selected_bundles_local: list[np.ndarray] = []
    selected_centroids: list[np.ndarray] = []
    used_mask = np.zeros(m, dtype=np.float32)
    selected_fitness: list[float] = []

    def _eval_population(
        pop: np.ndarray,
        archive_centroids: np.ndarray | None,
        used_mask: np.ndarray,
    ) -> np.ndarray:
        # pop: (P, B) int64 indices into pool
        q_align = q_sim_pool[pop].mean(axis=1)
        intra_sim = sim_pool[pop[:, pair_i], pop[:, pair_j]].mean(axis=1)
        coherence = query_weight * q_align + (1.0 - query_weight) * intra_sim
        mean_cooc = cooc_rate_pool[pop[:, pair_i], pop[:, pair_j]].mean(axis=1)
        mean_rk = r_k_pool[pop].mean(axis=1)

        if archive_centroids is not None and len(archive_centroids) > 0:
            centroids = _l2_normalize(z_pool[pop].mean(axis=1))  # (P, D)
            max_cos = (centroids @ archive_centroids.T).max(axis=1)
            reuse_frac = used_mask[pop].mean(axis=1)
            inter_pen = max_cos + 0.5 * reuse_frac
        else:
            inter_pen = np.zeros(len(pop), dtype=np.float32)

        fitness = coherence - cooc_weight * mean_cooc - hub_weight * mean_rk - overlap_weight * inter_pen
        if selected_bundles_local:
            canonical = np.sort(pop, axis=1)
            for previous in selected_bundles_local:
                fitness[np.all(canonical == previous, axis=1)] = -np.inf
        return fitness.astype(np.float32)

    all_local = np.arange(m, dtype=np.int64)
    n_elites = max(1, pop_size // 4)
    for _ in range(n_bundles):
        unused_local = np.flatnonzero(used_mask == 0.0)
        archive_mat = np.asarray(selected_centroids, dtype=np.float32) if selected_centroids else None

        # Initialize population biased toward unused tags
        pop = np.empty((pop_size, bundle_size), dtype=np.int64)
        for p_i in range(pop_size):
            if p_i < pop_size // 2 and len(unused_local) >= bundle_size:
                pop[p_i] = rng.choice(unused_local, size=bundle_size, replace=False)
            else:
                pop[p_i] = rng.choice(all_local, size=bundle_size, replace=False)

        fitness = _eval_population(pop, archive_mat, used_mask)

        # Elitism retains at least one distinct option even in a nearly exhausted pool.
        if not np.isfinite(fitness).any():
            taken = {tuple(b) for b in selected_bundles_local}
            pop[0] = next(b for b in combinations(range(m), bundle_size) if b not in taken)
            fitness = _eval_population(pop, archive_mat, used_mask)

        for _gen in range(n_generations):
            elite_order = np.argsort(-fitness)[:n_elites]
            elites = pop[elite_order]
            next_pop = np.empty_like(pop)
            next_pop[:n_elites] = elites

            for child_i in range(n_elites, pop_size):
                mode_roll = rng.random()
                if mode_roll < 0.45:
                    # Single-tag random mutation
                    parent = elites[int(rng.integers(n_elites))].copy()
                    slot = int(rng.integers(bundle_size))
                    cand_pool = unused_local if (len(unused_local) > bundle_size and rng.random() < 0.75) else all_local
                    # Pick a tag not already in parent
                    for _try in range(8):
                        cand = int(cand_pool[int(rng.integers(len(cand_pool)))])
                        if cand not in parent:
                            parent[slot] = cand
                            break
                    next_pop[child_i] = parent
                elif mode_roll < 0.80:
                    # Guided mutation: replace one slot with best JEPA-coherent / low-cooc candidate
                    parent = elites[int(rng.integers(n_elites))].copy()
                    slot = int(rng.integers(bundle_size))
                    others = np.delete(parent, slot)
                    # Sample a small subset of candidates for fast CPU evaluation
                    sample_n = min(32, m)
                    cands = rng.choice(all_local, size=sample_n, replace=False)
                    # Exclude tags already in parent
                    cands = cands[~np.isin(cands, parent)]
                    if len(cands) > 0:
                        pair_sim = sim_pool[cands][:, others].mean(axis=1)
                        pair_cooc = cooc_rate_pool[cands][:, others].mean(axis=1)
                        cand_gain = (
                            indiv_score[cands]
                            + (1.0 - query_weight) * pair_sim
                            - cooc_weight * pair_cooc
                            - overlap_weight * 0.5 * used_mask[cands]
                        )
                        parent[slot] = int(cands[int(np.argmax(cand_gain))])
                    next_pop[child_i] = parent
                else:
                    # Crossover of two elites
                    p1 = elites[int(rng.integers(n_elites))]
                    p2 = elites[int(rng.integers(n_elites))]
                    union = np.unique(np.concatenate((p1, p2)))
                    next_pop[child_i] = rng.choice(union, size=bundle_size, replace=False)

            pop = next_pop
            fitness = _eval_population(pop, archive_mat, used_mask)

        best_idx = int(np.argmax(fitness))
        best_local = np.sort(pop[best_idx])
        best_centroid = _l2_normalize(z_pool[best_local].mean(axis=0))
        selected_bundles_local.append(best_local)
        selected_centroids.append(best_centroid)
        used_mask[best_local] = 1.0
        selected_fitness.append(float(fitness[best_idx]))

    # Compute final metrics and inter-bundle pairwise centroid diversity
    centroid_mat = np.asarray(selected_centroids, dtype=np.float32)
    centroid_sims = centroid_mat @ centroid_mat.T
    results: list[dict[str, Any]] = []

    for b_rank, local_b in enumerate(selected_bundles_local):
        cat_indices = [int(pool_idx[i]) for i in local_b]
        q_align = float(q_sim_pool[local_b].mean())
        intra_cos = float(sim_pool[local_b[pair_i], local_b[pair_j]].mean())
        coherence = float(query_weight * q_align + (1.0 - query_weight) * intra_cos)
        pair_rates = cooc_rate_pool[local_b[pair_i], local_b[pair_j]]
        pair_counts = cooc_count_pool[local_b[pair_i], local_b[pair_j]]
        mean_cooc_rate = float(pair_rates.mean())
        mean_cooc_count = float(pair_counts.mean())
        zero_cooc_frac = float((pair_counts == 0.0).sum() / max(1, n_pairs))
        mean_rk = float(r_k_pool[local_b].mean())

        if len(selected_bundles_local) > 1:
            other_sims = np.delete(centroid_sims[b_rank], b_rank)
            max_inter_cos = float(other_sims.max())
        else:
            max_inter_cos = 0.0

        entry: dict[str, Any] = {
            "rank": b_rank + 1,
            "tag_indices": cat_indices,
            "fitness": round(selected_fitness[b_rank], 6),
            "jepa_coherence": round(coherence, 6),
            "query_cosine": round(q_align, 6),
            "intra_jepa_cosine": round(intra_cos, 6),
            "mean_raw_cooccurrence_rate": round(mean_cooc_rate, 6),
            "mean_raw_cooccurrence_count": round(mean_cooc_count, 4),
            "zero_cooccurrence_pair_frac": round(zero_cooc_frac, 4),
            "mean_hubness_rk": round(mean_rk, 6),
            "max_inter_bundle_cosine": round(max_inter_cos, 6),
        }
        if tag_ids is not None:
            b_tag_ids = [str(tag_ids[i]) for i in cat_indices]
            entry["tag_ids"] = b_tag_ids
            if descriptions is not None:
                entry["glosses"] = {t: descriptions.get(t, "") for t in b_tag_ids}
        if terms is not None:
            entry["terms"] = [str(terms[i]) for i in cat_indices]
        results.append(entry)

    return results
