"""Unit tests for CPU CSLS hubness-suppressed steering and JEPA concept-bundle evolution."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from writing_assistant.priming.tags.steering import (
    CooccurrenceIndex,
    JEPACatalog,
    compute_csls_neighborhood_means,
    concept_arithmetic,
    evolve_concept_bundles,
    load_jepa_checkpoint,
    orthogonal_tangent_spread,
    orthonormal_tangent_basis,
    rank_candidates,
    score_candidates,
    slerp,
)


def _unit(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_csls_suppresses_synthetic_hub_ranked_first_by_raw_cosine() -> None:
    rng = np.random.default_rng(7)
    d = 32
    # Construct a dense cluster around hub direction e0 (index 0 is the hub, 1..20 are neighbors)
    e0 = np.zeros(d, dtype=np.float32)
    e0[0] = 1.0
    e1 = np.zeros(d, dtype=np.float32)
    e1[1] = 1.0

    vecs = [e0]  # index 0: synthetic hub sitting in a dense 20-vector cluster
    for _ in range(20):
        noise = rng.normal(0.0, 0.08, size=d).astype(np.float32)
        noise[:2] = 0.0
        vecs.append(_unit(e0 + noise))

    # Index 21: specific isolated target in direction e1 (slightly lower raw cosine to q than hub)
    target_idx = len(vecs)
    vecs.append(e1)

    # Add 20 scattered orthogonal background vectors so target has a sparse neighborhood
    for i in range(20):
        v = np.zeros(d, dtype=np.float32)
        v[(i % (d - 2)) + 2] = 1.0 if i % 2 == 0 else -1.0
        vecs.append(v)

    tag_vecs = np.asarray(vecs, dtype=np.float32)
    # Query slightly favors hub (0.72) over target (0.69) in raw cosine
    q = _unit(0.72 * e0 + 0.69 * e1)

    raw = score_candidates(q, tag_vecs, mode="raw_cosine")
    assert rank_candidates(raw, top_k=1)[0] == 0

    r_k = compute_csls_neighborhood_means(tag_vecs, k=10, chunk_size=16)
    assert r_k[0] > 0.90
    assert r_k[target_idx] < 0.15

    csls = score_candidates(q, tag_vecs, mode="csls", r_k_tags=r_k, k=10)
    assert rank_candidates(csls, top_k=1)[0] == target_idx

    # Inverse-support penalty further demotes high-support candidates and exclude_mask blocks masked tags
    support = np.full(len(tag_vecs), 10, dtype=np.int64)
    support[target_idx] = 5000
    csls_sup = score_candidates(
        q, tag_vecs, mode="csls_inv_support", r_k_tags=r_k, k=10, support=support, support_penalty=0.25
    )
    assert csls_sup[target_idx] < csls[target_idx]

    excl = np.zeros(len(tag_vecs), dtype=bool)
    excl[target_idx] = True
    csls_excl = score_candidates(q, tag_vecs, mode="csls", r_k_tags=r_k, k=10, exclude_mask=excl)
    assert not np.isfinite(csls_excl[target_idx])
    assert target_idx not in rank_candidates(csls_excl, top_k=5)


def test_slerp_endpoints_unit_norm_and_degenerate_cases() -> None:
    u = _unit(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    v = _unit(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

    np.testing.assert_allclose(slerp(u, v, 0.0), u, atol=1e-6)
    np.testing.assert_allclose(slerp(u, v, 1.0), v, atol=1e-6)

    mid = slerp(u, v, 0.5)
    assert np.isclose(np.linalg.norm(mid), 1.0, atol=1e-6)
    assert np.isclose(float(np.dot(mid, u)), math.cos(math.pi / 4.0), atol=1e-6)
    assert np.isclose(float(np.dot(mid, v)), math.cos(math.pi / 4.0), atol=1e-6)

    # Nearly parallel vectors
    v_near = _unit(u + 1e-7 * v)
    out_near = slerp(u, v_near, 0.5)
    assert np.all(np.isfinite(out_near))
    assert np.isclose(np.linalg.norm(out_near), 1.0, atol=1e-6)

    # Antiparallel vectors
    out_anti = slerp(u, -u, 0.5)
    assert np.all(np.isfinite(out_anti))
    assert np.isclose(np.linalg.norm(out_anti), 1.0, atol=1e-6)
    assert abs(float(np.dot(out_anti, u))) < 1e-6


def test_concept_arithmetic_and_orthogonal_tangent_spread() -> None:
    rng = np.random.default_rng(13)
    d = 24
    q = _unit(rng.standard_normal(d))
    add_v = _unit(rng.standard_normal(d))
    sub_v = _unit(rng.standard_normal(d))

    moved = concept_arithmetic(q, add_vecs=[(0.5, add_v)], sub_vecs=[(0.4, sub_v)])
    assert np.isclose(np.linalg.norm(moved), 1.0, atol=1e-6)
    assert float(np.dot(moved, add_v)) > float(np.dot(q, add_v))
    assert float(np.dot(moved, sub_v)) < float(np.dot(q, sub_v))

    # Gaussian tangent basis exactness
    basis = orthonormal_tangent_basis(q, n_dirs=4, seed=17)
    assert basis.shape == (4, d)
    assert float(np.max(np.abs(basis @ q))) < 1e-6
    assert float(np.max(np.abs(basis @ basis.T - np.eye(4)))) < 1e-6

    # Remote-seeded tangent basis exactness
    remotes = np.asarray([_unit(rng.standard_normal(d)) for _ in range(4)], dtype=np.float32)
    r_basis = orthonormal_tangent_basis(q, n_dirs=4, seed=17, remote_vecs=remotes)
    assert float(np.max(np.abs(r_basis @ q))) < 1e-6
    assert float(np.max(np.abs(r_basis @ r_basis.T - np.eye(4)))) < 1e-6

    # Geodesic step cosine angle check
    for alpha in (0.0, 0.35, 0.60, 1.0):
        shifted = orthogonal_tangent_spread(q, n_dirs=4, alpha=alpha, seed=17)
        assert shifted.shape == (4, d)
        np.testing.assert_allclose(np.linalg.norm(shifted, axis=1), 1.0, atol=1e-6)
        expected_cos = math.cos(alpha * math.pi / 2.0)
        np.testing.assert_allclose(shifted @ q, expected_cos, atol=1e-5)


def test_evolve_concept_bundles_prefers_low_cooccurrence_and_is_deterministic() -> None:
    d = 32
    rng = np.random.default_rng(42)

    # Create 4 distinct semantic clusters, each with 6 tags:
    # Cluster 0 has high co-occurrence among its tags; Cluster 1 has identical JEPA geometry but ZERO co-occurrence.
    q = np.zeros(d, dtype=np.float32)
    q[0] = 1.0

    tag_vecs_list: list[np.ndarray] = []
    tag_ids: list[str] = []
    terms: list[str] = []
    descriptions: dict[str, str] = {}

    for c in range(5):
        axis = np.zeros(d, dtype=np.float32)
        axis[c + 1] = 1.0
        for j in range(6):
            jitter = rng.normal(0.0, 0.02, size=d).astype(np.float32)
            # Clusters 0 and 1 have identical alignment to q (0.75) and high intra-cluster cosine
            q_w = 0.75 if c in (0, 1) else 0.55
            v = _unit(q_w * q + math.sqrt(1.0 - q_w**2) * axis + jitter)
            tid = f"Main/C{c}T{j}"
            tag_vecs_list.append(v)
            tag_ids.append(tid)
            terms.append(f"Cluster {c} Trope {j}")
            descriptions[tid] = f"Gloss for {tid}."

    tag_vecs = np.asarray(tag_vecs_list, dtype=np.float32)
    r_k = compute_csls_neighborhood_means(tag_vecs, k=5)

    # Synthetic train works: Cluster 0 tags always co-occur together; Cluster 1 tags appear alone (zero pairwise co-occ)
    works: list[list[int]] = []
    for _ in range(40):
        works.append([0, 1, 2, 3, 4, 5])
    for t in range(6, 12):
        for _ in range(10):
            works.append([t])
    cooc = CooccurrenceIndex.from_work_tag_lists(works, n_tags=len(tag_ids))

    bundles_a = evolve_concept_bundles(
        q,
        tag_vecs,
        r_k,
        cooc_index=cooc,
        tag_ids=tag_ids,
        terms=terms,
        descriptions=descriptions,
        n_bundles=4,
        bundle_size=3,
        pool_size=len(tag_ids),
        cooc_weight=1.5,
        hub_weight=0.3,
        overlap_weight=0.7,
        n_generations=35,
        pop_size=36,
        seed=17,
    )
    bundles_b = evolve_concept_bundles(
        q,
        tag_vecs,
        r_k,
        cooc_index=cooc,
        tag_ids=tag_ids,
        terms=terms,
        descriptions=descriptions,
        n_bundles=4,
        bundle_size=3,
        pool_size=len(tag_ids),
        cooc_weight=1.5,
        hub_weight=0.3,
        overlap_weight=0.7,
        n_generations=35,
        pop_size=36,
        seed=17,
    )

    # Exact determinism by seed
    assert bundles_a == bundles_b
    assert len(bundles_a) == 4

    # First bundle must pick the zero-co-occurrence Cluster 1 over the co-occurring Cluster 0
    top_bundle = bundles_a[0]
    assert all(6 <= idx < 12 for idx in top_bundle["tag_indices"])
    assert top_bundle["mean_raw_cooccurrence_rate"] == 0.0
    assert top_bundle["zero_cooccurrence_pair_frac"] == 1.0
    assert len(top_bundle["glosses"]) == 3

    # Distinct non-duplicate bundles
    tag_sets = [frozenset(b["tag_indices"]) for b in bundles_a]
    assert len(set(tag_sets)) == 4


def _make_synthetic_state_dict(
    vocab_size: int,
    embed_dim: int,
    desc_dim: int,
    *,
    include_id_emb: bool = True,
    v3_two_layer_desc: bool = False,
    seed: int = 5,
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    sd: dict[str, np.ndarray] = {}
    if include_id_emb:
        id_w = rng.normal(0.0, 0.05, size=(vocab_size + 1, embed_dim)).astype(np.float32)
        id_w[0] = 0.0
        sd["tag_emb.id_emb.weight"] = id_w
    if v3_two_layer_desc:
        sd["tag_emb.desc_proj.0.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, desc_dim)).astype(np.float32)
        sd["tag_emb.desc_proj.1.weight"] = np.ones(embed_dim, dtype=np.float32)
        sd["tag_emb.desc_proj.1.bias"] = np.zeros(embed_dim, dtype=np.float32)
        # Gap at index 2 represents GELU
        sd["tag_emb.desc_proj.3.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, embed_dim)).astype(np.float32)
        sd["tag_emb.desc_proj.3.bias"] = np.zeros(embed_dim, dtype=np.float32)
        sd["tag_emb.desc_proj.4.weight"] = np.ones(embed_dim, dtype=np.float32)
        sd["tag_emb.desc_proj.4.bias"] = np.zeros(embed_dim, dtype=np.float32)
    else:
        sd["tag_emb.desc_proj.0.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, desc_dim)).astype(np.float32)
        sd["tag_emb.desc_proj.1.weight"] = np.ones(embed_dim, dtype=np.float32)
        sd["tag_emb.desc_proj.1.bias"] = np.zeros(embed_dim, dtype=np.float32)
        sd["tag_emb.desc_scale"] = np.array(0.5, dtype=np.float32)

    sd["context_encoder.seed_query"] = rng.normal(0.0, 0.05, size=(1, 1, embed_dim)).astype(np.float32)
    sd["context_encoder.attn.in_proj_weight"] = rng.normal(0.0, 0.05, size=(3 * embed_dim, embed_dim)).astype(
        np.float32
    )
    sd["context_encoder.attn.in_proj_bias"] = rng.normal(0.0, 0.01, size=(3 * embed_dim,)).astype(np.float32)
    sd["context_encoder.attn.out_proj.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, embed_dim)).astype(np.float32)
    sd["context_encoder.attn.out_proj.bias"] = np.zeros(embed_dim, dtype=np.float32)
    sd["context_encoder.norm1.weight"] = np.ones(embed_dim, dtype=np.float32)
    sd["context_encoder.norm1.bias"] = np.zeros(embed_dim, dtype=np.float32)
    sd["context_encoder.ffn.0.weight"] = rng.normal(0.0, 0.05, size=(2 * embed_dim, embed_dim)).astype(np.float32)
    sd["context_encoder.ffn.0.bias"] = np.zeros(2 * embed_dim, dtype=np.float32)
    sd["context_encoder.ffn.3.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, 2 * embed_dim)).astype(np.float32)
    sd["context_encoder.ffn.3.bias"] = np.zeros(embed_dim, dtype=np.float32)
    sd["context_encoder.norm2.weight"] = np.ones(embed_dim, dtype=np.float32)
    sd["context_encoder.norm2.bias"] = np.zeros(embed_dim, dtype=np.float32)

    sd["predictor.net.0.weight"] = rng.normal(0.0, 0.05, size=(2 * embed_dim, embed_dim)).astype(np.float32)
    sd["predictor.net.0.bias"] = np.zeros(2 * embed_dim, dtype=np.float32)
    sd["predictor.net.1.weight"] = np.ones(2 * embed_dim, dtype=np.float32)
    sd["predictor.net.1.bias"] = np.zeros(2 * embed_dim, dtype=np.float32)
    sd["predictor.net.4.weight"] = rng.normal(0.0, 0.05, size=(embed_dim, 2 * embed_dim)).astype(np.float32)
    sd["predictor.net.4.bias"] = np.zeros(embed_dim, dtype=np.float32)
    return sd


def test_jepa_catalog_v2_and_v3_inductive_forward() -> None:
    vocab_size, embed_dim, desc_dim = 12, 16, 8
    rng = np.random.default_rng(9)
    tag_ids = [f"Main/T{i}" for i in range(vocab_size)]
    terms = [f"Trope {i}" for i in range(vocab_size)]
    support = np.arange(vocab_size, 0, -1, dtype=np.int64)
    desc_matrix = np.zeros((vocab_size + 1, desc_dim), dtype=np.float32)
    desc_matrix[1:] = rng.standard_normal((vocab_size, desc_dim)).astype(np.float32)
    desc_mask = np.zeros(vocab_size + 1, dtype=np.float32)
    desc_mask[1:] = 1.0

    # v2 schema (id_emb + desc_proj)
    cat_v2 = JEPACatalog(
        state_dict=_make_synthetic_state_dict(vocab_size, embed_dim, desc_dim, include_id_emb=True),
        tag_ids=tag_ids,
        terms=terms,
        support=support,
        desc_matrix=desc_matrix,
        desc_mask=desc_mask,
        num_heads=4,
    )
    q_v2 = cat_v2.encode_context(["Main/T0", "Main/T3", "Main/T7"])
    assert q_v2.shape == (embed_dim,)
    assert np.isclose(np.linalg.norm(q_v2), 1.0, atol=1e-6)
    q_empty = cat_v2.encode_context([])
    assert np.all(np.isfinite(q_empty)) and np.isclose(np.linalg.norm(q_empty), 1.0, atol=1e-6)

    # v3 inductive schema (no id_emb, 2-layer MLP desc_proj with GELU gap)
    cat_v3 = JEPACatalog(
        state_dict=_make_synthetic_state_dict(
            vocab_size, embed_dim, desc_dim, include_id_emb=False, v3_two_layer_desc=True
        ),
        tag_ids=tag_ids,
        terms=terms,
        support=support,
        desc_matrix=desc_matrix,
        desc_mask=desc_mask,
        num_heads=4,
    )
    q_v3 = cat_v3.encode_context(["Main/T1", "Main/T2"])
    assert q_v3.shape == (embed_dim,)
    assert np.isclose(np.linalg.norm(q_v3), 1.0, atol=1e-6)


def test_load_jepa_checkpoint_torch_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    import torch.nn.functional as F

    vocab_size, embed_dim, desc_dim = 10, 16, 8
    tag_ids = [f"Main/T{i}" for i in range(vocab_size)]
    vocab = {t: {"term": f"Trope {i}", "train_support": 100 - i} for i, t in enumerate(tag_ids)}
    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(json.dumps(vocab), encoding="utf-8")

    rng = np.random.default_rng(11)
    vecs = np.zeros((vocab_size + 1, desc_dim), dtype=np.float32)
    vecs[1:] = rng.standard_normal((vocab_size, desc_dim)).astype(np.float32)
    vecs_path = tmp_path / "vectors.npy"
    np.save(vecs_path, vecs)
    (tmp_path / "ids.json").write_text(json.dumps(tag_ids), encoding="utf-8")

    sd_np = _make_synthetic_state_dict(vocab_size, embed_dim, desc_dim, include_id_emb=True)
    ckpt_path = tmp_path / "best.pt"
    torch.save({"epoch": 7, "model": {k: torch.from_numpy(v) for k, v in sd_np.items()}}, ckpt_path)

    cat = load_jepa_checkpoint(ckpt_path, vocab_path, vectors_path=vecs_path)
    assert cat.epoch == 7

    # Reference PyTorch forward pass
    with torch.no_grad():
        raw_v = torch.from_numpy(vecs[1:])
        dm = torch.zeros((vocab_size + 1, desc_dim))
        dm[1:] = raw_v / raw_v.norm(dim=1, keepdim=True).clamp(min=1e-8)
        dmask = torch.zeros((vocab_size + 1, 1))
        dmask[1:] = 1.0

        proj = nn.Sequential(nn.Linear(desc_dim, embed_dim, bias=False), nn.LayerNorm(embed_dim))
        proj[0].weight.copy_(torch.from_numpy(sd_np["tag_emb.desc_proj.0.weight"]))
        proj[1].weight.copy_(torch.from_numpy(sd_np["tag_emb.desc_proj.1.weight"]))
        proj[1].bias.copy_(torch.from_numpy(sd_np["tag_emb.desc_proj.1.bias"]))
        embs = torch.from_numpy(sd_np["tag_emb.id_emb.weight"]) + float(sd_np["tag_emb.desc_scale"]) * proj(dm) * dmask
        embs[0].zero_()

        vis = torch.tensor([[1, 4, 8]], dtype=torch.long)
        x = embs[vis]
        mha = nn.MultiheadAttention(embed_dim, 4, batch_first=True)
        mha.in_proj_weight.copy_(torch.from_numpy(sd_np["context_encoder.attn.in_proj_weight"]))
        mha.in_proj_bias.copy_(torch.from_numpy(sd_np["context_encoder.attn.in_proj_bias"]))
        mha.out_proj.weight.copy_(torch.from_numpy(sd_np["context_encoder.attn.out_proj.weight"]))
        mha.out_proj.bias.copy_(torch.from_numpy(sd_np["context_encoder.attn.out_proj.bias"]))
        mha.eval()
        seed_q = torch.from_numpy(sd_np["context_encoder.seed_query"])
        attn_out, _ = mha(seed_q, x, x, need_weights=False)
        n1 = nn.LayerNorm(embed_dim)
        n1.weight.copy_(torch.from_numpy(sd_np["context_encoder.norm1.weight"]))
        n1.bias.copy_(torch.from_numpy(sd_np["context_encoder.norm1.bias"]))
        h = n1(seed_q + attn_out).squeeze(1)
        ffn = nn.Sequential(nn.Linear(embed_dim, 2 * embed_dim), nn.GELU(), nn.Dropout(0.0), nn.Linear(2 * embed_dim, embed_dim))
        ffn[0].weight.copy_(torch.from_numpy(sd_np["context_encoder.ffn.0.weight"]))
        ffn[0].bias.copy_(torch.from_numpy(sd_np["context_encoder.ffn.0.bias"]))
        ffn[3].weight.copy_(torch.from_numpy(sd_np["context_encoder.ffn.3.weight"]))
        ffn[3].bias.copy_(torch.from_numpy(sd_np["context_encoder.ffn.3.bias"]))
        n2 = nn.LayerNorm(embed_dim)
        n2.weight.copy_(torch.from_numpy(sd_np["context_encoder.norm2.weight"]))
        n2.bias.copy_(torch.from_numpy(sd_np["context_encoder.norm2.bias"]))
        h = n2(h + x.mean(dim=1) + ffn(h))
        pred = nn.Sequential(
            nn.Linear(embed_dim, 2 * embed_dim),
            nn.LayerNorm(2 * embed_dim),
            nn.GELU(),
            nn.Dropout(0.0),
            nn.Linear(2 * embed_dim, embed_dim),
        )
        pred[0].weight.copy_(torch.from_numpy(sd_np["predictor.net.0.weight"]))
        pred[0].bias.copy_(torch.from_numpy(sd_np["predictor.net.0.bias"]))
        pred[1].weight.copy_(torch.from_numpy(sd_np["predictor.net.1.weight"]))
        pred[1].bias.copy_(torch.from_numpy(sd_np["predictor.net.1.bias"]))
        pred[4].weight.copy_(torch.from_numpy(sd_np["predictor.net.4.weight"]))
        pred[4].bias.copy_(torch.from_numpy(sd_np["predictor.net.4.bias"]))
        q_ref = F.normalize(h + pred(h), dim=-1).squeeze(0).numpy()

    q_np = cat.encode_context(["Main/T0", "Main/T3", "Main/T7"])
    np.testing.assert_allclose(q_np, q_ref, atol=1e-5)
