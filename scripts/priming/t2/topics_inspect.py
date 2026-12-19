"""Structural inspection for Track 2 topic structures (tree vs graph vs hierarchy-shaped latent).

Produces:
  1. Depth/region samples with real tag names for every structure (given TV Tropes tree & DAG,
     Thompson Motif-Index tree, induced co-occurrence tree, co-occurrence graph, Lorentz
     hyperbolic radii, Box volumes & containment, HiT Poincaré radii & Thompson cross-walks).
  2. Top-8 neighbours of 10 concrete story-idea tags across every structure.
"""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from writing_assistant.priming.contract import CP
from writing_assistant.priming.tags.jepa_contrast import ContrastiveSet
from writing_assistant.priming.tags.matrix import write_json
from writing_assistant.priming.tags.review_baselines import Counts
from writing_assistant.priming.tags.review_protocol import prepare, vocabulary
from topics_latent import (
    HIT_REV,
    HIT_REPO,
    BoxSet,
    LorentzSet,
    _poincare_dist_matrix,
)
from topics_structure import (
    DEFAULT_MATRIX_ROOT,
    DEFAULT_RUN_DIR,
    REGISTRY_TERMS,
    CoocGraph,
    HierarchyScorer,
    load_given_dag,
    project_dag_to_tree,
)

IDEA_TAGS_TVTROPES = (
    "Main/EnemyMine",
    "Main/DealwiththeDevil",
    "Main/UnreliableNarrator",
    "Main/Revenge",
    "Main/EvilChancellor",
    "Main/Dystopia",
    "Main/TheCaper",
    "Main/LockedRoomMystery",
    "Main/FalseUtopia",
    "Main/GroundhogDayLoop",
)


def inspect_thompson(hit_tv_path: Path | None = None, tv_labels: dict | None = None,
                     device_str: str = "cpu") -> dict:
    """Inspect Thompson Motif-Index tree from CP/registry/terms.jsonl + optional HiT probe."""
    rows = []
    by_id = {}
    children_of: dict[str, list[str]] = defaultdict(list)
    with REGISTRY_TERMS.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["source"] == "scholarly/thompson":
                rows.append(r)
                by_id[r["term_id"]] = r
                for p in r.get("parent_ids", []):
                    children_of[p].append(r["term_id"])

    depths = Counter(len(r["path"]) for r in rows)
    roots = Counter(r["path"][0] for r in rows if r["path"])

    # Sample 3 rich subtrees at depths 1-4 (e.g., A0 Creator, D100 Transformation, K1800 Deception)
    sample_trees = []
    for root_code in ("scholarly/thompson:A0", "scholarly/thompson:D100", "scholarly/thompson:K1810"):
        if root_code not in by_id:
            continue
        r = by_id[root_code]
        ch = children_of.get(root_code, [])[:5]
        ch_list = []
        for cid in ch:
            gc = children_of.get(cid, [])[:3]
            ch_list.append({
                "id": cid.split(":")[-1],
                "term": by_id[cid]["term"],
                "children": [{"id": g.split(":")[-1], "term": by_id[g]["term"]} for g in gc],
            })
        sample_trees.append({
            "id": root_code.split(":")[-1],
            "path": r["path"],
            "term": r["term"],
            "direct_children_count": len(children_of.get(root_code, [])),
            "sample_children": ch_list,
        })

    out: dict = {
        "total_motifs": len(rows),
        "with_parent_ids": sum(1 for r in rows if r.get("parent_ids")),
        "path_depth_distribution": dict(sorted(depths.items())),
        "top_branches": roots.most_common(8),
        "sample_subtrees": sample_trees,
    }

    # Optional HiT zero-shot hierarchy probe on 500 Thompson parent-child pairs + TV Tropes cross-walk
    if hit_tv_path is not None and hit_tv_path.exists():
        from transformers import AutoModel, AutoTokenizer

        rng = np.random.default_rng(17)
        edges = [(r["term_id"], r["parent_ids"][0]) for r in rows
                 if r.get("parent_ids") and r["parent_ids"][0] in by_id]
        sample_idx = rng.choice(len(edges), size=min(500, len(edges)), replace=False)
        sample_edges = [edges[i] for i in sample_idx]
        # Collect unique terms to encode: sampled children, parents, and 500 random distractors
        distractors = [rows[i]["term_id"] for i in rng.choice(len(rows), size=500, replace=False)]
        needed = sorted({c for c, _ in sample_edges} | {p for _, p in sample_edges} | set(distractors))
        terms = [by_id[tid]["term"] for tid in needed]

        device = torch.device(device_str)
        tok = AutoTokenizer.from_pretrained(HIT_REPO, revision=HIT_REV)
        mod = AutoModel.from_pretrained(HIT_REPO, revision=HIT_REV).to(device).eval()
        vecs = []
        with torch.no_grad():
            for i in range(0, len(terms), 256):
                enc = tok(terms[i:i + 256], padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
                h = mod(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(((h * m).sum(1) / m.sum(1).clamp(min=1.0)).cpu().numpy().astype(np.float32))
        mat = np.concatenate(vecs, axis=0)
        idx_map = {tid: i for i, tid in enumerate(needed)}
        norms = np.linalg.norm(mat, axis=1)

        # Evaluate centripetal ordering (||child|| > ||parent||) and hyperbolic distance vs random
        child_deeper = 0
        closer_than_random = 0
        norm_diffs = []
        for c, p in sample_edges:
            ci, pi = idx_map[c], idx_map[p]
            ri = idx_map[distractors[int(rng.integers(len(distractors)))]]
            nd = float(norms[ci] - norms[pi])
            norm_diffs.append(nd)
            if nd > 0:
                child_deeper += 1
            d_cp = float(_poincare_dist_matrix(mat[ci:ci + 1], mat[pi:pi + 1])[0, 0])
            d_cr = float(_poincare_dist_matrix(mat[ci:ci + 1], mat[ri:ri + 1])[0, 0])
            if d_cp < d_cr:
                closer_than_random += 1

        # Cross-walk 10 TV Tropes idea tags to nearest sampled Thompson motifs (encode 2000 Thompson motifs)
        # Use our encoded `needed` pool (typically ~1300 motifs) for quick cross-walk examples
        tv_data = np.load(hit_tv_path, allow_pickle=False)
        tv_ids = tv_data["ids"].tolist()
        tv_emb = tv_data["embeddings"]
        tv_idx = {t: i for i, t in enumerate(tv_ids)}
        crosswalk = {}
        for tid in IDEA_TAGS_TVTROPES:
            if tid not in tv_idx:
                continue
            q = tv_emb[tv_idx[tid]:tv_idx[tid] + 1]
            dists = _poincare_dist_matrix(q, mat)[0]
            top5 = np.argsort(dists)[:5]
            tname = tv_labels[tid]["term"] if tv_labels and tid in tv_labels else tid
            crosswalk[tname] = [
                {"motif_id": needed[j].split(":")[-1], "term": by_id[needed[j]]["term"],
                 "dist": round(float(dists[j]), 2)}
                for j in top5
            ]
        out["hit_zeroshot_probe"] = {
            "sampled_edges": len(sample_edges),
            "child_norm_gt_parent_rate": child_deeper / len(sample_edges),
            "mean_child_minus_parent_norm": float(np.mean(norm_diffs)),
            "parent_closer_than_random_rate": closer_than_random / len(sample_edges),
            "tvtropes_to_thompson_crosswalk_sample": crosswalk,
        }
    return out


def inspect_tvtropes(matrix_root: Path = DEFAULT_MATRIX_ROOT,
                     run_dir: Path = DEFAULT_RUN_DIR,
                     review_v2_dir: Path = CP / "tracks/t2/review-v2") -> dict:
    matrix, out, (ids, baskets, support), _ = prepare("tvtropes", 20_000,
                                                      matrix_root=matrix_root, run_dir=run_dir)
    vocab = vocabulary(matrix)
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    counts = Counts(ids, baskets, support)
    id_to_idx = {t: i for i, t in enumerate(ids.tolist())}
    term_of = lambda tid: vocab[tid]["term"] if tid in vocab else (labels[tid]["term"] if tid in labels else tid)

    # 1. Given DAG & Given Tree samples
    dag = load_given_dag("tvtropes", ids, vocab)
    tree = project_dag_to_tree(dag)
    dag_scorer = HierarchyScorer(len(ids), dag)
    tree_scorer = HierarchyScorer(len(ids), tree)

    # Show multi-parent examples vs single-parent tree projection
    multi_parent_examples = []
    for tid in IDEA_TAGS_TVTROPES:
        i = id_to_idx.get(tid)
        if i is None:
            continue
        multi_parent_examples.append({
            "tag": term_of(tid),
            "train_support": int(vocab[tid]["train_support"]),
            "dag_parents": dag["tag_parents"].get(i, []),
            "tree_parent": tree["tag_parents"].get(i, []),
        })

    # Sample 3 TV Tropes index subtrees at depths 1-3
    idx_children: dict[str, list[str]] = defaultdict(list)
    for ch, ps in dag["node_parents"].items():
        for p in ps:
            idx_children[p].append(ch)
    idx_members: dict[str, list[str]] = defaultdict(list)
    for ti, ps in dag["tag_parents"].items():
        for p in ps:
            idx_members[p].append(term_of(ids[ti]))
    dag_depth_samples = []
    for root_idx in ("Narrative Tropes", "Time Travel Tropes", "Mystery Tropes"):
        sub_idxs = sorted(idx_children.get(root_idx, []))[:5]
        dag_depth_samples.append({
            "index": root_idx,
            "direct_tropes_count": len(idx_members.get(root_idx, [])),
            "sample_direct_tropes": sorted(idx_members.get(root_idx, []))[:6],
            "sample_child_indexes": [
                {"index": si, "tropes": sorted(idx_members.get(si, []))[:5]} for si in sub_idxs
            ],
        })

    # 2. Induced co-occurrence tree samples
    ind_raw = json.loads((out / "induced-tree.json").read_text())
    ind_children: dict[str, list[str]] = defaultdict(list)
    for ch, ps in ind_raw["node_parents"].items():
        for p in ps:
            ind_children[p].append(ch)
    leaf_tags: dict[str, list[int]] = defaultdict(list)
    for tid, leaf in ind_raw["tag_parents"].items():
        if tid in id_to_idx:
            leaf_tags[leaf].append(id_to_idx[tid])

    def _subtree_tags(node: str) -> list[int]:
        res = list(leaf_tags.get(node, []))
        for ch in ind_children.get(node, []):
            res.extend(_subtree_tags(ch))
        return res

    def _summarize_node(node: str, depth: int = 0) -> dict:
        ts = _subtree_tags(node)
        top_ts = sorted(ts, key=lambda i: -support[i])[:5]
        d = {
            "node": node,
            "depth": depth,
            "size": len(ts),
            "top_tags": [term_of(ids[i]) for i in top_ts],
        }
        if depth < 2 and ind_children.get(node):
            d["children"] = [_summarize_node(c, depth + 1) for c in sorted(ind_children[node])]
        return d

    induced_sample = _summarize_node("R", 0)
    # Also sample 3 leaf clusters
    sample_leaves = []
    for leaf, ts in sorted(leaf_tags.items(), key=lambda kv: -len(kv[1]))[10:14]:
        sample_leaves.append({
            "leaf": leaf,
            "size": len(ts),
            "tags": [term_of(ids[i]) for i in sorted(ts, key=lambda i: -support[i])[:8]],
        })

    # Build induced tree scorer for neighbour lookup
    ind_hier = {
        "tag_parents": {id_to_idx[tid]: [leaf] for tid, leaf in ind_raw["tag_parents"].items() if tid in id_to_idx},
        "node_parents": ind_raw["node_parents"],
        "node_labels": {k: k for k in set(ind_raw["node_parents"]) | set(leaf_tags) | {"R"}},
    }
    ind_scorer = HierarchyScorer(len(ids), ind_hier)

    # 3. Co-occurrence graph
    cooc = CoocGraph(counts, top_m=100)

    # 4. Flat EASE:200
    _, ease_fn = next(counts.methods(["ease:200"]))

    # 5. Flat Contrastive (review-v2/tvtropes/20000/contrast-64)
    contrast_ckpt = review_v2_dir / "tvtropes/20000/contrast-64/selected.pt"
    contrast_emb = None
    contrast_n = 0
    if contrast_ckpt.exists():
        st = torch.load(contrast_ckpt, map_location="cpu", weights_only=True)
        contrast_n = st["n"]
        m = ContrastiveSet(contrast_n, 64).eval()
        m.load_state_dict(st["model"])
        w = m.tags.weight[1:contrast_n + 1].detach().numpy()
        contrast_emb = w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-8)

    # 6. Lorentz models (cooc & hier)
    lorentz_info = {}
    lorentz_x = {}
    for mode in ("cooc", "hier"):
        for dim in (64, 32):
            p = out / f"lorentz-{mode}-{dim}/selected.pt"
            if p.exists():
                st = torch.load(p, map_location="cpu", weights_only=True)
                m = LorentzSet(st["n"], dim=dim, n_internal=st["n_internal"]).eval()
                m.load_state_dict(st["model"])
                with torch.no_grad():
                    x = m.embed(torch.arange(1, st["n"] + 1)).numpy()  # (n, d+1)
                x0 = x[:, 0]
                order = np.argsort(x0)
                corr_sup = float(np.corrcoef(x0, np.log1p(support[:st["n"]]))[0, 1])
                lorentz_x[mode] = (x, st["n"], dim)
                lorentz_info[mode] = {
                    "dim": dim,
                    "epoch": st["epoch"],
                    "corr_x0_log_support": round(corr_sup, 4),
                    "origin_most_general": [
                        {"tag": term_of(ids[i]), "x0": round(float(x0[i]), 3), "sup": int(support[i])}
                        for i in order[:10]
                    ],
                    "mid_shell": [
                        {"tag": term_of(ids[i]), "x0": round(float(x0[i]), 3), "sup": int(support[i])}
                        for i in order[len(order) // 2:len(order) // 2 + 8]
                    ],
                    "outer_most_specific": [
                        {"tag": term_of(ids[i]), "x0": round(float(x0[i]), 3), "sup": int(support[i])}
                        for i in order[-10:][::-1]
                    ],
                }
                break

    # 7. Box models (cooc & hier)
    box_info = {}
    box_models = {}
    for mode in ("cooc", "hier"):
        for dim in (64, 32):
            p = out / f"box-{mode}-{dim}/selected.pt"
            if p.exists():
                st = torch.load(p, map_location="cpu", weights_only=True)
                m = BoxSet(st["n"], dim=dim, n_internal=st["n_internal"]).eval()
                m.load_state_dict(st["model"])
                with torch.no_grad():
                    lo, hi = m.boxes(torch.arange(1, st["n"] + 1))
                    lvol = m.log_vol(lo, hi).numpy()
                order = np.argsort(lvol)
                corr_sup = float(np.corrcoef(lvol, np.log1p(support[:st["n"]]))[0, 1])
                box_models[mode] = (m, lo, hi, st["n"], dim)
                box_info[mode] = {
                    "dim": dim,
                    "epoch": st["epoch"],
                    "corr_logvol_log_support": round(corr_sup, 4),
                    "largest_boxes_most_general": [
                        {"tag": term_of(ids[i]), "log_vol": round(float(lvol[i]), 2), "sup": int(support[i])}
                        for i in order[-10:][::-1]
                    ],
                    "smallest_boxes_most_specific": [
                        {"tag": term_of(ids[i]), "log_vol": round(float(lvol[i]), 2), "sup": int(support[i])}
                        for i in order[:10]
                    ],
                }
                break

    # 8. HiT Poincaré embeddings
    hit_path = out / "hit/embeddings.npz"
    hit_info = {}
    hit_emb_fit = None
    if hit_path.exists():
        hd = np.load(hit_path, allow_pickle=False)
        h_map = {t: i for i, t in enumerate(hd["ids"].tolist())}
        fit_h = np.array([h_map[t] for t in ids.tolist()], dtype=np.int32)
        hit_emb_fit = hd["embeddings"][fit_h]
        h_norms = np.linalg.norm(hit_emb_fit, axis=1)
        order = np.argsort(h_norms)
        hit_info = {
            "origin_most_general": [
                {"tag": term_of(ids[i]), "norm": round(float(h_norms[i]), 3)} for i in order[:10]
            ],
            "outer_most_specific": [
                {"tag": term_of(ids[i]), "norm": round(float(h_norms[i]), 3)} for i in order[-10:][::-1]
            ],
        }

    # 9. Top-8 neighbours of the 10 idea tags across ALL structures!
    neighbours: dict[str, dict[str, list[str]]] = {}
    for tid in IDEA_TAGS_TVTROPES:
        i = id_to_idx.get(tid)
        if i is None:
            continue
        tname = term_of(tid)
        nbrs: dict[str, list[str]] = {}

        # Flat EASE:200
        if i < 4096:
            s = ease_fn([i])
            s[i] = -np.inf
            top = np.argsort(s)[::-1][:8]
            nbrs["flat_ease200"] = [term_of(ids[j]) for j in top]
        else:
            nbrs["flat_ease200"] = ["(outside EASE top-4096)"]

        # Flat Contrastive
        if contrast_emb is not None and i < contrast_n:
            s = contrast_emb @ contrast_emb[i]
            s[i] = -np.inf
            top = np.argsort(s)[::-1][:8]
            nbrs["flat_contrast64"] = [term_of(ids[j]) for j in top]

        # Given Tree & Given DAG
        for label, sc in (("tree_given", tree_scorer), ("graph_given_dag", dag_scorer), ("tree_induced", ind_scorer)):
            s = sc.score([i], alpha=0.3, size_power=0.75)
            s[i] = -np.inf
            top = np.argsort(s)[::-1][:8]
            nbrs[label] = [term_of(ids[j]) for j in top if s[j] > 0]

        # Co-occurrence graph
        s = cooc.score([i], alpha=0.35, hops=2)
        s[i] = -np.inf
        top = np.argsort(s)[::-1][:8]
        nbrs["graph_cooc"] = [term_of(ids[j]) for j in top if s[j] > 0]

        # Lorentz (cooc & hier)
        for mode, (x, n_m, _) in lorentz_x.items():
            if i < n_m:
                neg_inner = x[i, 0] * x[:, 0] - x[:, 1:] @ x[i, 1:]
                dist = np.arccosh(np.maximum(neg_inner, 1.0 + 1e-5))
                dist[i] = np.inf
                top = np.argsort(dist)[:8]
                nbrs[f"lorentz_{mode}"] = [term_of(ids[j]) for j in top]

        # Box (cooc & hier): highest P(t | o) = conditional neighbours
        for mode, (m, lo, hi, n_m, _) in box_models.items():
            if i < n_m:
                with torch.no_grad():
                    lp = m.log_cond_prob(lo[i:i + 1], hi[i:i + 1], lo, hi).numpy()
                lp[i] = -np.inf
                top = np.argsort(lp)[::-1][:8]
                nbrs[f"box_{mode}"] = [term_of(ids[j]) for j in top]

        # HiT
        if hit_emb_fit is not None:
            dists = _poincare_dist_matrix(hit_emb_fit[i:i + 1], hit_emb_fit)[0]
            dists[i] = np.inf
            top = np.argsort(dists)[:8]
            nbrs["hit_zeroshot"] = [term_of(ids[j]) for j in top]

        neighbours[tname] = nbrs

    thompson = inspect_thompson(hit_path, labels)

    result = {
        "tvtropes": {
            "multi_parent_examples": multi_parent_examples,
            "given_dag_depth_samples": dag_depth_samples,
            "induced_tree_sample": induced_sample,
            "induced_tree_leaves": sample_leaves,
            "lorentz": lorentz_info,
            "box": box_info,
            "hit": hit_info,
            "idea_tag_neighbours": neighbours,
        },
        "thompson": thompson,
    }
    write_json(run_dir / "inspection.json", result)
    return result


def main() -> None:
    p = ArgumentParser(description="Inspect Track 2 topic structures with real tag names")
    p.add_argument("--matrix-root", type=Path, default=DEFAULT_MATRIX_ROOT)
    p.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    a = p.parse_args()
    res = inspect_tvtropes(matrix_root=a.matrix_root, run_dir=a.run_dir)
    print("Wrote", a.run_dir / "inspection.json")
    print("Thompson motifs:", res["thompson"]["total_motifs"],
          "HiT probe:", res["thompson"].get("hit_zeroshot_probe", {}).get("child_norm_gt_parent_rate"))
    print("TV Tropes idea tags inspected:", len(res["tvtropes"]["idea_tag_neighbours"]))


if __name__ == "__main__":
    main()
