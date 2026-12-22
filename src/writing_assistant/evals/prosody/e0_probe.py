"""E0: CPU analysis and speaker-disjoint linear probes on extracted E0 shards.

CLI:
    python -m writing_assistant.evals.prosody.e0_probe \
        --test-shards /path/to/test_shards \
        --test-split /path/to/test.txt \
        --out-dir /path/to/e0_report \
        [--train-shards /path/to/train_shards] \
        [--train-split /path/to/train_100.txt]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from writing_assistant.evals.prosody.e0_extract import ATTENTION_KEYS
from writing_assistant.evals.prosody.helsinki import (
    STRATA,
    WordMeta,
    load_helsinki_split,
    stratum_mask,
    tag_utterances_pos,
    word_majority_baseline,
)


@dataclass
class LoadedShards:
    manifest: dict[str, Any]
    meta: list[dict[str, Any]]
    surprisal_sum: np.ndarray
    surprisal_mean: np.ndarray
    hidden_states: np.ndarray
    attention: dict[str, np.ndarray]


def load_extracted_shards(shards_dir: str | Path) -> LoadedShards:
    """Load all completed shards from an ``e0_extract`` output directory."""
    root = Path(shards_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    shard_indices = sorted(int(i) for i in manifest.get("completed_shards", []))
    if not shard_indices:
        raise ValueError(f"no completed shards found in {root}")

    meta: list[dict[str, Any]] = []
    surp_sum_parts: list[np.ndarray] = []
    surp_mean_parts: list[np.ndarray] = []
    hidden_parts: list[np.ndarray] = []
    has_attn = bool(manifest.get("extract_attention", False))
    attn_parts: dict[str, list[np.ndarray]] = {k: [] for k in ATTENTION_KEYS}

    for sidx in shard_indices:
        meta_path = root / f"shard_{sidx:04d}.meta.jsonl"
        npz_path = root / f"shard_{sidx:04d}.npz"
        with meta_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    meta.append(json.loads(line))
        with np.load(npz_path) as data:
            surp_sum_parts.append(data["surprisal_sum"].astype(np.float32, copy=False))
            surp_mean_parts.append(data["surprisal_mean"].astype(np.float32, copy=False))
            hidden_parts.append(data["hidden_states"])
            if has_attn:
                for k in ATTENTION_KEYS:
                    if k in data:
                        attn_parts[k].append(data[k])

    attention: dict[str, np.ndarray] = {}
    if has_attn:
        for k in ATTENTION_KEYS:
            if attn_parts[k]:
                attention[k] = np.concatenate(attn_parts[k], axis=0)

    return LoadedShards(
        manifest=manifest,
        meta=meta,
        surprisal_sum=np.concatenate(surp_sum_parts, axis=0),
        surprisal_mean=np.concatenate(surp_mean_parts, axis=0),
        hidden_states=np.concatenate(hidden_parts, axis=0),
        attention=attention,
    )


def partial_spearman_rho(
    x: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray,
) -> tuple[float, float]:
    """Partial Spearman rho between ``x`` and ``y`` controlling for ``controls`` via rank residualization.

    ``controls`` has shape ``[N, K]`` (or ``[N]``). Rows with any non-finite value are dropped.
    """
    from scipy.stats import pearsonr, rankdata

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    c_arr = np.asarray(controls, dtype=np.float64)
    if c_arr.ndim == 1:
        c_arr = c_arr[:, None]

    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & np.all(np.isfinite(c_arr), axis=1)
    n = int(valid.sum())
    if n < c_arr.shape[1] + 3:
        return float("nan"), float("nan")

    rx = rankdata(x_arr[valid])
    ry = rankdata(y_arr[valid])
    if np.std(rx) == 0.0 or np.std(ry) == 0.0:
        return float("nan"), float("nan")

    rc = np.column_stack([np.ones(n, dtype=np.float64)] + [rankdata(c_arr[valid, j]) for j in range(c_arr.shape[1])])
    bx, *_ = np.linalg.lstsq(rc, rx, rcond=None)
    by, *_ = np.linalg.lstsq(rc, ry, rcond=None)
    res_x = rx - rc @ bx
    res_y = ry - rc @ by
    if np.std(res_x) < 1e-12 or np.std(res_y) < 1e-12:
        return float("nan"), float("nan")
    stat = pearsonr(res_x, res_y)
    return float(stat.statistic), float(stat.pvalue)


def _spearman_matrix_vs_target(
    X: np.ndarray,
    y: np.ndarray,
    controls: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Spearman rho (and optional partial rho) for every column of ``X`` (``[N, M]``) vs ``y``."""
    from scipy.stats import rankdata

    n, m = X.shape
    y_arr = np.asarray(y, dtype=np.float64)
    base_valid = np.isfinite(y_arr)
    if controls is not None:
        c_arr = np.asarray(controls, dtype=np.float64)
        if c_arr.ndim == 1:
            c_arr = c_arr[:, None]
        base_valid = base_valid & np.all(np.isfinite(c_arr), axis=1)
    else:
        c_arr = None

    rhos = np.full(m, np.nan, dtype=np.float64)
    partial_rhos = np.full(m, np.nan, dtype=np.float64)

    # Fast path when all columns share the exact same finite mask (typical for attention heads).
    col_finite = np.isfinite(X)
    shared_mask = base_valid & np.all(col_finite, axis=1)
    all_share = bool(np.array_equal(col_finite, np.broadcast_to(col_finite[:, :1], X.shape)))

    if all_share and int(shared_mask.sum()) >= 4:
        nv = int(shared_mask.sum())
        ry = rankdata(y_arr[shared_mask])
        ry_c = ry - ry.mean()
        ry_norm = float(np.linalg.norm(ry_c))

        if c_arr is not None:
            rc = np.column_stack(
                [np.ones(nv, dtype=np.float64)]
                + [rankdata(c_arr[shared_mask, j]) for j in range(c_arr.shape[1])]
            )
            q_mat, _ = np.linalg.qr(rc)
            ry_res = ry - q_mat @ (q_mat.T @ ry)
            ry_res_norm = float(np.linalg.norm(ry_res))
        else:
            q_mat = None
            ry_res = None
            ry_res_norm = 0.0

        X_valid = X[shared_mask].astype(np.float64, copy=False)
        for j in range(m):
            rx = rankdata(X_valid[:, j])
            rx_c = rx - rx.mean()
            rx_norm = float(np.linalg.norm(rx_c))
            if rx_norm > 1e-12 and ry_norm > 1e-12:
                rhos[j] = float(np.dot(rx_c, ry_c) / (rx_norm * ry_norm))
            if q_mat is not None and ry_res is not None and ry_res_norm > 1e-12:
                rx_res = rx - q_mat @ (q_mat.T @ rx)
                rx_res_norm = float(np.linalg.norm(rx_res))
                if rx_res_norm > 1e-12:
                    partial_rhos[j] = float(np.dot(rx_res, ry_res) / (rx_res_norm * ry_res_norm))
        return rhos, partial_rhos

    # General fallback for heterogeneous NaN patterns.
    from scipy.stats import spearmanr

    for j in range(m):
        col = X[:, j].astype(np.float64, copy=False)
        v = base_valid & np.isfinite(col)
        if int(v.sum()) < 4 or np.std(col[v]) == 0.0 or np.std(y_arr[v]) == 0.0:
            continue
        rhos[j] = float(spearmanr(col[v], y_arr[v]).statistic)
        if c_arr is not None:
            pr, _ = partial_spearman_rho(col, y_arr, c_arr)
            partial_rhos[j] = pr
    return rhos, partial_rhos


def _speaker_split_halves(speakers: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    unique_spk = sorted(set(speakers))
    half_a = set(unique_spk[0::2])
    mask_a = np.array([s in half_a for s in speakers], dtype=bool)
    mask_b = ~mask_a
    return mask_a, mask_b


def evaluate_surprisal_1d_probe(
    x_test: np.ndarray,
    y2_test: np.ndarray,
    y3_test: np.ndarray,
    speakers_test: Sequence[str],
    *,
    x_train: np.ndarray | None = None,
    y2_train: np.ndarray | None = None,
    y3_train: np.ndarray | None = None,
) -> dict[str, float]:
    """1D LogisticRegression probe on surprisal (train->test if train provided, else 5-fold speaker GroupKFold)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold

    valid_test = np.isfinite(x_test)
    if int(valid_test.sum()) < 10:
        return {"acc_2way": float("nan"), "acc_3way": float("nan")}

    if x_train is not None and y2_train is not None and y3_train is not None:
        vt = np.isfinite(x_train)
        if int(vt.sum()) < 10 or len(np.unique(y2_train[vt])) < 2:
            return {"acc_2way": float("nan"), "acc_3way": float("nan")}
        clf2 = LogisticRegression(max_iter=300)
        clf2.fit(x_train[vt, None], y2_train[vt])
        acc2 = float(np.mean(clf2.predict(x_test[valid_test, None]) == y2_test[valid_test]))

        if len(np.unique(y3_train[vt])) >= 2:
            clf3 = LogisticRegression(max_iter=300)
            clf3.fit(x_train[vt, None], y3_train[vt])
            acc3 = float(np.mean(clf3.predict(x_test[valid_test, None]) == y3_test[valid_test]))
        else:
            acc3 = float("nan")
        return {"acc_2way": acc2, "acc_3way": acc3}

    # Speaker-grouped CV on test when no train shards are provided.
    xv = x_test[valid_test, None]
    y2v = y2_test[valid_test]
    y3v = y3_test[valid_test]
    spkv = np.array([s for s, keep in zip(speakers_test, valid_test, strict=True) if keep])
    n_splits = min(5, len(set(spkv)))
    if n_splits < 2 or len(np.unique(y2v)) < 2:
        return {"acc_2way": float("nan"), "acc_3way": float("nan")}

    gkf = GroupKFold(n_splits=n_splits)
    p2 = np.zeros_like(y2v)
    p3 = np.zeros_like(y3v)
    for tr, te in gkf.split(xv, y2v, groups=spkv):
        clf2 = LogisticRegression(max_iter=300)
        clf2.fit(xv[tr], y2v[tr])
        p2[te] = clf2.predict(xv[te])
        clf3 = LogisticRegression(max_iter=300)
        clf3.fit(xv[tr], y3v[tr])
        p3[te] = clf3.predict(xv[te])
    return {
        "acc_2way": float(np.mean(p2 == y2v)),
        "acc_3way": float(np.mean(p3 == y3v)),
    }


def evaluate_attention_metric(
    attn_arr: np.ndarray,
    y_cont: np.ndarray,
    controls: np.ndarray,
    speakers: Sequence[str],
    *,
    train_attn_arr: np.ndarray | None = None,
    train_y_cont: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate one incoming-attention array ``[N, L, H]`` against continuous prominence.

    Reports:
    - Layer-mean profile (mean across heads per layer) and best layer.
    - In-sample best ``(layer, head)`` (flagged as upper bound).
    - Speaker-disjoint split-half CV best ``(layer, head)`` to avoid multiple-testing inflation.
    - Optional train-selected best ``(layer, head)`` evaluated on test.
    """
    n, n_layers, n_heads = attn_arr.shape
    if n < 10:
        return {"n": n}

    # Layer-mean across heads: [N, L].
    layer_means = np.nanmean(attn_arr.astype(np.float32), axis=2)
    lm_rho, lm_prho = _spearman_matrix_vs_target(layer_means, y_cont, controls)
    best_layer = int(np.nanargmax(np.abs(lm_rho))) if np.any(np.isfinite(lm_rho)) else 0

    # Per-head matrix: [N, L * H].
    flat = attn_arr.reshape(n, n_layers * n_heads)
    head_rho, head_prho = _spearman_matrix_vs_target(flat, y_cont, controls)
    if np.any(np.isfinite(head_rho)):
        best_flat = int(np.nanargmax(np.abs(head_rho)))
        best_l, best_h = divmod(best_flat, n_heads)
        insample_best = {
            "layer": best_l,
            "head": best_h,
            "spearman_rho": float(head_rho[best_flat]),
            "partial_spearman_rho": float(head_prho[best_flat]),
        }
    else:
        insample_best = {"layer": -1, "head": -1, "spearman_rho": float("nan"), "partial_spearman_rho": float("nan")}

    # Split-half speaker-disjoint CV for best (layer, head).
    mask_a, mask_b = _speaker_split_halves(speakers)
    split_half_cv: dict[str, Any] = {}
    if int(mask_a.sum()) >= 10 and int(mask_b.sum()) >= 10:
        rho_a, _ = _spearman_matrix_vs_target(flat[mask_a], y_cont[mask_a], None)
        rho_b, _ = _spearman_matrix_vs_target(flat[mask_b], y_cont[mask_b], None)
        if np.any(np.isfinite(rho_a)) and np.any(np.isfinite(rho_b)):
            idx_a = int(np.nanargmax(np.abs(rho_a)))
            idx_b = int(np.nanargmax(np.abs(rho_b)))
            la, ha = divmod(idx_a, n_heads)
            lb, hb = divmod(idx_b, n_heads)
            # Evaluate head selected on half A using half B (and vice versa), preserving direction.
            sign_a = 1.0 if rho_a[idx_a] >= 0 else -1.0
            sign_b = 1.0 if rho_b[idx_b] >= 0 else -1.0
            eval_b_rho = float(rho_b[idx_a])
            eval_a_rho = float(rho_a[idx_b])
            pr_b, _ = partial_spearman_rho(flat[mask_b, idx_a], y_cont[mask_b], controls[mask_b])
            pr_a, _ = partial_spearman_rho(flat[mask_a, idx_b], y_cont[mask_a], controls[mask_a])
            split_half_cv = {
                "a_selected_head": [la, ha],
                "b_selected_head": [lb, hb],
                "held_out_rho_a_to_b": eval_b_rho,
                "held_out_rho_b_to_a": eval_a_rho,
                "held_out_aligned_rho_mean": float(0.5 * (sign_a * eval_b_rho + sign_b * eval_a_rho)),
                "held_out_aligned_partial_rho_mean": float(0.5 * (sign_a * pr_b + sign_b * pr_a)),
            }

    out: dict[str, Any] = {
        "n": n,
        "layer_mean_rhos": [float(x) for x in lm_rho],
        "layer_mean_partial_rhos": [float(x) for x in lm_prho],
        "best_layer_mean": {
            "layer": best_layer,
            "spearman_rho": float(lm_rho[best_layer]),
            "partial_spearman_rho": float(lm_prho[best_layer]),
        },
        "insample_best_head": insample_best,
        "split_half_cv_best_head": split_half_cv,
    }

    if train_attn_arr is not None and train_y_cont is not None and len(train_y_cont) >= 10:
        tr_flat = train_attn_arr.reshape(len(train_y_cont), n_layers * n_heads)
        tr_rho, _ = _spearman_matrix_vs_target(tr_flat, train_y_cont, None)
        if np.any(np.isfinite(tr_rho)):
            tr_best = int(np.nanargmax(np.abs(tr_rho)))
            tl, th = divmod(tr_best, n_heads)
            out["train_selected_best_head"] = {
                "layer": tl,
                "head": th,
                "train_spearman_rho": float(tr_rho[tr_best]),
                "test_spearman_rho": float(head_rho[tr_best]),
                "test_partial_spearman_rho": float(head_prho[tr_best]),
            }

    return out


def evaluate_hidden_state_probes(
    train_hidden: np.ndarray,
    train_y_cont: np.ndarray,
    train_y_disc: np.ndarray,
    test_hidden: np.ndarray,
    test_y_cont: np.ndarray,
    test_y_disc: np.ndarray,
    test_metas: Sequence[WordMeta],
    layer_indices: Sequence[int],
    *,
    ridge_alpha: float = 100.0,
    logreg_c: float = 0.1,
) -> dict[str, Any]:
    """Train speaker-disjoint Ridge + LogisticRegression probes per layer and evaluate per stratum."""
    import gc
    import inspect
    from scipy.stats import spearmanr
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import r2_score
    from sklearn.preprocessing import StandardScaler

    logreg_kwargs: dict[str, Any] = {"max_iter": 200, "tol": 1e-3}
    if "alpha" in inspect.signature(LogisticRegression.__init__).parameters:
        logreg_kwargs["alpha"] = 1.0 / logreg_c
    else:
        logreg_kwargs["C"] = logreg_c

    train_y2 = (train_y_disc >= 1).astype(np.int32)
    test_y2 = (test_y_disc >= 1).astype(np.int32)
    strata_masks = {s: stratum_mask(test_metas, s) for s in STRATA}

    per_layer: list[dict[str, Any]] = []
    for pos, layer_idx in enumerate(layer_indices):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(train_hidden[:, pos, :].astype(np.float32))
        x_te = scaler.transform(test_hidden[:, pos, :].astype(np.float32))

        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(x_tr, train_y_cont)
        pred_cont = ridge.predict(x_te)

        clf2 = LogisticRegression(**logreg_kwargs)
        clf2.fit(x_tr, train_y2)
        pred_2 = clf2.predict(x_te)
        n_iter_2 = [int(x) for x in np.atleast_1d(getattr(clf2, "n_iter_", []))]

        clf3 = LogisticRegression(**logreg_kwargs)
        clf3.fit(x_tr, train_y_disc)
        pred_3 = clf3.predict(x_te)
        n_iter_3 = [int(x) for x in np.atleast_1d(getattr(clf3, "n_iter_", []))]

        max_it = int(logreg_kwargs["max_iter"])
        layer_res: dict[str, Any] = {
            "layer": int(layer_idx),
            "solver": {
                "logreg_2way_n_iter": n_iter_2,
                "logreg_2way_converged": all(i < max_it for i in n_iter_2) if n_iter_2 else True,
                "logreg_3way_n_iter": n_iter_3,
                "logreg_3way_converged": all(i < max_it for i in n_iter_3) if n_iter_3 else True,
            },
            "strata": {},
        }
        for s in STRATA:
            m = strata_masks[s]
            n = int(m.sum())
            if n < 2:
                layer_res["strata"][s] = {"n": n}
                continue
            rho = float(spearmanr(pred_cont[m], test_y_cont[m]).statistic)
            r2 = float(r2_score(test_y_cont[m], pred_cont[m]))
            layer_res["strata"][s] = {
                "n": n,
                "ridge_spearman_rho": rho,
                "ridge_r2": r2,
                "logreg_acc_2way": float(np.mean(pred_2[m] == test_y2[m])),
                "logreg_acc_3way": float(np.mean(pred_3[m] == test_y_disc[m])),
            }
        per_layer.append(layer_res)
        all_s = layer_res["strata"].get("all", {})
        print(
            f"[probe] layer {layer_idx} ({pos + 1}/{len(layer_indices)}): "
            f"all rho={all_s.get('ridge_spearman_rho', float('nan')):.3f} "
            f"2w={100 * all_s.get('logreg_acc_2way', float('nan')):.2f}% "
            f"3w={100 * all_s.get('logreg_acc_3way', float('nan')):.2f}%",
            flush=True,
        )
        del x_tr, x_te, ridge, clf2, clf3
        gc.collect()

    best_by_stratum: dict[str, dict[str, Any]] = {}
    for s in STRATA:
        valid_layers = [
            row for row in per_layer if np.isfinite(row["strata"].get(s, {}).get("ridge_spearman_rho", float("nan")))
        ]
        if valid_layers:
            best_row = max(valid_layers, key=lambda r: r["strata"][s]["ridge_spearman_rho"])
            best_by_stratum[s] = {"layer": best_row["layer"], **best_row["strata"][s]}

    return {"per_layer": per_layer, "best_by_stratum": best_by_stratum}


def _align_shard_metas_to_helsinki(
    shard_meta: Sequence[dict[str, Any]],
    helsinki_split_path: str | Path,
) -> tuple[list[WordMeta], list[Any]]:
    utts = load_helsinki_split(helsinki_split_path)
    needed_ids = {row["file_id"] for row in shard_meta}
    filtered_utts = [u for u in utts if u.file_id in needed_ids]
    tagged = tag_utterances_pos(filtered_utts)
    lookup: dict[tuple[str, int], WordMeta] = {}
    for utt_metas in tagged:
        for wm in utt_metas:
            lookup[(wm.file_id, wm.word_idx)] = wm

    aligned: list[WordMeta] = []
    for row in shard_meta:
        key = (row["file_id"], int(row["word_idx"]))
        if key not in lookup:
            raise KeyError(f"shard word {key} not found in {helsinki_split_path}")
        aligned.append(lookup[key])
    return aligned, filtered_utts


def render_e0_readme(report: dict[str, Any]) -> str:
    """Render plain-English Markdown summary for E0."""
    model = report["model_name"]
    lines = [
        f"# E0: Attention, Surprisal & Hidden-State Prosody Probe (`{model}`)",
        "",
        f"- Test words evaluated: **{report['n_test_words']:,}** across **{report['n_test_speakers']}** speakers.",
    ]
    if report.get("n_train_words"):
        lines.append(
            f"- Train words (for linear probes): **{report['n_train_words']:,}** across **{report['n_train_speakers']}** speakers "
            f"(speaker overlap with test: **{report['speaker_overlap_count']}**)."
        )

    lines += ["", "## Verdict (Stop-Early Check)", f"- {report['verdict']}", ""]

    if report.get("word_majority_baseline"):
        lines += [
            "## Word-Majority Baseline",
            "",
            "| Stratum | Words | 2-way Acc | 3-way Acc | OOV% |",
            "|---|---:|---:|---:|---:|",
        ]
        for s in STRATA:
            b = report["word_majority_baseline"].get(s, {})
            if b.get("n", 0) == 0:
                continue
            lines.append(
                f"| `{s}` | {b['n']:,} | {100*b['acc_2way']:.2f}% | {100*b['acc_3way']:.2f}% | {100*b['oov_rate']:.1f}% |"
            )
        lines.append("")

    lines += [
        "## Controls & Surprisal vs. CWT Continuous Prominence",
        "",
        "| Stratum | Words | `rel_pos` $\\rho$ | `-zipf_freq` $\\rho$ | `surprisal_sum` $\\rho$ (partial $\\rho$) | `surprisal_mean` $\\rho$ (partial $\\rho$) | Surprisal 1D 2-way / 3-way |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in STRATA:
        sr = report["surprisal"].get(s, {})
        if sr.get("n", 0) < 4:
            continue
        lines.append(
            f"| `{s}` | {sr['n']:,} | {sr['ctrl_rel_pos_rho']:.3f} | {sr['ctrl_neg_zipf_rho']:.3f} | "
            f"{sr['surprisal_sum_rho']:.3f} ({sr['surprisal_sum_partial_rho']:.3f}) | "
            f"{sr['surprisal_mean_rho']:.3f} ({sr['surprisal_mean_partial_rho']:.3f}) | "
            f"{100*sr['probe_sum']['acc_2way']:.1f}% / {100*sr['probe_sum']['acc_3way']:.1f}% |"
        )
    lines.append("")

    if report.get("attention"):
        lines += [
            "## Incoming Attention vs. CWT Prominence (with Sink-Exclusion Ablation)",
            "",
            "| Stratum | Metric | Best Layer Mean $\\rho$ (partial) | In-Sample Best Head $\\rho$ (L,H) | Split-Half CV Held-Out $\\rho$ (partial) |",
            "|---|---|---:|---:|---:|",
        ]
        for s in STRATA:
            sa = report["attention"].get(s, {})
            for k in ATTENTION_KEYS:
                ak = sa.get(k, {})
                if not ak or ak.get("n", 0) < 10:
                    continue
                bl = ak["best_layer_mean"]
                ih = ak["insample_best_head"]
                cv = ak.get("split_half_cv_best_head", {})
                cv_str = (
                    f"{cv['held_out_aligned_rho_mean']:.3f} ({cv['held_out_aligned_partial_rho_mean']:.3f})"
                    if cv
                    else "n/a"
                )
                lines.append(
                    f"| `{s}` | `{k}` | {bl['spearman_rho']:.3f} ({bl['partial_spearman_rho']:.3f}) [L{bl['layer']}] | "
                    f"{ih['spearman_rho']:.3f} (L{ih['layer']},H{ih['head']}) | {cv_str} |"
                )
        lines.append("")
        if report.get("sink_exclusion_delta"):
            lines.append("### Sink-Exclusion Delta (`raw_strict_nosink - raw_strict_allsink`, by `|rho|`)")
            for s, delta in report["sink_exclusion_delta"].items():
                lines.append(
                    f"- `{s}`: layer-mean delta = `{delta['layer_mean_abs_delta']:+.3f}`, "
                    f"in-sample best-head delta = `{delta['best_head_abs_delta']:+.3f}`"
                )
            lines.append("")

    if report.get("hidden_state_probes"):
        lines += [
            "## Frozen Hidden-State Linear Probes (Exploratory Test-Selected Best Layer per Stratum)",
            "",
            "Note: `Best Layer` maximizes test-set Ridge $\\rho$ within each stratum (exploratory); see the full per-layer profile below.",
            "",
            "| Stratum | Best Layer | Ridge $\\rho$ | Ridge $R^2$ | 2-way Acc | 3-way Acc |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for s in STRATA:
            b = report["hidden_state_probes"]["best_by_stratum"].get(s)
            if not b:
                continue
            lines.append(
                f"| `{s}` | L{b['layer']} | {b['ridge_spearman_rho']:.3f} | {b['ridge_r2']:.3f} | "
                f"{100*b['logreg_acc_2way']:.2f}% | {100*b['logreg_acc_3way']:.2f}% |"
            )
        lines += [
            "",
            "### Full Per-Layer Profile (`all` & `internal_content`)",
            "",
            "| Layer | `all` Ridge $\\rho$ | `all` 3-way | `internal_content` Ridge $\\rho$ | `internal_content` $R^2$ | `internal_content` 3-way |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
        for row in report["hidden_state_probes"].get("per_layer", []):
            a = row["strata"].get("all", {})
            ic = row["strata"].get("internal_content", {})
            if "ridge_spearman_rho" not in a or "ridge_spearman_rho" not in ic:
                continue
            lines.append(
                f"| L{row['layer']} | {a['ridge_spearman_rho']:.3f} | {100*a['logreg_acc_3way']:.2f}% | "
                f"{ic['ridge_spearman_rho']:.3f} | {ic['ridge_r2']:.3f} | {100*ic['logreg_acc_3way']:.2f}% |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_e0_probe(
    *,
    test_shards_dir: str | Path,
    test_split_path: str | Path,
    out_dir: str | Path,
    train_shards_dir: str | Path | None = None,
    train_split_path: str | Path | None = None,
    ridge_alpha: float = 100.0,
    probe_layers: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Run full E0 CPU analysis and linear probes and write ``report.json`` + ``README.md``."""
    from scipy.stats import spearmanr
    from wordfreq import zipf_frequency

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_shards = load_extracted_shards(test_shards_dir)
    test_metas, test_utts = _align_shard_metas_to_helsinki(test_shards.meta, test_split_path)
    test_speakers = [m.speaker_id for m in test_metas]
    y_cont = np.array([m.prom_cont for m in test_metas], dtype=np.float64)
    y_disc = np.array([m.prom_disc for m in test_metas], dtype=np.int32)
    y_2way = (y_disc >= 1).astype(np.int32)
    rel_pos = np.array([m.rel_pos for m in test_metas], dtype=np.float64)
    zipf_freq = np.array([zipf_frequency(m.word.lower(), "en") for m in test_metas], dtype=np.float64)
    controls = np.column_stack([rel_pos, zipf_freq])

    train_shards: LoadedShards | None = None
    train_y_cont: np.ndarray | None = None
    train_y_disc: np.ndarray | None = None
    train_y_2way: np.ndarray | None = None
    speaker_overlap: set[str] = set()
    if train_shards_dir is not None:
        train_shards = load_extracted_shards(train_shards_dir)
        train_speakers = {row["speaker_id"] for row in train_shards.meta}
        speaker_overlap = train_speakers & set(test_speakers)
        train_y_cont = np.array([float(row["prom_cont"]) for row in train_shards.meta], dtype=np.float64)
        train_y_disc = np.array([int(row["prom_disc"]) for row in train_shards.meta], dtype=np.int32)
        train_y_2way = (train_y_disc >= 1).astype(np.int32)

    # Word-majority baseline if train split is available.
    wm_baseline: dict[str, Any] | None = None
    if train_split_path is not None:
        train_utts = load_helsinki_split(train_split_path)
        # Re-group test_metas by utterance matching test_utts order.
        by_fid: dict[str, list[WordMeta]] = {}
        for m in test_metas:
            by_fid.setdefault(m.file_id, []).append(m)
        ordered_utts = [u for u in test_utts if u.file_id in by_fid]
        ordered_metas = [by_fid[u.file_id] for u in ordered_utts]
        wm_baseline = word_majority_baseline(train_utts, ordered_utts, test_metas=ordered_metas)

    # Surprisal & controls per stratum.
    surprisal_results: dict[str, Any] = {}
    for s in STRATA:
        mask = stratum_mask(test_metas, s)
        n = int(mask.sum())
        if n < 4:
            surprisal_results[s] = {"n": n}
            continue
        yc = y_cont[mask]
        yd = y_disc[mask]
        y2 = y_2way[mask]
        ctrl = controls[mask]
        spks = [spk for spk, keep in zip(test_speakers, mask, strict=True) if keep]

        def _corr(arr: np.ndarray) -> tuple[float, float]:
            v = np.isfinite(arr) & np.isfinite(yc)
            if int(v.sum()) < 4 or np.std(arr[v]) == 0.0:
                return float("nan"), float("nan")
            rho = float(spearmanr(arr[v], yc[v]).statistic)
            prho, _ = partial_spearman_rho(arr, yc, ctrl)
            return rho, prho

        s_sum_rho, s_sum_prho = _corr(test_shards.surprisal_sum[mask])
        s_mean_rho, s_mean_prho = _corr(test_shards.surprisal_mean[mask])
        pos_rho = float(spearmanr(rel_pos[mask], yc).statistic) if np.std(rel_pos[mask]) > 0 else float("nan")
        neg_zipf_rho = float(spearmanr(-zipf_freq[mask], yc).statistic) if np.std(zipf_freq[mask]) > 0 else float("nan")

        probe_sum = evaluate_surprisal_1d_probe(
            test_shards.surprisal_sum[mask],
            y2,
            yd,
            spks,
            x_train=train_shards.surprisal_sum if train_shards is not None else None,
            y2_train=train_y_2way,
            y3_train=train_y_disc,
        )
        surprisal_results[s] = {
            "n": n,
            "ctrl_rel_pos_rho": pos_rho,
            "ctrl_neg_zipf_rho": neg_zipf_rho,
            "surprisal_sum_rho": s_sum_rho,
            "surprisal_sum_partial_rho": s_sum_prho,
            "surprisal_mean_rho": s_mean_rho,
            "surprisal_mean_partial_rho": s_mean_prho,
            "probe_sum": probe_sum,
        }

    # Incoming attention evaluation per stratum.
    # For `*_nosink` metrics, also exclude position-0 words (`is_first_token=True`) because
    # models without an explicit BOS token (e.g. Qwen3) turn token 0 into an attention sink.
    is_first_token = np.array([bool(row.get("is_first_token", False)) for row in test_shards.meta], dtype=bool)
    attention_results: dict[str, Any] = {}
    sink_deltas: dict[str, dict[str, float]] = {}
    if test_shards.attention:
        for s in STRATA:
            base_mask = stratum_mask(test_metas, s)
            attention_results[s] = {}
            for k in ATTENTION_KEYS:
                if k not in test_shards.attention:
                    continue
                mask = (base_mask & (~is_first_token)) if k.endswith("_nosink") else base_mask
                spks = [spk for spk, keep in zip(test_speakers, mask, strict=True) if keep]
                tr_attn = train_shards.attention.get(k) if train_shards is not None else None
                attention_results[s][k] = evaluate_attention_metric(
                    test_shards.attention[k][mask],
                    y_cont[mask],
                    controls[mask],
                    spks,
                    train_attn_arr=tr_attn,
                    train_y_cont=train_y_cont,
                )
            if "raw_strict_nosink" in attention_results[s] and "raw_strict_allsink" in attention_results[s]:
                ns = attention_results[s]["raw_strict_nosink"]
                al = attention_results[s]["raw_strict_allsink"]
                if "best_layer_mean" in ns and "best_layer_mean" in al:
                    sink_deltas[s] = {
                        "layer_mean_abs_delta": abs(ns["best_layer_mean"]["spearman_rho"])
                        - abs(al["best_layer_mean"]["spearman_rho"]),
                        "best_head_abs_delta": abs(ns["insample_best_head"]["spearman_rho"])
                        - abs(al["insample_best_head"]["spearman_rho"]),
                    }

    # Frozen hidden-state linear probes.
    # Free large attention arrays before fitting high-dimensional linear probes.
    test_shards.attention.clear()
    if train_shards is not None:
        train_shards.attention.clear()
    hidden_probe_results: dict[str, Any] | None = None
    if train_shards is not None and train_y_cont is not None and train_y_disc is not None:
        all_layers = [int(x) for x in test_shards.manifest["hidden_layers"]]
        if [int(x) for x in train_shards.manifest.get("hidden_layers", [])] != all_layers:
            raise ValueError("train and test shards have different hidden_layers")
        if probe_layers is not None:
            wanted = set(int(x) for x in probe_layers)
            keep_pos = [i for i, lyr in enumerate(all_layers) if lyr in wanted]
            if not keep_pos:
                raise ValueError(f"none of probe_layers {sorted(wanted)} found in shard layers {all_layers}")
            tr_h = train_shards.hidden_states[:, keep_pos, :]
            te_h = test_shards.hidden_states[:, keep_pos, :]
            sel_layers = [all_layers[i] for i in keep_pos]
        else:
            tr_h = train_shards.hidden_states
            te_h = test_shards.hidden_states
            sel_layers = all_layers
        hidden_probe_results = evaluate_hidden_state_probes(
            tr_h,
            train_y_cont,
            train_y_disc,
            te_h,
            y_cont,
            y_disc,
            test_metas,
            sel_layers,
            ridge_alpha=ridge_alpha,
        )

    # Stop-early verdict based on internal_content partial rho.
    ic_surp = surprisal_results.get("internal_content", {}).get("surprisal_sum_partial_rho", float("nan"))
    ic_vwa_cv = (
        attention_results.get("internal_content", {})
        .get("vwa_strict_nosink", {})
        .get("split_half_cv_best_head", {})
        .get("held_out_aligned_partial_rho_mean", float("nan"))
    )
    if np.isfinite(ic_vwa_cv) and abs(ic_vwa_cv) >= 0.15:
        verdict = (
            f"SIGNAL: VWA incoming attention (strict, no-sink) retains held-out partial rho={ic_vwa_cv:.3f} "
            f"on internal content words beyond position/frequency controls (surprisal partial rho={ic_surp:.3f})."
        )
    elif np.isfinite(ic_vwa_cv):
        verdict = (
            f"NULL / WEAK ATTENTION SIGNAL: VWA incoming attention held-out partial rho={ic_vwa_cv:.3f} "
            f"on internal content words (surprisal partial rho={ic_surp:.3f}); check hidden-state probes for text-side ceiling."
        )
    elif test_shards.attention:
        verdict = (
            f"INCONCLUSIVE (too few speakers for split-half CV): internal content surprisal partial rho={ic_surp:.3f}."
        )
    else:
        verdict = (
            f"Surprisal-only / hidden-state run (no attention extracted); internal content surprisal partial rho={ic_surp:.3f}."
        )

    report: dict[str, Any] = {
        "model_name": test_shards.manifest.get("model_name", ""),
        "n_test_words": len(test_metas),
        "n_test_speakers": len(set(test_speakers)),
        "n_train_words": len(train_shards.meta) if train_shards is not None else 0,
        "n_train_speakers": len({r["speaker_id"] for r in train_shards.meta}) if train_shards is not None else 0,
        "speaker_overlap_count": len(speaker_overlap),
        "verdict": verdict,
        "word_majority_baseline": wm_baseline,
        "surprisal": surprisal_results,
        "attention": attention_results,
        "sink_exclusion_delta": sink_deltas,
        "hidden_state_probes": hidden_probe_results,
    }

    (out_path / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_path / "README.md").write_text(render_e0_readme(report), encoding="utf-8")
    return report


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E0: CPU analysis and linear probes on extracted shards")
    parser.add_argument("--test-shards", required=True, help="Directory with extracted test shards")
    parser.add_argument("--test-split", required=True, help="Original Helsinki test .txt split for POS tagging")
    parser.add_argument("--out-dir", required=True, help="Output directory for report.json and README.md")
    parser.add_argument("--train-shards", default=None, help="Optional directory with extracted train shards")
    parser.add_argument("--train-split", default=None, help="Optional Helsinki train .txt split for word-majority baseline")
    parser.add_argument("--ridge-alpha", type=float, default=100.0, help="Ridge regularization alpha (default: 100.0)")
    parser.add_argument(
        "--probe-layers",
        default=None,
        help="Optional comma-separated subset of extracted hidden layers to fit linear probes on",
    )
    args = parser.parse_args(argv)

    probe_layers = (
        [int(x.strip()) for x in args.probe_layers.split(",") if x.strip()]
        if args.probe_layers
        else None
    )
    report = run_e0_probe(
        test_shards_dir=args.test_shards,
        test_split_path=args.test_split,
        out_dir=args.out_dir,
        train_shards_dir=args.train_shards,
        train_split_path=args.train_split,
        ridge_alpha=args.ridge_alpha,
        probe_layers=probe_layers,
    )
    print(f"E0 probe complete -> {args.out_dir}\nVerdict: {report['verdict']}")


if __name__ == "__main__":
    main()
