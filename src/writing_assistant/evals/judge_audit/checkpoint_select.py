"""Disjoint val/calib ordered checkpoint selector for Pre-RL Judge Audits.

Selection rule:
1. Enforce disjoint `group_id`s between `val` and `calib` splits.
2. Reject any checkpoint failing hard gates or required labeled slice floors (returns `None` if all fail).
3. Rank surviving checkpoints by fixed primary held-out `val` metric.
4. Break ties (within `tie_tol`) by ECE -> flip_rate -> sibling `std_p`.
5. `eval_loss` is recorded as diagnostic metadata ONLY and never used for ranking.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_LOWER_IS_BETTER: frozenset[str] = frozenset({"nll", "brier", "ece", "flip_rate"})


def _extract_group_ids(records: Sequence[dict[str, Any]]) -> set[str]:
    return {str(r.get("group_id") or r.get("seed_id") or r.get("pair_id")) for r in records}


def validate_disjoint_splits(
    val_records: Sequence[dict[str, Any]],
    calib_records: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Verify `val` and `calib` share zero `group_id`s; raise `ValueError` on leakage."""
    val_groups = _extract_group_ids(val_records)
    calib_groups = _extract_group_ids(calib_records)
    overlap = sorted(val_groups & calib_groups)
    if overlap:
        sample = ", ".join(overlap[:10])
        raise ValueError(
            f"val/calib split leakage: {len(overlap)} shared group_id(s) (e.g. {sample})"
        )
    return {
        "disjoint": True,
        "val_groups": len(val_groups),
        "calib_groups": len(calib_groups),
        "overlap_count": 0,
    }


def _lookup_slice_metric(
    val_metrics: dict[str, Any],
    slice_name: str,
    metric_name: str,
) -> float | None:
    for container_key in ("by_bucket", "by_subsource", "slices"):
        container = val_metrics.get(container_key)
        if isinstance(container, dict) and slice_name in container:
            val = container[slice_name].get(metric_name)
            return float(val) if val is not None else None
    return None


def _get_overall_metric(metrics: dict[str, Any], key: str) -> float | None:
    if not metrics:
        return None
    overall = metrics.get("overall", metrics)
    if key in overall and overall[key] is not None:
        return float(overall[key])
    # Strip optional `val_` prefix.
    if key.startswith("val_"):
        bare = key[4:]
        if bare in overall and overall[bare] is not None:
            return float(overall[bare])
    return None


def select_checkpoint(
    candidates: Sequence[dict[str, Any]],
    *,
    primary_metric: str = "auc",
    slice_floors: dict[str, tuple[str, float]] | None = None,
    tie_tol: float = 1e-4,
    val_records: Sequence[dict[str, Any]] | None = None,
    calib_records: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Select the best checkpoint using the ordered gate -> primary val -> tie-break rule.

    Returns a dict with:
    - `selected`: `checkpoint_id` of the winner, or `None` if no candidate passes all gates/floors.
    - `ranking`: ordered list of surviving candidates (best first) with diagnostic `eval_loss`.
    - `rejected`: list of rejected candidates with explicit rejection reasons.
    """
    split_check: dict[str, Any] | None = None
    if val_records is not None and calib_records is not None:
        split_check = validate_disjoint_splits(val_records, calib_records)

    bare_metric = primary_metric[4:] if primary_metric.startswith("val_") else primary_metric
    lower_is_better = bare_metric in _LOWER_IS_BETTER

    surviving: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for cand in candidates:
        cid = str(cand["checkpoint_id"])
        reasons: list[str] = []

        # Optional per-candidate disjointness check if raw splits are attached.
        if cand.get("val_records") is not None and cand.get("calib_records") is not None:
            validate_disjoint_splits(cand["val_records"], cand["calib_records"])

        gates_passed = cand.get("gates_passed")
        verdict = cand.get("audit_verdict")
        if gates_passed is False or verdict in ("FAIL", "INCOMPLETE"):
            reasons.append(f"failed_gates (gates_passed={gates_passed}, verdict={verdict})")
        elif gates_passed is None and verdict not in ("PASS", "PASS_WITH_WARNINGS"):
            reasons.append(f"unverified_gates (verdict={verdict})")

        val_metrics = cand.get("val_metrics") or {}
        primary_val = _get_overall_metric(val_metrics, primary_metric)
        if primary_val is None:
            reasons.append(f"missing_primary_metric ({primary_metric})")

        if slice_floors:
            for sname, (mname, floor) in slice_floors.items():
                observed = _lookup_slice_metric(val_metrics, sname, mname)
                if observed is None:
                    reasons.append(f"missing_slice ({sname}.{mname})")
                elif observed < floor:
                    reasons.append(f"slice_floor_failed ({sname}.{mname}={observed:.4f} < {floor:.4f})")

        calib_metrics = cand.get("calib_metrics") or val_metrics
        sibling_metrics = cand.get("sibling_metrics") or {}
        ece = _get_overall_metric(calib_metrics, "ece")
        flip_rate = _get_overall_metric(calib_metrics, "flip_rate")
        sib_std_p = _get_overall_metric(sibling_metrics, "std_p")

        entry = {
            "checkpoint_id": cid,
            "primary_metric": primary_metric,
            "primary_value": primary_val,
            "ece": ece,
            "flip_rate": flip_rate,
            "sibling_std_p": sib_std_p,
            "eval_loss_diagnostic": cand.get("eval_loss"),
            "audit_verdict": verdict,
        }

        if reasons:
            rejected.append({**entry, "reasons": reasons})
        else:
            surviving.append(entry)

    if not surviving:
        return {
            "selected": None,
            "primary_metric": primary_metric,
            "split_check": split_check,
            "ranking": [],
            "rejected": rejected,
        }

    # Find best primary metric to apply tie_tol cleanly around the top primary score.
    if lower_is_better:
        best_primary = min(float(e["primary_value"]) for e in surviving)
    else:
        best_primary = max(float(e["primary_value"]) for e in surviving)

    def _primary_dist(e: dict[str, Any]) -> float:
        pv = float(e["primary_value"])
        return (pv - best_primary) if lower_is_better else (best_primary - pv)

    def _sort_key(e: dict[str, Any]) -> tuple[int, float, float, float, float, str]:
        dist = _primary_dist(e)
        in_tie_band = 0 if dist <= tie_tol else 1
        ece_k = float(e["ece"]) if e["ece"] is not None else float("inf")
        flip_k = float(e["flip_rate"]) if e["flip_rate"] is not None else float("inf")
        disp_k = -float(e["sibling_std_p"]) if e["sibling_std_p"] is not None else float("inf")
        # Inside the tie band, tie-breakers decide; outside, primary metric distance dominates.
        return (
            in_tie_band,
            0.0 if in_tie_band == 0 else dist,
            ece_k,
            flip_k,
            disp_k,
            e["checkpoint_id"],
        )

    ranking = sorted(surviving, key=_sort_key)
    return {
        "selected": ranking[0]["checkpoint_id"],
        "primary_metric": primary_metric,
        "tie_tol": tie_tol,
        "split_check": split_check,
        "ranking": ranking,
        "rejected": rejected,
    }
