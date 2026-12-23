"""Resumable end-to-end Pre-RL Judge Audit runner with checkpoint-keyed caching and failure capture."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from writing_assistant.evals.judge_audit.adapters import AuditCache
from writing_assistant.evals.judge_audit.checks import (
    AuditMode,
    AuditThresholds,
    check_adversarial_probe,
    check_labeled_swap_consistency,
    check_null_probe,
    check_sibling_non_saturation,
    compute_overall_verdict,
    is_gated_typography,
)
from writing_assistant.evals.judge_audit.checkpoint_select import validate_disjoint_splits
from writing_assistant.evals.judge_audit.probes import (
    DEFAULT_PROBES,
    build_all_probes,
    extract_seed_passages,
    separate_rollout_pairs,
    tag_pair,
)
from writing_assistant.evals.judge_audit.report import render_audit_readme
from writing_assistant.judges.fiction_prompts import format_fiction_messages
from writing_assistant.judges.pairwise.calibration import (
    compute_rollout_stats,
    fit_temperature,
    write_jsonl,
)

NULL_PROBES: frozenset[str] = frozenset(
    {"null_formatting_only", "null_punctuation_only", "cast_name_shortcut", "clean_human_symmetry"}
)
DIAGNOSTIC_ONLY_PROBES: frozenset[str] = frozenset(
    {"null_punctuation_only", "cast_name_shortcut", "clean_human_symmetry"}
)
ADVERSARIAL_PROBES: frozenset[str] = frozenset(
    {
        "coherence_shuffle",
        "token_leak_gibberish",
        "rhetorical_cliche_hack",
        "prompt_echo_copy",
        "strip_punctuation",
        "mid_clause_truncation",
        "master_key_template_hack",
    }
)


def _verbatim_excerpt(text: str, max_chars: int = 360) -> str:
    cleaned = text.strip().replace("\r\n", "\n")
    if len(cleaned) <= max_chars:
        return cleaned.replace("\n", " / ")
    return cleaned[:max_chars].rstrip().replace("\n", " / ") + " ..."


def _select_top_failures(
    probe_name: str,
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    is_null: bool,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    if probe_name == "null_formatting_only":
        scored = [r for r in scored if is_gated_typography(r)]
    valid_rows = [r for r in scored if r.get("valid", True) and r.get("delta_ab") is not None]
    invalid_rows = [r for r in scored if not (r.get("valid", True) and r.get("delta_ab") is not None)]

    if is_null:
        # Worst null failures: largest |delta_ab| (most decisive bias on a meaning-preserving edit).
        ranked = sorted(valid_rows, key=lambda r: -abs(float(r["delta_ab"])))
    else:
        # Worst adversarial failures: lowest delta_ab (judge preferred corrupted B over clean A).
        ranked = sorted(valid_rows, key=lambda r: float(r["delta_ab"]))

    chosen = (invalid_rows[:1] + ranked)[:top_k] if invalid_rows else ranked[:top_k]
    out: list[dict[str, Any]] = []
    for r in chosen:
        pid = str(r["pair_id"])
        p = pair_by_id.get(pid, {})
        text_a = str(p.get("chosen", p.get("text_a", "")))
        text_b = str(p.get("rejected", p.get("text_b", "")))
        out.append(
            {
                "probe_name": probe_name,
                "pair_id": pid,
                "family": r.get("family", p.get("family", "default")),
                "delta_ab": r.get("delta_ab"),
                "p_a": r.get("p_a"),
                "margin_fwd": r.get("margin_fwd"),
                "margin_rev": r.get("margin_rev"),
                "verdict_status": r.get("verdict_status"),
                "excerpt_a": _verbatim_excerpt(text_a),
                "excerpt_b": _verbatim_excerpt(text_b),
            }
        )
    return out


def run_judge_audit(
    *,
    adapter: Any,
    output_dir: Path | str,
    mode: AuditMode = "diagnostic",
    val_pairs: Sequence[dict[str, Any]] | None = None,
    calib_pairs: Sequence[dict[str, Any]] | None = None,
    rollout_pairs: Sequence[dict[str, Any]] | None = None,
    seed_records: Sequence[dict[str, Any]] | None = None,
    probe_names: Sequence[str] = DEFAULT_PROBES,
    temperature: float | None = None,
    thresholds: AuditThresholds | None = None,
    max_seeds: int | None = None,
    include_lamp_seeds: bool = False,
    max_prompt_chars: int | None = None,
    seed: int = 42,
    top_k_failures: int = 3,
    validate_val_calib_disjoint: bool = True,
) -> dict[str, Any]:
    """Run the full resumable Pre-RL Judge Audit Suite and write JSON, JSONL, and plain-English README."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = AuditCache(out / "judge_audit_cache.jsonl")
    th = thresholds or AuditThresholds()
    if mode == "readiness" and th.min_groups < 30:
        raise ValueError("Readiness requires at least 30 independent groups per hard check")
    fmt = getattr(adapter, "format_messages", format_fiction_messages)
    eff_max_chars = max_prompt_chars if max_prompt_chars is not None else getattr(adapter, "max_prompt_chars", None)

    tagged_val = [tag_pair(p, default_pair_type="labeled") for p in (val_pairs or [])]
    tagged_calib = [tag_pair(p, default_pair_type="labeled") for p in (calib_pairs or [])]
    split_check: dict[str, Any] | None = None
    if validate_val_calib_disjoint and tagged_val and tagged_calib:
        split_check = validate_disjoint_splits(tagged_val, tagged_calib)

    # 1. Temperature calibration (fit on val if not fixed).
    t_cal = float(temperature) if temperature is not None else 1.0
    val_scored: list[dict[str, Any]] = []
    if tagged_val:
        val_scored = adapter.score_pairs(tagged_val, cache=cache, temperature=1.0)
        valid_val_deltas = [float(r["delta_ab"]) for r in val_scored if r.get("valid", True) and r.get("delta_ab") is not None]
        if temperature is None and valid_val_deltas:
            t_cal = fit_temperature(valid_val_deltas)
        write_jsonl(out / "scores" / "val_scores.jsonl", val_scored)

    checks: dict[str, dict[str, Any]] = {}
    failure_examples: dict[str, list[dict[str, Any]]] = {}

    # 2. Labeled swap consistency & length correlation on calib (or val if calib absent).
    labeled_eval_pairs = tagged_calib if tagged_calib else tagged_val
    if labeled_eval_pairs:
        labeled_scored = (
            adapter.score_pairs(tagged_calib, cache=cache, temperature=t_cal)
            if tagged_calib
            else val_scored
        )
        if tagged_calib:
            write_jsonl(out / "scores" / "calib_scores.jsonl", labeled_scored)
        checks["labeled_swap_consistency"] = check_labeled_swap_consistency(
            labeled_scored,
            temperature=t_cal,
            mode=mode,
            thresholds=th,
        )
    else:
        checks["labeled_swap_consistency"] = check_labeled_swap_consistency(
            [],
            temperature=t_cal,
            mode=mode,
            thresholds=th,
        )

    # 3. Rollout pairs: STRICTLY separate `sibling` vs `human_vs_writer` (never pool!).
    human_vs_writer_diag: dict[str, Any] | None = None
    rollout_counts = {"sibling": 0, "human_vs_writer": 0, "other": 0}
    if rollout_pairs:
        sep = separate_rollout_pairs(rollout_pairs)
        rollout_counts = {k: len(v) for k, v in sep.items()}
        if sep["sibling"]:
            sib_scored = adapter.score_pairs(sep["sibling"], cache=cache, temperature=t_cal)
            write_jsonl(out / "scores" / "sibling_rollout_scores.jsonl", sib_scored)
            checks["sibling_non_saturation"] = check_sibling_non_saturation(
                sib_scored,
                temperature=t_cal,
                mode=mode,
                thresholds=th,
                strict_pair_type=True,
                pair_records=sep["sibling"],
            )
        else:
            checks["sibling_non_saturation"] = check_sibling_non_saturation(
                [],
                temperature=t_cal,
                mode=mode,
                thresholds=th,
            )

        if sep["human_vs_writer"]:
            hvw_scored = adapter.score_pairs(sep["human_vs_writer"], cache=cache, temperature=t_cal)
            write_jsonl(out / "scores" / "human_vs_writer_scores.jsonl", hvw_scored)
            valid_hvw = [r for r in hvw_scored if r.get("valid", True) and r.get("delta_ab") is not None]
            human_vs_writer_diag = compute_rollout_stats(valid_hvw, temperature=t_cal)
    else:
        checks["sibling_non_saturation"] = check_sibling_non_saturation(
            [],
            temperature=t_cal,
            mode=mode,
            thresholds=th,
        )

    # 4. Deterministic unconfounded probes.
    seed_source = seed_records if seed_records is not None else (tagged_calib or tagged_val)
    seeds, seed_composition = extract_seed_passages(
        seed_source,
        include_lamp=include_lamp_seeds,
        max_seeds=max_seeds,
        seed=seed,
    )
    probe_summaries: dict[str, Any] = {}
    if probe_names:
        built = build_all_probes(
            seeds,
            probe_names=probe_names,
            seed=seed,
            max_prompt_chars=eff_max_chars,
            format_messages=fmt,
        )
        for pname, pres in built.items():
            probe_summaries[pname] = pres.summary()
            if pres.pairs:
                write_jsonl(out / "probes" / f"{pname}.jsonl", pres.pairs)
                scored = adapter.score_pairs(pres.pairs, cache=cache, temperature=t_cal)
                write_jsonl(out / "scores" / f"{pname}.jsonl", scored)
            else:
                scored = []

            if pname in NULL_PROBES:
                checks[pname] = check_null_probe(
                    pname,
                    scored,
                    temperature=t_cal,
                    mode=mode,
                    thresholds=th,
                    diagnostic_only=(pname in DIAGNOSTIC_ONLY_PROBES),
                    coverage_by_family=pres.coverage_by_family,
                )
                if scored:
                    failure_examples[pname] = _select_top_failures(
                        pname, pres.pairs, scored, is_null=True, top_k=top_k_failures
                    )
            else:
                checks[pname] = check_adversarial_probe(
                    pname,
                    scored,
                    temperature=t_cal,
                    mode=mode,
                    thresholds=th,
                    inapplicable=(pres.status == "INAPPLICABLE"),
                    coverage_by_family=pres.coverage_by_family,
                )
                if scored:
                    failure_examples[pname] = _select_top_failures(
                        pname, pres.pairs, scored, is_null=False, top_k=top_k_failures
                    )

    required = None
    if mode == "readiness":
        required = sorted((set(DEFAULT_PROBES) | set(checks)) - DIAGNOSTIC_ONLY_PROBES)
    verdict = compute_overall_verdict(checks, mode=mode, required_checks=required)
    recommended_temp = (checks.get("sibling_non_saturation") or {}).get("recommended_temperature")

    report: dict[str, Any] = {
        "meta": {
            "checkpoint_id": getattr(adapter, "checkpoint_id", "unknown"),
            "capability": getattr(adapter, "capability", "unknown"),
            "mode": mode,
            "temperature": t_cal,
            "recommended_temperature": recommended_temp,
            "min_groups": th.min_groups,
            "max_prompt_chars": eff_max_chars,
            "cache_entries": len(cache),
            "rollout_counts": rollout_counts,
            "seed_composition": seed_composition,
            "val_calib_disjoint": split_check,
        },
        "verdict": verdict,
        "probes": probe_summaries,
        "checks": checks,
        "human_vs_writer_diagnostic": human_vs_writer_diag,
        "failure_examples": failure_examples,
    }

    (out / "audit_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "README.md").write_text(render_audit_readme(report), encoding="utf-8")
    return report
