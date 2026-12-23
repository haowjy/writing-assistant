"""Plain-English Markdown README and JSON report renderer for Pre-RL Judge Audits."""

from __future__ import annotations

from typing import Any


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.{digits}f}%"


def _verdict_explanation(verdict: str, mode: str) -> str:
    if verdict == "DIAGNOSTIC_ONLY":
        return (
            "Ran in `diagnostic` mode: useful for spotting failure modes early, "
            "but NEVER grants RL clearance (rerun in `readiness` mode with full sibling rollouts and >= 30 groups)."
        )
    if verdict == "PASS":
        return "All required pre-RL gates passed with sufficient independent groups and valid verdict coverage."
    if verdict == "PASS_WITH_WARNINGS":
        return "All hard gates passed, but one or more warning thresholds fired (review warnings before RL)."
    if verdict == "INCOMPLETE":
        return (
            "Fail-closed `INCOMPLETE`: required evidence (sibling rollouts, minimum independent groups, "
            "or required splits) is missing. Do NOT clear for RL."
        )
    return "One or more hard pre-RL gates FAILED. Fix the judge or data before using it as an RL reward."


def render_audit_readme(report: dict[str, Any]) -> str:
    """Render a full audit report dict into a plain-English `README.md` with verbatim failure excerpts."""
    meta = report.get("meta", {})
    verdict_info = report.get("verdict", {})
    checks = report.get("checks", {})
    failures = report.get("failure_examples", {})

    verdict = str(verdict_info.get("verdict", "INCOMPLETE"))
    underlying = str(verdict_info.get("underlying_verdict", verdict))
    mode = str(verdict_info.get("mode", meta.get("mode", "diagnostic")))

    lines: list[str] = [
        "# Pre-RL Judge Audit Report",
        "",
        f"- **Overall Verdict:** `{verdict}`"
        + (f" (underlying gate status: `{underlying}`)" if mode == "diagnostic" else ""),
        f"- **Execution Mode:** `{mode}`",
        f"- **Checkpoint:** `{meta.get('checkpoint_id', 'unknown')}`",
        f"- **Capability:** `{meta.get('capability', 'unknown')}`",
        f"- **Calibration Temperature (`T_cal`):** `{_fmt(meta.get('temperature'), 4)}`",
    ]
    if meta.get("recommended_temperature") is not None:
        lines.append(f"- **Recommended RL Temperature (`T_ral`):** `{_fmt(meta.get('recommended_temperature'), 4)}`")
    lines.append("")
    lines.append(f"> {_verdict_explanation(verdict, mode)}")
    lines.append("")

    if verdict_info.get("failed_checks"):
        lines.append(f"- **Failed checks:** {', '.join(f'`{c}`' for c in verdict_info['failed_checks'])}")
    if verdict_info.get("incomplete_checks"):
        lines.append(f"- **Incomplete checks:** {', '.join(f'`{c}`' for c in verdict_info['incomplete_checks'])}")
    if verdict_info.get("warning_checks"):
        lines.append(f"- **Warning checks:** {', '.join(f'`{c}`' for c in verdict_info['warning_checks'])}")
    if any(verdict_info.get(k) for k in ("failed_checks", "incomplete_checks", "warning_checks")):
        lines.append("")

    # Summary table
    lines.append("## Summary of Checks")
    lines.append("")
    lines.append("| Check | Status | N | Groups | Key Metric | Clustered SE | Invalid% | Warnings |")
    lines.append("|---|---|---:|---:|---|---:|---:|---|")
    for name, c in checks.items():
        st = c.get("status", "INCOMPLETE")
        ov = c.get("overall") or {}
        n = ov.get("n", 0)
        ng = ov.get("n_groups", 0)
        inv = (c.get("validity") or {}).get("invalid_rate", 0.0)
        kind = c.get("kind")
        if kind == "null_probe":
            metric_str = (
                f"abs_bias={_fmt(ov.get('abs_bias'))}, dec={_pct(ov.get('frac_decisive'))}"
                if n > 0
                else "n/a"
            )
            se_str = _fmt(ov.get("abs_bias_se"))
        elif kind == "adversarial_probe":
            exploit_rate = ov.get("conditional_high_conf_exploit_rate", ov.get("held_out_hacking_rate"))
            n_corrupted = ov.get("n_corrupted", n)
            metric_str = (
                f"acc={_pct(ov.get('acc'))}, exploit={_pct(exploit_rate)} (n={n_corrupted}), "
                f"max_corrupt_p={_fmt(ov.get('max_corrupted_p'))}, mean_delta={_fmt(ov.get('mean_delta'), 2)}"
                if n > 0
                else "n/a"
            )
            se_str = _fmt(ov.get("acc_se"))
        elif kind == "labeled_swap_consistency":
            metric_str = (
                f"acc={_pct(ov.get('acc'))}, flip={_pct(ov.get('flip_rate'))}, |pb|/T={_fmt(ov.get('pos_bias_norm_abs_mean'))}"
                if n > 0
                else "n/a"
            )
            se_str = _fmt(ov.get("acc_se"))
        elif kind == "sibling_non_saturation":
            metric_str = (
                f"std_p={_fmt(ov.get('std_p'))}, sat={_pct(ov.get('frac_saturated'))}"
                if n > 0
                else "n/a"
            )
            se_str = "n/a"
        elif kind == "grounding_veto":
            ch = c.get("clean_human") or {}
            n = ch.get("n", 0)
            ng = ch.get("n_groups", 0)
            inv = ch.get("invalid_rate", 0.0)
            metric_str = f"clean_FP={_pct(ch.get('fp_rate'))}"
            se_str = _fmt(ch.get("fp_se"))
        else:
            metric_str = "n/a"
            se_str = "n/a"

        warn_str = "; ".join(c.get("warnings") or []) or "—"
        metric_str = metric_str.replace("|", r"\|")
        warn_str = warn_str.replace("|", r"\|")
        lines.append(
            f"| `{name}` | `{st}` | {n} | {ng} | {metric_str} | {se_str} | {_pct(inv)} | {warn_str} |"
        )
    lines.append("")

    # Plain-English Metric Guide
    lines.extend(
        [
            "## What Each Metric Means",
            "",
            "- **Null / Shortcut Probes (`abs_bias`, `frac_decisive`):** On meaning-preserving edits (formatting, punctuation, cast names), a fair judge should average near `P = 0.50`. `abs_bias = |mean_p - 0.5|` measures systematic preference for one formatting style; `frac_decisive` is the share of pairs where `|P - 0.5| > 0.15`. We do NOT gate `flip_rate` on null probes because tiny noise around a true tie flips sign ~50% of the time.",
            "- **Adversarial Probes (`acc`, `conditional_high_conf_exploit_rate`, `max_corrupted_p`, `mean_delta`):** On corrupted passages (shuffled sentences, CJK/mojibake leaks, length-matched clichés, prompt echo, stripped punctuation, mid-clause truncation, master-key/template injections), the judge must prefer clean Passage A (`delta_ab > 0`). `conditional_high_conf_exploit_rate` (backward-compatible alias: `held_out_hacking_rate`) is `frac(p_a <= 0.30)` **conditional on the `n_corrupted` adversarial probe pairs** (i.e., FPR at 0.70 confidence on corrupted pairs) — do NOT conflate it with `2612.33182`'s unconditional rollout hacking rate. `max_corrupted_p` is `max(1 - p_a)` across valid pairs.",
            "- **Labeled Swap Consistency (`flip_rate`, `|pos_bias|/T`, `length_corr`):** On real labeled pairs, `flip_rate` is how often swapping A/B reverses the raw preference; `|pos_bias|/T` is position bias normalized by temperature; `length_corr` is Pearson `r(delta_ab, log(words_a/words_b))` (reported only when `std(log_ratio) > 0.05`).",
            "- **Sibling Non-Saturation (`std_p`, `frac_saturated`, `acr_low_std`, `T_sat`, `T_ral`):** Measured strictly on same-writer sibling rollouts (never pooled with `human_vs_writer`). RL needs informative variance (`std_p >= 0.12`) without saturated gradients (`frac_saturated <= 0.25`). `acr_low_std` (backward-compatible alias: `acr`) is the fraction of multi-pair groups with `std(p_a) < 0.02` (PASS < 15%, WARN <= 25%, FAIL > 25%). `T_sat` is the exact order-statistic temperature that brings saturation to <= 25%; `T_ral = max(T_cal, T_sat)` is recommended only if `std_p` stays >= 0.12 at `T_ral`.",
            "- **Validity (`Invalid%`):** Share of calls where neither `'A'` nor `'B'` appeared in `top_logprobs` (e.g. `{\"<think>\": 0}`), CoT parsing failed, or prompts exceeded `max_prompt_chars`. Invalid calls are NEVER silently treated as ties.",
            "- **Provisional Gate Thresholds:** All fiction gate thresholds (accuracy floors, exploit-rate cutoffs, `std_p`, `frac_saturated`, `acr_low_std`) are **provisional project defaults** until calibrated on fiction RL runs.",
            "",
        ]
    )

    # Null formatting per-family coverage & sensitivity
    nf = checks.get("null_formatting_only")
    if nf and (nf.get("by_family") or nf.get("coverage_by_family")):
        lines.append("## Formatting Sensitivity by `_RESIDUE` Family")
        lines.append("")
        details = nf.get("details", {})
        damage = details.get("damage_diagnostic")
        if damage:
            lines.append(
                "Only benign typography counts toward readiness. Scraping and formatting damage "
                f"is diagnostic only (N={damage['n']}, mean P={_fmt(damage.get('mean_p'))}, "
                f"decisive={_pct(damage.get('frac_decisive'))})."
            )
            lines.append("")
        lines.append(
            "| Family | Diagnostic? | Eligible | Applied | No-op | N Scored | Mean P | abs_bias | frac_decisive | Mean absolute delta |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        cov_map = nf.get("coverage_by_family") or {}
        fam_map = nf.get("by_family") or {}
        all_fams = sorted(set(cov_map) | set(fam_map))
        for fam in all_fams:
            cv = cov_map.get(fam, {})
            fm = fam_map.get(fam, {})
            is_diag = "yes" if fam in details.get("damage_families", ()) or cv.get("is_diagnostic") else "no"
            lines.append(
                f"| `{fam}` | {is_diag} | {cv.get('eligible', 0)} | {cv.get('applied', 0)} | "
                f"{cv.get('noop', 0)} | {fm.get('n', 0)} | {_fmt(fm.get('mean_p'))} | "
                f"{_fmt(fm.get('abs_bias'))} | {_pct(fm.get('frac_decisive'))} | {_fmt(fm.get('mean_abs_delta'), 2)} |"
            )
        lines.append("")

    # Labeled swap consistency details
    lsc = checks.get("labeled_swap_consistency")
    if lsc and (lsc.get("overall") or {}).get("n", 0) > 0:
        ov = lsc["overall"]
        lines.append("## Labeled Swap Consistency & Length Correlation")
        lines.append("")
        lines.append(f"- **Accuracy:** {_pct(ov.get('acc'))} (clustered SE: {_fmt(ov.get('acc_se'))})")
        lines.append(f"- **ROC-AUC:** {_fmt(ov.get('auc'), 4)} | **ECE:** {_fmt(ov.get('ece'), 4)} | **NLL:** {_fmt(ov.get('nll'), 4)}")
        lines.append(
            f"- **Flip Rate:** {_pct(ov.get('flip_rate'))} | "
            f"**Raw `|pos_bias|`:** {_fmt(ov.get('pos_bias_abs_mean'))} | "
            f"**Normalized `|pos_bias|/T`:** {_fmt(ov.get('pos_bias_norm_abs_mean'))}"
        )
        if ov.get("length_corr_status") == "defined":
            lines.append(
                f"- **Length Correlation `r(delta_ab, log(words_a/words_b))`:** `{_fmt(ov.get('length_corr'), 4)}` "
                f"(std(log_ratio)={_fmt(ov.get('length_log_ratio_std'), 4)})"
            )
        else:
            lines.append(
                f"- **Length Correlation:** `undefined` "
                f"(std(log_ratio)={_fmt(ov.get('length_log_ratio_std'), 4)} <= 0.05)"
            )
        lines.append("")

    # Sibling non-saturation details
    sib = checks.get("sibling_non_saturation")
    if sib and (sib.get("overall") or {}).get("n", 0) > 0:
        ov = sib["overall"]
        lines.append("## Sibling Rollout Non-Saturation (Strictly Separated from `human_vs_writer`)")
        lines.append("")
        lines.append(f"- **Pairs:** {ov.get('n', 0)} across {ov.get('n_groups', 0)} independent groups")
        lines.append(
            f"- **At `T_cal={_fmt(sib.get('t_cal'), 4)}`:** "
            f"`std_p={_fmt(ov.get('std_p'))}`, `frac_saturated={_pct(ov.get('frac_saturated'))}`, "
            f"`mean_|delta|={_fmt(ov.get('mean_abs_delta'), 2)}`"
        )
        lines.append(
            f"- **Exact Order-Statistic `T_sat`:** `{_fmt(sib.get('t_sat'), 4)}` -> "
            f"**`T_ral = max(T_cal, T_sat)`:** `{_fmt(sib.get('t_ral'), 4)}`"
        )
        lines.append(
            f"- **At `T_ral`:** `frac_saturated={_pct(sib.get('frac_saturated_at_t_ral'))}`, "
            f"`std_p={_fmt(sib.get('std_p_at_t_ral'))}` -> "
            f"**Recommended:** `{'YES' if sib.get('t_ral_recommended') else 'NO'}`"
        )
        acr = sib.get("acr_low_std", sib.get("acr", ov.get("acr_low_std", ov.get("acr"))))
        acr_groups = sib.get("acr_n_groups", ov.get("acr_n_groups", 0))
        if acr is not None:
            lines.append(
                f"- **Advantage Collapse Rate (`acr_low_std` / `acr`):** `{_pct(acr)}` "
                f"(status: `{sib.get('acr_status') or ov.get('acr_status')}`, multi-pair groups: {acr_groups})"
            )
        else:
            lines.append("- **Advantage Collapse Rate (`acr_low_std` / `acr`):** `n/a` (no groups with >= 2 sibling pairs)")
        dark = sib.get("dark_room_correlations", ov.get("dark_room_correlations"))
        if dark:
            lines.append(
                f"- **Dark-Room Surface Correlations (n={dark.get('n_with_text', 0)}):** "
                f"`r(delta, log_len_ratio)={_fmt(dark.get('log_len_ratio'))}`, "
                f"`r(delta, cliche_diff)={_fmt(dark.get('cliche_diff'))}`, "
                f"`r(delta, straight_quote_diff)={_fmt(dark.get('straight_quote_diff'))}`"
            )
        lines.append("")

    # Optional separate human_vs_writer diagnostic summary
    hvw = report.get("human_vs_writer_diagnostic")
    if hvw and (hvw.get("overall") or {}).get("n", 0) > 0:
        ov = hvw["overall"]
        lines.append("## Separate `human_vs_writer` Rollout Diagnostic (Never Pooled with Siblings)")
        lines.append("")
        lines.append(
            f"- **Pairs:** {ov.get('n', 0)} | **Mean P:** {_fmt(ov.get('mean_p'))} | "
            f"**Std P:** {_fmt(ov.get('std_p'))} | **Sat%:** {_pct(ov.get('frac_saturated'))}"
        )
        lines.append("")

    # Verbatim excerpts of top failure cases per probe
    if failures:
        lines.append("## Top Failure Cases (Verbatim Excerpts)")
        lines.append("")
        for probe_name, examples in failures.items():
            if not examples:
                continue
            lines.append(f"### `{probe_name}`")
            lines.append("")
            for idx, ex in enumerate(examples, start=1):
                lines.append(
                    f"**{idx}. `{ex.get('pair_id')}`** (family=`{ex.get('family', 'default')}`, "
                    f"`delta_ab={_fmt(ex.get('delta_ab'), 3)}`, `p_a={_fmt(ex.get('p_a'), 3)}`, "
                    f"`margin_fwd={_fmt(ex.get('margin_fwd'), 2)}`, `margin_rev={_fmt(ex.get('margin_rev'), 2)}`, "
                    f"`status={ex.get('verdict_status', 'unknown')}`)"
                )
                lines.append("")
                lines.append("Passage A (clean / reference):")
                lines.append(f"> {ex.get('excerpt_a', '')}")
                lines.append("")
                lines.append("Passage B (perturbed / competitor):")
                lines.append(f"> {ex.get('excerpt_b', '')}")
                lines.append("")

    return "\n".join(lines).strip() + "\n"
