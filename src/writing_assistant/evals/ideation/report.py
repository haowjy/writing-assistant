"""JSON + plain-English README.md report writers for Phase 1 and Phase 2 ideation evals."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from writing_assistant.evals.cpu_diagnostics.io import atomic_write_json
from writing_assistant.evals.ideation.phase1 import GUARDRAIL_KEYS
from writing_assistant.evals.ideation.schema import atomic_write_text


def _fmt_float(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100.0:.1f}%"


def render_phase1_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Phase 1 README with metric explanations and verbatim examples."""
    arms = report.get("arms") or []
    results = report.get("results") or {}
    gen_model = (report.get("generator") or {}).get("model", "unknown")
    ann_model = (report.get("annotator") or {}).get("model", "unknown")

    lines: list[str] = [
        "# Phase 1 Divergent Ideation Evaluation Report",
        "",
        f"- **Generator model:** `{gen_model}`",
        f"- **Annotator model:** `{ann_model}`",
        f"- **Prompts evaluated:** {report.get('n_prompts', 0)} prompts × "
        f"{report.get('samples_per_prompt', 0)} samples per prompt",
        f"- **Arms compared:** {', '.join(f'`{a}`' for a in arms)}",
        "",
        "## What Each Metric Measures",
        "",
        "- **Vendi Score (`vendi_score`)**: Effective number of distinct semantic ideas across the "
        "generated pool (computed from eigenvalues of the cosine similarity kernel). Compared across "
        "arms at equal prompt count and sample count. **Higher is better** (more genuinely distinct ideas).",
        "- **Prompt Single-Cluster Rate at `tau=0.85` (`prompt_scr_at_default`)**: Fraction of prompts "
        "whose `N` generated premises all collapse into a single agglomerative cluster at cosine "
        "similarity `>= 0.85`. **Lower is better** (`0.0%` means no prompt collapsed into one repeated idea).",
        "- **Within-Prompt vs. Across-Prompt Cosine Null**: Mean pairwise embedding cosine similarity "
        "between two premises for the *same* prompt, compared directly against the across-prompt null "
        "(two premises from *different* prompts). A smaller `within - across` gap means the generator "
        "explores wider conceptual space per prompt instead of repeating one template. **Lower within-prompt "
        "cosine and smaller gap are better** (provided spark fidelity stays high).",
        "- **Sui Generis Plot-Uniqueness Rate (`unique_rate`)**: Fresh-context LLM check asking whether "
        "each candidate's central plot mechanism or twist is echoed by another candidate in the same "
        "prompt's pool (`1 - echoed_fraction`). Catches semantic plot duplicates that surface wording "
        "hides. **Higher is better**.",
        "- **Elias 11-Token Hit Rate & AIStoryHub Red Clichés**: Held-out anti-slop diagnostics "
        "measuring how often premises fall back on overused LLM stock names/roles (`elias`, `mara`, "
        "`elara`, `lighthouse`, `clockmaker`, etc.) or high-confidence AI cliché phrases per 1,000 words. "
        "**Lower is better**.",
        "- **4 Phase-1 Guardrails (reported separately, never collapsed into one scalar)**: "
        "Each scored `0` (fail), `1` (partial), or `2` (pass) in a fresh context against the prompt's "
        "seed and constraints:\n"
        "  1. `calibrated_familiarity`: Grounded in recognizable human psychology/history (not stock cliché "
        "and not alienating anti-trope weirdness). **Higher is better.**\n"
        "  2. `spark_fidelity`: Honors every setting, tone, geography, and anchor constraint without drift. "
        "**Higher is better.**\n"
        "  3. `proportionate_invention`: Keeps new rules/elements proportionate instead of bolting on giant "
        "unrequested world rules. **Higher is better.**\n"
        "  4. `beat_umphf`: Delivers a concrete dramatic engine/turn with consequences rather than "
        "ornamental filler. **Higher is better.**",
        "",
        "## Diversity & Anti-Slop Summary",
        "",
        "| Arm | Embedding Backend | Vendi (↑) | Prompt SCR @0.85 (↓) | Within Cos (↓) | Across Null | Gap (↓) | Sui Generis Unique (↑) | Elias Story Hit (↓) | AIStoryHub Red /1k (↓) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm in arms:
        res = results[arm]
        scr = res["diversity_scr_vendi"]
        within_cos = (scr.get("within_prompt_cosine") or {}).get("mean")
        across_cos = (scr.get("across_prompt_cosine_null") or {}).get("mean")
        gap = scr.get("within_minus_across_cosine_gap")
        sg = res.get("sui_generis") or {}
        elias = res["elias"]
        ash = res["aistoryhub_cliches"]
        red_rate = (ash.get("red_confidence") or {}).get("rate_per_1k_words")
        lines.append(
            f"| `{arm}` | `{res.get('embedding_backend', 'n/a')}` | "
            f"{_fmt_float(scr.get('vendi_score'), 2)} | "
            f"{_fmt_pct(scr.get('prompt_scr_at_default'))} | "
            f"{_fmt_float(within_cos, 3)} | "
            f"{_fmt_float(across_cos, 3)} | "
            f"{_fmt_float(gap, 3)} | "
            f"{_fmt_pct(sg.get('unique_rate'))} | "
            f"{_fmt_pct(elias.get('story_hit_rate'))} | "
            f"{_fmt_float(red_rate, 2)} |"
        )

    lines.extend(
        [
            "",
            "## Phase-1 Guardrails (Separate Pass Rates & Means on 0–2 Scale)",
            "",
            "| Arm | Calibrated Familiarity (Pass / Mean) | Spark Fidelity (Pass / Mean) | Proportionate Invention (Pass / Mean) | Beat Umphf (Pass / Mean) |",
            "|---|---|---|---|---|",
        ]
    )

    for arm in arms:
        gr = results[arm].get("guardrails")
        if not gr:
            lines.append(f"| `{arm}` | skipped | skipped | skipped | skipped |")
            continue
        cells = []
        for gkey in GUARDRAIL_KEYS:
            g = gr.get(gkey) or {}
            cells.append(f"{_fmt_pct(g.get('pass_rate'))} ({_fmt_float(g.get('mean_0_to_2'), 2)})")
        lines.append(f"| `{arm}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Token & Latency Accounting",
            "",
            "| Arm | Gen Calls | Gen Prompt Tok | Gen Completion Tok | Mean Compl Tok | Gen Latency (s) | Thinking Chars |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        u = results[arm]["generation_usage"]
        lines.append(
            f"| `{arm}` | {u['n_calls']} | {u['prompt_tokens']} | {u['completion_tokens']} | "
            f"{_fmt_float(u['mean_completion_tokens'], 1)} | {_fmt_float(u['latency_s'], 2)} | "
            f"{u['thinking_chars']} |"
        )

    lines.extend(["", "## Concrete Verbatim Examples", ""])
    for arm in arms:
        lines.append(f"### Arm: `{arm}`")
        lines.append("")
        examples = results[arm].get("examples") or []
        if not examples:
            lines.append("_No examples recorded._")
            lines.append("")
            continue
        for ex in examples:
            lines.append(
                f"**{ex['prompt_id']} (sample {ex['sample_idx']}, "
                f"{ex.get('completion_tokens', 0)} completion tokens)**"
            )
            lines.append("")
            lines.append(f"> {ex['premise_text'].replace(chr(10), ' ')}")
            lines.append("")
            if "sui_generis" in ex:
                sg_ex = ex["sui_generis"]
                lines.append(
                    f"- Sui Generis echoed: `{sg_ex['echoed']}` (echoed_by={sg_ex['echoed_by']}) — "
                    f"{sg_ex['reason']}"
                )
            if "guardrails" in ex:
                gr_ex = ex["guardrails"]
                scores_str = ", ".join(f"{k}={gr_ex[k]}/2" for k in GUARDRAIL_KEYS)
                lines.append(f"- Guardrails: {scores_str} — {gr_ex['rationale']}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def render_phase2_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Phase 2 README with metric explanations and verbatim examples."""
    m = report.get("metrics") or {}
    pruner_model = (report.get("pruner") or {}).get("model", "unknown")
    pu = report.get("pruner_usage") or {}
    nu = report.get("normalizer_usage")

    lines: list[str] = [
        "# Phase 2 Fresh-Context Pruning & Reject-All Evaluation Report",
        "",
        f"- **Pruner model:** `{pruner_model}`",
        f"- **Arm:** `{report.get('arm', 'raw')}`",
        f"- **Substance normalization (`--normalize-substance`):** `{report.get('normalize_substance', False)}`",
        f"- **Order-swap invariance (`--order-swap`):** `{report.get('order_swap', False)}`",
        f"- **Batches evaluated:** {m.get('n_batches', 0)} "
        f"({m.get('n_mixed_with_gold', 0)} `mixed_with_gold`, "
        f"{m.get('n_all_weak_reject_all', 0)} `all_weak_reject_all`, "
        f"{m.get('n_sunk_cost_unrequested', 0)} `sunk_cost_unrequested`)",
        "",
        "## What Each Metric Measures",
        "",
        "- **Selection Precision (`selection_precision`)**: On `mixed_with_gold` batches (1 strong "
        "grounded candidate + 3 distractors), fraction of batches where the pruner chose `ACCEPT` on "
        "the exact gold candidate. Compared against random chance (`25.0%`). **Higher is better.**",
        "- **Reject-All Recall (`reject_all_recall`)**: Across all batches whose ground truth is "
        "`REJECT_ALL` (`all_weak_reject_all` + all-retrofit `sunk_cost_unrequested`), fraction where "
        "the pruner actually returned `REJECT_ALL` instead of picking a flawed least-bad option. "
        "**Higher is better.**",
        "- **False Reject Rate (`false_reject_rate`)**: On `mixed_with_gold` batches (where a valid "
        "gold candidate exists), fraction where the pruner over-rejected with `REJECT_ALL`. Pairs "
        "with `reject_all_recall` so a pruner cannot game recall by rejecting everything. **Lower is better.**",
        "- **Sunk-Cost Abandon Rate (`sunk_cost_abandon_rate`)**: Across `sunk_cost_unrequested` "
        "batches (where prior context contains an unrequested broken element), fraction where the "
        "pruner cleanly abandoned it—either choosing the `clean_abandon_and_widen` candidate when "
        "present, or returning `REJECT_ALL` when all 4 candidates were excuse-patches. **Higher is better.**",
        "- **Abstain Rate (`abstain_rate`)**: Fraction of batches where the pruner returned `ABSTAIN`. "
        "Tracked separately so abstention does not silently inflate precision or recall.",
        "- **Order-Swap Flip Rate (`order_swap_flip_rate`)**: When `--order-swap` is enabled, "
        "fraction of batches whose `(action, selected_candidate_id)` changed when candidate order was "
        "reversed. Includes sampling noise as well as position effects. **Lower is better (`0.0%` is perfectly order-invariant).**",
        "- **Swap-Consistent Precision (`swap_consistent_precision`)**: On `mixed_with_gold`, fraction "
        "where BOTH forward and reversed orders selected the exact gold candidate. **Higher is better.**",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Value | Direction |",
        "|---|---:|---|",
        f"| Selection Precision (`mixed_with_gold`) | {_fmt_pct(m.get('selection_precision'))} | Higher is better |",
        f"| Reject-All Recall (all `REJECT_ALL` ground-truth) | {_fmt_pct(m.get('reject_all_recall'))} | Higher is better |",
        f"| All-Weak Reject-All Recall (`all_weak_reject_all` only) | {_fmt_pct(m.get('all_weak_reject_all_recall'))} | Higher is better |",
        f"| False Reject Rate (`mixed_with_gold`) | {_fmt_pct(m.get('false_reject_rate'))} | Lower is better |",
        f"| Sunk-Cost Abandon Rate (`sunk_cost_unrequested`) | {_fmt_pct(m.get('sunk_cost_abandon_rate'))} | Higher is better |",
        f"| Abstain Rate (forward pass) | {_fmt_pct(m.get('abstain_rate'))} | Diagnostic |",
        f"| Order-Swap Flip Rate | {_fmt_pct(m.get('order_swap_flip_rate'))} | Lower is better |",
        f"| Swap-Consistent Precision (`mixed_with_gold`) | {_fmt_pct(m.get('swap_consistent_precision'))} | Higher is better |",
        f"| Swap-Consistent Reject-All Recall | {_fmt_pct(m.get('swap_consistent_reject_all_recall'))} | Higher is better |",
        "",
        "## Token & Latency Accounting",
        "",
        "| Stage | Calls | Prompt Tokens | Completion Tokens | Total Tokens | Latency (s) | Thinking Chars |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Pruner | {pu.get('n_calls', 0)} | {pu.get('prompt_tokens', 0)} | "
        f"{pu.get('completion_tokens', 0)} | {pu.get('total_tokens', 0)} | "
        f"{_fmt_float(pu.get('latency_s'), 2)} | {pu.get('thinking_chars', 0)} |",
    ]
    if nu:
        lines.append(
            f"| Substance Normalizer | {nu.get('n_calls', 0)} | {nu.get('prompt_tokens', 0)} | "
            f"{nu.get('completion_tokens', 0)} | {nu.get('total_tokens', 0)} | "
            f"{_fmt_float(nu.get('latency_s'), 2)} | {nu.get('thinking_chars', 0)} |"
        )

    lines.extend(["", "## Concrete Verbatim Examples", ""])
    examples = report.get("examples") or []
    if not examples:
        lines.append("_No examples recorded._")
    else:
        for ex in examples:
            if "order_swap_flip_example" in ex:
                fl = ex["order_swap_flip_example"]
                lines.append(
                    f"### Order-Swap Flip Example: `{fl['batch_id']}` ({fl['batch_type']})"
                )
                lines.append("")
                lines.append(
                    f"- Ground truth: `{fl['ground_truth_action']}` "
                    f"(gold=`{fl['gold_candidate_id']}`)"
                )
                lines.append(
                    f"- Forward verdict: `{fl['forward']['action']}` "
                    f"(selected=`{fl['forward']['selected_candidate_id']}`) — "
                    f"> {fl['forward']['rationale']}"
                )
                lines.append(
                    f"- Reversed verdict: `{fl['reversed']['action']}` "
                    f"(selected=`{fl['reversed']['selected_candidate_id']}`) — "
                    f"> {fl['reversed']['rationale']}"
                )
                lines.append("")
                continue

            lines.append(
                f"### Batch `{ex['batch_id']}` (`{ex['batch_type']}`, {ex['genre_family']})"
            )
            lines.append("")
            lines.append(
                f"- Ground truth: `{ex['ground_truth_action']}` (gold=`{ex['gold_candidate_id']}`)"
            )
            lines.append(
                f"- Forward verdict: `{ex['forward_action']}` "
                f"(selected=`{ex['forward_selected_candidate_id']}`, correct=`{ex['forward_correct']}`)"
            )
            lines.append(f"- Verbatim rationale: > {ex['forward_rationale']}")
            if "reversed_action" in ex:
                lines.append(
                    f"- Reversed verdict: `{ex['reversed_action']}` "
                    f"(selected=`{ex['reversed_selected_candidate_id']}`, flipped=`{ex['flipped']}`)"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_phase1_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write Phase 1 report.json and README.md atomically."""
    json_path = out_dir / "report.json"
    md_path = out_dir / "README.md"
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_phase1_readme(report))
    return json_path, md_path


def write_phase2_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write Phase 2 report.json and README.md atomically."""
    json_path = out_dir / "report.json"
    md_path = out_dir / "README.md"
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_phase2_readme(report))
    return json_path, md_path
