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


def render_prior_ablation_readme(report: dict[str, Any]) -> str:
    """Render a plain-English 4-form prior ablation README with decoy FP and verbatim examples."""
    forms = report.get("forms") or []
    results = report.get("results") or {}
    gen_model = (report.get("generator") or {}).get("model", "unknown")
    ann_model = (report.get("annotator") or {}).get("model", "unknown")

    lines: list[str] = [
        "# 4-Form Prior Representation Ablation Report",
        "",
        f"- **Generator model:** `{gen_model}`",
        f"- **Annotator model:** `{ann_model}`",
        f"- **Prompts evaluated:** {report.get('n_prompts', 0)} prompts × "
        f"{report.get('samples_per_prompt', 0)} samples per prompt "
        f"({report.get('priors_per_sample', 0)} matched prior(s) per sample, seed={report.get('seed', 0)})",
        f"- **Eval prior pool size:** {report.get('n_prior_pool', 0)}",
        f"- **Prior forms compared:** {', '.join(f'`{f}`' for f in forms)}",
        "",
        "## What Each Prior Form & Metric Measures",
        "",
        "- **Matched 4 Prior Forms** (evaluated on the exact same seeded prior draws per prompt/sample):\n"
        "  - `bare_label`: Raw term name only (tests whether the label alone is legible or triggers shallow name-dropping).\n"
        "  - `mechanism_gloss`: Term plus a cleaned mechanism gloss (from on-disk registry/TV Tropes description when available, otherwise cached 1-sentence LLM gloss).\n"
        "  - `concrete_example`: Cached 1–2 sentence observable behavioral or environmental manifestation (StoryBox/CCI style).\n"
        "  - `causal_question`: Cached provocative causal constraint or dilemma question (YARN/Apocalypse-World style).",
        "- **Blind Plot-Enactment Rate (`true_enacted_rate`) vs. Decoy False-Positive Rate (`decoy_false_positive_rate`)**: "
        "For each premise, a fresh-context annotator receives a shuffled list containing the actual supplied prior(s) plus 1 random decoy prior from the same eval pool, without knowing which is which, and labels each as `enacted_in_plot`, `mention_only`, or `absent`. "
        "**Higher `true_enacted_rate` and larger `enactment_lift_over_decoy` (`true_enacted - decoy_fp`) are better**; `decoy_false_positive_rate` calibrates how often the annotator hallucinates enactment on an unsupplied prior (**lower is better**).",
        "- **Vendi Score (`vendi_score`) & Prompt SCR @0.85**: Semantic diversity across generated premises (**higher Vendi / lower SCR is better**).",
        "- **Sui Generis Unique Rate (`unique_rate`)**: Fraction of premises whose core plot mechanism is not echoed by another premise in the same prompt pool (**higher is better**).",
        "- **Elias Hit Rate & AIStoryHub Red Clichés /1k**: Anti-slop diagnostics (**lower is better**).",
        "- **4 Phase-1 Guardrails** (`calibrated_familiarity`, `spark_fidelity`, `proportionate_invention`, `beat_umphf`): Scored separately on `0/1/2` (**higher is better**).",
        "",
        "## Blind Plot-Enactment & Decoy Calibration",
        "",
        "| Form | True Enacted (↑) | True Mention-Only | True Absent (↓) | Decoy FP Rate (↓) | Decoy Any Hit (↓) | Enactment Lift (↑) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]

    for form in forms:
        en = (results.get(form) or {}).get("blind_enactment")
        if not en:
            lines.append(f"| `{form}` | skipped | skipped | skipped | skipped | skipped | skipped |")
            continue
        lines.append(
            f"| `{form}` | {_fmt_pct(en.get('true_enacted_rate'))} | "
            f"{_fmt_pct(en.get('true_mention_only_rate'))} | "
            f"{_fmt_pct(en.get('true_absent_rate'))} | "
            f"{_fmt_pct(en.get('decoy_false_positive_rate'))} | "
            f"{_fmt_pct(en.get('decoy_any_hit_rate'))} | "
            f"{_fmt_pct(en.get('enactment_lift_over_decoy'))} |"
        )

    lines.extend(
        [
            "",
            "## Diversity & Anti-Slop Summary",
            "",
            "| Form | Embedding Backend | Vendi (↑) | Prompt SCR @0.85 (↓) | Within Cos (↓) | Gap (↓) | Sui Generis Unique (↑) | Elias Story Hit (↓) | AIStoryHub Red /1k (↓) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for form in forms:
        res = results[form]
        scr = res["diversity_scr_vendi"]
        within_cos = (scr.get("within_prompt_cosine") or {}).get("mean")
        gap = scr.get("within_minus_across_cosine_gap")
        sg = res.get("sui_generis") or {}
        elias = res["elias"]
        ash = res["aistoryhub_cliches"]
        red_rate = (ash.get("red_confidence") or {}).get("rate_per_1k_words")
        lines.append(
            f"| `{form}` | `{res.get('embedding_backend', 'n/a')}` | "
            f"{_fmt_float(scr.get('vendi_score'), 2)} | "
            f"{_fmt_pct(scr.get('prompt_scr_at_default'))} | "
            f"{_fmt_float(within_cos, 3)} | "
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
            "| Form | Calibrated Familiarity (Pass / Mean) | Spark Fidelity (Pass / Mean) | Proportionate Invention (Pass / Mean) | Beat Umphf (Pass / Mean) |",
            "|---|---|---|---|---|",
        ]
    )
    for form in forms:
        gr = results[form].get("guardrails")
        if not gr:
            lines.append(f"| `{form}` | skipped | skipped | skipped | skipped |")
            continue
        cells = []
        for gkey in GUARDRAIL_KEYS:
            g = gr.get(gkey) or {}
            cells.append(f"{_fmt_pct(g.get('pass_rate'))} ({_fmt_float(g.get('mean_0_to_2'), 2)})")
        lines.append(f"| `{form}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## Token & Latency Accounting",
            "",
            "| Form | Prior Render Tok | Gen Calls | Gen Prompt Tok | Gen Completion Tok | Total Gen Tok | Gen Latency (s) |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for form in forms:
        ru = results[form]["render_usage"]
        gu = results[form]["generation_usage"]
        lines.append(
            f"| `{form}` | {ru['total_tokens']} | {gu['n_calls']} | {gu['prompt_tokens']} | "
            f"{gu['completion_tokens']} | {gu['total_tokens']} | {_fmt_float(gu['latency_s'], 2)} |"
        )

    lines.extend(["", "## Concrete Verbatim Examples", ""])
    for form in forms:
        lines.append(f"### Form: `{form}`")
        lines.append("")
        examples = results[form].get("examples") or []
        if not examples:
            lines.append("_No examples recorded._")
            lines.append("")
            continue
        for ex in examples:
            lines.append(
                f"**{ex['prompt_id']} (sample {ex['sample_idx']}, "
                f"{ex.get('completion_tokens', 0)} completion tokens)**"
            )
            for p in ex.get("priors") or []:
                lines.append(
                    f"- Supplied prior `{p['term_id']}` ({p['source']}): {p['rendered_form']}"
                )
            lines.append("")
            lines.append(f"> {ex['premise_text'].replace(chr(10), ' ')}")
            lines.append("")
            if "enactment" in ex:
                en_ex = ex["enactment"]
                item_bits = [
                    f"{it['raw_term']}{' [DECOY]' if it['is_decoy'] else ''}={it['verdict']}"
                    for it in (en_ex.get("items") or [])
                ]
                lines.append(f"- Blind enactment: {', '.join(item_bits)} — {en_ex['rationale']}")
            if "guardrails" in ex:
                gr_ex = ex["guardrails"]
                scores_str = ", ".join(f"{k}={gr_ex[k]}/2" for k in GUARDRAIL_KEYS)
                lines.append(f"- Guardrails: {scores_str} — {gr_ex['rationale']}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_prior_ablation_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write 4-form prior ablation report.json and README.md atomically."""
    json_path = out_dir / "report.json"
    md_path = out_dir / "README.md"
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_prior_ablation_readme(report))
    return json_path, md_path


def render_stage_a_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Goal 3 Stage A 2-model bridge README with token budget & craft wins."""
    arms = report.get("arms") or []
    results = report.get("results") or {}
    comparisons = report.get("craft_comparisons")
    judge_info = report.get("craft_judge")

    lines: list[str] = [
        "# Goal 3 Stage A: 2-Model Text Bridge Evaluation Report",
        "",
        f"- **Direct Writer (`thinking=False`):** `{(report.get('direct_writer') or {}).get('model', 'unknown')}`",
        f"- **Thinking Writer (`thinking=True`):** `{(report.get('thinking_writer') or {}).get('model', 'unknown')}`",
        f"- **Bridge Primer / Pruner:** `{(report.get('primer') or {}).get('model', 'unknown')}` / "
        f"`{(report.get('pruner') or {}).get('model', 'unknown')}`",
        f"- **Bridge config:** `prior_form={report.get('prior_form')}`, "
        f"`k_candidates={report.get('k_candidates')}`, "
        f"`priors_per_candidate={report.get('priors_per_candidate')}`, seed={report.get('seed')}",
        f"- **Prompts evaluated:** {report.get('n_prompts', 0)} prompts × "
        f"{report.get('samples_per_prompt', 0)} samples per prompt",
        f"- **Arms compared:** {', '.join(f'`{a}`' for a in arms)}",
        "",
        "## What Each Arm & Metric Measures",
        "",
        "- **`one_model_direct`**: Disciplined Writer drafts the scene directly from the prompt (`thinking=False`).",
        "- **`one_model_thinking`**: Disciplined Writer plans and drafts in a single model with `thinking=True`.",
        "- **`two_model_bridge`**: Model 1 (Unconstrained Primer) generates `K` prior-conditioned rough premise notes → "
        "Fresh-Context Phase 2 Pruner selects 1 winner (allowing at most 1 widened regeneration batch on `REJECT_ALL`) → "
        "Model 2 (Disciplined Writer, `thinking=False`) writes the scene conditioned ONLY on the prompt + winning note "
        "(never seeing rejected notes). On abstention or a second rejection it drafts directly.",
        "- **Token Accounting**: Tracks exact `primer_tokens`, `pruner_tokens`, `writer_tokens`, and `total_tokens` "
        "(prompt + completion). Reports charge each shared render to its first scene; checkpoints list renders separately.",
        "- **Layer-0 Hard Veto Pass Rate (`layer0_veto.pass_rate`)**: Deterministic zero-latency gate checking script leaks, "
        "mojibake, repetition loops, unclosed `<think>` tags, and prompt-echo copying. **Higher is better (`100.0%` ideal).**",
        "- **Pairwise Prose-Craft Win Rate**: Bidirectional A/B swap-debiased logprob judge "
        f"(`{judge_info['model'] if judge_info else 'skipped'}`, `T_ral={judge_info['temperature'] if judge_info else 'n/a'}`). "
        "Cancels position bias in logit space (`delta_ab = 0.5 * ((lA_fwd - lB_fwd) - (lA_rev - lB_rev))`). "
        "**`A Win Rate > 50%` and `Mean P(A > B) > 0.50` favor Arm A.**",
        "",
        "## Token & Latency Budget Comparison",
        "",
        "| Arm | Scenes | Primer Tok | Pruner Tok | Writer Tok | Total Tok | Mean Total Tok/Scene | Mean Latency (s) | Thinking Chars | Reject-All Retries | Fallbacks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm in arms:
        ta = results[arm]["token_accounting"]
        lines.append(
            f"| `{arm}` | {ta['n_scenes']} | {ta['primer_tokens']} | {ta['pruner_tokens']} | "
            f"{ta['writer_tokens']} | {ta['total_tokens']} | {_fmt_float(ta['mean_total_tokens'], 1)} | "
            f"{_fmt_float(ta['mean_latency_s'], 2)} | {ta['thinking_chars']} | "
            f"{ta['reject_all_retries']} | {ta['fallback_count']} |"
        )

    lines.extend(
        [
            "",
            "## Pairwise Prose-Craft Win Rates (Swap-Debiased)",
            "",
        ]
    )
    if not comparisons:
        lines.append("_Pairwise prose-craft judge was skipped (`--skip-craft-judge`)._")
    else:
        lines.extend(
            [
                "| Arm A | Arm B | Pairs | A Win Rate | B Win Rate | Tie Rate | Mean P(A > B) | Mean Δ_AB | Mean |Pos Bias| |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for comp in comparisons.values():
            lines.append(
                f"| `{comp['arm_a']}` | `{comp['arm_b']}` | {comp['n_pairs']} | "
                f"{_fmt_pct(comp['a_win_rate'])} | {_fmt_pct(comp['b_win_rate'])} | "
                f"{_fmt_pct(comp['tie_rate'])} | {_fmt_float(comp['mean_p_a'], 3)} | "
                f"{_fmt_float(comp['mean_delta_ab'], 3)} | {_fmt_float(comp['mean_abs_pos_bias'], 3)} |"
            )

    lines.extend(
        [
            "",
            "## Diversity, Anti-Slop & Layer-0 Hard Veto Summary",
            "",
            "| Arm | Vendi (↑) | Prompt SCR @0.85 (↓) | Within Cos (↓) | Gap (↓) | Elias Story Hit (↓) | AIStoryHub Red /1k (↓) | Layer-0 Pass (↑) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        res = results[arm]
        scr = res["diversity_scr_vendi"]
        within_cos = (scr.get("within_prompt_cosine") or {}).get("mean")
        gap = scr.get("within_minus_across_cosine_gap")
        elias = res["elias"]
        ash = res["aistoryhub_cliches"]
        red_rate = (ash.get("red_confidence") or {}).get("rate_per_1k_words")
        l0 = res["layer0_veto"]
        lines.append(
            f"| `{arm}` | {_fmt_float(scr.get('vendi_score'), 2)} | "
            f"{_fmt_pct(scr.get('prompt_scr_at_default'))} | "
            f"{_fmt_float(within_cos, 3)} | {_fmt_float(gap, 3)} | "
            f"{_fmt_pct(elias.get('story_hit_rate'))} | {_fmt_float(red_rate, 2)} | "
            f"{_fmt_pct(l0.get('pass_rate'))} ({l0.get('n_passed', 0)}/{l0.get('n_scenes', 0)}) |"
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
                f"total={ex['total_tokens']} tok: primer={ex['primer_tokens']}, "
                f"pruner={ex['pruner_tokens']}, writer={ex['writer_tokens']})**"
            )
            if arm == "two_model_bridge":
                lines.append(
                    f"- Reject-all retries: `{ex.get('reject_all_retries', 0)}`, "
                    f"fallback_used: `{ex.get('fallback_used', False)}`"
                )
                for p in ex.get("winning_priors") or []:
                    lines.append(
                        f"- Winning prior `{p['term_id']}` ({p['source']}): {p['rendered_form']}"
                    )
                if ex.get("winning_note"):
                    lines.append(
                        f"- Winning compact note: > {ex['winning_note'].replace(chr(10), ' ')}"
                    )
            lines.append("")
            excerpt = ex["scene_text"].replace("\n", " ")
            if len(excerpt) > 600:
                excerpt = excerpt[:600].rstrip() + "..."
            lines.append(f"> {excerpt}")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def write_stage_a_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write Goal 3 Stage A bridge report.json and README.md atomically."""
    json_path = out_dir / "report.json"
    md_path = out_dir / "README.md"
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_stage_a_readme(report))
    return json_path, md_path


def render_race_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Matched-Token Ideation Race README with token & survival tables."""
    arms = report.get("arms") or []
    results = report.get("results") or {}
    gen_model = (report.get("generator") or {}).get("model", "unknown")
    pruner_model = (report.get("pruner") or {}).get("model", "unknown")
    ann_model = (report.get("annotator") or {}).get("model", "unknown")

    budget_mode = report.get("budget_mode") or "matched_sample_count"
    token_budget = report.get("token_budget_per_prompt")
    budget_line = (
        f"- **Budget mode:** `{budget_mode}` (cap: `{token_budget}` gen tokens/prompt)"
        if token_budget is not None
        else f"- **Budget mode:** `{budget_mode}`"
    )
    budget_note = (
        "This run enforces a per-prompt generation token budget (stopping before launching a new "
        "call once cumulative per-prompt generation tokens, including Arm B shake rounds and "
        "failed generation attempts, reach the budget, up to `samples_per_prompt` samples). "
        "Only the last admitted call can overshoot. An exhausted prompt may have no premises. "
        "End-to-end totals include "
        "generation, failed attempts, normalization and pruning, but exclude diagnostic scoring."
        if budget_mode == "matched_token_budget"
        else "This run fixes samples per prompt, not total tokens. Compare the observed costs before "
        "drawing conclusions about performance at equal budgets. End-to-end totals include generation, "
        "failed attempts, normalization and pruning, but exclude diagnostic scoring."
    )

    lines: list[str] = [
        "# Matched-Token Ideation Race Report",
        "",
        f"- **Generator model:** `{gen_model}`",
        f"- **Pruner model:** `{pruner_model}` (substance normalization: `{report.get('normalize_substance', True)}`, batch size: `{report.get('pruner_batch_size', 4)}`)",
        f"- **Annotator model:** `{ann_model}`",
        f"- **Prompts evaluated:** {report.get('n_prompts', 0)} prompts × "
        f"up to {report.get('samples_per_prompt', 0)} samples per prompt",
        budget_line,
        f"- **Arm B shake rounds:** `{report.get('shake_rounds', 2)}`",
        f"- **Arm C / E JEPA bundles:** `{report.get('jepa_bundles_path') or 'not used'}`",
        f"- **Arm D / E base model:** `{(report.get('base_model') or {}).get('model', 'not used')}`",
        f"- **Arms compared:** {', '.join(f'`{a}`' for a in arms)}",
        "",
        "## What Each Arm & Metric Measures",
        "",
        "- **`vs_cot` (Arm A):** Flat Verbalized Sampling + brief CoT planning — enumerates lower-probability "
        "tail directions, picks one grounded tail angle, plans its dramatic engine, and outputs the premise.",
        "- **`llm_card_shake` (Arm B):** Multi-round compact 3-field concept-card evolution (`mechanism`, "
        "`tension`, `twist`) via mutation, recombination, and divergence, followed by 1-pass premise synthesis. "
        "All shake-round tokens are charged to Arm B's generation total.",
        "- **`jepa_bundle_evo` (Arm C):** CPU-evolved Track 2 JEPA concept bundles (low co-occurrence, "
        "CSLS hubness-suppressed) loaded from plain JSONL and turned into premises in 1 LLM synthesis pass.",
        "- **`base_model_fewshot` (Arm D):** A pre-RLHF base model continues a few-shot document of "
        "seed / constraints / premise examples, with no chat template. The examples' prompt tokens are "
        "charged to Arm D on every sample.",
        "- **`jepa_base_fewshot` (Arm E):** CPU-evolved Track 2 JEPA concept bundles synthesized by a "
        "pre-RLHF base model continuing a few-shot document of seed / constraints / concept bundle / "
        "premise examples, with no chat template. The examples' prompt tokens are charged to Arm E on "
        "every sample.",
        "- **Token Accounting & Pruner Survival:** Every arm's premises are passed through the "
        "fresh-context Phase 2 Pruner (with style-stripped substance normalization enabled by default). "
        "`tokens_per_surviving_premise` divides total generation tokens by the number of premises that "
        "survive the pruner (`ACCEPT`). **Lower `tokens_per_surviving_premise` and higher `pruner_accept_rate` "
        "with high diversity are better.**",
        "- **Diversity & Anti-Slop:** Vendi Score (`↑`), Prompt SCR @0.85 (`↓`), Within/Across Cosine (`↓`), "
        "Sui Generis Plot-Uniqueness (`↑`), Elias Hit Rate (`↓`), and AIStoryHub Red Clichés /1k (`↓`).",
        "",
        "## Observed Token Costs & Pruner Survival",
        "",
        budget_note,
        "Call counts are checkpointed requests, not HTTP attempts. In budget mode each billed "
        "retry failure is checkpointed separately.",
        "",
        "| Arm | Prompt Tok | Compl Tok | Think Chars | Total Gen Tok | Failed Calls (Tok) | Budget Util | Tok / Premise | Surviving / Batches | Tok / Surviving (↓) | Pruner Accept (↑) | Pruner Reject-All |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm in arms:
        ta = results[arm]["token_accounting"]
        lines.append(
            f"| `{arm}` | {ta['prompt_tokens']} | {ta['completion_tokens']} | "
            f"{ta['thinking_chars']} | {ta['total_tokens']} | "
            f"{ta.get('failed_generation_calls', 0)} ({ta.get('failed_generation_tokens', 0)}) | "
            f"{_fmt_pct(ta.get('mean_budget_utilization'))} | "
            f"{_fmt_float(ta['tokens_per_premise'], 1)} | "
            f"{ta['n_surviving_premises']}/{ta['n_pruner_batches']} | "
            f"{_fmt_float(ta['tokens_per_surviving_premise'], 1)} | "
            f"{_fmt_pct(ta['pruner_accept_rate'])} | "
            f"{_fmt_pct(ta['pruner_reject_all_rate'])} |"
        )

    lines.extend(
        [
            "",
            "## Diversity & Anti-Slop Summary",
            "",
            "| Arm | Embedding Backend | Vendi (↑) | Prompt SCR @0.85 (↓) | Within Cos (↓) | Across Null | Gap (↓) | Sui Generis Unique (↑) | Elias Story Hit (↓) | AIStoryHub Red /1k (↓) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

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
            "## Stage Token Breakdown (Generation + Pruner)",
            "",
            "| Arm | Shake Tok | Synthesis Tok | Normalizer Tok | Pruner Tok | End-to-End Total Tok | E2E Tok / Surviving |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in arms:
        su = results[arm]["stage_usage"]
        ta = results[arm]["token_accounting"]
        shake_tok = (su.get("shake") or {}).get("total_tokens", 0)
        synth_tok = (su.get("synthesis") or {}).get("total_tokens", 0)
        norm_tok = (su.get("normalizer") or {}).get("total_tokens", 0)
        prune_tok = (su.get("pruner") or {}).get("total_tokens", 0)
        lines.append(
            f"| `{arm}` | {shake_tok} | {synth_tok} | {norm_tok} | {prune_tok} | "
            f"{ta['end_to_end_total_tokens']} | "
            f"{_fmt_float(ta['end_to_end_tokens_per_surviving_premise'], 1)} |"
        )

    has_guardrails = any(results[arm].get("guardrails") for arm in arms)
    if has_guardrails:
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

    lines.extend(["", "## Concrete Verbatim Examples", ""])
    for arm in arms:
        lines.append(f"### Arm: `{arm}`")
        lines.append("")
        examples = results[arm].get("examples") or []
        if not examples:
            lines.append("_Budget exhausted before any premise was completed._")
            lines.append("")
            continue
        for ex in examples:
            lines.append(
                f"**{ex['prompt_id']} (sample {ex['sample_idx']}, "
                f"{ex.get('completion_tokens', 0)} completion tokens)**"
            )
            if "selected_angle" in ex and ex["selected_angle"]:
                lines.append(f"- VS-CoT selected angle: {ex['selected_angle']}")
            if "card" in ex:
                c = ex["card"]
                lines.append(
                    f"- Evolved card: mechanism={c.get('mechanism', '')} | "
                    f"tension={c.get('tension', '')} | twist={c.get('twist', '')}"
                )
            if "bundle" in ex:
                terms = ", ".join(c.get("term", "") for c in ex["bundle"].get("concepts", []))
                lines.append(
                    f"- JEPA bundle #{ex['bundle'].get('bundle_index', 0)} "
                    f"(coherence={ex['bundle'].get('jepa_coherence', 0.0):.3f}): {terms}"
                )
            lines.append("")
            lines.append(f"> {ex['premise_text'].replace(chr(10), ' ')}")
            lines.append("")
            if "pruner" in ex:
                pr = ex["pruner"]
                lines.append(
                    f"- Pruner: action=`{pr['action']}`, survived=`{pr['survived']}` — {pr['rationale']}"
                )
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


def write_race_report(report: dict[str, Any], out_dir: Path) -> tuple[Path, Path]:
    """Write Matched-Token Ideation Race report.json and README.md atomically."""
    json_path = out_dir / "report.json"
    md_path = out_dir / "README.md"
    atomic_write_json(json_path, report)
    atomic_write_text(md_path, render_race_readme(report))
    return json_path, md_path
