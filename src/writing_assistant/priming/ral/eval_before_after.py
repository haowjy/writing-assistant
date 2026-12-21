"""Frozen before/after RAL evaluation with persisted per-pair verdicts and paired register strata."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.judges.pairwise.scoring import adapter_fingerprint, score_pairs_with_loaded_model
from writing_assistant.priming.contract import sha256
from writing_assistant.priming.judge.prompts import format_fiction_messages
from writing_assistant.priming.ral.loop import RALConfig
from writing_assistant.priming.ral.rollout import (
    REQUIRED_TEMPLATE,
    HumanReferencePool,
    Track1GlossSampler,
    atomic_write_json,
    atomic_write_text,
    free_cuda,
    generate_two_stage_rollout,
    load_judge_4bit,
    load_loop_dev_eval_prompts,
    load_writer_4bit,
    surface_diagnostics,
    validate_rollout,
)


def assign_stratum(dialogue_ratio: float) -> str:
    """Assign a fixed register stratum (`narration` / `dialogue` / `mixed`)."""
    if dialogue_ratio < 0.15:
        return "narration"
    if dialogue_ratio >= 0.25:
        return "dialogue"
    return "mixed"


def _write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + ("\n" if rows else "")
    atomic_write_text(path, text)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _generate_eval_arm(
    cfg: RALConfig,
    prompts: list[dict[str, str]],
    gloss_sampler: Track1GlossSampler,
    *,
    writer_lora_dir: Path | None,
    out_path: Path,
) -> list[dict[str, Any]]:
    """Generate (or reload) paired eval stories for one arm (Before or After)."""
    generation_key = sha256(
        json.dumps(
            [
                prompts,
                gloss_sampler.entries,
                REQUIRED_TEMPLATE,
                cfg.seed,
                cfg.writer_model,
                adapter_fingerprint(writer_lora_dir),
                cfg.writer_max_seq_len,
                cfg.thinking_budget,
                cfg.max_prose_tokens,
                cfg.temperature,
                cfg.top_p,
                cfg.min_words,
                cfg.eval_samples_per_prompt,
            ],
            sort_keys=True,
        )
    )
    if out_path.exists():
        rows = _read_jsonl(out_path)
        if len(rows) == len(prompts) * cfg.eval_samples_per_prompt and all(
            r.get("generation_key") == generation_key for r in rows
        ):
            return rows

    model, tok = load_writer_4bit(
        cfg.writer_model,
        max_seq_len=cfg.writer_max_seq_len,
        lora_dir=writer_lora_dir,
        for_training=False,
        lora_r=cfg.writer_lora_r,
        lora_alpha=cfg.writer_lora_alpha,
        seed=cfg.seed,
    )
    rows = []
    try:
        max_prompt_len = max(256, cfg.writer_max_seq_len - cfg.max_new_tokens)
        for p in prompts:
            for s in range(cfg.eval_samples_per_prompt):
                primed_prompt, ideas = gloss_sampler.build_primed_prompt(
                    p["text"], prompt_id=p["row_id"], sample_idx=s, seed=cfg.seed + 7777
                )
                chat_str = tok.apply_chat_template(
                    [{"role": "user", "content": primed_prompt}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                prompt_ids = tok.encode(chat_str, add_special_tokens=False)[:max_prompt_len]
                think_ids, prose_ids, comp_ids, _ = generate_two_stage_rollout(
                    model,
                    tok,
                    prompt_ids,
                    thinking_budget=cfg.thinking_budget,
                    max_prose_tokens=cfg.max_prose_tokens,
                    temperature=cfg.temperature,
                    top_p=cfg.top_p,
                )
                raw_text = tok.decode(comp_ids, skip_special_tokens=True)
                is_valid, prose, reason = validate_rollout(raw_text, min_words=cfg.min_words)
                rows.append(
                    {
                        "generation_key": generation_key,
                        "prompt_id": p["row_id"],
                        "prompt": p["text"],
                        "sample_idx": s,
                        "ideas": ideas,
                        "is_valid": is_valid,
                        "invalid_reason": reason,
                        "think_tokens": len(think_ids),
                        "prose_tokens": len(prose_ids),
                        "prose": prose,
                        "diag": surface_diagnostics(prose),
                    }
                )
    finally:
        del model, tok
        free_cuda()

    _write_jsonl_atomic(out_path, rows)
    return rows


def _format_before_after_readme(
    summary: dict[str, Any],
    before_rows: list[dict[str, Any]],
    after_rows: list[dict[str, Any]],
    pair_scores: list[dict[str, Any]],
) -> str:
    """Build `eval_before_after/README.md` with plain-English metrics and side-by-side excerpts."""
    b = summary["before"]
    a = summary["after"]
    h2h = summary["head_to_head"]

    lines = [
        "# Paired Writer + Judge RAL Pilot: Before vs After Evaluation",
        "",
        "All metrics below are computed with **frozen** evaluators on a fixed subset of `loop-dev` "
        "fiction prompts (never `audit-dev` or `test`), paired by exact prompt + Track 1 trope draw + "
        "gloss, fixed Before register stratum, and one shared matched human reference per pair.",
        "",
        "## Summary Metrics",
        "",
        "| Metric | Before (Step 0 Base) | After (RAL Writer LoRA) | Delta | What it measures |",
        "|---|---:|---:|---:|---|",
        f"| Frozen Judge: After vs Before win rate | — | **{h2h['after_win_rate']:.1%}** "
        f"(mean p={h2h['mean_p_after_wins']:.3f}) | — | Frozen cold-start judge preference (swap-debiased) |",
        f"| Frozen Judge vs Human (mean p_win) | {b['judge_vs_human_p']:.3f} | {a['judge_vs_human_p']:.3f} | "
        f"{a['judge_vs_human_p'] - b['judge_vs_human_p']:+.3f} | Probability frozen judge picks model over shared human ref |",
        f"| WQRM-PRE (all paragraphs) | {b['wqrm_all']:.3f} | {a['wqrm_all']:.3f} | "
        f"{a['wqrm_all'] - b['wqrm_all']:+.3f} | Frozen Salesforce WQRM-PRE prose score (0–10) |",
        f"| WQRM-PRE (paired narration stratum) | {b['wqrm_narration']:.3f} | {a['wqrm_narration']:.3f} | "
        f"{a['wqrm_narration'] - b['wqrm_narration']:+.3f} | Pairs assigned to narration stratum from Before |",
        f"| WQRM-PRE (paired dialogue stratum) | {b['wqrm_dialogue']:.3f} | {a['wqrm_dialogue']:.3f} | "
        f"{a['wqrm_dialogue'] - b['wqrm_dialogue']:+.3f} | Pairs assigned to dialogue stratum from Before |",
        f"| Jina Diversity (100 × mean cos dist) | {b['jina_diversity']:.2f} | {a['jina_diversity']:.2f} | "
        f"{a['jina_diversity'] - b['jina_diversity']:+.2f} | Within-prompt semantic spread across samples |",
        f"| Mean Word Count | {b['mean_words']:.1f} | {a['mean_words']:.1f} | "
        f"{a['mean_words'] - b['mean_words']:+.1f} | Checks against GRPO length shrinkage |",
        f"| Dialogue Ratio (quote-line share) | {b['mean_dialogue_ratio']:.1%} | {a['mean_dialogue_ratio']:.1%} | "
        f"{(a['mean_dialogue_ratio'] - b['mean_dialogue_ratio']) * 100:+.1f} pp | Share of lines containing dialogue |",
        f"| Participial Rate (per 100 words) | {b['mean_participial_rate']:.2f} | {a['mean_participial_rate']:.2f} | "
        f"{a['mean_participial_rate'] - b['mean_participial_rate']:+.2f} | Comma + `-ing` trailing clause tell |",
        f"| Cliché Rate (per 1,000 words) | {b['mean_cliche_rate']:.2f} | {a['mean_cliche_rate']:.2f} | "
        f"{a['mean_cliche_rate'] - b['mean_cliche_rate']:+.2f} | 'not X, but Y' and LLM stock phrases |",
        "",
        "## Side-by-Side Before vs After Prose Excerpts",
        "",
    ]

    paired = list(zip(before_rows, after_rows, pair_scores, strict=True))
    narration_pairs = [x for x in paired if x[0]["is_valid"] and x[1]["is_valid"] and x[2].get("stratum") == "narration"]
    dialogue_pairs = [x for x in paired if x[0]["is_valid"] and x[1]["is_valid"] and x[2].get("stratum") == "dialogue"]
    valid_all = [x for x in paired if x[0]["is_valid"] and x[1]["is_valid"]]
    narration_pick = (narration_pairs + [x for x in valid_all if x not in narration_pairs])[:2]
    dialogue_pick = (dialogue_pairs + [x for x in valid_all if x not in narration_pick and x not in dialogue_pairs])[:2]

    def _append_section(title: str, picks: list[tuple[dict, dict, dict]]) -> None:
        lines.append(f"### {title}")
        lines.append("")
        for idx, (br, ar, sc) in enumerate(picks, start=1):
            idea_str = "; ".join(f"**{d['term']}**: {d['gloss']}" for d in ar["ideas"])
            lines.extend(
                [
                    f"#### Pair {idx} (`{ar['prompt_id']}`, sample {ar['sample_idx']}, stratum=`{sc.get('stratum', 'mixed')}`)",
                    f"- **Prompt:** {ar['prompt']}",
                    f"- **Track 1 Ideas:** {idea_str}",
                    f"- **Frozen Judge (After vs Before):** `p(After > Before) = {sc['p_after_vs_before']:.3f}` "
                    f"(`delta = {sc['delta_after_vs_before']:+.2f}`)",
                    f"- **Before stats:** {int(br['diag']['word_count'])} words, "
                    f"dialogue {br['diag']['dialogue_ratio']:.0%}, WQRM-PRE {br.get('wqrm_pre', float('nan')):.2f}",
                    f"- **After stats:** {int(ar['diag']['word_count'])} words, "
                    f"dialogue {ar['diag']['dialogue_ratio']:.0%}, WQRM-PRE {ar.get('wqrm_pre', float('nan')):.2f}",
                    "",
                    "**Before (Step 0 Base):**",
                    "",
                    "> " + br["prose"].replace("\n", "\n> "),
                    "",
                    "**After (RAL Writer LoRA):**",
                    "",
                    "> " + ar["prose"].replace("\n", "\n> "),
                    "",
                ]
            )

    _append_section("Narration-Focused Pairs", narration_pick)
    _append_section("Dialogue-Focused Pairs", dialogue_pick)
    return "\n".join(lines) + "\n"


def summarize_and_render_eval(
    eval_dir: Path,
    *,
    arm_div: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Render `metrics.json` and `README.md` purely from persisted `scored_{before,after}.jsonl` & `pair_scores.jsonl`."""
    before_rows = _read_jsonl(eval_dir / "scored_before.jsonl")
    after_rows = _read_jsonl(eval_dir / "scored_after.jsonl")
    pair_scores = _read_jsonl(eval_dir / "pair_scores.jsonl")
    div = arm_div or {"before": 0.0, "after": 0.0}

    def _agg(rows: list[dict[str, Any]], div_val: float) -> dict[str, float]:
        valid = [r for r in rows if r["is_valid"]]
        wqrm_all = [r["wqrm_pre"] for r in valid if math.isfinite(r.get("wqrm_pre", float("nan")))]
        wqrm_narr = [
            r["wqrm_pre"] for r in valid if r.get("stratum") == "narration" and math.isfinite(r.get("wqrm_pre", float("nan")))
        ]
        wqrm_dial = [
            r["wqrm_pre"] for r in valid if r.get("stratum") == "dialogue" and math.isfinite(r.get("wqrm_pre", float("nan")))
        ]
        return {
            "n_total": float(len(rows)),
            "n_valid": float(len(valid)),
            "judge_vs_human_p": float(np.mean([r["judge_vs_human_p"] for r in valid])) if valid else 0.0,
            "wqrm_all": float(np.mean(wqrm_all)) if wqrm_all else float("nan"),
            "wqrm_narration": float(np.mean(wqrm_narr)) if wqrm_narr else float("nan"),
            "wqrm_dialogue": float(np.mean(wqrm_dial)) if wqrm_dial else float("nan"),
            "jina_diversity": float(div_val),
            "mean_words": float(np.mean([r["diag"]["word_count"] for r in valid])) if valid else 0.0,
            "mean_dialogue_ratio": float(np.mean([r["diag"]["dialogue_ratio"] for r in valid])) if valid else 0.0,
            "mean_participial_rate": float(np.mean([r["diag"]["participial_rate"] for r in valid])) if valid else 0.0,
            "mean_cliche_rate": float(np.mean([r["diag"]["cliche_rate"] for r in valid])) if valid else 0.0,
        }

    summary = {
        "before": _agg(before_rows, div.get("before", 0.0)),
        "after": _agg(after_rows, div.get("after", 0.0)),
        "head_to_head": {
            "n_pairs": len(pair_scores),
            "after_win_rate": float(np.mean([s["after_won"] for s in pair_scores])) if pair_scores else 0.0,
            "mean_p_after_wins": float(np.mean([s["p_after_vs_before"] for s in pair_scores])) if pair_scores else 0.5,
        },
    }
    atomic_write_json(eval_dir / "metrics.json", summary)
    atomic_write_text(eval_dir / "README.md", _format_before_after_readme(summary, before_rows, after_rows, pair_scores))
    return summary


def run_before_after_eval(
    cfg: RALConfig,
    *,
    final_writer_lora: Path,
) -> dict[str, Any]:
    """Run frozen before/after evaluation, persist per-pair verdicts, and render report."""
    from writing_assistant.priming.harness.metrics import diversity
    from writing_assistant.priming.harness.scorers import JinaEmbedder
    from writing_assistant.priming.harness.style import WqrmScorer

    if cfg.human_pool_path is None or not cfg.human_pool_path.exists():
        raise FileNotFoundError(f"Human reference pool JSONL required, got: {cfg.human_pool_path}")

    eval_dir = cfg.out_dir / "eval_before_after"
    eval_dir.mkdir(parents=True, exist_ok=True)

    prompts = load_loop_dev_eval_prompts(count=cfg.eval_prompts)
    gloss_sampler = Track1GlossSampler.from_files(cfg.descriptions_path, cfg.vocab_path)
    human_pool = HumanReferencePool.from_jsonl(cfg.human_pool_path, min_words=max(80, cfg.min_words - 20))

    before_rows = _generate_eval_arm(
        cfg, prompts, gloss_sampler, writer_lora_dir=None, out_path=eval_dir / "before_generations.jsonl"
    )
    after_rows = _generate_eval_arm(
        cfg, prompts, gloss_sampler, writer_lora_dir=final_writer_lora, out_path=eval_dir / "after_generations.jsonl"
    )

    # Assign fixed register stratum from Before + ONE shared matched human ref per (prompt_id, sample_idx).
    rng = random.Random(cfg.seed + 2026)
    shared_refs: list[str] = []
    for br, ar in zip(before_rows, after_rows, strict=True):
        stratum = assign_stratum(float(br["diag"]["dialogue_ratio"]))
        br["stratum"] = stratum
        ar["stratum"] = stratum
        shared_refs.append(
            human_pool.sample_matched(
                max(cfg.min_words, int(br["diag"]["word_count"])),
                target_dialogue_ratio=float(br["diag"]["dialogue_ratio"]),
                tol=cfg.length_match_tol,
                rng=rng,
            )
        )

    # 1. Frozen cold-start judge via shared `judges/pairwise/scoring.py`
    model, tok = load_judge_4bit(
        cfg.judge_model,
        max_seq_len=cfg.judge_max_seq_len,
        adapter_dir=cfg.judge_init_lora,
        adapter_name="frozen",
        is_trainable=False,
    )
    try:
        model.eval()
        judge_pairs: list[dict[str, Any]] = []
        for idx, (br, ar, ref) in enumerate(zip(before_rows, after_rows, shared_refs, strict=True)):
            if br["is_valid"] and ar["is_valid"]:
                judge_pairs.append(
                    {"pair_id": f"h2h:{idx}", "chosen": ar["prose"], "rejected": br["prose"], "context": ar["prompt"], "kind": "prose"}
                )
            if br["is_valid"]:
                judge_pairs.append(
                    {"pair_id": f"bh:{idx}", "chosen": br["prose"], "rejected": ref, "context": br["prompt"], "kind": "prose"}
                )
            if ar["is_valid"]:
                judge_pairs.append(
                    {"pair_id": f"ah:{idx}", "chosen": ar["prose"], "rejected": ref, "context": ar["prompt"], "kind": "prose"}
                )
        scored_map = {
            r["pair_id"]: r
            for r in score_pairs_with_loaded_model(
                model,
                tok,
                judge_pairs,
                format_messages=format_fiction_messages,
                max_seq_length=cfg.judge_max_seq_len,
                batch_size=cfg.judge_batch_size,
                temperature=cfg.judge_temperature,
            )
        }
    finally:
        del model, tok
        free_cuda()

    pair_scores: list[dict[str, Any]] = []
    for idx, (br, ar, ref) in enumerate(zip(before_rows, after_rows, shared_refs, strict=True)):
        h2h = scored_map.get(f"h2h:{idx}", {"delta_ab": 0.0, "p_a": 0.5})
        br["judge_vs_human_p"] = float(scored_map[f"bh:{idx}"]["p_a"]) if f"bh:{idx}" in scored_map else 0.0
        ar["judge_vs_human_p"] = float(scored_map[f"ah:{idx}"]["p_a"]) if f"ah:{idx}" in scored_map else 0.0
        br["human_ref_sha"] = sha256(ref)[:12]
        ar["human_ref_sha"] = sha256(ref)[:12]
        pair_scores.append(
            {
                "prompt_id": ar["prompt_id"],
                "sample_idx": ar["sample_idx"],
                "stratum": br["stratum"],
                "human_ref_sha": br["human_ref_sha"],
                "delta_after_vs_before": float(h2h["delta_ab"]),
                "p_after_vs_before": float(h2h["p_a"]),
                "after_won": bool(float(h2h["delta_ab"]) > 0.0),
                "before_vs_human_p": br["judge_vs_human_p"],
                "after_vs_human_p": ar["judge_vs_human_p"],
            }
        )

    # 2. Frozen WQRM-PRE
    wqrm = WqrmScorer(name="wqrm-pre")
    try:
        for rows in (before_rows, after_rows):
            scores = wqrm.score_documents([r["prose"] for r in rows])
            for r, s in zip(rows, scores, strict=True):
                r["wqrm_pre"] = float(s) if math.isfinite(s) else float("nan")
    finally:
        del wqrm
        free_cuda()

    # 3. Frozen Jina diversity
    jina = JinaEmbedder()
    arm_div: dict[str, float] = {}
    try:
        for name, rows in (("before", before_rows), ("after", after_rows)):
            by_p: dict[str, list[str]] = {}
            for r in rows:
                if r["is_valid"]:
                    by_p.setdefault(r["prompt_id"], []).append(r["prose"])
            divs = [100.0 * float(diversity(jina(texts))) for texts in by_p.values() if len(texts) >= 2]
            arm_div[name] = float(np.mean(divs)) if divs else 0.0
    finally:
        del jina
        free_cuda()

    # Persist per-pair verdicts and scored arms atomically before summarizing.
    _write_jsonl_atomic(eval_dir / "pair_scores.jsonl", pair_scores)
    _write_jsonl_atomic(eval_dir / "scored_before.jsonl", before_rows)
    _write_jsonl_atomic(eval_dir / "scored_after.jsonl", after_rows)
    return summarize_and_render_eval(eval_dir, arm_div=arm_div)
