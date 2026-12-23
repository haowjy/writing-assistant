"""Phase 1 Divergent Ideation runner & scorer (CPU diagnostics + Sui Generis + 4 guardrails)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.evals.cpu_diagnostics.io import StoryRecord
from writing_assistant.evals.cpu_diagnostics.metrics import (
    compute_aistoryhub_cliches,
    compute_elias_collapse,
    compute_scr_and_spread,
    compute_surface_craft,
)
from writing_assistant.evals.ideation.client import IdeationClient
from writing_assistant.evals.ideation.schema import (
    IdeationPrompt,
    PremiseCandidate,
    append_jsonl_checkpoint,
    checkpoint_key,
    compute_config_hash,
    load_jsonl_checkpoint,
)

VALID_PHASE1_ARMS: tuple[str, ...] = (
    "direct",
    "verbalized_sampling",
    "divergent_angles",
)

DIVERGENT_ANGLES: tuple[tuple[str, str], ...] = (
    (
        "institutional_friction",
        "Anchor the turning point in an institutional rule, paperwork bottleneck, or procedural loophole that traps ordinary people.",
    ),
    (
        "material_scarcity",
        "Drive the conflict through a concrete physical or economic constraint—weather, supply, debt, or maintenance failure.",
    ),
    (
        "kinship_faultline",
        "Center the dilemma on an asymmetric obligation between family members, mentors, or longtime neighbors.",
    ),
    (
        "epistemic_gap",
        "Build the tension around what one party knows, suspects, or misreads from observable physical evidence.",
    ),
    (
        "moral_compromise",
        "Force a practical choice where every available move protects one legitimate stakeholder at the expense of another.",
    ),
    (
        "hidden_competence",
        "Let a seemingly minor tradesperson, clerk, or bystander hold the decisive practical leverage.",
    ),
    (
        "ironic_reversal",
        "Have an attempt to cover up or stabilize the situation accidentally create the very exposure the actor feared.",
    ),
    (
        "geographic_pressure",
        "Use the local terrain, climate, or seasonal calendar as an active deadline that forecloses easy exits.",
    ),
)

GUARDRAIL_KEYS: tuple[str, ...] = (
    "calibrated_familiarity",
    "spark_fidelity",
    "proportionate_invention",
    "beat_umphf",
)


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_phase1_messages(
    prompt: IdeationPrompt,
    arm: str,
    sample_idx: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build ideator messages for one arm with zero explicit word limits."""
    if arm not in VALID_PHASE1_ARMS:
        raise ValueError(f"Unknown Phase 1 arm {arm!r}; expected one of {VALID_PHASE1_ARMS}")

    constraints_block = "\n".join(f"- {c}" for c in prompt.constraints)
    base_user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        "Pitch one complete, concrete story premise with a specific protagonist, "
        "grounded human motives, and a clear dramatic turning point."
    )

    meta: dict[str, Any] = {"arm": arm, "sample_idx": sample_idx}

    if arm == "direct":
        system = (
            "You are a fiction development partner brainstorming grounded story premises. "
            "Respect every author constraint and deliver a single distinct premise directly, "
            "without meta-commentary."
        )
        user = base_user
    elif arm == "verbalized_sampling":
        system = (
            "You are a fiction development partner brainstorming original, grounded story premises. "
            "Before answering, silently consider a wide distribution of plausible directions for "
            "this seed—including the most common predictable ones—and deliberately select one "
            "lower-probability, less-trodden direction that remains psychologically and "
            "historically grounded. Output only the chosen premise, without preamble or probabilities."
        )
        user = (
            f"{base_user}\n\n"
            "Bypass the first predictable angle and commit to a genuinely distinct, "
            "human-grounded direction from the tail of plausible ideas."
        )
    else:  # divergent_angles
        angle_name, angle_hint = DIVERGENT_ANGLES[sample_idx % len(DIVERGENT_ANGLES)]
        meta["angle_name"] = angle_name
        system = (
            "You are a fiction development partner exploring genuinely different dramatic "
            "mechanisms for the same story seed. Respect every author constraint and output "
            "only the premise, without headings or preamble."
        )
        user = (
            f"{base_user}\n\n"
            f"Structural lens for this pitch ({angle_name}): {angle_hint}"
        )

    return [{"role": "system", "content": system}, {"role": "user", "content": user}], meta


def _build_sui_generis_messages(
    prompt: IdeationPrompt,
    target_idx: int,
    pool_texts: list[str],
) -> list[dict[str, str]]:
    """Fresh-context annotator prompt checking if target_idx echoes another pool premise."""
    others_lines = [
        f"[{idx}] {text}"
        for idx, text in enumerate(pool_texts)
        if idx != target_idx
    ]
    others_block = "\n\n".join(others_lines)
    system = (
        "You are a strict story-premise analyst checking plot-mechanism uniqueness within a "
        "brainstorm pool for the same seed. Two premises echo each other if they share the same "
        "central plot mechanism, twist, or core conflict resolution—not merely because they share "
        "the required seed setting or genre. Respond with a single JSON object only."
    )
    user = (
        f"Seed: {prompt.seed_text}\n\n"
        f"Target premise [{target_idx}]:\n{pool_texts[target_idx]}\n\n"
        f"Other premises in the same pool:\n{others_block}\n\n"
        "Return JSON with exact keys:\n"
        '{"echoed": true or false, "echoed_by": [list of integer indices from the other premises '
        'that share the same core plot mechanism, or []], "reason": "brief explanation"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_guardrail_messages(
    prompt: IdeationPrompt,
    premise_text: str,
) -> list[dict[str, str]]:
    """Fresh-context annotator prompt scoring Jimmy's 4 Phase-1 guardrails separately."""
    constraints_block = "\n".join(f"- {c}" for c in prompt.constraints)
    system = (
        "You are a disciplined fiction editor auditing a single brainstormed premise against "
        "four independent guardrails. Score each guardrail on an integer 0/1/2 scale "
        "(0 = clear fail, 1 = partial / mixed, 2 = clear pass). Do not average them. "
        "Respond with a single JSON object only."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Candidate premise:\n{premise_text}\n\n"
        "Score each guardrail independently (0 = fail, 1 = partial, 2 = pass):\n"
        "1. calibrated_familiarity: Feels grounded in recognizable human psychology, social "
        "dynamics, or real history—neither flat stock AI cliché nor alienating anti-trope weirdness.\n"
        "2. spark_fidelity: Honors the author's seed and all stated setting, tone, geography, "
        "and anchor constraints without silently drifting or dropping them.\n"
        "3. proportionate_invention: Any new plot or world elements are proportionate to the "
        "premise rather than bolting on giant unrequested magic/world rules.\n"
        "4. beat_umphf: Delivers a concrete dramatic engine, dilemma, or turning point with "
        "real consequences rather than ornamental phrasing or low-consequence filler.\n\n"
        "Return JSON with exact keys:\n"
        '{"calibrated_familiarity": 0|1|2, "spark_fidelity": 0|1|2, '
        '"proportionate_invention": 0|1|2, "beat_umphf": 0|1|2, "rationale": "brief explanation"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _coerce_score_012(value: Any, field_name: str) -> int:
    if isinstance(value, bool):
        return 2 if value else 0
    if isinstance(value, (int, float)):
        ival = int(round(value))
        if ival in (0, 1, 2):
            return ival
    if isinstance(value, str):
        low = value.strip().lower()
        if low in ("0", "fail", "false"):
            return 0
        if low in ("1", "partial", "mixed"):
            return 1
        if low in ("2", "pass", "true"):
            return 2
    raise ValueError(f"Invalid 0/1/2 guardrail score for {field_name}: {value!r}")


def _aggregate_usage(rows: list[dict[str, Any]]) -> dict[str, Any]:
    prompt_tokens = sum(int(r.get("prompt_tokens", 0)) for r in rows)
    completion_tokens = sum(int(r.get("completion_tokens", 0)) for r in rows)
    latency_s = sum(float(r.get("latency_s", 0.0)) for r in rows)
    thinking_chars = sum(int(r.get("thinking_chars", 0)) for r in rows)
    n = len(rows)
    return {
        "n_calls": n,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "mean_completion_tokens": (completion_tokens / n) if n else 0.0,
        "latency_s": latency_s,
        "mean_latency_s": (latency_s / n) if n else 0.0,
        "thinking_chars": thinking_chars,
    }


def _aggregate_guardrails(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    out: dict[str, Any] = {"n_scored": n}
    for key in GUARDRAIL_KEYS:
        vals = [int(r[key]) for r in rows if key in r]
        if not vals:
            out[key] = {
                "mean_0_to_2": 0.0,
                "pass_rate": 0.0,
                "partial_rate": 0.0,
                "fail_rate": 0.0,
            }
            continue
        m = len(vals)
        out[key] = {
            "mean_0_to_2": sum(vals) / m,
            "pass_rate": sum(1 for v in vals if v == 2) / m,
            "partial_rate": sum(1 for v in vals if v == 1) / m,
            "fail_rate": sum(1 for v in vals if v == 0) / m,
        }
    return out


def run_phase1_eval(
    prompts: list[IdeationPrompt],
    *,
    generator_client: IdeationClient,
    annotator_client: IdeationClient | None = None,
    arms: list[str] | tuple[str, ...] = ("direct", "verbalized_sampling"),
    samples_per_prompt: int = 8,
    out_dir: Path,
    use_tfidf_fallback: bool = False,
    skip_sui_generis: bool = False,
    skip_guardrails: bool = False,
) -> dict[str, Any]:
    """Run Phase 1 generation, CPU diversity scoring, Sui Generis, and 4 guardrails."""
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    for arm in arms:
        if arm not in VALID_PHASE1_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected one of {VALID_PHASE1_ARMS}")

    scorer_client = annotator_client or generator_client
    out_dir.mkdir(parents=True, exist_ok=True)

    gen_ckpt_path = out_dir / "phase1_generations.jsonl"
    sg_ckpt_path = out_dir / "phase1_sui_generis.jsonl"
    gr_ckpt_path = out_dir / "phase1_guardrails.jsonl"

    gen_cache = load_jsonl_checkpoint(gen_ckpt_path)
    sg_cache = load_jsonl_checkpoint(sg_ckpt_path)
    gr_cache = load_jsonl_checkpoint(gr_ckpt_path)

    gen_fp = generator_client.fingerprint()
    ann_fp = scorer_client.fingerprint()

    arm_reports: dict[str, Any] = {}

    for arm in arms:
        gen_cfg_hash = compute_config_hash(
            {"stage": "phase1_gen", "arm": arm, "generator": gen_fp}
        )

        # 1. Generate (resumable)
        candidates: list[PremiseCandidate] = []
        by_prompt: dict[str, list[PremiseCandidate]] = defaultdict(list)

        for prompt in prompts:
            for s_idx in range(samples_per_prompt):
                key = checkpoint_key(prompt.prompt_id, arm, s_idx, gen_cfg_hash)
                if key in gen_cache:
                    cand = PremiseCandidate.from_checkpoint_row(gen_cache[key])
                else:
                    messages, meta = build_phase1_messages(prompt, arm, s_idx)
                    resp = generator_client.complete_text(
                        messages,
                        task_tag=f"p1:{arm}:{prompt.prompt_id}:s{s_idx}",
                    )
                    cand = PremiseCandidate(
                        prompt_id=prompt.prompt_id,
                        arm=arm,
                        sample_idx=s_idx,
                        config_hash=gen_cfg_hash,
                        premise_text=resp.text,
                        prompt_tokens=resp.prompt_tokens,
                        completion_tokens=resp.completion_tokens,
                        latency_s=resp.latency_s,
                        thinking_chars=resp.thinking_chars,
                        raw_meta=meta,
                    )
                    row = cand.to_checkpoint_row()
                    append_jsonl_checkpoint(gen_ckpt_path, row)
                    gen_cache[key] = row
                candidates.append(cand)
                by_prompt[prompt.prompt_id].append(cand)

        # 2. CPU diagnostics + embeddings (reusing evals/cpu_diagnostics/metrics.py)
        texts = [c.premise_text for c in candidates]
        prompt_ids = [c.prompt_id for c in candidates]
        story_records = [
            StoryRecord(
                pair_key=f"{c.prompt_id}::{arm}::s{c.sample_idx}",
                text=c.premise_text,
                prompt_id=c.prompt_id,
                text_field="premise_text",
                model=generator_client.model,
            )
            for c in candidates
        ]

        embeddings: np.ndarray | None = None
        embedding_backend = "tfidf_svd_fallback"
        if not use_tfidf_fallback and getattr(generator_client, "embedding_model", None):
            embeddings = generator_client.embed_texts(texts)
            embedding_backend = str(generator_client.embedding_model)

        scr_metrics = compute_scr_and_spread(
            texts,
            prompt_ids=prompt_ids,
            embeddings=embeddings,
            tau_default=0.85,
        )
        elias_metrics = compute_elias_collapse(texts)
        aistoryhub_metrics = compute_aistoryhub_cliches(texts)
        surface_metrics = compute_surface_craft(story_records)

        # 3. Local Sui Generis plot-uniqueness scorer (resumable)
        sg_rows: list[dict[str, Any]] = []
        sg_summary: dict[str, Any] | None = None
        if not skip_sui_generis and samples_per_prompt >= 2:
            per_prompt_sg: dict[str, dict[str, Any]] = {}
            for prompt in prompts:
                pool = by_prompt[prompt.prompt_id]
                pool_texts = [c.premise_text for c in pool]
                pool_digest = _text_digest("\n---\n".join(pool_texts))
                sg_cfg_hash = compute_config_hash(
                    {
                        "stage": "phase1_sui_generis",
                        "arm": arm,
                        "annotator": ann_fp,
                        "pool_digest": pool_digest,
                    }
                )
                prompt_echoes = 0
                for s_idx in range(len(pool)):
                    key = checkpoint_key(prompt.prompt_id, arm, s_idx, sg_cfg_hash)
                    if key in sg_cache:
                        row = sg_cache[key]
                    else:
                        messages = _build_sui_generis_messages(prompt, s_idx, pool_texts)
                        resp = scorer_client.complete_json(
                            messages,
                            task_tag=f"p1_sg:{arm}:{prompt.prompt_id}:s{s_idx}",
                        )
                        parsed = resp.parsed_json or {}
                        echoed = bool(parsed.get("echoed", False))
                        raw_by = parsed.get("echoed_by") or []
                        echoed_by = [
                            int(x)
                            for x in raw_by
                            if isinstance(x, (int, float))
                            and 0 <= int(x) < len(pool)
                            and int(x) != s_idx
                        ]
                        if echoed_by and not echoed:
                            echoed = True
                        row = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": arm,
                            "sample_idx": s_idx,
                            "config_hash": sg_cfg_hash,
                            "echoed": echoed,
                            "echoed_by": echoed_by,
                            "reason": str(parsed.get("reason", "")),
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "latency_s": resp.latency_s,
                            "thinking_chars": resp.thinking_chars,
                        }
                        append_jsonl_checkpoint(sg_ckpt_path, row)
                        sg_cache[key] = row
                    sg_rows.append(row)
                    if row.get("echoed"):
                        prompt_echoes += 1

                n_pool = len(pool)
                per_prompt_sg[prompt.prompt_id] = {
                    "n_candidates": n_pool,
                    "echo_count": prompt_echoes,
                    "echoed_fraction": prompt_echoes / n_pool if n_pool else 0.0,
                    "unique_rate": 1.0 - (prompt_echoes / n_pool) if n_pool else 0.0,
                }

            total_n = len(sg_rows)
            total_echoes = sum(1 for r in sg_rows if r.get("echoed"))
            echoed_frac = total_echoes / total_n if total_n else 0.0
            sg_summary = {
                "n_candidates": total_n,
                "echo_count": total_echoes,
                "echoed_fraction": echoed_frac,
                "unique_rate": 1.0 - echoed_frac,
                "per_prompt": per_prompt_sg,
                "usage": _aggregate_usage(sg_rows),
            }

        # 4. Phase-1 Guardrails (resumable, 4 separate scores — never collapsed)
        gr_rows: list[dict[str, Any]] = []
        gr_summary: dict[str, Any] | None = None
        if not skip_guardrails:
            for prompt in prompts:
                for cand in by_prompt[prompt.prompt_id]:
                    gr_cfg_hash = compute_config_hash(
                        {
                            "stage": "phase1_guardrails",
                            "arm": arm,
                            "annotator": ann_fp,
                            "text_digest": _text_digest(cand.premise_text),
                        }
                    )
                    key = checkpoint_key(cand.prompt_id, arm, cand.sample_idx, gr_cfg_hash)
                    if key in gr_cache:
                        row = gr_cache[key]
                    else:
                        messages = _build_guardrail_messages(prompt, cand.premise_text)
                        resp = scorer_client.complete_json(
                            messages,
                            task_tag=f"p1_gr:{arm}:{cand.prompt_id}:s{cand.sample_idx}",
                        )
                        parsed = resp.parsed_json or {}
                        scores = {
                            gkey: _coerce_score_012(parsed.get(gkey), gkey)
                            for gkey in GUARDRAIL_KEYS
                        }
                        row = {
                            "id": cand.prompt_id,
                            "prompt_id": cand.prompt_id,
                            "arm": arm,
                            "sample_idx": cand.sample_idx,
                            "config_hash": gr_cfg_hash,
                            **scores,
                            "rationale": str(parsed.get("rationale", "")),
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "latency_s": resp.latency_s,
                            "thinking_chars": resp.thinking_chars,
                        }
                        append_jsonl_checkpoint(gr_ckpt_path, row)
                        gr_cache[key] = row
                    gr_rows.append(row)

            gr_summary = {
                **_aggregate_guardrails(gr_rows),
                "usage": _aggregate_usage(gr_rows),
            }

        # Collect concrete verbatim examples for README.md (up to 3)
        sg_by_key = {(r["prompt_id"], int(r["sample_idx"])): r for r in sg_rows}
        gr_by_key = {(r["prompt_id"], int(r["sample_idx"])): r for r in gr_rows}
        examples: list[dict[str, Any]] = []
        for cand in candidates[:3]:
            ex: dict[str, Any] = {
                "prompt_id": cand.prompt_id,
                "sample_idx": cand.sample_idx,
                "premise_text": cand.premise_text,
                "completion_tokens": cand.completion_tokens,
            }
            if (cand.prompt_id, cand.sample_idx) in sg_by_key:
                sgr = sg_by_key[(cand.prompt_id, cand.sample_idx)]
                ex["sui_generis"] = {
                    "echoed": bool(sgr.get("echoed", False)),
                    "echoed_by": list(sgr.get("echoed_by") or []),
                    "reason": str(sgr.get("reason", "")),
                }
            if (cand.prompt_id, cand.sample_idx) in gr_by_key:
                grr = gr_by_key[(cand.prompt_id, cand.sample_idx)]
                ex["guardrails"] = {
                    **{k: int(grr[k]) for k in GUARDRAIL_KEYS},
                    "rationale": str(grr.get("rationale", "")),
                }
            examples.append(ex)

        arm_reports[arm] = {
            "n_prompts": len(prompts),
            "samples_per_prompt": samples_per_prompt,
            "n_candidates": len(candidates),
            "embedding_backend": embedding_backend,
            "generation_usage": _aggregate_usage([c.to_checkpoint_row() for c in candidates]),
            "diversity_scr_vendi": scr_metrics,
            "elias": elias_metrics,
            "aistoryhub_cliches": aistoryhub_metrics,
            "surface_craft": surface_metrics,
            "sui_generis": sg_summary,
            "guardrails": gr_summary,
            "examples": examples,
        }

    return {
        "eval": "ideation_phase1",
        "generator": gen_fp,
        "annotator": ann_fp,
        "n_prompts": len(prompts),
        "samples_per_prompt": samples_per_prompt,
        "arms": list(arms),
        "results": arm_reports,
    }
