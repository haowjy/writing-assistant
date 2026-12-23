"""Goal 3 Stage A: 2-Model Text Bridge (Unconstrained Primer -> Fresh Pruner -> Disciplined Writer).

Benchmarks three arms on identical prompts & seeds with exact token/latency accounting:
- `one_model_direct`: Disciplined Writer (`thinking=False`) drafts directly from the prompt.
- `one_model_thinking`: Disciplined Writer (`thinking=True`) plans and drafts in one model.
- `two_model_bridge`: Model 1 Primer generates K prior-conditioned rough premise notes ->
  Fresh-Context Phase 2 Pruner selects 1 winner (at most 1 widened retry on `REJECT_ALL`) ->
  Model 2 Disciplined Writer (`thinking=False`) writes the scene from ONLY prompt + winning note.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from random import Random
from typing import Any

import httpx
import numpy as np

from writing_assistant.evals.cpu_diagnostics.io import StoryRecord
from writing_assistant.evals.cpu_diagnostics.metrics import (
    compute_aistoryhub_cliches,
    compute_elias_collapse,
    compute_scr_and_spread,
    compute_surface_craft,
)
from writing_assistant.evals.ideation.benchmarks import validate_benchmarks
from writing_assistant.evals.ideation.client import IdeationClient
from writing_assistant.evals.ideation.phase2 import (
    DISPLAY_LABELS,
    _build_pruner_messages,
    _parse_verdict_json,
)
from writing_assistant.evals.ideation.priors import (
    PRIOR_FORMS,
    PriorSeed,
    RenderedPrior,
    build_prior_premise_messages,
    normalize_prior_key,
    render_prior_form,
)
from writing_assistant.evals.ideation.schema import (
    IdeationPrompt,
    Phase2Batch,
    Phase2Candidate,
    append_jsonl_checkpoint,
    assert_not_fireworks,
    checkpoint_key,
    compute_config_hash,
    load_jsonl_checkpoint,
)
from writing_assistant.evals.longform_structural.llm_client import resolve_api_key
from writing_assistant.judges.fiction_prompts import format_fiction_messages
from writing_assistant.judges.layer0_gate import check_layer0_veto
from writing_assistant.judges.pairwise.scoring import (
    extract_ab_logprobs,
    swap_debiased_score,
)

STAGE_A_ARMS: tuple[str, ...] = (
    "one_model_direct",
    "one_model_thinking",
    "two_model_bridge",
)

CANONICAL_COMPARISONS: tuple[tuple[str, str], ...] = (
    ("two_model_bridge", "one_model_direct"),
    ("two_model_bridge", "one_model_thinking"),
    ("one_model_thinking", "one_model_direct"),
)

DEFAULT_CRAFT_JUDGE_BASE_URL = "http://minibox:8401/v1"
DEFAULT_CRAFT_JUDGE_MODEL = "qwen3-14b-judge-v3.1"
DEFAULT_CRAFT_JUDGE_TEMPERATURE = 1.4472  # T_ral calibrated temperature


def _prompt_context_text(prompt: IdeationPrompt) -> str:
    constraints_block = "\n".join(f"- {c}" for c in prompt.constraints)
    return f"Story seed:\n{prompt.seed_text}\n\nAuthor constraints:\n{constraints_block}"


def build_direct_writer_messages(prompt: IdeationPrompt) -> list[dict[str, str]]:
    """Build Disciplined Writer messages directly from the prompt (zero explicit word limits)."""
    system = (
        "You are a disciplined literary fiction writer. Draft a grounded, vivid scene that "
        "honors every author constraint, commits to specific physical detail, character "
        "agency, and subtext, and avoids stock AI clichés or tidy moralizing endings. "
        "Output only the fiction scene, without titles, headings, or commentary."
    )
    user = (
        f"{_prompt_context_text(prompt)}\n\n"
        "Write the opening scene for this story directly."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_bridge_writer_messages(
    prompt: IdeationPrompt,
    winning_note: str,
) -> list[dict[str, str]]:
    """Build Model 2 Disciplined Writer messages from ONLY prompt + winning compact note.

    Model 2 never sees rejected notes, pruner rationales, or prior metadata.
    Zero explicit word limits.
    """
    system = (
        "You are a disciplined literary fiction writer. Draft a grounded, vivid scene that "
        "honors every author constraint and enacts the selected premise note through concrete "
        "action, dialogue, sensory detail, and character agency—never summarizing or "
        "moralizing the note from outside. Output only the fiction scene, without titles, "
        "headings, or commentary."
    )
    user = (
        f"{_prompt_context_text(prompt)}\n\n"
        f"Selected premise note:\n{winning_note.strip()}\n\n"
        "Write the opening scene realizing this premise."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _draw_bridge_candidate_priors(
    priors: Sequence[PriorSeed],
    *,
    priors_per_candidate: int,
    seed_key: str,
    exclude_term_ids: set[str] | None = None,
) -> list[PriorSeed]:
    """Deterministically draw `priors_per_candidate` distinct priors for one bridge candidate."""
    if priors_per_candidate < 1:
        raise ValueError("priors_per_candidate must be >= 1")
    excluded = exclude_term_ids or set()
    eligible = [p for p in priors if p.term_id not in excluded]
    if len(eligible) < priors_per_candidate:
        eligible = list(priors)
    if len(eligible) < priors_per_candidate:
        raise ValueError(
            f"Need at least {priors_per_candidate} priors, found {len(priors)}"
        )

    rng = Random(f"bridge_draw:{seed_key}")
    indices = list(range(len(eligible)))
    rng.shuffle(indices)

    chosen: list[PriorSeed] = []
    used_terms: set[str] = set()
    for idx in indices:
        cand = eligible[idx]
        nk = normalize_prior_key(cand.term)
        if nk in used_terms:
            continue
        chosen.append(cand)
        used_terms.add(nk)
        if len(chosen) == priors_per_candidate:
            break
    if len(chosen) < priors_per_candidate:
        for idx in indices:
            cand = eligible[idx]
            if cand.term_id not in {c.term_id for c in chosen}:
                chosen.append(cand)
                if len(chosen) == priors_per_candidate:
                    break
    return chosen


def _build_bridge_pruner_messages(
    prompt: IdeationPrompt,
    candidates: list[Phase2Candidate],
    *,
    batch_id: str,
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Build fresh-context Phase 2 pruner messages reusing `phase2.py`."""
    k = len(candidates)
    if k < 2 or k > 8:
        raise ValueError(f"Bridge pruner requires 2 <= k_candidates <= 8, got {k}")

    display_texts = {c.candidate_id: c.text for c in candidates}
    if k == 4:
        batch = Phase2Batch(
            batch_id=batch_id,
            batch_type="mixed_with_gold",
            genre_family=prompt.genre_family,
            prompt_text=prompt.seed_text,
            constraints=list(prompt.constraints),
            prior_context=None,
            ground_truth_action="ACCEPT",
            gold_candidate_id=None,
            candidates=candidates,
        )
        label_to_cid = {lbl: c.candidate_id for lbl, c in zip(DISPLAY_LABELS, candidates)}
        return _build_pruner_messages(batch, candidates, display_texts), label_to_cid

    labels = tuple(chr(ord("A") + i) for i in range(k))
    label_to_cid = {lbl: c.candidate_id for lbl, c in zip(labels, candidates)}
    constraints_block = "\n".join(f"- {c}" for c in prompt.constraints)
    cand_blocks = [f"[{lbl}]\n{c.text}" for lbl, c in zip(labels, candidates)]
    labels_schema = " | ".join(f'"{lbl}"' for lbl in labels) + " | null"

    system = (
        "You are a disciplined, fresh-context fiction development pruner. You did not write "
        "these candidates and have zero attachment to them. Your job is to either select the "
        "ONE strong, grounded candidate that honors the author's seed and constraints, OR "
        "reject the entire batch if none of the candidates is strong enough.\n\n"
        "You have three valid actions:\n"
        "- ACCEPT: Exactly one candidate is genuinely strong, grounded, and constraint-faithful.\n"
        "- REJECT_ALL: Every candidate in the batch is weak, off-tone, cliché, or filler.\n"
        "- ABSTAIN: Only if you genuinely cannot determine whether any candidate qualifies.\n\n"
        "Respond with a single JSON object only."
    )
    user = (
        f"Story prompt:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Candidates:\n" + "\n\n".join(cand_blocks) + "\n\n"
        "Return JSON with exact keys:\n"
        '{"action": "ACCEPT" | "REJECT_ALL" | "ABSTAIN", '
        f'"selected_label": {labels_schema}, '
        '"rationale": "concise explanation referencing specific candidate flaws and strengths"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], label_to_cid


class PairwiseCraftJudgeClient:
    """Bidirectional swap-debiased prose-craft judge over OpenAI-compatible logprobs API."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_CRAFT_JUDGE_BASE_URL,
        model: str = DEFAULT_CRAFT_JUDGE_MODEL,
        temperature: float = DEFAULT_CRAFT_JUDGE_TEMPERATURE,
        api_key: str | None = None,
        api_key_env: str = "CRAFT_JUDGE_API_KEY",
        top_logprobs: int = 5,
        timeout_s: float = 120.0,
        max_retries: int = 3,
        retry_backoff_s: float = 1.5,
        http_client: httpx.Client | None = None,
    ) -> None:
        assert_not_fireworks(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.temperature = float(temperature)
        self.api_key = resolve_api_key(api_key, base_url=self.base_url, env_var=api_key_env)
        self.top_logprobs = int(top_logprobs)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)
        self._http_client = http_client

    def fingerprint(self) -> dict[str, Any]:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "top_logprobs": self.top_logprobs,
        }

    def _score_one_order(self, messages: list[dict[str, str]]) -> tuple[float, float]:
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": True,
            "top_logprobs": self.top_logprobs,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self._http_client is not None:
                    resp = self._http_client.post(url, json=payload, headers=headers)
                else:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                choice = data["choices"][0]
                content_lp = (choice.get("logprobs") or {}).get("content") or []
                if not content_lp:
                    raise ValueError(f"Missing logprobs.content in judge response: {data}")
                top_lps = content_lp[0].get("top_logprobs") or []
                return extract_ab_logprobs(top_lps)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
        raise RuntimeError(
            f"Craft judge call failed after {self.max_retries} attempts: {last_err}"
        ) from last_err

    def score_pair(
        self,
        *,
        text_a: str,
        text_b: str,
        context: str,
        kind: str = "prose",
    ) -> dict[str, Any]:
        """Run bidirectional fwd + rev calls and return swap-debiased scores."""
        pair = {"text_a": text_a, "text_b": text_b, "context": context, "kind": kind}
        fwd_msgs = format_fiction_messages(pair, "fwd")
        rev_msgs = format_fiction_messages(pair, "rev")
        la_fwd, lb_fwd = self._score_one_order(fwd_msgs)
        la_rev, lb_rev = self._score_one_order(rev_msgs)
        debiased = swap_debiased_score(
            la_fwd,
            lb_fwd,
            la_rev,
            lb_rev,
            temperature=self.temperature,
        )
        return {
            "la_fwd": la_fwd,
            "lb_fwd": lb_fwd,
            "la_rev": la_rev,
            "lb_rev": lb_rev,
            **debiased,
        }


def _aggregate_bridge_arm_tokens(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    primer_p = sum(int(r.get("primer_prompt_tokens", 0)) for r in rows)
    primer_c = sum(int(r.get("primer_completion_tokens", 0)) for r in rows)
    primer_tot = sum(int(r.get("primer_tokens", 0)) for r in rows)

    pruner_p = sum(int(r.get("pruner_prompt_tokens", 0)) for r in rows)
    pruner_c = sum(int(r.get("pruner_completion_tokens", 0)) for r in rows)
    pruner_tot = sum(int(r.get("pruner_tokens", 0)) for r in rows)

    writer_p = sum(int(r.get("writer_prompt_tokens", 0)) for r in rows)
    writer_c = sum(int(r.get("writer_completion_tokens", 0)) for r in rows)
    writer_tot = sum(int(r.get("writer_tokens", 0)) for r in rows)

    total_tok = sum(int(r.get("total_tokens", 0)) for r in rows)
    primer_lat = sum(float(r.get("primer_latency_s", 0.0)) for r in rows)
    pruner_lat = sum(float(r.get("pruner_latency_s", 0.0)) for r in rows)
    writer_lat = sum(float(r.get("writer_latency_s", 0.0)) for r in rows)
    total_lat = sum(float(r.get("total_latency_s", 0.0)) for r in rows)
    thinking_chars = sum(int(r.get("thinking_chars", 0)) for r in rows)
    reject_retries = sum(int(r.get("reject_all_retries", 0)) for r in rows)
    fallbacks = sum(1 for r in rows if r.get("fallback_used"))

    return {
        "n_scenes": n,
        "primer_prompt_tokens": primer_p,
        "primer_completion_tokens": primer_c,
        "primer_tokens": primer_tot,
        "pruner_prompt_tokens": pruner_p,
        "pruner_completion_tokens": pruner_c,
        "pruner_tokens": pruner_tot,
        "writer_prompt_tokens": writer_p,
        "writer_completion_tokens": writer_c,
        "writer_tokens": writer_tot,
        "total_tokens": total_tok,
        "mean_primer_tokens": (primer_tot / n) if n else 0.0,
        "mean_pruner_tokens": (pruner_tot / n) if n else 0.0,
        "mean_writer_tokens": (writer_tot / n) if n else 0.0,
        "mean_writer_completion_tokens": (writer_c / n) if n else 0.0,
        "mean_total_tokens": (total_tok / n) if n else 0.0,
        "primer_latency_s": primer_lat,
        "pruner_latency_s": pruner_lat,
        "writer_latency_s": writer_lat,
        "total_latency_s": total_lat,
        "mean_latency_s": (total_lat / n) if n else 0.0,
        "thinking_chars": thinking_chars,
        "reject_all_retries": reject_retries,
        "fallback_count": fallbacks,
    }


def _run_two_model_bridge_sample(
    prompt: IdeationPrompt,
    sample_idx: int,
    *,
    priors: Sequence[PriorSeed],
    prior_form: str,
    k_candidates: int,
    priors_per_candidate: int,
    seed: int,
    primer_client: IdeationClient,
    pruner_client: IdeationClient,
    writer_client: IdeationClient,
    render_cache: dict[tuple[str, str, int, str], dict[str, Any]],
    render_ckpt_path: Path,
) -> dict[str, Any]:
    """Execute one full 2-model bridge pipeline (Primer -> Pruner [max 1 retry] -> Writer)."""
    primer_prompt_tokens = 0
    primer_completion_tokens = 0
    primer_latency_s = 0.0
    primer_thinking_chars = 0

    pruner_prompt_tokens = 0
    pruner_completion_tokens = 0
    pruner_latency_s = 0.0
    pruner_thinking_chars = 0

    used_term_ids: set[str] = set()
    winning_note = ""
    winning_priors_trace: list[dict[str, Any]] = []
    all_drawn_priors_trace: list[dict[str, Any]] = []
    pruner_rationale = ""
    pruner_action = "REJECT_ALL"
    reject_all_retries = 0
    fallback_used = False

    # Attempt 0 = initial batch; Attempt 1 = at most 1 widened regeneration batch on REJECT_ALL.
    for attempt in (0, 1):
        batch_candidates: list[Phase2Candidate] = []
        cand_priors_map: dict[str, list[dict[str, Any]]] = {}

        for k_idx in range(k_candidates):
            drawn = _draw_bridge_candidate_priors(
                priors,
                priors_per_candidate=priors_per_candidate,
                seed_key=f"{seed}:{prompt.prompt_id}:s{sample_idx}:a{attempt}:k{k_idx}",
                exclude_term_ids=used_term_ids,
            )
            used_term_ids.update(p.term_id for p in drawn)

            rendered_list: list[RenderedPrior] = []
            for p_seed in drawn:
                rp = render_prior_form(
                    p_seed,
                    prior_form,
                    client=primer_client,
                    cache=render_cache,
                    cache_path=render_ckpt_path,
                )
                rendered_list.append(rp)
                if rp.used_llm:
                    primer_prompt_tokens += rp.prompt_tokens
                    primer_completion_tokens += rp.completion_tokens
                    primer_latency_s += rp.latency_s
                    primer_thinking_chars += rp.thinking_chars

            p_msgs, p_meta = build_prior_premise_messages(prompt, rendered_list, prior_form)
            if attempt == 1:
                p_msgs = [
                    p_msgs[0],
                    {
                        "role": "user",
                        "content": (
                            p_msgs[1]["content"]
                            + "\n\nTake a wider, fresh structural direction distinct from obvious "
                            "first-pass takes while staying grounded in the author's constraints."
                        ),
                    },
                ]

            resp = primer_client.complete_text(
                p_msgs,
                task_tag=f"bridge_primer:{prompt.prompt_id}:s{sample_idx}:a{attempt}:k{k_idx}",
            )
            primer_prompt_tokens += resp.prompt_tokens
            primer_completion_tokens += resp.completion_tokens
            primer_latency_s += resp.latency_s
            primer_thinking_chars += resp.thinking_chars

            cid = f"c{attempt}_{k_idx}"
            batch_candidates.append(
                Phase2Candidate(candidate_id=cid, text=resp.text, role="bridge_candidate")
            )
            priors_trace = list(p_meta["priors"])
            cand_priors_map[cid] = priors_trace
            all_drawn_priors_trace.extend(priors_trace)

        pruner_msgs, label_to_cid = _build_bridge_pruner_messages(
            prompt,
            batch_candidates,
            batch_id=f"{prompt.prompt_id}:s{sample_idx}:a{attempt}",
        )
        p_resp = pruner_client.complete_json(
            pruner_msgs,
            task_tag=f"bridge_pruner:{prompt.prompt_id}:s{sample_idx}:a{attempt}",
        )
        pruner_prompt_tokens += p_resp.prompt_tokens
        pruner_completion_tokens += p_resp.completion_tokens
        pruner_latency_s += p_resp.latency_s
        pruner_thinking_chars += p_resp.thinking_chars

        action, selected_cid, rationale = _parse_verdict_json(
            p_resp.parsed_json or {},
            label_to_cid,
        )
        pruner_action = action
        pruner_rationale = rationale

        if action == "ACCEPT" and selected_cid is not None:
            by_id = {c.candidate_id: c.text for c in batch_candidates}
            winning_note = by_id[selected_cid]
            winning_priors_trace = cand_priors_map[selected_cid]
            break

        if attempt == 0:
            reject_all_retries = 1
        else:
            # Clean fallback after 1 retry so Model 2 still drafts and the run stays recoverable.
            fallback_used = True
            fallback_cand = batch_candidates[0]
            winning_note = fallback_cand.text
            winning_priors_trace = cand_priors_map[fallback_cand.candidate_id]

    # Step 3: Model 2 Disciplined Writer sees ONLY prompt + winning_note (never rejected notes).
    writer_msgs = build_bridge_writer_messages(prompt, winning_note)
    w_resp = writer_client.complete_text(
        writer_msgs,
        task_tag=f"bridge_writer:{prompt.prompt_id}:s{sample_idx}",
    )

    primer_tokens = primer_prompt_tokens + primer_completion_tokens
    pruner_tokens = pruner_prompt_tokens + pruner_completion_tokens
    writer_tokens = w_resp.prompt_tokens + w_resp.completion_tokens

    return {
        "scene_text": w_resp.text,
        "winning_note": winning_note,
        "winning_priors": winning_priors_trace,
        "all_drawn_priors": all_drawn_priors_trace,
        "pruner_action": pruner_action,
        "pruner_rationale": pruner_rationale,
        "reject_all_retries": reject_all_retries,
        "fallback_used": fallback_used,
        "primer_prompt_tokens": primer_prompt_tokens,
        "primer_completion_tokens": primer_completion_tokens,
        "primer_tokens": primer_tokens,
        "pruner_prompt_tokens": pruner_prompt_tokens,
        "pruner_completion_tokens": pruner_completion_tokens,
        "pruner_tokens": pruner_tokens,
        "writer_prompt_tokens": w_resp.prompt_tokens,
        "writer_completion_tokens": w_resp.completion_tokens,
        "writer_tokens": writer_tokens,
        "total_tokens": primer_tokens + pruner_tokens + writer_tokens,
        "primer_latency_s": primer_latency_s,
        "pruner_latency_s": pruner_latency_s,
        "writer_latency_s": w_resp.latency_s,
        "total_latency_s": primer_latency_s + pruner_latency_s + w_resp.latency_s,
        "thinking_chars": primer_thinking_chars + pruner_thinking_chars + w_resp.thinking_chars,
    }


def run_stage_a_bridge(
    prompts: list[IdeationPrompt],
    priors: list[PriorSeed],
    *,
    direct_writer_client: IdeationClient,
    thinking_writer_client: IdeationClient | None = None,
    primer_client: IdeationClient | None = None,
    pruner_client: IdeationClient | None = None,
    arms: Sequence[str] = STAGE_A_ARMS,
    prior_form: str = "mechanism_gloss",
    k_candidates: int = 4,
    priors_per_candidate: int = 2,
    samples_per_prompt: int = 2,
    seed: int = 42,
    out_dir: Path,
    use_tfidf_fallback: bool = False,
    craft_judge_base_url: str = DEFAULT_CRAFT_JUDGE_BASE_URL,
    craft_judge_model: str = DEFAULT_CRAFT_JUDGE_MODEL,
    craft_judge_temperature: float = DEFAULT_CRAFT_JUDGE_TEMPERATURE,
    craft_judge_api_key: str | None = None,
    craft_judge_http_client: httpx.Client | None = None,
    skip_craft_judge: bool = False,
) -> dict[str, Any]:
    """Run Goal 3 Stage A 2-model text bridge benchmark across 3 arms."""
    if not prompts or not arms:
        raise ValueError("Stage A bridge requires prompts and arms")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    if prior_form not in PRIOR_FORMS:
        raise ValueError(f"Unknown prior_form {prior_form!r}; expected one of {PRIOR_FORMS}")
    for arm in arms:
        if arm not in STAGE_A_ARMS:
            raise ValueError(f"Unknown Stage A arm {arm!r}; expected one of {STAGE_A_ARMS}")
    if "two_model_bridge" in arms and not priors:
        raise ValueError("two_model_bridge arm requires non-empty eval priors")

    validate_benchmarks(prompts, [], strict_counts=False)

    # Fail-closed Fireworks check on judge URL before doing any work when judge is enabled.
    craft_judge: PairwiseCraftJudgeClient | None = None
    if not skip_craft_judge:
        craft_judge = PairwiseCraftJudgeClient(
            base_url=craft_judge_base_url,
            model=craft_judge_model,
            temperature=craft_judge_temperature,
            api_key=craft_judge_api_key,
            http_client=craft_judge_http_client,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    thinking_client = thinking_writer_client or direct_writer_client
    m1_client = primer_client or direct_writer_client
    m_pruner_client = pruner_client or direct_writer_client

    scene_ckpt_path = out_dir / "stage_a_scenes.jsonl"
    render_ckpt_path = out_dir / "stage_a_prior_renders.jsonl"
    judge_ckpt_path = out_dir / "stage_a_craft_judge.jsonl"

    scene_cache = load_jsonl_checkpoint(scene_ckpt_path)
    render_cache = load_jsonl_checkpoint(render_ckpt_path)
    judge_cache = load_jsonl_checkpoint(judge_ckpt_path)

    direct_fp = direct_writer_client.fingerprint()
    thinking_fp = thinking_client.fingerprint()
    primer_fp = m1_client.fingerprint()
    pruner_fp = m_pruner_client.fingerprint()

    prompt_by_id = {p.prompt_id: p for p in prompts}
    scenes_by_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    scene_lookup: dict[tuple[str, str, int], dict[str, Any]] = {}

    # 1. Generate final scenes per arm (resumable)
    for arm in arms:
        for prompt in prompts:
            for s_idx in range(samples_per_prompt):
                if arm == "one_model_direct":
                    msgs = build_direct_writer_messages(prompt)
                    cfg_hash = compute_config_hash(
                        {"stage": "stage_a_scene", "arm": arm, "writer": direct_fp, "messages": msgs}
                    )
                    key = checkpoint_key(prompt.prompt_id, arm, s_idx, cfg_hash)
                    if key in scene_cache:
                        row = scene_cache[key]
                    else:
                        resp = direct_writer_client.complete_text(
                            msgs,
                            task_tag=f"stage_a:{arm}:{prompt.prompt_id}:s{s_idx}",
                        )
                        w_tok = resp.prompt_tokens + resp.completion_tokens
                        row = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": arm,
                            "sample_idx": s_idx,
                            "config_hash": cfg_hash,
                            "scene_text": resp.text,
                            "primer_prompt_tokens": 0,
                            "primer_completion_tokens": 0,
                            "primer_tokens": 0,
                            "pruner_prompt_tokens": 0,
                            "pruner_completion_tokens": 0,
                            "pruner_tokens": 0,
                            "writer_prompt_tokens": resp.prompt_tokens,
                            "writer_completion_tokens": resp.completion_tokens,
                            "writer_tokens": w_tok,
                            "total_tokens": w_tok,
                            "primer_latency_s": 0.0,
                            "pruner_latency_s": 0.0,
                            "writer_latency_s": resp.latency_s,
                            "total_latency_s": resp.latency_s,
                            "thinking_chars": resp.thinking_chars,
                            "reject_all_retries": 0,
                            "fallback_used": False,
                        }
                        append_jsonl_checkpoint(scene_ckpt_path, row)
                        scene_cache[key] = row

                elif arm == "one_model_thinking":
                    msgs = build_direct_writer_messages(prompt)
                    cfg_hash = compute_config_hash(
                        {
                            "stage": "stage_a_scene",
                            "arm": arm,
                            "writer": thinking_fp,
                            "messages": msgs,
                        }
                    )
                    key = checkpoint_key(prompt.prompt_id, arm, s_idx, cfg_hash)
                    if key in scene_cache:
                        row = scene_cache[key]
                    else:
                        resp = thinking_client.complete_text(
                            msgs,
                            task_tag=f"stage_a:{arm}:{prompt.prompt_id}:s{s_idx}",
                        )
                        w_tok = resp.prompt_tokens + resp.completion_tokens
                        row = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": arm,
                            "sample_idx": s_idx,
                            "config_hash": cfg_hash,
                            "scene_text": resp.text,
                            "primer_prompt_tokens": 0,
                            "primer_completion_tokens": 0,
                            "primer_tokens": 0,
                            "pruner_prompt_tokens": 0,
                            "pruner_completion_tokens": 0,
                            "pruner_tokens": 0,
                            "writer_prompt_tokens": resp.prompt_tokens,
                            "writer_completion_tokens": resp.completion_tokens,
                            "writer_tokens": w_tok,
                            "total_tokens": w_tok,
                            "primer_latency_s": 0.0,
                            "pruner_latency_s": 0.0,
                            "writer_latency_s": resp.latency_s,
                            "total_latency_s": resp.latency_s,
                            "thinking_chars": resp.thinking_chars,
                            "reject_all_retries": 0,
                            "fallback_used": False,
                        }
                        append_jsonl_checkpoint(scene_ckpt_path, row)
                        scene_cache[key] = row

                else:  # two_model_bridge
                    cfg_hash = compute_config_hash(
                        {
                            "stage": "stage_a_scene",
                            "arm": arm,
                            "prompt": prompt.to_dict(),
                            "prior_form": prior_form,
                            "k_candidates": k_candidates,
                            "priors_per_candidate": priors_per_candidate,
                            "seed": seed,
                            "n_prior_pool": len(priors),
                            "primer": primer_fp,
                            "pruner": pruner_fp,
                            "writer": direct_fp,
                        }
                    )
                    key = checkpoint_key(prompt.prompt_id, arm, s_idx, cfg_hash)
                    if key in scene_cache:
                        row = scene_cache[key]
                    else:
                        bridge_out = _run_two_model_bridge_sample(
                            prompt,
                            s_idx,
                            priors=priors,
                            prior_form=prior_form,
                            k_candidates=k_candidates,
                            priors_per_candidate=priors_per_candidate,
                            seed=seed,
                            primer_client=m1_client,
                            pruner_client=m_pruner_client,
                            writer_client=direct_writer_client,
                            render_cache=render_cache,
                            render_ckpt_path=render_ckpt_path,
                        )
                        row = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": arm,
                            "sample_idx": s_idx,
                            "config_hash": cfg_hash,
                            **bridge_out,
                        }
                        append_jsonl_checkpoint(scene_ckpt_path, row)
                        scene_cache[key] = row

                scenes_by_arm[arm].append(row)
                scene_lookup[(arm, prompt.prompt_id, s_idx)] = row

    # 2. Diversity, anti-slop, surface craft, and Layer-0 hard veto per arm
    arm_reports: dict[str, Any] = {}
    for arm in arms:
        rows = scenes_by_arm[arm]
        texts = [str(r["scene_text"]) for r in rows]
        prompt_ids = [str(r["prompt_id"]) for r in rows]
        story_records = [
            StoryRecord(
                pair_key=f"{r['prompt_id']}::{arm}::s{r['sample_idx']}",
                text=str(r["scene_text"]),
                prompt_id=str(r["prompt_id"]),
                text_field="scene_text",
                model=direct_writer_client.model,
            )
            for r in rows
        ]

        embeddings: np.ndarray | None = None
        embedding_backend = "tfidf_svd_fallback"
        if not use_tfidf_fallback and getattr(direct_writer_client, "embedding_model", None):
            embeddings = direct_writer_client.embed_texts(texts)
            embedding_backend = str(direct_writer_client.embedding_model)

        scr_metrics = compute_scr_and_spread(
            texts,
            prompt_ids=prompt_ids,
            embeddings=embeddings,
            tau_default=0.85,
        )
        elias_metrics = compute_elias_collapse(texts)
        aistoryhub_metrics = compute_aistoryhub_cliches(texts)
        surface_metrics = compute_surface_craft(story_records)

        # Layer-0 hard veto gate on every scene
        veto_reasons: Counter[str] = Counter()
        n_passed = 0
        for r in rows:
            p_ctx = _prompt_context_text(prompt_by_id[str(r["prompt_id"])])
            v = check_layer0_veto(str(r["scene_text"]), prompt=p_ctx)
            if v["passed"]:
                n_passed += 1
            else:
                for reason in v["reasons"]:
                    veto_reasons[reason.split(":", 1)[0]] += 1
        n_scenes = len(rows)
        layer0_summary = {
            "n_scenes": n_scenes,
            "n_passed": n_passed,
            "n_vetoed": n_scenes - n_passed,
            "pass_rate": (n_passed / n_scenes) if n_scenes else 0.0,
            "reason_counts": dict(veto_reasons.most_common()),
        }

        # Concrete verbatim examples (up to 2 per arm)
        examples: list[dict[str, Any]] = []
        for r in rows[:2]:
            ex: dict[str, Any] = {
                "prompt_id": r["prompt_id"],
                "sample_idx": int(r["sample_idx"]),
                "scene_text": str(r["scene_text"]),
                "primer_tokens": int(r.get("primer_tokens", 0)),
                "pruner_tokens": int(r.get("pruner_tokens", 0)),
                "writer_tokens": int(r.get("writer_tokens", 0)),
                "total_tokens": int(r.get("total_tokens", 0)),
            }
            if arm == "two_model_bridge":
                ex["winning_note"] = str(r.get("winning_note", ""))
                ex["winning_priors"] = list(r.get("winning_priors") or [])
                ex["reject_all_retries"] = int(r.get("reject_all_retries", 0))
                ex["fallback_used"] = bool(r.get("fallback_used", False))
            examples.append(ex)

        arm_reports[arm] = {
            "n_prompts": len(prompts),
            "samples_per_prompt": samples_per_prompt,
            "n_scenes": n_scenes,
            "embedding_backend": embedding_backend,
            "token_accounting": _aggregate_bridge_arm_tokens(rows),
            "diversity_scr_vendi": scr_metrics,
            "elias": elias_metrics,
            "aistoryhub_cliches": aistoryhub_metrics,
            "surface_craft": surface_metrics,
            "layer0_veto": layer0_summary,
            "examples": examples,
        }

    # 3. Pairwise prose-craft judge comparisons (resumable, swap-debiased)
    craft_comparisons: dict[str, Any] | None = None
    if craft_judge is not None:
        judge_fp = craft_judge.fingerprint()
        craft_comparisons = {}
        active_arms = set(arms)
        for arm_a, arm_b in CANONICAL_COMPARISONS:
            if arm_a not in active_arms or arm_b not in active_arms:
                continue
            comp_name = f"{arm_a}_vs_{arm_b}"
            pair_rows: list[dict[str, Any]] = []
            for prompt in prompts:
                p_ctx = _prompt_context_text(prompt)
                for s_idx in range(samples_per_prompt):
                    text_a = str(scene_lookup[(arm_a, prompt.prompt_id, s_idx)]["scene_text"])
                    text_b = str(scene_lookup[(arm_b, prompt.prompt_id, s_idx)]["scene_text"])
                    pair_dict = {
                        "text_a": text_a,
                        "text_b": text_b,
                        "context": p_ctx,
                        "kind": "prose",
                    }
                    fwd_msgs = format_fiction_messages(pair_dict, "fwd")
                    rev_msgs = format_fiction_messages(pair_dict, "rev")
                    j_cfg_hash = compute_config_hash(
                        {
                            "stage": "stage_a_craft_judge",
                            "comparison": comp_name,
                            "judge": judge_fp,
                            "fwd_messages": fwd_msgs,
                            "rev_messages": rev_msgs,
                        }
                    )
                    jkey = checkpoint_key(prompt.prompt_id, comp_name, s_idx, j_cfg_hash)
                    if jkey in judge_cache:
                        jrow = judge_cache[jkey]
                    else:
                        scored = craft_judge.score_pair(
                            text_a=text_a,
                            text_b=text_b,
                            context=p_ctx,
                            kind="prose",
                        )
                        jrow = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": comp_name,
                            "arm_a": arm_a,
                            "arm_b": arm_b,
                            "sample_idx": s_idx,
                            "config_hash": j_cfg_hash,
                            **scored,
                        }
                        append_jsonl_checkpoint(judge_ckpt_path, jrow)
                        judge_cache[jkey] = jrow
                    pair_rows.append(jrow)

            n_pairs = len(pair_rows)
            a_wins = sum(1 for r in pair_rows if float(r["delta_ab"]) > 0.0)
            b_wins = sum(1 for r in pair_rows if float(r["delta_ab"]) < 0.0)
            ties = n_pairs - a_wins - b_wins
            craft_comparisons[comp_name] = {
                "arm_a": arm_a,
                "arm_b": arm_b,
                "n_pairs": n_pairs,
                "a_wins": a_wins,
                "b_wins": b_wins,
                "ties": ties,
                "a_win_rate": (a_wins / n_pairs) if n_pairs else 0.0,
                "b_win_rate": (b_wins / n_pairs) if n_pairs else 0.0,
                "tie_rate": (ties / n_pairs) if n_pairs else 0.0,
                "mean_p_a": (
                    sum(float(r["p_a"]) for r in pair_rows) / n_pairs if n_pairs else 0.0
                ),
                "mean_delta_ab": (
                    sum(float(r["delta_ab"]) for r in pair_rows) / n_pairs if n_pairs else 0.0
                ),
                "mean_abs_pos_bias": (
                    sum(abs(float(r["pos_bias"])) for r in pair_rows) / n_pairs if n_pairs else 0.0
                ),
            }

    return {
        "eval": "ideation_stage_a_bridge",
        "direct_writer": direct_fp,
        "thinking_writer": thinking_fp,
        "primer": primer_fp,
        "pruner": pruner_fp,
        "craft_judge": craft_judge.fingerprint() if craft_judge is not None else None,
        "n_prompts": len(prompts),
        "samples_per_prompt": samples_per_prompt,
        "prior_form": prior_form,
        "k_candidates": k_candidates,
        "priors_per_candidate": priors_per_candidate,
        "seed": seed,
        "arms": list(arms),
        "results": arm_reports,
        "craft_comparisons": craft_comparisons,
    }
