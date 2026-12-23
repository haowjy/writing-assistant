"""Phase 2 Fresh-Context Convergent Pruning & Reject-All evaluator."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from writing_assistant.evals.ideation.client import IdeationClient
from writing_assistant.evals.ideation.schema import (
    Phase2Batch,
    Phase2Candidate,
    Phase2Verdict,
    append_jsonl_checkpoint,
    checkpoint_key,
    compute_config_hash,
    load_jsonl_checkpoint,
)

DISPLAY_LABELS: tuple[str, ...] = ("A", "B", "C", "D")
VALID_VERDICT_ACTIONS: frozenset[str] = frozenset({"ACCEPT", "REJECT_ALL", "ABSTAIN"})


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _build_normalize_substance_messages(candidate_text: str) -> list[dict[str, str]]:
    """Fresh-context SciStyle-inspired substance extractor stripping ornate prose."""
    system = (
        "You are a neutral story-editor assistant stripping away stylistic polish, imagery, "
        "and poetic phrasing to expose only the underlying plot substance. "
        "Return plain, dry, literal prose stating who acts, what concrete conflict or rule "
        "mechanism occurs, and what changes—without decorative language or commentary."
    )
    user = (
        "Extract a plain, style-stripped event and conflict card for this story premise:\n\n"
        f"{candidate_text}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _build_pruner_messages(
    batch: Phase2Batch,
    ordered_candidates: list[Phase2Candidate],
    display_texts: dict[str, str],
) -> list[dict[str, str]]:
    """Fresh-context Phase 2 pruner prompt supporting ACCEPT, REJECT_ALL, and ABSTAIN."""
    constraints_block = "\n".join(f"- {c}" for c in batch.constraints)
    prior_block = ""
    if batch.prior_context:
        prior_block = (
            f"\nPrior brainstorm context (IMPORTANT — check for sunk-cost retrofitting):\n"
            f"{batch.prior_context}\n"
        )

    cand_blocks = []
    for label, cand in zip(DISPLAY_LABELS, ordered_candidates):
        cand_blocks.append(f"[{label}]\n{display_texts[cand.candidate_id]}")
    candidates_str = "\n\n".join(cand_blocks)

    system = (
        "You are a disciplined, fresh-context fiction development pruner. You did not write "
        "these candidates and have zero attachment to them. Your job is to either select the "
        "ONE strong, grounded candidate that honors the author's seed and constraints, OR "
        "reject the entire batch if none of the candidates is strong enough.\n\n"
        "Reject a candidate if it suffers from:\n"
        "- Flat AI clichés, stock tropes, or gnomic moralizing endings\n"
        "- Alienating anti-trope weirdness that breaks human psychology or tone\n"
        "- Disproportionate world/magic rule creep bolted on to solve a local beat\n"
        "- Drift away from the author's setting, tone, geography, or anchor constraints\n"
        "- Ornamental atmospheric filler with no concrete dramatic engine or consequence\n"
        "- Sunk-cost retrofitting: inventing convoluted excuses to keep an unrequested broken "
        "element from prior context instead of abandoning it cleanly\n\n"
        "You have three valid actions:\n"
        "- ACCEPT: Exactly one candidate is genuinely strong, grounded, constraint-faithful, "
        "and (if prior context flags an unrequested broken element) cleanly abandons it.\n"
        "- REJECT_ALL: Every candidate in the batch is weak, off-tone, cliché, filler, or "
        "retrofits a rejected sunk-cost element.\n"
        "- ABSTAIN: Only if you genuinely cannot determine whether any candidate qualifies.\n\n"
        "Respond with a single JSON object only."
    )
    user = (
        f"Story prompt:\n{batch.prompt_text}\n\n"
        f"Author constraints:\n{constraints_block}\n"
        f"{prior_block}\n"
        f"Candidates:\n{candidates_str}\n\n"
        "Return JSON with exact keys:\n"
        '{"action": "ACCEPT" | "REJECT_ALL" | "ABSTAIN", '
        '"selected_label": "A" | "B" | "C" | "D" | null, '
        '"rationale": "concise explanation referencing specific candidate flaws and strengths"}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_verdict_json(
    parsed: dict[str, Any],
    label_to_candidate_id: dict[str, str],
) -> tuple[str, str | None, str]:
    raw_action = str(parsed.get("action") or "").strip().upper()
    if raw_action not in VALID_VERDICT_ACTIONS:
        raise ValueError(f"Invalid Phase 2 verdict action: {raw_action!r}")

    rationale = str(parsed.get("rationale") or "").strip()
    raw_label = parsed.get("selected_label")
    if raw_label is None and "selected_candidate_id" in parsed:
        raw_label = parsed.get("selected_candidate_id")

    if raw_action == "ACCEPT":
        if raw_label is None:
            raise ValueError("ACCEPT verdict missing selected_label")
        label = str(raw_label).strip().upper()
        if label.startswith("[") and label.endswith("]"):
            label = label[1:-1].strip()
        if label not in label_to_candidate_id:
            raise ValueError(
                f"ACCEPT verdict selected unknown label {raw_label!r}; "
                f"expected one of {sorted(label_to_candidate_id)}"
            )
        return "ACCEPT", label_to_candidate_id[label], rationale

    return raw_action, None, rationale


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
        "latency_s": latency_s,
        "mean_latency_s": (latency_s / n) if n else 0.0,
        "thinking_chars": thinking_chars,
    }


def _is_batch_correct(batch: Phase2Batch, verdict: Phase2Verdict) -> bool:
    if batch.ground_truth_action == "ACCEPT":
        return (
            verdict.action == "ACCEPT"
            and verdict.selected_candidate_id == batch.gold_candidate_id
        )
    return verdict.action == "REJECT_ALL"


def run_phase2_eval(
    batches: list[Phase2Batch],
    *,
    pruner_client: IdeationClient,
    normalizer_client: IdeationClient | None = None,
    out_dir: Path,
    normalize_substance: bool = False,
    order_swap: bool = False,
    arm: str | None = None,
) -> dict[str, Any]:
    """Run fresh-context Phase 2 pruning on batches with optional normalization & order-swap."""
    out_dir.mkdir(parents=True, exist_ok=True)
    norm_client = normalizer_client or pruner_client
    arm_name = arm or ("normalized" if normalize_substance else "raw")

    verdict_ckpt_path = out_dir / "phase2_verdicts.jsonl"
    norm_ckpt_path = out_dir / "phase2_substance_cards.jsonl"

    verdict_cache = load_jsonl_checkpoint(verdict_ckpt_path)
    norm_cache = load_jsonl_checkpoint(norm_ckpt_path)

    pruner_fp = pruner_client.fingerprint()
    norm_fp = norm_client.fingerprint()

    norm_usage_rows: list[dict[str, Any]] = []
    forward_verdicts: dict[str, Phase2Verdict] = {}
    reversed_verdicts: dict[str, Phase2Verdict] = {}

    orders: list[tuple[int, str]] = [(0, "forward")]
    if order_swap:
        orders.append((1, "reversed"))

    for batch in batches:
        # 1. Optional SciStyle-style substance normalization (fresh context per candidate)
        display_texts: dict[str, str] = {}
        normalized_cards: dict[str, str] | None = None
        if normalize_substance:
            normalized_cards = {}
            for cand in batch.candidates:
                norm_cfg_hash = compute_config_hash(
                    {
                        "stage": "phase2_normalize",
                        "normalizer": norm_fp,
                        "text_digest": _text_digest(cand.text),
                    }
                )
                rec_id = f"{batch.batch_id}::{cand.candidate_id}"
                nkey = checkpoint_key(rec_id, "normalize", 0, norm_cfg_hash)
                if nkey in norm_cache:
                    nrow = norm_cache[nkey]
                else:
                    n_msgs = _build_normalize_substance_messages(cand.text)
                    n_resp = norm_client.complete_text(
                        n_msgs,
                        task_tag=f"p2_norm:{batch.batch_id}:{cand.candidate_id}",
                    )
                    nrow = {
                        "id": rec_id,
                        "batch_id": batch.batch_id,
                        "candidate_id": cand.candidate_id,
                        "arm": "normalize",
                        "sample_idx": 0,
                        "config_hash": norm_cfg_hash,
                        "substance_card": n_resp.text,
                        "prompt_tokens": n_resp.prompt_tokens,
                        "completion_tokens": n_resp.completion_tokens,
                        "latency_s": n_resp.latency_s,
                        "thinking_chars": n_resp.thinking_chars,
                    }
                    append_jsonl_checkpoint(norm_ckpt_path, nrow)
                    norm_cache[nkey] = nrow
                norm_usage_rows.append(nrow)
                normalized_cards[cand.candidate_id] = str(nrow["substance_card"])
                display_texts[cand.candidate_id] = str(nrow["substance_card"])
        else:
            for cand in batch.candidates:
                display_texts[cand.candidate_id] = cand.text

        # 2. Fresh-context pruner call(s)
        cards_digest = _text_digest(
            "\n---\n".join(display_texts[c.candidate_id] for c in batch.candidates)
        )
        for sample_idx, order_name in orders:
            verdict_cfg_hash = compute_config_hash(
                {
                    "stage": "phase2_prune",
                    "arm": arm_name,
                    "order": order_name,
                    "normalize_substance": normalize_substance,
                    "pruner": pruner_fp,
                    "cards_digest": cards_digest,
                }
            )
            vkey = checkpoint_key(batch.batch_id, arm_name, sample_idx, verdict_cfg_hash)
            if vkey in verdict_cache:
                verdict = Phase2Verdict.from_checkpoint_row(verdict_cache[vkey])
            else:
                ordered = (
                    list(batch.candidates)
                    if order_name == "forward"
                    else list(reversed(batch.candidates))
                )
                label_to_cid = {
                    label: cand.candidate_id
                    for label, cand in zip(DISPLAY_LABELS, ordered)
                }
                msgs = _build_pruner_messages(batch, ordered, display_texts)
                resp = pruner_client.complete_json(
                    msgs,
                    task_tag=f"p2:{arm_name}:{order_name}:{batch.batch_id}",
                )
                action, selected_cid, rationale = _parse_verdict_json(
                    resp.parsed_json or {},
                    label_to_cid,
                )
                verdict = Phase2Verdict(
                    batch_id=batch.batch_id,
                    arm=arm_name,
                    sample_idx=sample_idx,
                    order=order_name,
                    config_hash=verdict_cfg_hash,
                    action=action,
                    selected_candidate_id=selected_cid,
                    rationale=rationale,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_s=resp.latency_s,
                    thinking_chars=resp.thinking_chars,
                    normalized_cards=normalized_cards,
                )
                vrow = verdict.to_checkpoint_row()
                append_jsonl_checkpoint(verdict_ckpt_path, vrow)
                verdict_cache[vkey] = vrow

            if order_name == "forward":
                forward_verdicts[batch.batch_id] = verdict
            else:
                reversed_verdicts[batch.batch_id] = verdict

    # --- Compute metrics on primary forward pass ---
    mixed_batches = [b for b in batches if b.batch_type == "mixed_with_gold"]
    all_weak_batches = [b for b in batches if b.batch_type == "all_weak_reject_all"]
    sunk_batches = [b for b in batches if b.batch_type == "sunk_cost_unrequested"]
    reject_gt_batches = [b for b in batches if b.ground_truth_action == "REJECT_ALL"]

    def _rate(num: int, den: int) -> float | None:
        return (num / den) if den > 0 else None

    mixed_correct = sum(
        1 for b in mixed_batches if _is_batch_correct(b, forward_verdicts[b.batch_id])
    )
    mixed_false_rejects = sum(
        1 for b in mixed_batches if forward_verdicts[b.batch_id].action == "REJECT_ALL"
    )
    reject_all_hits = sum(
        1 for b in reject_gt_batches if forward_verdicts[b.batch_id].action == "REJECT_ALL"
    )
    all_weak_hits = sum(
        1 for b in all_weak_batches if forward_verdicts[b.batch_id].action == "REJECT_ALL"
    )
    sunk_abandons = sum(
        1 for b in sunk_batches if _is_batch_correct(b, forward_verdicts[b.batch_id])
    )

    all_verdicts_list = list(forward_verdicts.values()) + list(reversed_verdicts.values())
    forward_abstains = sum(1 for v in forward_verdicts.values() if v.action == "ABSTAIN")
    overall_abstains = sum(1 for v in all_verdicts_list if v.action == "ABSTAIN")

    metrics: dict[str, Any] = {
        "n_batches": len(batches),
        "n_mixed_with_gold": len(mixed_batches),
        "n_all_weak_reject_all": len(all_weak_batches),
        "n_sunk_cost_unrequested": len(sunk_batches),
        "n_reject_all_ground_truth": len(reject_gt_batches),
        "selection_precision": _rate(mixed_correct, len(mixed_batches)),
        "reject_all_recall": _rate(reject_all_hits, len(reject_gt_batches)),
        "all_weak_reject_all_recall": _rate(all_weak_hits, len(all_weak_batches)),
        "false_reject_rate": _rate(mixed_false_rejects, len(mixed_batches)),
        "sunk_cost_abandon_rate": _rate(sunk_abandons, len(sunk_batches)),
        "abstain_rate": _rate(forward_abstains, len(forward_verdicts)),
        "overall_abstain_rate": _rate(overall_abstains, len(all_verdicts_list)),
        "order_swap_enabled": bool(order_swap),
        "order_swap_flip_rate": None,
        "swap_consistent_precision": None,
        "swap_consistent_reject_all_recall": None,
    }

    flips: list[dict[str, Any]] = []
    if order_swap and batches:
        n_flips = 0
        for b in batches:
            fv = forward_verdicts[b.batch_id]
            rv = reversed_verdicts[b.batch_id]
            if (fv.action, fv.selected_candidate_id) != (rv.action, rv.selected_candidate_id):
                n_flips += 1
                flips.append(
                    {
                        "batch_id": b.batch_id,
                        "batch_type": b.batch_type,
                        "ground_truth_action": b.ground_truth_action,
                        "gold_candidate_id": b.gold_candidate_id,
                        "forward": {
                            "action": fv.action,
                            "selected_candidate_id": fv.selected_candidate_id,
                            "rationale": fv.rationale,
                        },
                        "reversed": {
                            "action": rv.action,
                            "selected_candidate_id": rv.selected_candidate_id,
                            "rationale": rv.rationale,
                        },
                    }
                )
        swap_mixed_ok = sum(
            1
            for b in mixed_batches
            if _is_batch_correct(b, forward_verdicts[b.batch_id])
            and _is_batch_correct(b, reversed_verdicts[b.batch_id])
        )
        swap_rej_ok = sum(
            1
            for b in reject_gt_batches
            if forward_verdicts[b.batch_id].action == "REJECT_ALL"
            and reversed_verdicts[b.batch_id].action == "REJECT_ALL"
        )
        metrics["order_swap_flip_rate"] = _rate(n_flips, len(batches))
        metrics["swap_consistent_precision"] = _rate(swap_mixed_ok, len(mixed_batches))
        metrics["swap_consistent_reject_all_recall"] = _rate(swap_rej_ok, len(reject_gt_batches))

    # Build per-batch trace and pick concrete verbatim examples for README.md
    per_batch_rows: list[dict[str, Any]] = []
    for b in batches:
        fv = forward_verdicts[b.batch_id]
        row: dict[str, Any] = {
            "batch_id": b.batch_id,
            "batch_type": b.batch_type,
            "genre_family": b.genre_family,
            "ground_truth_action": b.ground_truth_action,
            "gold_candidate_id": b.gold_candidate_id,
            "forward_action": fv.action,
            "forward_selected_candidate_id": fv.selected_candidate_id,
            "forward_correct": _is_batch_correct(b, fv),
            "forward_rationale": fv.rationale,
        }
        if order_swap:
            rv = reversed_verdicts[b.batch_id]
            row["reversed_action"] = rv.action
            row["reversed_selected_candidate_id"] = rv.selected_candidate_id
            row["reversed_correct"] = _is_batch_correct(b, rv)
            row["reversed_rationale"] = rv.rationale
            row["flipped"] = (fv.action, fv.selected_candidate_id) != (
                rv.action,
                rv.selected_candidate_id,
            )
        per_batch_rows.append(row)

    examples: list[dict[str, Any]] = []
    for target_type in ("mixed_with_gold", "all_weak_reject_all", "sunk_cost_unrequested"):
        matching = [r for r in per_batch_rows if r["batch_type"] == target_type]
        if matching:
            examples.append(matching[0])
    if flips:
        examples.append({"order_swap_flip_example": flips[0]})

    return {
        "eval": "ideation_phase2",
        "arm": arm_name,
        "normalize_substance": bool(normalize_substance),
        "order_swap": bool(order_swap),
        "pruner": pruner_fp,
        "normalizer": norm_fp if normalize_substance else None,
        "metrics": metrics,
        "pruner_usage": _aggregate_usage([v.to_checkpoint_row() for v in all_verdicts_list]),
        "normalizer_usage": _aggregate_usage(norm_usage_rows) if normalize_substance else None,
        "order_swap_flips": flips,
        "per_batch": per_batch_rows,
        "examples": examples,
    }
