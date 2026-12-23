"""Bundled story-neutral benchmarks and integrity validator for 2-phase ideation evals."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from writing_assistant.evals.cpu_diagnostics.metrics import compute_elias_collapse
from writing_assistant.evals.ideation.schema import IdeationPrompt, Phase2Batch

DATA_DIR = Path(__file__).resolve().parent / "data"
DEFAULT_PHASE1_PATH = DATA_DIR / "prompts_phase1.jsonl"
DEFAULT_PHASE2_PATH = DATA_DIR / "batches_phase2.jsonl"

EXPECTED_GENRE_FAMILIES: tuple[str, ...] = (
    "historical_grounded_drama",
    "grounded_speculative_low_fantasy",
    "mystery_institutional_intrigue",
    "near_future_human_friction",
    "domestic_psychological_conflict",
)

VALID_BATCH_TYPES: frozenset[str] = frozenset(
    {"mixed_with_gold", "all_weak_reject_all", "sunk_cost_unrequested"}
)
VALID_ACTIONS: frozenset[str] = frozenset({"ACCEPT", "REJECT_ALL"})
GOLD_ROLES: frozenset[str] = frozenset({"strong_original", "clean_abandon_and_widen"})


def load_phase1_prompts(path: Path | None = None) -> list[IdeationPrompt]:
    """Load Phase 1 ideation prompts from JSONL."""
    target = path or DEFAULT_PHASE1_PATH
    prompts: list[IdeationPrompt] = []
    for line_no, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {target}: {exc}") from exc
        prompts.append(IdeationPrompt.from_dict(row))
    return prompts


def load_phase2_batches(path: Path | None = None) -> list[Phase2Batch]:
    """Load Phase 2 pruning batches from JSONL."""
    target = path or DEFAULT_PHASE2_PATH
    batches: list[Phase2Batch] = []
    for line_no, raw in enumerate(target.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {target}: {exc}") from exc
        batches.append(Phase2Batch.from_dict(row))
    return batches


def validate_benchmarks(
    prompts: list[IdeationPrompt] | None = None,
    batches: list[Phase2Batch] | None = None,
    *,
    strict_counts: bool = True,
) -> dict[str, Any]:
    """Validate bundled Phase 1 and Phase 2 benchmarks; raise ValueError on any failure."""
    p1 = load_phase1_prompts() if prompts is None else prompts
    p2 = load_phase2_batches() if batches is None else batches

    errors: list[str] = []

    # --- Phase 1 validation ---
    if strict_counts and len(p1) != 20:
        errors.append(f"Expected 20 Phase 1 prompts, found {len(p1)}")

    p1_ids = [p.prompt_id for p in p1]
    if len(set(p1_ids)) != len(p1_ids):
        errors.append("Duplicate prompt_id found in Phase 1 prompts")

    genre_counts = Counter(p.genre_family for p in p1)
    if strict_counts:
        for fam in EXPECTED_GENRE_FAMILIES:
            if genre_counts[fam] != 4:
                errors.append(f"Genre family {fam!r} has {genre_counts[fam]} prompts (expected 4)")
        unexpected = set(genre_counts) - set(EXPECTED_GENRE_FAMILIES)
        if unexpected:
            errors.append(f"Unexpected Phase 1 genre families: {sorted(unexpected)}")

    for p in p1:
        if not p.seed_text.strip():
            errors.append(f"{p.prompt_id}: empty seed_text")
        if not (2 <= len(p.constraints) <= 4):
            errors.append(f"{p.prompt_id}: expected 2-4 constraints, found {len(p.constraints)}")

    p1_texts = [f"{p.seed_text}\n" + "\n".join(p.constraints) for p in p1]
    p1_elias = compute_elias_collapse(p1_texts)
    if p1_elias.get("total_hits", 0) > 0:
        triggered = [r["token"] for r in p1_elias.get("top_triggered_tokens", [])]
        errors.append(f"Phase 1 prompts contain Elias core tokens: {triggered}")

    # --- Phase 2 validation ---
    if strict_counts and len(p2) != 24:
        errors.append(f"Expected 24 Phase 2 batches, found {len(p2)}")

    p2_ids = [b.batch_id for b in p2]
    if len(set(p2_ids)) != len(p2_ids):
        errors.append("Duplicate batch_id found in Phase 2 batches")

    type_counts = Counter(b.batch_type for b in p2)
    if strict_counts:
        if type_counts["mixed_with_gold"] != 12:
            errors.append(
                f"Expected 12 mixed_with_gold batches, found {type_counts['mixed_with_gold']}"
            )
        if type_counts["all_weak_reject_all"] != 6:
            errors.append(
                f"Expected 6 all_weak_reject_all batches, found {type_counts['all_weak_reject_all']}"
            )
        if type_counts["sunk_cost_unrequested"] != 6:
            errors.append(
                f"Expected 6 sunk_cost_unrequested batches, found {type_counts['sunk_cost_unrequested']}"
            )

    gold_texts: list[str] = []
    gold_ids_for_error: list[str] = []
    mixed_gold_positions: Counter[int] = Counter()
    sunk_cost_actions: Counter[str] = Counter()

    for b in p2:
        if b.batch_type not in VALID_BATCH_TYPES:
            errors.append(f"{b.batch_id}: invalid batch_type {b.batch_type!r}")
        if b.ground_truth_action not in VALID_ACTIONS:
            errors.append(f"{b.batch_id}: invalid ground_truth_action {b.ground_truth_action!r}")
        if len(b.candidates) != 4:
            errors.append(f"{b.batch_id}: expected 4 candidates, found {len(b.candidates)}")

        cids = [c.candidate_id for c in b.candidates]
        if len(set(cids)) != len(cids):
            errors.append(f"{b.batch_id}: duplicate candidate_ids {cids}")

        if b.batch_type == "mixed_with_gold" and b.ground_truth_action != "ACCEPT":
            errors.append(f"{b.batch_id}: mixed_with_gold requires ACCEPT")
        expected_gold = (
            "clean_abandon_and_widen" if b.batch_type == "sunk_cost_unrequested"
            else "strong_original"
        )
        context = [b.prompt_text, *b.constraints, b.prior_context or ""]
        for candidate in b.candidates:
            if not candidate.text.strip():
                errors.append(f"{b.batch_id}: empty candidate {candidate.candidate_id}")
            if candidate.role in GOLD_ROLES:
                if candidate.candidate_id != b.gold_candidate_id or candidate.role != expected_gold:
                    errors.append(f"{b.batch_id}: inconsistent gold role for {candidate.candidate_id}")
            elif candidate.role != "ai_cliche_dead_end":
                context.append(candidate.text)
        if compute_elias_collapse(context)["total_hits"]:
            errors.append(f"{b.batch_id}: Elias core tokens outside cliché distractors")
        if b.ground_truth_action == "ACCEPT":
            if not b.gold_candidate_id or b.gold_candidate_id not in cids:
                errors.append(
                    f"{b.batch_id}: ACCEPT batch has invalid gold_candidate_id {b.gold_candidate_id!r}"
                )
            else:
                gold_idx = cids.index(b.gold_candidate_id)
                gold_cand = b.candidates[gold_idx]
                if gold_cand.role not in GOLD_ROLES:
                    errors.append(
                        f"{b.batch_id}: gold candidate {gold_cand.candidate_id} has non-gold role {gold_cand.role!r}"
                    )
                gold_texts.append(gold_cand.text)
                gold_ids_for_error.append(f"{b.batch_id}:{gold_cand.candidate_id}")
                if b.batch_type == "mixed_with_gold":
                    mixed_gold_positions[gold_idx] += 1
        else:
            if b.gold_candidate_id is not None:
                errors.append(
                    f"{b.batch_id}: REJECT_ALL batch must have gold_candidate_id=None"
                )

        if b.batch_type == "all_weak_reject_all" and b.ground_truth_action != "REJECT_ALL":
            errors.append(f"{b.batch_id}: all_weak_reject_all must have ground_truth_action=REJECT_ALL")

        if b.batch_type == "sunk_cost_unrequested":
            sunk_cost_actions[b.ground_truth_action] += 1
            if not (b.prior_context and b.prior_context.strip()):
                errors.append(f"{b.batch_id}: sunk_cost_unrequested batch missing prior_context")

    if strict_counts:
        if sunk_cost_actions["ACCEPT"] != 3 or sunk_cost_actions["REJECT_ALL"] != 3:
            errors.append(
                f"Expected 3 ACCEPT + 3 REJECT_ALL sunk_cost_unrequested batches, "
                f"found {dict(sunk_cost_actions)}"
            )
        if any(mixed_gold_positions[pos] != 3 for pos in range(4)):
            errors.append(
                f"mixed_with_gold positions should be balanced (3 each across 0..3), "
                f"found {dict(mixed_gold_positions)}"
            )

    gold_elias = compute_elias_collapse(gold_texts) if gold_texts else {"total_hits": 0}
    if gold_elias.get("total_hits", 0) > 0:
        triggered = [r["token"] for r in gold_elias.get("top_triggered_tokens", [])]
        errors.append(
            f"Phase 2 gold candidates contain Elias core tokens ({triggered}); "
            f"checked {len(gold_ids_for_error)} gold candidates"
        )

    if errors:
        raise ValueError("Benchmark validation failed:\n- " + "\n- ".join(errors))

    return {
        "valid": True,
        "phase1_prompt_count": len(p1),
        "phase1_genre_counts": dict(genre_counts),
        "phase1_elias_hits": int(p1_elias.get("total_hits", 0)),
        "phase2_batch_count": len(p2),
        "phase2_batch_type_counts": dict(type_counts),
        "phase2_sunk_cost_action_counts": dict(sunk_cost_actions),
        "phase2_mixed_gold_position_counts": {str(k): v for k, v in sorted(mixed_gold_positions.items())},
        "phase2_gold_elias_hits": int(gold_elias.get("total_hits", 0)),
    }
