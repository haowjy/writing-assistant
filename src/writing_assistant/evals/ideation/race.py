"""Matched-Token Ideation Race comparing chat, card, JEPA-bundle and base-model ideation arms."""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from writing_assistant.evals.ideation.benchmarks import validate_benchmarks
from writing_assistant.evals.ideation.client import (
    IdeationClient,
    LLMRequestError,
    LLMResponse,
)
from writing_assistant.evals.ideation.phase1 import _aggregate_usage, score_premises
from writing_assistant.evals.ideation.phase2 import (
    _build_normalize_substance_messages,
    _build_pruner_messages,
    _parse_verdict_json,
)
from writing_assistant.evals.ideation.schema import (
    IdeationPrompt,
    PremiseCandidate,
    append_jsonl_checkpoint,
    checkpoint_key,
    compute_config_hash,
    load_jsonl_checkpoint,
)

DEFAULT_RACE_ARMS: tuple[str, ...] = (
    "vs_cot",
    "llm_card_shake",
    "jepa_bundle_evo",
)
# Arm D is opt-in: it needs a second, pre-RLHF model behind a `/completions` endpoint.
RACE_ARMS: tuple[str, ...] = (*DEFAULT_RACE_ARMS, "base_model_fewshot")

CARD_FIELDS: tuple[str, ...] = ("mechanism", "tension", "twist")


MIN_BASE_PREMISE_CHARS = 20
BASE_MODEL_STOP: tuple[str, ...] = ("\n---", "\nStory seed:", "\n\nStory seed:")

# (seed, constraints, premise) examples; their seeds must stay unlike every benchmark seed.
BASE_MODEL_EXAMPLES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    (
        "In 1911, the cashier of a slate quarry's company store is told to stop all credit "
        "the week before the strike vote.",
        (
            "Setting: North Wales quarry village, a wet spring",
            "Tone: wry and domestic, with politics kept at kitchen scale",
            "Anchor: the cashier's cottage belongs to the quarry",
        ),
        "Nesta Pugh obeys the order to the letter and begins selling on deposit instead, taking "
        "wedding boots, a harmonium, and finally the union's own banner as security for flour. By "
        "polling day her back room holds something from every house in the village, and both the "
        "manager and the strike committee want to see her list. She votes with the men, then learns "
        "that the only way to feed them through the strike is to pawn the banner to the manager's wife.",
    ),
    (
        "In a hill parish where the church bell will not sound for anyone who has lied that day, "
        "it stays silent on the morning of a wedding.",
        (
            "Setting: isolated sheep-farming parish, early summer",
            "Tone: comic at first, then tender",
            "Anchor: the bell's habit is well known and nobody is trying to explain it",
        ),
        "The ringer, a widower who has not missed a wedding in his life, insists the rope is "
        "frayed, because the lie he told at breakfast was to the bride: he said he was glad she was "
        "leaving. While the guests take turns at the rope and fail one after another, each has to "
        "account for a small untruth, and the queue becomes livelier than the feast. When the bride "
        "tries it herself and gets no sound, the groom sits down beside her and asks what she said "
        "yesterday that she would like to take back.",
    ),
    (
        "A school bus driver finds a child's hearing aid under a seat, and every family on the "
        "route says it isn't theirs.",
        (
            "Setting: present-day prairie county, the last weeks of term",
            "Tone: plain, patient, quietly angry",
            "Anchor: the driver has no authority to ask questions",
        ),
        "Dolores starts talking to her passengers with her face turned from the mirror, and works "
        "out which boy has stopped answering. His parents know: the aid is on loan from a clinic "
        "that bills for losses, and they would rather deny it than admit he hides it to avoid being "
        "teased. She can return it and expose them, or keep it in her glove box and hand it to him "
        "each morning for the length of the ride, which works until a substitute takes her route.",
    ),
)


class BundleError(ValueError):
    """Invalid Arm C input, before starting any model calls."""


def _required_text(data: dict[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected non-empty string for {key!r}")
    return value.strip()


def _bundle_metric(data: dict[str, Any], key: str) -> float:
    value = data.get(key, 0.0)
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError(f"Expected finite number for {key!r}")
    return float(value)


@dataclass(frozen=True)
class JEPAConcept:
    """One concept inside an exported JEPA bundle."""

    id: str
    term: str
    gloss: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JEPAConcept:
        if not isinstance(data, dict) or not isinstance(data.get("gloss", ""), str):
            raise ValueError("Expected JEPA concept object with optional string gloss")
        return cls(
            id=_required_text(data, "id"),
            term=_required_text(data, "term"),
            gloss=data.get("gloss", "").strip(),
        )


@dataclass(frozen=True)
class JEPAConceptBundle:
    """One CPU-evolved JEPA concept bundle loaded from plain JSONL."""

    prompt_id: str
    bundle_index: int
    concepts: tuple[JEPAConcept, ...]
    jepa_coherence: float = 0.0
    raw_cooccurrence_rate: float = 0.0
    mean_r_k: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "bundle_index": self.bundle_index,
            "concepts": [c.to_dict() for c in self.concepts],
            "jepa_coherence": self.jepa_coherence,
            "raw_cooccurrence_rate": self.raw_cooccurrence_rate,
            "mean_r_k": self.mean_r_k,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JEPAConceptBundle:
        prompt_id = _required_text(data, "prompt_id")
        index = data.get("bundle_index")
        if type(index) is not int or index < 0:
            raise ValueError("Expected nonnegative integer bundle_index")
        raw_concepts = data.get("concepts")
        if not isinstance(raw_concepts, list) or not raw_concepts:
            raise ValueError(f"JEPA bundle for {prompt_id!r} missing non-empty concepts list")
        concepts = tuple(JEPAConcept.from_dict(c) for c in raw_concepts)
        return cls(
            prompt_id=prompt_id,
            bundle_index=index,
            concepts=concepts,
            jepa_coherence=_bundle_metric(data, "jepa_coherence"),
            raw_cooccurrence_rate=_bundle_metric(data, "raw_cooccurrence_rate"),
            mean_r_k=_bundle_metric(data, "mean_r_k"),
        )


def load_jepa_bundles(path: Path) -> dict[str, list[JEPAConceptBundle]]:
    """Load plain-JSONL evolved JEPA bundles grouped by prompt_id and sorted by bundle_index."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise BundleError(f"Cannot read JEPA bundles {path}: {exc}") from exc

    grouped: dict[str, list[JEPAConceptBundle]] = defaultdict(list)
    seen: set[tuple[str, int]] = set()
    for line_no, raw in enumerate(lines, start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
            if not isinstance(row, dict):
                raise ValueError("Expected JSON object")
            bundle = JEPAConceptBundle.from_dict(row)
            key = bundle.prompt_id, bundle.bundle_index
            if key in seen:
                raise ValueError(f"Duplicate bundle {key}")
            seen.add(key)
        except ValueError as exc:
            raise BundleError(f"{path} line {line_no}: {exc}") from exc
        grouped[bundle.prompt_id].append(bundle)

    for pid in grouped:
        grouped[pid].sort(key=lambda b: b.bundle_index)
    return dict(grouped)


def _format_constraints(constraints: Sequence[str]) -> str:
    return "\n".join(f"- {c}" for c in constraints)


def build_vs_cot_messages(
    prompt: IdeationPrompt,
    sample_idx: int,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build Arm A (Verbalized Sampling + CoT) messages with zero explicit word limits."""
    constraints_block = _format_constraints(prompt.constraints)
    system = (
        "You are a fiction development partner brainstorming original, grounded story premises. "
        "Use Verbalized Sampling with brief chain-of-thought planning: first enumerate several "
        "plausible directions for the seed with rough probability estimates, explicitly including "
        "lower-probability tail directions that avoid stock clichés; then pick one low-probability "
        "tail direction that remains psychologically and historically grounded, briefly plan its "
        "concrete dramatic engine, and write the final premise. Respond with a single JSON object only."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Sample slot: {sample_idx + 1}\n\n"
        "Return JSON with exact keys:\n"
        '{"tail_candidates": [{"angle": "plausible direction", "probability": 0.08}], '
        '"selected_angle": "chosen low-probability direction", '
        '"cot_plan": "brief chain-of-thought plan of the dramatic engine and stakes", '
        '"premise": "one complete, concrete story premise with a specific protagonist, '
        'grounded human motives, and a clear dramatic turning point"}'
    )
    meta = {"arm": "vs_cot", "sample_idx": sample_idx}
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], meta


def build_card_shake_messages(
    prompt: IdeationPrompt,
    *,
    n_cards: int,
    round_idx: int,
    previous_cards: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    """Build Arm B compact 3-field concept-card generation or shake messages (zero word limits)."""
    constraints_block = _format_constraints(prompt.constraints)
    if round_idx == 0 or not previous_cards:
        system = (
            "You are a fiction concept architect generating compact 3-field story concept cards "
            "(mechanism, tension, twist). Each card must propose a genuinely different dramatic "
            "engine while honoring every author constraint. Respond with a single JSON object only."
        )
        user = (
            f"Story seed:\n{prompt.seed_text}\n\n"
            f"Author constraints:\n{constraints_block}\n\n"
            f"Generate {n_cards} distinct compact concept cards. Return JSON with exact key:\n"
            '{"cards": [{"mechanism": "concrete institutional, material, or social engine", '
            '"tension": "competing human obligations or dilemma", '
            '"twist": "grounded dramatic reversal or consequence"}]}'
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    cards_block = "\n".join(
        f"[{idx + 1}] mechanism: {card['mechanism']} | tension: {card['tension']} | twist: {card['twist']}"
        for idx, card in enumerate(previous_cards)
    )
    system = (
        "You are a fiction concept architect shaking and evolving a pool of compact 3-field "
        "story concept cards (mechanism, tension, twist). Mutate predictable elements, "
        "recombine unexpected halves across cards, and diverge overlapping cards so every "
        "resulting card carries a distinct, grounded dramatic engine. "
        "Respond with a single JSON object only."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Current concept cards (shake round {round_idx}):\n{cards_block}\n\n"
        f"Evolve these into {n_cards} sharper, more distinct 3-field concept cards through "
        "mutation, recombination, and divergence while honoring every author constraint. "
        "Return JSON with exact key:\n"
        '{"cards": [{"mechanism": "...", "tension": "...", "twist": "..."}]}'
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_card_synthesis_messages(
    prompt: IdeationPrompt,
    card: dict[str, str],
) -> list[dict[str, str]]:
    """Build Arm B 1-pass premise synthesis prompt from one 3-field concept card (zero word limits)."""
    constraints_block = _format_constraints(prompt.constraints)
    system = (
        "You are a fiction development partner turning a compact 3-field concept card into "
        "one complete, grounded story premise. Respect every author constraint and enact the "
        "card's mechanism, tension, and twist concretely without headings or meta-commentary."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        "Concept card to enact:\n"
        f"- Mechanism: {card['mechanism']}\n"
        f"- Tension: {card['tension']}\n"
        f"- Twist: {card['twist']}\n\n"
        "Pitch one complete, concrete story premise with a specific protagonist, grounded human "
        "motives, and a clear dramatic turning point that enacts this concept card."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_jepa_bundle_synthesis_messages(
    prompt: IdeationPrompt,
    bundle: JEPAConceptBundle,
) -> list[dict[str, str]]:
    """Build Arm C 1-pass premise synthesis prompt from a CPU-evolved JEPA bundle (zero word limits)."""
    constraints_block = _format_constraints(prompt.constraints)
    concept_lines = [
        f"- {c.term}: {c.gloss}" if c.gloss else f"- {c.term}"
        for c in bundle.concepts
    ]
    concepts_block = "\n".join(concept_lines)
    system = (
        "You are a fiction development partner synthesizing a concept bundle into one complete, "
        "grounded story premise. Enact the supplied concepts organically as concrete plot "
        "mechanics and human motives rather than listing or naming them abstractly. "
        "Respect every author constraint and output only the premise, without headings or meta-commentary."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Concept bundle to synthesize:\n{concepts_block}\n\n"
        "Pitch one complete, concrete story premise with a specific protagonist, grounded human "
        "motives, and a clear dramatic turning point that enacts this concept bundle."
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _base_model_block(seed: str, constraints: Sequence[str], premise: str = "") -> str:
    return (
        f"Story seed:\n{seed}\n\n"
        f"Author constraints:\n{_format_constraints(constraints)}\n\n"
        f"Premise:\n{premise}"
    )


def build_base_model_fewshot_prompt(
    prompt: IdeationPrompt,
    sample_idx: int,
) -> tuple[str, list[str], dict[str, Any]]:
    """Build Arm D's few-shot document for a base model to continue (zero word limits).

    Returns (prompt text, stop sequences, meta). The example order rotates with the sample
    slot so that one example is not always the nearest to the target.
    """
    shift = sample_idx % len(BASE_MODEL_EXAMPLES)
    examples = BASE_MODEL_EXAMPLES[shift:] + BASE_MODEL_EXAMPLES[:shift]
    blocks = [_base_model_block(*example) for example in examples]
    blocks.append(_base_model_block(prompt.seed_text, prompt.constraints))
    meta = {"arm": "base_model_fewshot", "sample_idx": sample_idx}
    return "\n---\n".join(blocks), list(BASE_MODEL_STOP), meta


def _parse_base_model_premise(text: str, task_tag: str) -> str:
    # The newline before a leading separator may belong to the prompt.
    premise = "\n" + text.strip()
    for marker in BASE_MODEL_STOP:
        premise = premise.partition(marker)[0]
    premise = premise.strip()
    if len(premise) < MIN_BASE_PREMISE_CHARS:
        raise ValueError(f"Degenerate base-model premise for {task_tag}: {premise!r}")
    return premise


def _parse_vs_cot_json(parsed: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    premise = _required_text(parsed, "premise")
    extra = {
        "selected_angle": str(parsed.get("selected_angle") or "").strip(),
        "cot_plan": str(parsed.get("cot_plan") or "").strip(),
        "tail_candidates": parsed.get("tail_candidates")
        if isinstance(parsed.get("tail_candidates"), list)
        else [],
    }
    return premise, extra


def _parse_card_shake_json(parsed: dict[str, Any], expected_n: int) -> list[dict[str, str]]:
    raw_cards = parsed.get("cards")
    if not isinstance(raw_cards, list) or len(raw_cards) < expected_n:
        raise ValueError(
            f"Card shake JSON expected at least {expected_n} cards, got {len(raw_cards) if isinstance(raw_cards, list) else raw_cards!r}"
        )
    cards: list[dict[str, str]] = []
    for item in raw_cards[:expected_n]:
        if not isinstance(item, dict):
            raise ValueError(f"Card shake item is not a dict: {item!r}")
        cards.append({name: _required_text(item, name) for name in CARD_FIELDS})
    return cards


def _run_race_pruner(
    prompts: list[IdeationPrompt],
    by_prompt: dict[str, list[PremiseCandidate]],
    *,
    arm: str,
    pruner_client: IdeationClient,
    normalizer_client: IdeationClient,
    out_dir: Path,
    normalize_substance: bool,
    pruner_batch_size: int,
) -> dict[str, Any]:
    """Run fresh-context Substance-Normalized Pruner over generated premises for one arm."""
    pruner_ckpt_path = out_dir / "race_pruner.jsonl"
    pruner_cache = load_jsonl_checkpoint(pruner_ckpt_path)

    pruner_fp = pruner_client.fingerprint()
    norm_fp = normalizer_client.fingerprint()

    norm_usage_rows: list[dict[str, Any]] = []
    verdict_rows: list[dict[str, Any]] = []
    verdict_by_candidate: dict[tuple[str, int], dict[str, Any]] = {}

    for prompt in prompts:
        pool = by_prompt[prompt.prompt_id]
        # 1. Optional fresh-context substance normalization per candidate
        display_texts: dict[str, str] = {}
        if normalize_substance:
            for cand in pool:
                cid = f"s{cand.sample_idx}"
                n_msgs = _build_normalize_substance_messages(cand.premise_text)
                norm_cfg_hash = compute_config_hash(
                    {
                        "stage": "race_normalize",
                        "arm": arm,
                        "normalizer": norm_fp,
                        "messages": n_msgs,
                    }
                )
                rec_id = f"{prompt.prompt_id}::{cid}"
                nkey = checkpoint_key(rec_id, f"{arm}:normalize", cand.sample_idx, norm_cfg_hash)
                if nkey in pruner_cache:
                    nrow = pruner_cache[nkey]
                else:
                    n_resp = normalizer_client.complete_text(
                        n_msgs,
                        task_tag=f"race_norm:{arm}:{prompt.prompt_id}:{cid}",
                    )
                    nrow = {
                        "id": rec_id,
                        "prompt_id": prompt.prompt_id,
                        "candidate_id": cid,
                        "arm": f"{arm}:normalize",
                        "sample_idx": cand.sample_idx,
                        "config_hash": norm_cfg_hash,
                        "substance_card": n_resp.text,
                        "prompt_tokens": n_resp.prompt_tokens,
                        "completion_tokens": n_resp.completion_tokens,
                        "latency_s": n_resp.latency_s,
                        "thinking_chars": n_resp.thinking_chars,
                    }
                    append_jsonl_checkpoint(pruner_ckpt_path, nrow)
                    pruner_cache[nkey] = nrow
                norm_usage_rows.append(nrow)
                display_texts[cid] = str(nrow["substance_card"])
        else:
            for cand in pool:
                display_texts[f"s{cand.sample_idx}"] = cand.premise_text

        # 2. Batch candidates (up to 8 per Phase 2 label limit) and prune in fresh context
        for batch_idx, start in enumerate(range(0, len(pool), pruner_batch_size)):
            chunk = pool[start : start + pruner_batch_size]
            cand_map = {f"s{c.sample_idx}": display_texts[f"s{c.sample_idx}"] for c in chunk}
            p_msgs, label_to_cid = _build_pruner_messages(
                prompt.seed_text,
                prompt.constraints,
                cand_map,
            )
            v_cfg_hash = compute_config_hash(
                {
                    "stage": "race_prune",
                    "arm": arm,
                    "normalize_substance": normalize_substance,
                    "pruner": pruner_fp,
                    "messages": p_msgs,
                    "label_map": label_to_cid,
                }
            )
            vkey = checkpoint_key(prompt.prompt_id, arm, batch_idx, v_cfg_hash)
            if vkey in pruner_cache:
                vrow = pruner_cache[vkey]
            else:
                p_resp = pruner_client.complete_json(
                    p_msgs,
                    task_tag=f"race_prune:{arm}:{prompt.prompt_id}:b{batch_idx}",
                )
                action, selected_cid, rationale = _parse_verdict_json(
                    p_resp.parsed_json or {},
                    label_to_cid,
                )
                vrow = {
                    "id": prompt.prompt_id,
                    "prompt_id": prompt.prompt_id,
                    "arm": arm,
                    "sample_idx": batch_idx,
                    "config_hash": v_cfg_hash,
                    "candidate_ids": list(cand_map.keys()),
                    "action": action,
                    "selected_candidate_id": selected_cid,
                    "rationale": rationale,
                    "prompt_tokens": p_resp.prompt_tokens,
                    "completion_tokens": p_resp.completion_tokens,
                    "latency_s": p_resp.latency_s,
                    "thinking_chars": p_resp.thinking_chars,
                }
                append_jsonl_checkpoint(pruner_ckpt_path, vrow)
                pruner_cache[vkey] = vrow

            verdict_rows.append(vrow)
            selected_cid = vrow.get("selected_candidate_id")
            for c in chunk:
                cid = f"s{c.sample_idx}"
                survived = vrow["action"] == "ACCEPT" and selected_cid == cid
                verdict_by_candidate[(prompt.prompt_id, c.sample_idx)] = {
                    "batch_idx": batch_idx,
                    "action": vrow["action"],
                    "survived": survived,
                    "selected_candidate_id": selected_cid,
                    "rationale": vrow.get("rationale", ""),
                }

    n_batches = len(verdict_rows)
    n_accepted = sum(1 for r in verdict_rows if r["action"] == "ACCEPT")
    n_rejected_all = sum(1 for r in verdict_rows if r["action"] == "REJECT_ALL")
    n_abstain = sum(1 for r in verdict_rows if r["action"] == "ABSTAIN")

    pruner_only_usage = _aggregate_usage(verdict_rows)
    norm_usage = _aggregate_usage(norm_usage_rows) if normalize_substance else _aggregate_usage([])
    combined_pruner_usage = _aggregate_usage(verdict_rows + norm_usage_rows)

    return {
        "normalize_substance": bool(normalize_substance),
        "pruner_batch_size": pruner_batch_size,
        "n_batches": n_batches,
        "n_accepted": n_accepted,
        "n_surviving_premises": n_accepted,
        "n_rejected_all": n_rejected_all,
        "n_abstain": n_abstain,
        "accept_rate": (n_accepted / n_batches) if n_batches else 0.0,
        "reject_all_rate": (n_rejected_all / n_batches) if n_batches else 0.0,
        "abstain_rate": (n_abstain / n_batches) if n_batches else 0.0,
        "pruner_only_usage": pruner_only_usage,
        "normalizer_usage": norm_usage if normalize_substance else None,
        "combined_usage": combined_pruner_usage,
        "verdict_by_candidate": verdict_by_candidate,
    }


def _spend_slot_key(
    *,
    fingerprint: str,
    arm: str,
    prompt_id: str,
    stage: str,
    sample_idx: int,
) -> tuple[str, str, str, str, int]:
    return (fingerprint, arm, prompt_id, stage, sample_idx)


def _spend_row_key(row: dict[str, Any]) -> tuple[str, str, str, str, int, int]:
    return (
        *_spend_slot_key(
            fingerprint=str(row.get("fingerprint") or row["config_hash"]),
            arm=str(row["arm"]),
            prompt_id=str(row.get("prompt_id") or row["id"]),
            stage=str(row["stage"]),
            sample_idx=int(row["sample_idx"]),
        ),
        int(row["attempt"]),
    )


def _load_spend_ledger(path: Path, *, truncate_corrupt_tail: bool = True) -> list[dict[str, Any]]:
    """Load append-only failed-attempt spend entries without collapsing retries."""
    if not path.exists():
        return []
    raw_bytes = path.read_bytes()
    if not raw_bytes:
        return []

    lines = raw_bytes.splitlines(keepends=True)
    entries: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str, int]] = set()
    valid_end_offset = 0
    cursor = 0
    had_corrupt_tail = False

    for idx, line_bytes in enumerate(lines):
        is_last = idx == len(lines) - 1
        stripped = line_bytes.strip()
        if not stripped:
            cursor += len(line_bytes)
            valid_end_offset = cursor
            continue
        try:
            row = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if is_last:
                had_corrupt_tail = True
                break
            raise ValueError(f"Corrupt JSONL line {idx + 1} in {path}: {exc}") from exc

        if not isinstance(row, dict):
            if is_last:
                had_corrupt_tail = True
                break
            raise ValueError(f"Expected JSON object on line {idx + 1} in {path}")

        required = ("id", "arm", "sample_idx", "config_hash", "stage", "attempt")
        missing = [k for k in required if k not in row]
        if missing:
            if is_last:
                had_corrupt_tail = True
                break
            raise ValueError(f"Missing spend key fields {missing} on line {idx + 1} in {path}")

        dedup_key = _spend_row_key(row)
        if dedup_key not in seen:
            seen.add(dedup_key)
            entries.append(row)
        cursor += len(line_bytes)
        valid_end_offset = cursor

    if had_corrupt_tail and truncate_corrupt_tail:
        with path.open("r+b") as fh:
            fh.truncate(valid_end_offset)
            fh.flush()
            os.fsync(fh.fileno())
    elif truncate_corrupt_tail and not raw_bytes.endswith(b"\n"):
        with path.open("ab") as fh:
            fh.write(b"\n")

    return entries


def _record_failed_spend(
    spend_path: Path,
    spend_rows: list[dict[str, Any]],
    *,
    prompt_id: str,
    arm: str,
    stage: str,
    sample_idx: int,
    config_hash: str,
    resp: Any,
    error: Exception,
) -> dict[str, Any]:
    """Persist token spend for a response that failed validation before raising."""
    slot_key = _spend_slot_key(
        fingerprint=config_hash,
        arm=arm,
        prompt_id=prompt_id,
        stage=stage,
        sample_idx=sample_idx,
    )
    attempt = sum(1 for r in spend_rows if _spend_row_key(r)[:5] == slot_key) + 1
    row = {
        "id": prompt_id,
        "prompt_id": prompt_id,
        "arm": arm,
        "sample_idx": sample_idx,
        "stage": stage,
        "attempt": attempt,
        "config_hash": config_hash,
        "fingerprint": config_hash,
        "status": "failed",
        "error": str(error),
        "prompt_tokens": int(resp.prompt_tokens),
        "completion_tokens": int(resp.completion_tokens),
        "thinking_chars": int(resp.thinking_chars),
        "latency_s": float(resp.latency_s),
    }
    append_jsonl_checkpoint(spend_path, row)
    spend_rows.append(row)
    return row


def _matching_failed_spend(
    spend_rows: list[dict[str, Any]],
    *,
    prompt_id: str,
    arm: str,
    stage: str,
    sample_idx: int,
    config_hash: str,
) -> list[dict[str, Any]]:
    slot_key = _spend_slot_key(
        fingerprint=config_hash,
        arm=arm,
        prompt_id=prompt_id,
        stage=stage,
        sample_idx=sample_idx,
    )
    return [r for r in spend_rows if _spend_row_key(r)[:5] == slot_key]


def run_ideation_race(
    prompts: list[IdeationPrompt],
    *,
    generator_client: IdeationClient,
    pruner_client: IdeationClient | None = None,
    normalizer_client: IdeationClient | None = None,
    annotator_client: IdeationClient | None = None,
    base_model_client: IdeationClient | None = None,
    arms: list[str] | tuple[str, ...] = DEFAULT_RACE_ARMS,
    samples_per_prompt: int = 8,
    shake_rounds: int = 2,
    pruner_batch_size: int = 4,
    token_budget_per_prompt: int | None = None,
    normalize_substance: bool = True,
    jepa_bundles_path: Path | None = None,
    out_dir: Path,
    use_tfidf_fallback: bool = False,
    skip_sui_generis: bool = False,
    skip_guardrails: bool = False,
) -> dict[str, Any]:
    """Run the Matched-Token Ideation Race across the requested arms."""
    if not prompts or not arms:
        raise ValueError("Ideation race requires non-empty prompts and arms")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    if shake_rounds < 1:
        raise ValueError("shake_rounds must be >= 1")
    if pruner_batch_size < 1:
        raise ValueError("pruner_batch_size must be >= 1")
    if token_budget_per_prompt is not None and (
        type(token_budget_per_prompt) is not int or token_budget_per_prompt <= 0
    ):
        raise ValueError("token_budget_per_prompt must be a positive integer")
    pruner_batch_size = min(pruner_batch_size, 8)
    for arm in arms:
        if arm not in RACE_ARMS:
            raise ValueError(f"Unknown race arm {arm!r}; expected one of {RACE_ARMS}")
    if "base_model_fewshot" in arms and base_model_client is None:
        raise ValueError(
            "Arm 'base_model_fewshot' requires base_model_client: a pre-RLHF base model, "
            "never the chat generator"
        )

    budget_mode = (
        "matched_token_budget" if token_budget_per_prompt is not None else "matched_sample_count"
    )

    validate_benchmarks(prompts, [], strict_counts=False)

    # Fail fast if Arm C is requested without valid JEPA bundles covering every prompt
    jepa_bundles_by_prompt: dict[str, list[JEPAConceptBundle]] = {}
    if "jepa_bundle_evo" in arms:
        if jepa_bundles_path is None:
            raise BundleError(
                "Arm 'jepa_bundle_evo' requires --jepa-bundles PATH "
                "(generate one via scripts/priming/export_jepa_bundles.py)."
            )
        jepa_bundles_by_prompt = load_jepa_bundles(jepa_bundles_path)
        min_bundles = 1 if token_budget_per_prompt is not None else samples_per_prompt
        for prompt in prompts:
            avail = jepa_bundles_by_prompt.get(prompt.prompt_id, [])
            if len(avail) < min_bundles:
                raise BundleError(
                    f"JEPA bundles file {jepa_bundles_path} has {len(avail)} bundle(s) for "
                    f"prompt {prompt.prompt_id!r}, need at least {min_bundles}"
                )

    eff_pruner = pruner_client or generator_client
    eff_normalizer = normalizer_client or eff_pruner
    eff_annotator = annotator_client or eff_pruner

    out_dir.mkdir(parents=True, exist_ok=True)
    gen_ckpt_path = out_dir / "race_generations.jsonl"
    spend_ckpt_path = out_dir / "race_spend.jsonl"
    gen_cache = load_jsonl_checkpoint(gen_ckpt_path)
    spend_rows = _load_spend_ledger(spend_ckpt_path)
    gen_fp = generator_client.fingerprint()
    base_fp = (
        base_model_client.fingerprint()
        if "base_model_fewshot" in arms and base_model_client is not None
        else None
    )

    arm_reports: dict[str, Any] = {}

    for arm in arms:
        by_prompt: dict[str, list[PremiseCandidate]] = defaultdict(list)
        shake_usage_rows: list[dict[str, Any]] = []
        failed_usage_rows: list[dict[str, Any]] = []

        for prompt in prompts:
            prompt_gen_tokens = 0
            current_cards: list[dict[str, str]] | None = None
            if arm == "llm_card_shake":
                # Multi-round compact 3-field concept-card evolution
                for round_idx in range(shake_rounds):
                    s_msgs = build_card_shake_messages(
                        prompt,
                        n_cards=samples_per_prompt,
                        round_idx=round_idx,
                        previous_cards=current_cards,
                    )
                    s_cfg_hash = compute_config_hash(
                        {
                            "stage": "race_card_shake",
                            "generator": gen_fp,
                            "round_idx": round_idx,
                            "token_budget_per_prompt": token_budget_per_prompt,
                            "messages": s_msgs,
                        }
                    )
                    prior_failed = _matching_failed_spend(
                        spend_rows,
                        prompt_id=prompt.prompt_id,
                        arm=arm,
                        stage="race_card_shake",
                        sample_idx=round_idx,
                        config_hash=s_cfg_hash,
                    )
                    failed_usage_rows.extend(prior_failed)
                    prompt_gen_tokens += sum(
                        int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))
                        for r in prior_failed
                    )

                    skey = checkpoint_key(prompt.prompt_id, f"{arm}:shake", round_idx, s_cfg_hash)
                    if skey in gen_cache:
                        srow = gen_cache[skey]
                    else:
                        try:
                            s_resp = generator_client.complete_json(
                                s_msgs,
                                task_tag=f"race_shake:{prompt.prompt_id}:r{round_idx}",
                            )
                        except LLMRequestError as exc:
                            _record_failed_spend(
                                spend_ckpt_path,
                                spend_rows,
                                prompt_id=prompt.prompt_id,
                                arm=arm,
                                stage="race_card_shake",
                                sample_idx=round_idx,
                                config_hash=s_cfg_hash,
                                resp=exc,
                                error=exc,
                            )
                            raise
                        try:
                            cards = _parse_card_shake_json(
                                s_resp.parsed_json or {},
                                expected_n=samples_per_prompt,
                            )
                        except ValueError as exc:
                            _record_failed_spend(
                                spend_ckpt_path,
                                spend_rows,
                                prompt_id=prompt.prompt_id,
                                arm=arm,
                                stage="race_card_shake",
                                sample_idx=round_idx,
                                config_hash=s_cfg_hash,
                                resp=s_resp,
                                error=exc,
                            )
                            raise
                        srow = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": f"{arm}:shake",
                            "sample_idx": round_idx,
                            "config_hash": s_cfg_hash,
                            "cards": cards,
                            "prompt_tokens": s_resp.prompt_tokens,
                            "completion_tokens": s_resp.completion_tokens,
                            "latency_s": s_resp.latency_s,
                            "thinking_chars": s_resp.thinking_chars,
                        }
                        append_jsonl_checkpoint(gen_ckpt_path, srow)
                        gen_cache[skey] = srow
                    shake_usage_rows.append(srow)
                    prompt_gen_tokens += int(srow.get("prompt_tokens", 0)) + int(
                        srow.get("completion_tokens", 0)
                    )
                    current_cards = [dict(c) for c in srow["cards"]]

            max_samples = samples_per_prompt
            if arm == "jepa_bundle_evo":
                max_samples = min(
                    samples_per_prompt,
                    len(jepa_bundles_by_prompt[prompt.prompt_id]),
                )

            sample_specs: list[
                tuple[int, str, dict[str, Any], dict[str, Any], str]
            ] = []
            for s_idx in range(max_samples):
                arm_fp = gen_fp
                if arm == "base_model_fewshot":
                    text, stop, meta = build_base_model_fewshot_prompt(prompt, s_idx)
                    request: dict[str, Any] = {"prompt": text, "stop": stop}
                    arm_fp = base_fp
                    stage = "race_base_fewshot"
                elif arm == "vs_cot":
                    messages, meta = build_vs_cot_messages(prompt, s_idx)
                    request = {"messages": messages}
                    stage = "race_vs_cot"
                elif arm == "llm_card_shake":
                    assert current_cards is not None
                    card = current_cards[s_idx]
                    request = {"messages": build_card_synthesis_messages(prompt, card)}
                    meta = {"arm": arm, "shake_rounds": shake_rounds, "card": card}
                    stage = "race_card_synth"
                else:
                    bundle = jepa_bundles_by_prompt[prompt.prompt_id][s_idx]
                    request = {"messages": build_jepa_bundle_synthesis_messages(prompt, bundle)}
                    meta = {"arm": arm, "bundle": bundle.to_dict()}
                    stage = "race_jepa_synth"

                cfg_hash = compute_config_hash(
                    {
                        "stage": stage,
                        "generator": arm_fp,
                        "token_budget_per_prompt": token_budget_per_prompt,
                        **request,
                    }
                )
                prior_failed = _matching_failed_spend(
                    spend_rows,
                    prompt_id=prompt.prompt_id,
                    arm=arm,
                    stage=stage,
                    sample_idx=s_idx,
                    config_hash=cfg_hash,
                )
                failed_usage_rows.extend(prior_failed)
                prompt_gen_tokens += sum(
                    int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))
                    for r in prior_failed
                )
                sample_specs.append((s_idx, stage, request, meta, cfg_hash))

            prompt_cands: dict[int, PremiseCandidate] = {}
            uncached_specs: list[
                tuple[int, str, dict[str, Any], dict[str, Any], str, str]
            ] = []
            # Replay and charge all cached successful samples before checking budget for new calls.
            for s_idx, stage, request, meta, cfg_hash in sample_specs:
                key = checkpoint_key(prompt.prompt_id, arm, s_idx, cfg_hash)
                if key in gen_cache:
                    cand = PremiseCandidate.from_checkpoint_row(gen_cache[key])
                    # Reuse identical model requests, not stale bundle scores or shake counts.
                    cand = replace(cand, raw_meta={**cand.raw_meta, **meta})
                    prompt_cands[s_idx] = cand
                    prompt_gen_tokens += cand.prompt_tokens + cand.completion_tokens
                else:
                    uncached_specs.append((s_idx, stage, request, meta, cfg_hash, key))

            for s_idx, stage, request, meta, cfg_hash, key in uncached_specs:
                if (
                    token_budget_per_prompt is not None
                    and s_idx > 0
                    and prompt_gen_tokens >= token_budget_per_prompt
                ):
                    break

                task_tag = f"{stage}:{prompt.prompt_id}:s{s_idx}"
                resp: LLMResponse | None = None
                try:
                    if arm == "vs_cot":
                        resp = generator_client.complete_json(**request, task_tag=task_tag)
                        premise_text, extra = _parse_vs_cot_json(resp.parsed_json or {})
                        meta.update(extra)
                    elif arm == "base_model_fewshot":
                        assert base_model_client is not None
                        resp = base_model_client.complete_raw(**request, task_tag=task_tag)
                        premise_text = _parse_base_model_premise(resp.text, task_tag)
                    else:
                        resp = generator_client.complete_text(**request, task_tag=task_tag)
                        premise_text = resp.text.strip()
                        if not premise_text:
                            raise ValueError(f"Empty premise text returned for {task_tag}")
                except (LLMRequestError, ValueError) as exc:
                    spent = exc if isinstance(exc, LLMRequestError) else resp
                    if spent is None:  # the call itself broke, so no usage was reported
                        raise
                    _record_failed_spend(
                        spend_ckpt_path,
                        spend_rows,
                        prompt_id=prompt.prompt_id,
                        arm=arm,
                        stage=stage,
                        sample_idx=s_idx,
                        config_hash=cfg_hash,
                        resp=spent,
                        error=exc,
                    )
                    raise
                cand = PremiseCandidate(
                    prompt_id=prompt.prompt_id,
                    arm=arm,
                    sample_idx=s_idx,
                    config_hash=cfg_hash,
                    premise_text=premise_text,
                    prompt_tokens=resp.prompt_tokens,
                    completion_tokens=resp.completion_tokens,
                    latency_s=resp.latency_s,
                    thinking_chars=resp.thinking_chars,
                    raw_meta=meta,
                )
                row = cand.to_checkpoint_row()
                append_jsonl_checkpoint(gen_ckpt_path, row)
                gen_cache[key] = row
                prompt_cands[s_idx] = cand
                prompt_gen_tokens += cand.prompt_tokens + cand.completion_tokens

            by_prompt[prompt.prompt_id].extend(
                cand for _, cand in sorted(prompt_cands.items())
            )

        # Phase 1 diversity, anti-slop, Sui Generis, and optional guardrails (reused)
        scored = score_premises(
            prompts,
            by_prompt,
            generator_client=generator_client,
            scorer_client=eff_annotator,
            out_dir=out_dir,
            stage="race",
            use_tfidf_fallback=use_tfidf_fallback,
            skip_sui_generis=skip_sui_generis,
            skip_guardrails=skip_guardrails,
        )

        # Phase 2 Substance-Normalized Pruner over generated premises
        pruner_res = _run_race_pruner(
            prompts,
            by_prompt,
            arm=arm,
            pruner_client=eff_pruner,
            normalizer_client=eff_normalizer,
            out_dir=out_dir,
            normalize_substance=normalize_substance,
            pruner_batch_size=pruner_batch_size,
        )

        # Exact matched-token accounting (including shake rounds and failed attempts!)
        all_candidates = [c for prompt in prompts for c in by_prompt[prompt.prompt_id]]
        synthesis_rows = [c.to_checkpoint_row() for c in all_candidates]
        all_gen_rows = shake_usage_rows + synthesis_rows + failed_usage_rows

        gen_total_usage = _aggregate_usage(all_gen_rows)
        shake_usage = _aggregate_usage(shake_usage_rows) if shake_usage_rows else None
        synth_usage = _aggregate_usage(synthesis_rows)
        failed_usage = _aggregate_usage(failed_usage_rows)
        pruner_combined = pruner_res["combined_usage"]

        n_premises = len(all_candidates)
        n_surviving = pruner_res["n_surviving_premises"]
        gen_total_tokens = gen_total_usage["total_tokens"]
        end_to_end_tokens = gen_total_tokens + pruner_combined["total_tokens"]
        mean_budget_utilization = (
            gen_total_tokens / (len(prompts) * token_budget_per_prompt)
            if token_budget_per_prompt is not None
            else None
        )

        token_accounting = {
            "budget_mode": budget_mode,
            "token_budget_per_prompt": token_budget_per_prompt,
            "mean_budget_utilization": mean_budget_utilization,
            "prompt_tokens": gen_total_usage["prompt_tokens"],
            "completion_tokens": gen_total_usage["completion_tokens"],
            "thinking_chars": gen_total_usage["thinking_chars"],
            "total_tokens": gen_total_tokens,
            "failed_generation_calls": failed_usage["n_calls"],
            "failed_generation_tokens": failed_usage["total_tokens"],
            "latency_s": gen_total_usage["latency_s"],
            "n_gen_calls": gen_total_usage["n_calls"],
            "n_premises": n_premises,
            "tokens_per_premise": (gen_total_tokens / n_premises) if n_premises else 0.0,
            "n_pruner_batches": pruner_res["n_batches"],
            "n_surviving_premises": n_surviving,
            "tokens_per_surviving_premise": (
                (gen_total_tokens / n_surviving) if n_surviving > 0 else None
            ),
            "pruner_prompt_tokens": pruner_combined["prompt_tokens"],
            "pruner_completion_tokens": pruner_combined["completion_tokens"],
            "pruner_thinking_chars": pruner_combined["thinking_chars"],
            "pruner_total_tokens": pruner_combined["total_tokens"],
            "end_to_end_total_tokens": end_to_end_tokens,
            "end_to_end_tokens_per_surviving_premise": (
                (end_to_end_tokens / n_surviving) if n_surviving > 0 else None
            ),
            "pruner_accept_rate": pruner_res["accept_rate"],
            "pruner_reject_all_rate": pruner_res["reject_all_rate"],
            "pruner_abstain_rate": pruner_res["abstain_rate"],
        }

        # Enrich verbatim examples with pruner status and arm-specific metadata
        cand_by_key = {(c.prompt_id, c.sample_idx): c for c in all_candidates}
        verdict_by_cand = pruner_res["verdict_by_candidate"]
        for ex in scored["examples"]:
            ekey = (ex["prompt_id"], int(ex["sample_idx"]))
            if ekey in verdict_by_cand:
                ex["pruner"] = verdict_by_cand[ekey]
            cand_obj = cand_by_key.get(ekey)
            if cand_obj is not None:
                if arm == "llm_card_shake" and "card" in cand_obj.raw_meta:
                    ex["card"] = cand_obj.raw_meta["card"]
                elif arm == "jepa_bundle_evo" and "bundle" in cand_obj.raw_meta:
                    ex["bundle"] = cand_obj.raw_meta["bundle"]
                elif arm == "vs_cot" and "selected_angle" in cand_obj.raw_meta:
                    ex["selected_angle"] = cand_obj.raw_meta["selected_angle"]

        scored["generation_usage"] = gen_total_usage
        scored["stage_usage"] = {
            "shake": shake_usage,
            "synthesis": synth_usage,
            "failed_attempts": failed_usage if failed_usage_rows else None,
            "pruner": pruner_res["pruner_only_usage"],
            "normalizer": pruner_res["normalizer_usage"],
        }
        scored["pruner"] = {
            "normalize_substance": pruner_res["normalize_substance"],
            "pruner_batch_size": pruner_res["pruner_batch_size"],
            "n_batches": pruner_res["n_batches"],
            "n_accepted": pruner_res["n_accepted"],
            "n_surviving_premises": n_surviving,
            "n_rejected_all": pruner_res["n_rejected_all"],
            "n_abstain": pruner_res["n_abstain"],
            "pruner_accept_rate": pruner_res["accept_rate"],
            "pruner_reject_all_rate": pruner_res["reject_all_rate"],
            "pruner_abstain_rate": pruner_res["abstain_rate"],
        }
        scored["token_accounting"] = token_accounting
        arm_reports[arm] = scored

    return {
        "eval": "ideation_race",
        "generator": gen_fp,
        "base_model": base_fp,
        "pruner": eff_pruner.fingerprint(),
        "normalizer": eff_normalizer.fingerprint() if normalize_substance else None,
        "annotator": eff_annotator.fingerprint(),
        "normalize_substance": bool(normalize_substance),
        "n_prompts": len(prompts),
        "samples_per_prompt": samples_per_prompt,
        "token_budget_per_prompt": token_budget_per_prompt,
        "budget_mode": budget_mode,
        "shake_rounds": shake_rounds,
        "pruner_batch_size": pruner_batch_size,
        "jepa_bundles_path": str(jepa_bundles_path) if jepa_bundles_path is not None else None,
        "arms": list(arms),
        "results": arm_reports,
    }
