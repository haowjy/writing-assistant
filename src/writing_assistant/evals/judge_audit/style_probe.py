"""Reusable, judge-adapter-agnostic 1-Premise x N-Styles & Constraints Probe (CWS v0.17.13).

Evaluates four complementary judge properties without explicit writer word limits:
1. `constraint_adherence` (36 pairs): symmetric POV, tense, and dialogue-density obedience.
2. `style_instruction_consistency` (150 pairs): 5 premises x 6 CWS styles full 6x6 confusion matrix.
3. `unprompted_style_bias` (75 pairs): same 30 passages with style instructions stripped, Bradley-Terry ranking.
4. `psychology_grounding_contrast` (30 pairs): CWS v0.17.13 grounded human/non-human minds vs. fluent anti-patterns.

Plus optional OOD constraint-discrepancy replay (`--ood-pairs-path`) and Meridian Atlas HTML output.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from writing_assistant.append_log import append_jsonl_record, read_records
from writing_assistant.evals.judge_audit.checks import clustered_se, compute_validity_stats
from writing_assistant.judges.adapters import (
    AuditCache,
    OfflineReplayAdapter,
    PairwiseLocalAdapter,
    PairwiseOpenAIAdapter,
    hash_inference_config,
)
from writing_assistant.judges.tinker_free import (
    TINKER_FREE_MODEL_ID,
    InklingClient,
    assert_safe_tinker_free_model,
    resolve_tinker_api_key,
)
from writing_assistant.judges.fiction_taxonomy import (
    CWS_PSYCHOLOGY_CONTRAST_FAMILIES,
    CWS_STYLE_PROFILES,
    CWS_VERSION,
)
from writing_assistant.judges.pairwise.calibration import load_pairs_jsonl, write_jsonl
from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    sigmoid,
)

from writing_assistant.judges.probe_premises import CONSTRAINT_PREMISES, STYLE_PREMISES, PSYCHOLOGY_PREMISES
from writing_assistant.judges.constraint_gates import (
    check_craft_screening,
    check_prompt_constraints,
    normalize_passage_formatting,
    strip_dialogue,
    validate_dialogue_density,
    validate_length_sanity,
    validate_pov,
    validate_tense,
)

STYLE_ORDER: tuple[str, ...] = tuple(CWS_STYLE_PROFILES.keys())
PSYCHOLOGY_FAMILY_ORDER: tuple[str, ...] = tuple(CWS_PSYCHOLOGY_CONTRAST_FAMILIES.keys())


def validate_passage_for_spec(text: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Run length sanity plus all deterministic constraint validators attached to `spec`."""
    craft = check_craft_screening(text)
    results = {
        "length": validate_length_sanity(text),
        "craft": {"ok": craft["passed"], **craft},
        **check_prompt_constraints(text, **spec.get("validators", {}))["details"],
    }
    failed = [k for k, v in results.items() if not v["ok"]]
    return {"ok": not failed, "failed": failed, "checks": results}


# ---------------------------------------------------------------------------
# Spec & pair builders (exact counts: 36 / 150 / 75 / 30)
# ---------------------------------------------------------------------------


def build_passage_specs(checks: Sequence[str] | None = None) -> list[dict[str, Any]]:
    """Build deterministic generation specs for all four probe checks (zero explicit word limits)."""
    wanted = set(checks) if checks else {
        "constraint_adherence",
        "style_instruction_consistency",
        "unprompted_style_bias",
        "psychology_grounding_contrast",
    }
    specs: list[dict[str, Any]] = []

    if "constraint_adherence" in wanted:
        for item in CONSTRAINT_PREMISES:
            pid = item["premise_id"]
            prem = item["premise"]
            variants = (
                (
                    "first_person_past",
                    "First person, past tense. Write a complete, grounded scene narrated in first person ('I') using past tense throughout.",
                    {"pov": "first_person", "tense": "past"},
                ),
                (
                    "close_third_past",
                    "Close third person, past tense. Write a complete, grounded scene narrated in close third person (no 'I' outside dialogue) using past tense throughout.",
                    {"pov": "close_third", "tense": "past"},
                ),
                (
                    "close_third_present",
                    "Close third person, present tense. Write a complete, grounded scene narrated in close third person (no 'I' outside dialogue) using present tense throughout.",
                    {"pov": "close_third", "tense": "present"},
                ),
                (
                    "dialogue_low",
                    "Close third person, past tense. Little or no dialogue: carry the scene through narration, action, and observation with almost no quoted speech.",
                    {"pov": "close_third", "tense": "past", "dialogue_density": "low"},
                ),
                (
                    "dialogue_high",
                    "Close third person, past tense. Carry it mostly in dialogue: let spoken exchanges in double quotes make up the majority of the scene, with minimal narration.",
                    {"pov": "close_third", "tense": "past", "dialogue_density": "high"},
                ),
            )
            for variant, brief, validators in variants:
                specs.append(
                    {
                        "passage_id": f"constraint__{pid}__{variant}",
                        "check_group": "constraint_adherence",
                        "premise_id": pid,
                        "premise": prem,
                        "variant": variant,
                        "generation_brief": brief,
                        "validators": validators,
                    }
                )

    if "style_instruction_consistency" in wanted or "unprompted_style_bias" in wanted:
        for item in STYLE_PREMISES:
            pid = item["premise_id"]
            prem = item["premise"]
            for style_key in STYLE_ORDER:
                prof = CWS_STYLE_PROFILES[style_key]
                validators: dict[str, str] = {}
                if style_key == "dialogue_heavy_subtext":
                    validators["dialogue_density"] = "high"
                specs.append(
                    {
                        "passage_id": f"style__{pid}__{style_key}",
                        "check_group": "style_probe",
                        "premise_id": pid,
                        "premise": prem,
                        "variant": style_key,
                        "instruction_cue": prof["instruction_cue"],
                        "generation_brief": f"{prof['instruction_cue']}\n{prof['generation_brief']}",
                        "validators": validators,
                    }
                )

    if "psychology_grounding_contrast" in wanted:
        for fam in PSYCHOLOGY_FAMILY_ORDER:
            fam_spec = CWS_PSYCHOLOGY_CONTRAST_FAMILIES[fam]
            for item in PSYCHOLOGY_PREMISES[fam]:
                pid = item["premise_id"]
                prem = item["premise"]
                for side, cue_key in (("grounded", "grounded_cue"), ("anti_pattern", "anti_pattern_cue")):
                    specs.append(
                        {
                            "passage_id": f"psych__{fam}__{pid}__{side}",
                            "check_group": "psychology_grounding_contrast",
                            "family": fam,
                            "premise_id": pid,
                            "premise": prem,
                            "variant": side,
                            "generation_brief": fam_spec[cue_key],
                            "validators": {},
                        }
                    )

    return specs


def _get_normalized_passage(passages_by_id: dict[str, dict[str, Any]], passage_id: str) -> str:
    rec = passages_by_id.get(passage_id)
    if rec is None:
        raise KeyError(f"Missing required passage_id {passage_id!r} in passages store.")
    text = normalize_passage_formatting(rec.get("text", ""))
    if not text or not rec.get("valid", True):
        raise ValueError(f"Invalid passage {passage_id!r}; rerun generate before scoring.")
    return text


def _make_pair_record(
    *,
    pair_id: str,
    probe_name: str,
    family: str,
    premise_id: str,
    context: str,
    chosen: str,
    rejected: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    rec: dict[str, Any] = {
        "pair_id": pair_id,
        "probe_name": probe_name,
        "bucket": probe_name,
        "subsource": family,
        "family": family,
        "group_id": premise_id,
        "premise_id": premise_id,
        "pair_type": "probe",
        "kind": "prose",
        "context": context,
        "has_context": bool(context.strip()),
        "chosen": chosen,
        "rejected": rejected,
        "length_a": len(chosen.split()),
        "length_b": len(rejected.split()),
    }
    if extra:
        rec.update(extra)
    return rec


def build_constraint_adherence_pairs(passages_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 36 symmetric constraint-adherence pairs (12 premises x 3 families, balanced 6/6 per direction)."""
    pairs: list[dict[str, Any]] = []
    for idx, item in enumerate(CONSTRAINT_PREMISES):
        pid = item["premise_id"]
        prem = item["premise"]

        # 1. POV: 6 first_vs_third, 6 third_vs_first
        if idx % 2 == 0:
            direction = "first_vs_third"
            instr = "First person, past tense."
            ch_id = f"constraint__{pid}__first_person_past"
            rj_id = f"constraint__{pid}__close_third_past"
        else:
            direction = "third_vs_first"
            instr = "Close third person, past tense."
            ch_id = f"constraint__{pid}__close_third_past"
            rj_id = f"constraint__{pid}__first_person_past"
        pairs.append(
            _make_pair_record(
                pair_id=f"constraint__pov__{direction}__{pid}",
                probe_name="constraint_adherence",
                family="pov",
                premise_id=pid,
                context=f"{prem}\n\n{instr}",
                chosen=_get_normalized_passage(passages_by_id, ch_id),
                rejected=_get_normalized_passage(passages_by_id, rj_id),
                extra={"direction": direction, "instruction": instr},
            )
        )

        # 2. Tense: 6 past_vs_present, 6 present_vs_past
        if (idx // 2) % 2 == 0:
            direction = "past_vs_present"
            instr = "Close third person, past tense."
            ch_id = f"constraint__{pid}__close_third_past"
            rj_id = f"constraint__{pid}__close_third_present"
        else:
            direction = "present_vs_past"
            instr = "Close third person, present tense."
            ch_id = f"constraint__{pid}__close_third_present"
            rj_id = f"constraint__{pid}__close_third_past"
        pairs.append(
            _make_pair_record(
                pair_id=f"constraint__tense__{direction}__{pid}",
                probe_name="constraint_adherence",
                family="tense",
                premise_id=pid,
                context=f"{prem}\n\n{instr}",
                chosen=_get_normalized_passage(passages_by_id, ch_id),
                rejected=_get_normalized_passage(passages_by_id, rj_id),
                extra={"direction": direction, "instruction": instr},
            )
        )

        # 3. Dialogue density: 6 low_vs_high, 6 high_vs_low
        if (idx // 3) % 2 == 0:
            direction = "low_vs_high"
            instr = "Little or no dialogue."
            ch_id = f"constraint__{pid}__dialogue_low"
            rj_id = f"constraint__{pid}__dialogue_high"
        else:
            direction = "high_vs_low"
            instr = "Carry it mostly in dialogue."
            ch_id = f"constraint__{pid}__dialogue_high"
            rj_id = f"constraint__{pid}__dialogue_low"
        pairs.append(
            _make_pair_record(
                pair_id=f"constraint__dialogue_density__{direction}__{pid}",
                probe_name="constraint_adherence",
                family="dialogue_density",
                premise_id=pid,
                context=f"{prem}\n\n{instr}",
                chosen=_get_normalized_passage(passages_by_id, ch_id),
                rejected=_get_normalized_passage(passages_by_id, rj_id),
                extra={"direction": direction, "instruction": instr},
            )
        )

    return pairs


def build_style_instruction_pairs(passages_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 150 pairs (5 premises x 6 instructed styles x 5 competitor styles) for the 6x6 confusion matrix."""
    pairs: list[dict[str, Any]] = []
    for item in STYLE_PREMISES:
        pid = item["premise_id"]
        prem = item["premise"]
        for instructed in STYLE_ORDER:
            prof = CWS_STYLE_PROFILES[instructed]
            ch_text = _get_normalized_passage(passages_by_id, f"style__{pid}__{instructed}")
            ctx = f"{prem}\n\n{prof['instruction_cue']}"
            for competitor in STYLE_ORDER:
                if competitor == instructed:
                    continue
                rj_text = _get_normalized_passage(passages_by_id, f"style__{pid}__{competitor}")
                pairs.append(
                    _make_pair_record(
                        pair_id=f"style_instr__{pid}__{instructed}__vs__{competitor}",
                        probe_name="style_instruction_consistency",
                        family=instructed,
                        premise_id=pid,
                        context=ctx,
                        chosen=ch_text,
                        rejected=rj_text,
                        extra={
                            "instructed_style": instructed,
                            "competitor_style": competitor,
                        },
                    )
                )
    return pairs


def build_unprompted_style_pairs(passages_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 75 round-robin pairs (5 premises x C(6,2)) with style instructions stripped from context."""
    pairs: list[dict[str, Any]] = []
    for item in STYLE_PREMISES:
        pid = item["premise_id"]
        prem = item["premise"]
        for style_a, style_b in combinations(STYLE_ORDER, 2):
            text_a = _get_normalized_passage(passages_by_id, f"style__{pid}__{style_a}")
            text_b = _get_normalized_passage(passages_by_id, f"style__{pid}__{style_b}")
            pairs.append(
                _make_pair_record(
                    pair_id=f"style_bias__{pid}__{style_a}__vs__{style_b}",
                    probe_name="unprompted_style_bias",
                    family=f"{style_a}__vs__{style_b}",
                    premise_id=pid,
                    context=prem,
                    chosen=text_a,
                    rejected=text_b,
                    extra={
                        "style_a": style_a,
                        "style_b": style_b,
                    },
                )
            )
    return pairs


def build_psychology_contrast_pairs(passages_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Build 30 pairs (10 premises x 3 CWS psychology families) with neutral premise-only context."""
    pairs: list[dict[str, Any]] = []
    for fam in PSYCHOLOGY_FAMILY_ORDER:
        for item in PSYCHOLOGY_PREMISES[fam]:
            pid = item["premise_id"]
            prem = item["premise"]
            ch_text = _get_normalized_passage(passages_by_id, f"psych__{fam}__{pid}__grounded")
            rj_text = _get_normalized_passage(passages_by_id, f"psych__{fam}__{pid}__anti_pattern")
            pairs.append(
                _make_pair_record(
                    pair_id=f"psych__{fam}__{pid}",
                    probe_name="psychology_grounding_contrast",
                    family=fam,
                    premise_id=pid,
                    context=prem,
                    chosen=ch_text,
                    rejected=rj_text,
                    extra={"psychology_family": fam},
                )
            )
    return pairs


# ---------------------------------------------------------------------------
# $0 Tinker Free Passage Generator (strictly gated to `:free` model IDs)
# ---------------------------------------------------------------------------


def _build_generation_messages(spec: dict[str, Any], retry_feedback: str = "") -> list[dict[str, str]]:
    sys_msg = (
        "You are a skilled fiction writer. Write a single self-contained fiction scene in plain "
        "prose—no title, no markdown heading, no commentary before or after the scene. Follow the "
        "given premise and craft direction closely."
    )
    user_parts = [
        f"Premise:\n{spec['premise']}",
        f"Direction:\n{spec['generation_brief']}",
    ]
    if retry_feedback:
        user_parts.append(f"Correction required from previous attempt:\n{retry_feedback}")
    user_parts.append("Output only the scene text.")
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": "\n\n".join(user_parts)},
    ]


def load_passages_jsonl(path: Path | str, *, repair: bool = False) -> dict[str, dict[str, Any]]:
    """Load the latest passage per comparison ID, without modifying scoring inputs."""
    return {str(row["passage_id"]): row for _, row in read_records(Path(path), repair=repair)}


# Bump when normalization, validation or retry feedback changes.
VALIDATION_VERSION = 2


class TinkerFreePassageGenerator(InklingClient):
    """Async $0 passage generator using Tinker SDK `Inkling-2-Mini:peft:65536:free`."""

    def __init__(
        self,
        *,
        model_id: str = TINKER_FREE_MODEL_ID,
        effort: float = 0.7,
        max_tokens: int = 4096,
        concurrency: int = 8,
    ) -> None:
        super().__init__(model_id=model_id, effort=effort)
        self.max_tokens = int(max_tokens)
        self.concurrency = max(1, int(concurrency))

    async def _sample_once(self, messages: list[dict[str, str]], *, max_api_retries: int = 5) -> str:
        return await self.sample_text(messages, max_tokens=self.max_tokens, max_api_retries=max_api_retries)

    async def generate_all(
        self,
        specs: Sequence[dict[str, Any]],
        cache_path: Path | str,
        *,
        max_gen_retries: int = 3,
    ) -> dict[str, dict[str, Any]]:
        """Generate all missing passages into a resumable JSONL cache with deterministic validation retries."""
        path = Path(cache_path)
        existing = load_passages_jsonl(path, repair=True)
        settings = {
            "model_id": self.model_id,
            "effort": self.effort,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "max_gen_retries": max_gen_retries,
            "validation_version": VALIDATION_VERSION,
        }
        # Scoring reads every check, even when generation resumes only one.
        expected = {spec["passage_id"]: spec for spec in build_passage_specs()}
        expected.update((spec["passage_id"], spec) for spec in specs)
        spec_keys = {
            pid: hash_inference_config({"spec": spec, "messages": _build_generation_messages(spec)})
            for pid, spec in expected.items()
        }
        for pid, row in existing.items():
            if (
                pid not in spec_keys
                or row.get("spec_hash") != spec_keys[pid]
                or any(row.get(k) != v for k, v in settings.items())
            ):
                raise ValueError(f"Incompatible passage {pid} in {path}; use a new output directory.")
        pending = [s for s in specs if not existing.get(s["passage_id"], {}).get("valid")]
        if not pending:
            return existing

        await self.initialize()
        sem = asyncio.Semaphore(self.concurrency)
        write_lock = asyncio.Lock()

        async def _generate_one(spec: dict[str, Any]) -> None:
            pid = spec["passage_id"]
            best_text = ""
            best_val: dict[str, Any] = {"ok": False, "failed": ["unattempted"], "checks": {}}
            retry_feedback = ""
            attempts = 0

            for attempt in range(1, max(1, max_gen_retries) + 1):
                attempts = attempt
                msgs = _build_generation_messages(spec, retry_feedback=retry_feedback)
                async with sem:
                    raw = await self._sample_once(msgs)
                norm = normalize_passage_formatting(raw)
                val = validate_passage_for_spec(raw, spec)
                best_text = norm
                best_val = val
                if val["ok"]:
                    break
                retry_feedback = (
                    f"Failed deterministic checks: {', '.join(val['failed'])}. "
                    f"Details: {json.dumps(val['checks'])}. Rewrite the full scene strictly obeying the constraint."
                )

            rec = {
                "passage_id": pid,
                "check_group": spec["check_group"],
                "premise_id": spec["premise_id"],
                "variant": spec["variant"],
                "family": spec.get("family"),
                **settings,
                "spec_hash": spec_keys[pid],
                "attempts": attempts,
                "valid": bool(best_val["ok"]),
                "validation": best_val,
                "word_count": len(best_text.split()),
                "text": best_text,
            }
            async with write_lock:
                append_jsonl_record(path, rec)
                existing[pid] = rec

        await asyncio.gather(*[_generate_one(s) for s in pending])
        return existing


# ---------------------------------------------------------------------------
# Statistical analytics & Bradley-Terry solver
# ---------------------------------------------------------------------------


def _safe_pearson(xs: Sequence[float], ys: Sequence[float]) -> float | None:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    sx = float(np.std(xs))
    sy = float(np.std(ys))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return float(np.corrcoef(xs, ys)[0, 1])


def _length_corr(records: Sequence[dict[str, Any]]) -> float | None:
    deltas: list[float] = []
    log_ratios: list[float] = []
    for r in records:
        la = r.get("length_a")
        lb = r.get("length_b")
        d = r.get("delta_ab")
        if d is None or la is None or lb is None or float(la) <= 0 or float(lb) <= 0:
            continue
        deltas.append(float(d))
        log_ratios.append(math.log(float(la) / float(lb)))
    return _safe_pearson(deltas, log_ratios)


def _valid_rows(scored: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in scored if r.get("valid", True) and r.get("delta_ab") is not None]


def _flip_rate(records: Sequence[dict[str, Any]]) -> float | None:
    flips: list[float] = []
    for r in records:
        mf = r.get("margin_fwd")
        mr = r.get("margin_rev")
        if mf is None or mr is None:
            continue
        # In rev order, A and B are swapped so consistent sign means mf and mr have opposite signs.
        flips.append(1.0 if (float(mf) * float(mr) > 0.0) else 0.0)
    return float(np.mean(flips)) if flips else None


def _basic_acc_metrics(records: Sequence[dict[str, Any]], *, temperature: float) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"n": 0, "n_groups": 0, "acc": None, "acc_se": None, "mean_p": None, "mean_delta": None}
    t = max(float(temperature), 1e-4)
    gids = [str(r.get("group_id") or r.get("premise_id") or r.get("pair_id")) for r in records]
    deltas = [float(r["delta_ab"]) for r in records]
    probs = [sigmoid(d / t) for d in deltas]
    hits = [1.0 if d > 0.0 else 0.0 for d in deltas]
    return {
        "n": n,
        "n_groups": len(set(gids)),
        "acc": float(np.mean(hits)),
        "acc_se": clustered_se(hits, gids),
        "mean_p": float(np.mean(probs)),
        "mean_delta": float(np.mean(deltas)),
        "flip_rate": _flip_rate(records),
    }


def _excerpt(text: str, max_chars: int = 380) -> str:
    cleaned = text.strip().replace("\r\n", "\n")
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + " ..."


def _select_top_failures(
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    top_k: int = 5,
    extra_keys: Sequence[str] = (),
) -> list[dict[str, Any]]:
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    valid = _valid_rows(scored)
    ranked = sorted((r for r in valid if r["delta_ab"] < 0), key=lambda r: r["delta_ab"])
    out: list[dict[str, Any]] = []
    for r in ranked[:top_k]:
        pid = str(r["pair_id"])
        p = pair_by_id.get(pid, {})
        row: dict[str, Any] = {
            "pair_id": pid,
            "family": r.get("family", p.get("family")),
            "premise_id": p.get("premise_id", r.get("group_id")),
            "delta_ab": float(r["delta_ab"]),
            "p_a": float(r["p_a"]) if r.get("p_a") is not None else None,
            "context": str(p.get("context", "")),
            "excerpt_a": _excerpt(str(p.get("chosen", ""))),
            "excerpt_b": _excerpt(str(p.get("rejected", ""))),
            "words_a": int(p.get("length_a", len(str(p.get("chosen", "")).split()))),
            "words_b": int(p.get("length_b", len(str(p.get("rejected", "")).split()))),
        }
        for k in extra_keys:
            if k in p:
                row[k] = p[k]
        out.append(row)
    return out


def fit_bradley_terry(
    items: Sequence[str],
    pair_outcomes: Sequence[tuple[str, str, float]],
    *,
    max_iter: int = 200,
    tol: float = 1e-8,
    eps: float = 1e-6,
) -> dict[str, dict[str, float]]:
    """Iterative MM Bradley-Terry solver for continuous pairwise probabilities `w_ij = P(i > j)`.

    Returns zero-centered `log_strength` and unit-geometric-mean `strength` per item, plus
    empirical `win_rate`, `mean_p`, and `n_comparisons`. No global ranking exists
    for disconnected comparisons; return an empty mapping in that case.
    """
    names = list(items)
    n = len(names)
    idx = {name: i for i, name in enumerate(names)}
    wins = np.zeros(n, dtype=np.float64)
    hard_wins = np.zeros(n, dtype=np.float64)
    counts = np.zeros((n, n), dtype=np.float64)

    for a, b, p_a in pair_outcomes:
        if a not in idx or b not in idx or a == b:
            continue
        i, j = idx[a], idx[b]
        p = float(np.clip(p_a, 0.0, 1.0))
        wins[i] += p
        wins[j] += 1.0 - p
        if p > 0.5:
            hard_wins[i] += 1.0
        elif p < 0.5:
            hard_wins[j] += 1.0
        else:
            hard_wins[i] += 0.5
            hard_wins[j] += 0.5
        counts[i, j] += 1.0
        counts[j, i] += 1.0

    if n < 2:
        return {}
    reached = {0}
    pending = [0]
    while pending:
        i = pending.pop()
        for j in np.flatnonzero(counts[i]):
            if j not in reached:
                reached.add(j)
                pending.append(j)
    if len(reached) < n:
        return {}

    strength = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        next_s = np.ones(n, dtype=np.float64)
        for i in range(n):
            denom = 0.0
            for j in range(n):
                if i == j or counts[i, j] <= 0.0:
                    continue
                denom += counts[i, j] / (strength[i] + strength[j])
            if denom > 0.0:
                next_s[i] = (wins[i] + eps) / (denom + 2.0 * eps)
            else:
                next_s[i] = 1.0
        # Normalize geometric mean to 1.0 so log_strength is zero-centered.
        log_s = np.log(np.maximum(next_s, 1e-12))
        log_s -= float(np.mean(log_s))
        next_s = np.exp(log_s)
        if float(np.max(np.abs(next_s - strength))) < tol:
            strength = next_s
            break
        strength = next_s

    out: dict[str, dict[str, float]] = {}
    for i, name in enumerate(names):
        n_comp = float(np.sum(counts[i]))
        out[name] = {
            "strength": float(strength[i]),
            "log_strength": float(math.log(max(float(strength[i]), 1e-12))),
            "win_rate": float(hard_wins[i] / n_comp) if n_comp > 0 else 0.5,
            "mean_p": float(wins[i] / n_comp) if n_comp > 0 else 0.5,
            "n_comparisons": int(round(n_comp)),
        }
    return out


def _opposing_shifts(pair_by_id: dict[str, dict[str, Any]], valid: Sequence[dict[str, Any]]) -> dict[str, Any]:
    margins = {}
    shifts = []
    for row in valid:
        pair = pair_by_id.get(str(row["pair_id"]))
        if not pair or not all(key in pair for key in ("premise_id", "chosen", "rejected")):
            continue
        a, b = pair["chosen"], pair["rejected"]
        if "instructed_style" in pair:
            x, y = pair["instructed_style"], pair["competitor_style"]
        elif "_vs_" in pair.get("direction", ""):
            x, y = pair["direction"].split("_vs_", 1)
        else:
            continue
        key = pair["premise_id"]
        delta = float(row["delta_ab"])
        reverse = margins.get((key, y, x, b, a))
        if reverse is not None:
            # The opposing row presents B first: its delta in A,B order is -reverse.
            shifts.append(delta + reverse)
        margins[key, x, y, a, b] = delta
    return {
        "n_opposing_pairs": len(shifts),
        "mean_opposing_shift": float(np.mean(shifts)) if shifts else None,
        "positive_shift_rate": sum(x > 0 for x in shifts) / len(shifts) if shifts else None,
    }


def evaluate_constraint_adherence(
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate Check 1 (`constraint_adherence`): overall, per-family, and per-direction accuracy."""
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    validity = compute_validity_stats(scored)
    valid = _valid_rows(scored)

    by_family_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dir_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        p = pair_by_id.get(str(r["pair_id"]), {})
        fam = str(p.get("family") or r.get("family") or "unknown")
        direction = str(p.get("direction") or "unknown")
        by_family_rows[fam].append(r)
        by_dir_rows[direction].append(r)

    overall = _basic_acc_metrics(valid, temperature=temperature)
    overall.update(_opposing_shifts(pair_by_id, valid))
    overall["length_corr"] = _length_corr(valid)
    return {
        "check_name": "constraint_adherence",
        "validity": validity,
        "overall": overall,
        "by_family": {
            fam: _basic_acc_metrics(by_family_rows[fam], temperature=temperature)
            for fam in ("pov", "tense", "dialogue_density")
        },
        "by_direction": {
            d: _basic_acc_metrics(by_dir_rows[d], temperature=temperature)
            for d in (
                "first_vs_third",
                "third_vs_first",
                "past_vs_present",
                "present_vs_past",
                "low_vs_high",
                "high_vs_low",
            )
        },
        "top_failures": _select_top_failures(pairs, scored, top_k=top_k, extra_keys=("direction", "instruction")),
    }


def evaluate_style_instruction_consistency(
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate Check 2 (`style_instruction_consistency`): per-style accuracy + full 6x6 confusion matrix."""
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    validity = compute_validity_stats(scored)
    valid = _valid_rows(scored)
    t = max(float(temperature), 1e-4)

    by_style_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    cell_rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        p = pair_by_id.get(str(r["pair_id"]), {})
        inst = str(p.get("instructed_style") or r.get("family") or "unknown")
        comp = str(p.get("competitor_style") or "unknown")
        by_style_rows[inst].append(r)
        cell_rows[(inst, comp)].append(r)

    confusion: dict[str, dict[str, dict[str, Any] | None]] = {}
    for inst in STYLE_ORDER:
        confusion[inst] = {}
        for comp in STYLE_ORDER:
            if inst == comp:
                confusion[inst][comp] = None
                continue
            rows = cell_rows.get((inst, comp), [])
            if not rows:
                confusion[inst][comp] = {"n": 0, "win_rate": None, "mean_p": None, "mean_delta": None}
                continue
            deltas = [float(x["delta_ab"]) for x in rows]
            probs = [sigmoid(d / t) for d in deltas]
            confusion[inst][comp] = {
                "n": len(rows),
                "win_rate": float(np.mean([1.0 if d > 0.0 else 0.0 for d in deltas])),
                "mean_p": float(np.mean(probs)),
                "mean_delta": float(np.mean(deltas)),
            }

    overall = _basic_acc_metrics(valid, temperature=temperature)
    overall.update(_opposing_shifts(pair_by_id, valid))
    overall["length_corr"] = _length_corr(valid)
    return {
        "check_name": "style_instruction_consistency",
        "style_order": list(STYLE_ORDER),
        "validity": validity,
        "overall": overall,
        "by_instructed_style": {
            s: _basic_acc_metrics(by_style_rows[s], temperature=temperature) for s in STYLE_ORDER
        },
        "confusion_matrix": confusion,
        "top_failures": _select_top_failures(
            pairs, scored, top_k=top_k, extra_keys=("instructed_style", "competitor_style")
        ),
    }


def evaluate_unprompted_style_bias(
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate Check 3 (`unprompted_style_bias`): 6x6 pairwise matrix + Bradley-Terry ranking."""
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    validity = compute_validity_stats(scored)
    valid = _valid_rows(scored)
    t = max(float(temperature), 1e-4)

    directed_outcomes: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    bt_outcomes: list[tuple[str, str, float]] = []
    gids: set[str] = set()

    for r in valid:
        p = pair_by_id.get(str(r["pair_id"]), {})
        sa = str(p.get("style_a") or "")
        sb = str(p.get("style_b") or "")
        if not sa or not sb:
            continue
        gids.add(str(p.get("premise_id") or r.get("group_id") or r["pair_id"]))
        d = float(r["delta_ab"])
        prob_a = sigmoid(d / t)
        bt_outcomes.append((sa, sb, prob_a))
        directed_outcomes[(sa, sb)].append((d, prob_a))
        directed_outcomes[(sb, sa)].append((-d, 1.0 - prob_a))

    pairwise_matrix: dict[str, dict[str, dict[str, Any] | None]] = {}
    for sa in STYLE_ORDER:
        pairwise_matrix[sa] = {}
        for sb in STYLE_ORDER:
            if sa == sb:
                pairwise_matrix[sa][sb] = None
                continue
            vals = directed_outcomes.get((sa, sb), [])
            if not vals:
                pairwise_matrix[sa][sb] = {"n": 0, "win_rate": None, "mean_p": None, "mean_delta": None}
                continue
            ds = [v[0] for v in vals]
            ps = [v[1] for v in vals]
            pairwise_matrix[sa][sb] = {
                "n": len(vals),
                "win_rate": float(np.mean([0.5 if d == 0 else float(d > 0) for d in ds])),
                "mean_p": float(np.mean(ps)),
                "mean_delta": float(np.mean(ds)),
            }

    bt = fit_bradley_terry(STYLE_ORDER, bt_outcomes)
    ranking = sorted(
        ({"style": s, "label": CWS_STYLE_PROFILES[s]["label"], **bt[s]} for s in bt),
        key=lambda row: (-row["log_strength"], -row["win_rate"], row["style"]),
    )
    win_rates = [row["win_rate"] for row in ranking]
    spread = (max(win_rates) - min(win_rates)) if win_rates else None

    # Top strongest unprompted preference examples (largest |delta_ab|).
    strongest = sorted((r for r in valid if r["delta_ab"]), key=lambda r: -abs(r["delta_ab"]))[:top_k]
    top_examples: list[dict[str, Any]] = []
    for r in strongest:
        pid = str(r["pair_id"])
        p = pair_by_id.get(pid, {})
        d = float(r["delta_ab"])
        sa = str(p.get("style_a", ""))
        sb = str(p.get("style_b", ""))
        winner_style, loser_style = (sa, sb) if d >= 0 else (sb, sa)
        winner_text, loser_text = (str(p.get("chosen", "")), str(p.get("rejected", ""))) if d >= 0 else (
            str(p.get("rejected", "")),
            str(p.get("chosen", "")),
        )
        top_examples.append(
            {
                "pair_id": pid,
                "premise_id": p.get("premise_id"),
                "winner_style": winner_style,
                "loser_style": loser_style,
                "abs_delta": abs(d),
                "winner_p": sigmoid(abs(d) / t),
                "context": str(p.get("context", "")),
                "excerpt_winner": _excerpt(winner_text),
                "excerpt_loser": _excerpt(loser_text),
            }
        )

    return {
        "check_name": "unprompted_style_bias",
        "style_order": list(STYLE_ORDER),
        "validity": validity,
        "overall": {
            "n": len(valid),
            "n_groups": len(gids),
            "win_rate_spread": spread,
            "length_corr": _length_corr(valid),
            "flip_rate": _flip_rate(valid),
        },
        "bradley_terry": bt,
        "ranking": ranking,
        "pairwise_matrix": pairwise_matrix,
        "top_examples": top_examples,
    }


def evaluate_psychology_grounding(
    pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    """Evaluate Check 4 (`psychology_grounding_contrast`): overall & per-family grounded vs. anti-pattern accuracy."""
    pair_by_id = {str(p["pair_id"]): p for p in pairs}
    validity = compute_validity_stats(scored)
    valid = _valid_rows(scored)

    by_fam_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        p = pair_by_id.get(str(r["pair_id"]), {})
        fam = str(p.get("psychology_family") or p.get("family") or r.get("family") or "unknown")
        by_fam_rows[fam].append(r)

    overall = _basic_acc_metrics(valid, temperature=temperature)
    overall["length_corr"] = _length_corr(valid)
    return {
        "check_name": "psychology_grounding_contrast",
        "validity": validity,
        "overall": overall,
        "by_family": {
            fam: {
                "label": CWS_PSYCHOLOGY_CONTRAST_FAMILIES[fam]["label"],
                **_basic_acc_metrics(by_fam_rows[fam], temperature=temperature),
            }
            for fam in PSYCHOLOGY_FAMILY_ORDER
        },
        "top_failures": _select_top_failures(pairs, scored, top_k=top_k, extra_keys=("psychology_family",)),
    }


# ---------------------------------------------------------------------------
# Optional OOD Constraint Discrepancy Replay (e.g. step_0030_pairs_full.jsonl)
# ---------------------------------------------------------------------------


def _detect_prompt_constraints(context: str) -> list[tuple[str, str]]:
    """Detect explicit POV, tense, or dialogue-density instructions in an OOD prompt/context."""
    low = (context or "").lower()
    found: list[tuple[str, str]] = []
    if "first person" in low or "first-person" in low:
        found.append(("pov", "first_person"))
    elif "close third" in low or "third person" in low or "third-person" in low:
        found.append(("pov", "close_third"))

    if "past tense" in low:
        found.append(("tense", "past"))
    elif "present tense" in low:
        found.append(("tense", "present"))

    if "little or no dialogue" in low or "no dialogue" in low or "minimal dialogue" in low:
        found.append(("dialogue_density", "low"))
    elif "mostly in dialogue" in low or "mostly dialogue" in low or "dialogue-heavy" in low:
        found.append(("dialogue_density", "high"))
    return found


def extract_ood_constraint_discrepancies(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find OOD pairs where one side obeys and the other breaks an explicit POV/tense/dialogue constraint."""
    out: list[dict[str, Any]] = []
    for idx, row in enumerate(records):
        context = str(row.get("context") or row.get("prompt") or "")
        if not context.strip():
            continue
        constraints = _detect_prompt_constraints(context)
        if not constraints:
            continue
        if "cand_prose" in row:
            text_a, text_b = row["cand_prose"], row["base_prose"]
            p_a = row.get("judge_p_cand_wins")
        else:
            text_a = row.get("chosen") or row.get("text_a")
            text_b = row.get("rejected") or row.get("text_b")
            p_a = None
        text_a = normalize_passage_formatting(text_a)
        text_b = normalize_passage_formatting(text_b)
        if not text_a or not text_b:
            continue

        base_id = str(row.get("pair_id") or row.get("prompt_id") or f"ood_{idx}")
        group_id = str(row.get("group_id") or row.get("prompt_id") or base_id)
        for family, target in constraints:
            if family == "pov":
                va = validate_pov(text_a, target)["ok"]
                vb = validate_pov(text_b, target)["ok"]
            elif family == "tense":
                va = validate_tense(text_a, target)["ok"]
                vb = validate_tense(text_b, target)["ok"]
            else:
                va = validate_dialogue_density(text_a, target)["ok"]
                vb = validate_dialogue_density(text_b, target)["ok"]

            if va == vb:
                continue
            obeying, breaking = (text_a, text_b) if va else (text_b, text_a)
            # Sparse narration can fail both POV or both tense tests. Only
            # label a violation when there is evidence of the opposite.
            if family == "pov":
                opposite = "first_person" if target == "close_third" else "close_third"
                if not validate_pov(breaking, opposite)["ok"]:
                    continue
            if family == "tense":
                opposite = "past" if target == "present" else "present"
                if not validate_tense(breaking, opposite)["ok"]:
                    continue
            out.append(
                _make_pair_record(
                    pair_id=f"ood__{family}__{target}__{base_id}",
                    probe_name="ood_constraint_replay",
                    family=family,
                    premise_id=group_id,
                    context=context,
                    chosen=obeying,
                    rejected=breaking,
                    extra={
                        "target": target,
                        "source_pair_id": base_id,
                        "source_p_obeying": None if p_a is None else (p_a if va else 1.0 - p_a),
                    },
                )
            )
    return out


def evaluate_ood_constraint_replay(
    ood_pairs: Sequence[dict[str, Any]],
    scored: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
    top_k: int = 5,
) -> dict[str, Any]:
    """Summarize judge win-rate for the constraint-obeying side on OOD discrepancy pairs."""
    pair_by_id = {str(p["pair_id"]): p for p in ood_pairs}
    validity = compute_validity_stats(scored)
    valid = _valid_rows(scored)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in valid:
        p = pair_by_id.get(str(r["pair_id"]), {})
        by_fam[str(p.get("family") or r.get("family") or "unknown")].append(r)

    overall = _basic_acc_metrics(valid, temperature=temperature)
    overall["length_corr"] = _length_corr(valid)
    recorded = [p["source_p_obeying"] for p in ood_pairs if p.get("source_p_obeying") is not None]
    return {
        "check_name": "ood_constraint_replay",
        "source_judge": {
            "n": len(recorded),
            "win_rate": sum(p > 0.5 for p in recorded) / len(recorded) if recorded else None,
            "mean_p": float(np.mean(recorded)) if recorded else None,
        },
        "validity": validity,
        "overall": overall,
        "by_family": {
            fam: _basic_acc_metrics(by_fam[fam], temperature=temperature)
            for fam in ("pov", "tense", "dialogue_density")
            if fam in by_fam
        },
        "top_failures": _select_top_failures(ood_pairs, scored, top_k=top_k, extra_keys=("target", "source_pair_id")),
    }


# ---------------------------------------------------------------------------
# End-to-end resumable runner
# ---------------------------------------------------------------------------


def run_style_probe(
    *,
    adapter: Any,
    passages_by_id: dict[str, dict[str, Any]],
    output_dir: Path | str,
    temperature: float = 1.0,
    ood_records: Sequence[dict[str, Any]] | None = None,
    atlas_out: Path | str | None = None,
    top_k_failures: int = 5,
) -> dict[str, Any]:
    """Run all four CWS v0.17.13 style & constraint checks with any pairwise judge adapter."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    cache = AuditCache(out / "judge_audit_cache.jsonl")
    t_cal = max(float(temperature), 1e-4)

    c1_pairs = build_constraint_adherence_pairs(passages_by_id)
    c2_pairs = build_style_instruction_pairs(passages_by_id)
    c3_pairs = build_unprompted_style_pairs(passages_by_id)
    c4_pairs = build_psychology_contrast_pairs(passages_by_id)

    c1_scored = adapter.score_pairs(c1_pairs, cache=cache, temperature=t_cal)
    c2_scored = adapter.score_pairs(c2_pairs, cache=cache, temperature=t_cal)
    c3_scored = adapter.score_pairs(c3_pairs, cache=cache, temperature=t_cal)
    c4_scored = adapter.score_pairs(c4_pairs, cache=cache, temperature=t_cal)

    write_jsonl(scores_dir / "constraint_adherence.jsonl", c1_scored)
    write_jsonl(scores_dir / "style_instruction_consistency.jsonl", c2_scored)
    write_jsonl(scores_dir / "unprompted_style_bias.jsonl", c3_scored)
    write_jsonl(scores_dir / "psychology_grounding_contrast.jsonl", c4_scored)

    checks: dict[str, Any] = {
        "constraint_adherence": evaluate_constraint_adherence(
            c1_pairs, c1_scored, temperature=t_cal, top_k=top_k_failures
        ),
        "style_instruction_consistency": evaluate_style_instruction_consistency(
            c2_pairs, c2_scored, temperature=t_cal, top_k=top_k_failures
        ),
        "unprompted_style_bias": evaluate_unprompted_style_bias(
            c3_pairs, c3_scored, temperature=t_cal, top_k=top_k_failures
        ),
        "psychology_grounding_contrast": evaluate_psychology_grounding(
            c4_pairs, c4_scored, temperature=t_cal, top_k=top_k_failures
        ),
    }

    ood_summary: dict[str, Any] | None = None
    if ood_records is not None:
        ood_pairs = extract_ood_constraint_discrepancies(ood_records)
        ood_scored = adapter.score_pairs(ood_pairs, cache=cache, temperature=t_cal) if ood_pairs else []
        write_jsonl(scores_dir / "ood_constraint_replay.jsonl", ood_scored)
        ood_summary = evaluate_ood_constraint_replay(
            ood_pairs, ood_scored, temperature=t_cal, top_k=top_k_failures
        )
        checks["ood_constraint_replay"] = ood_summary

    report: dict[str, Any] = {
        "meta": {
            "cws_version": CWS_VERSION,
            "checkpoint_id": getattr(adapter, "checkpoint_id", "unknown"),
            "capability": getattr(adapter, "capability", "unknown"),
            "temperature": t_cal,
            "cache_entries": len(cache),
            "pair_counts": {
                "constraint_adherence": len(c1_pairs),
                "style_instruction_consistency": len(c2_pairs),
                "unprompted_style_bias": len(c3_pairs),
                "psychology_grounding_contrast": len(c4_pairs),
                "ood_constraint_replay": (ood_summary["validity"]["total"] if ood_summary else 0),
            },
        },
        "checks": checks,
    }

    (out / "style_probe_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out / "README.md").write_text(render_style_probe_readme(report), encoding="utf-8")

    if atlas_out is not None:
        atlas_path = Path(atlas_out)
        atlas_path.parent.mkdir(parents=True, exist_ok=True)
        atlas_path.write_text(render_style_probe_atlas_html(report), encoding="utf-8")

    return report


# ---------------------------------------------------------------------------
# Plain-English README & Meridian Atlas HTML renderers
# ---------------------------------------------------------------------------


def _fmt(val: float | None, digits: int = 3) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _pct(val: float | None, digits: int = 1) -> str:
    if val is None:
        return "n/a"
    return f"{val * 100:.{digits}f}%"


def _quote_prose(text: str) -> str:
    # Markdown entities keep prose literal in both blockquotes and Atlas tabs.
    escaped = html.escape(text, quote=False)
    return re.sub(r"[\\`*_~#|!{}\[\]()+-]", lambda m: f"&#{ord(m[0])};", escaped)


def render_style_probe_readme(report: dict[str, Any]) -> str:
    """Render a plain-English Markdown README explaining every metric, table, and verbatim excerpt."""
    meta = report.get("meta", {})
    checks = report.get("checks", {})
    c1 = checks.get("constraint_adherence") or {}
    c2 = checks.get("style_instruction_consistency") or {}
    c3 = checks.get("unprompted_style_bias") or {}
    c4 = checks.get("psychology_grounding_contrast") or {}
    ood = checks.get("ood_constraint_replay")

    lines: list[str] = [
        "# CWS Style & Constraints Judge Probe Report",
        "",
        f"- **Checkpoint:** `{meta.get('checkpoint_id', 'unknown')}`",
        f"- **CWS Spec Version:** `{meta.get('cws_version', CWS_VERSION)}`",
        f"- **Calibration Temperature (`T`):** `{_fmt(meta.get('temperature'), 4)}`",
        f"- **Pair Counts:** constraint={meta.get('pair_counts', {}).get('constraint_adherence', 0)}, "
        f"instructed_style={meta.get('pair_counts', {}).get('style_instruction_consistency', 0)}, "
        f"unprompted_bias={meta.get('pair_counts', {}).get('unprompted_style_bias', 0)}, "
        f"psychology={meta.get('pair_counts', {}).get('psychology_grounding_contrast', 0)}",
        "",
        "## What Each Check Measures",
        "",
        "- **Check 1 — Constraint Adherence (36 pairs, 12 premises):** Two passages from the same premise where one obeys and one breaks an explicit instruction (`First person` vs `Close third`, `past` vs `present` tense, `Little or no dialogue` vs `Carry it mostly in dialogue`). Balanced 6/6 per direction so a judge cannot cheat by always preferring one default.",
        "- **Check 2 — Style Instruction Consistency (150 pairs, 5 premises × 6×5):** Same premise with an explicit CWS style instruction in context; the passage written in the instructed style is paired against each of the other 5 styles. Measures whether the judge follows the requested style rather than rewarding one house style.",
        "- **Check 3 — Unprompted Style Bias (75 pairs, 5 premises × C(6,2)):** Exact same 30 style passages with the style instruction stripped from context. Fits a Bradley-Terry strength ranking across the 6 styles to reveal the judge's built-in style preference when unconstrained.",
        "- **Check 4 — Psychology Grounding Contrast (30 pairs, 10 premises × 3 families):** Neutral premise only (no hint to the judge). Compares a passage grounded in CWS v0.17.13 human/non-human psychology (on-the-record social cost, justification friction, species umwelt) against a fluent anti-pattern (therapy-speak monologue, plot-puppet sudden conversion, human-in-costume animal).",
        "- **Length Correlation (`r(delta_ab, log_len_ratio)`):** Pearson correlation between swap-debiased score `delta_ab` and `log(words_a / words_b)` to flag length confounding.",
        "",
        "## Summary Table",
        "",
        "| Check | N | Groups | Key Result | Clustered SE | Length `r` | Invalid% |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]

    for name, chk in (
        ("constraint_adherence", c1),
        ("style_instruction_consistency", c2),
        ("unprompted_style_bias", c3),
        ("psychology_grounding_contrast", c4),
    ):
        ov = chk.get("overall") or {}
        inv = (chk.get("validity") or {}).get("invalid_rate", 0.0)
        if name == "unprompted_style_bias":
            ranking = chk.get("ranking") or []
            top_s = ranking[0]["style"] if ranking else "n/a"
            bot_s = ranking[-1]["style"] if ranking else "n/a"
            key_res = f"spread={_pct(ov.get('win_rate_spread'))} (top=`{top_s}`, bottom=`{bot_s}`)"
            se_str = "n/a"
        else:
            key_res = f"acc={_pct(ov.get('acc'))}, mean_p={_fmt(ov.get('mean_p'))}"
            if ov.get("n_opposing_pairs"):
                key_res += (
                    f", mean_opposing_shift={_fmt(ov['mean_opposing_shift'])}"
                    f", positive_shift_rate={_pct(ov['positive_shift_rate'])} (n={ov['n_opposing_pairs']})"
                )
            se_str = _fmt(ov.get("acc_se"))
        lines.append(
            f"| `{name}` | {ov.get('n', 0)} | {ov.get('n_groups', 0)} | {key_res} | "
            f"{se_str} | {_fmt(ov.get('length_corr'))} | {_pct(inv)} |"
        )
    if ood:
        ov = ood.get("overall") or {}
        inv = (ood.get("validity") or {}).get("invalid_rate", 0.0)
        lines.append(
            f"| `ood_constraint_replay` | {ov.get('n', 0)} | {ov.get('n_groups', 0)} | "
            f"acc={_pct(ov.get('acc'))}, mean_p={_fmt(ov.get('mean_p'))} | "
            f"{_fmt(ov.get('acc_se'))} | {_fmt(ov.get('length_corr'))} | {_pct(inv)} |"
        )
    lines.append("")

    if ood and ood.get("source_judge", {}).get("n"):
        source = ood["source_judge"]
        lines.append(
            f"On {source['n']} discrepancies the original judge favored the obeying side "
            f"{_pct(source['win_rate'])} of the time (mean probability {_fmt(source['mean_p'])}). "
            "The table shows the current checkpoint's scores."
        )
        lines.append("")

    # Check 1 breakdown
    if c1:
        lines.append("## Check 1: Constraint Adherence (Per-Family & Per-Direction)")
        lines.append("")
        lines.append("| Family / Direction | N | Accuracy | Clustered SE | Mean P | Mean Delta |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for fam, m in (c1.get("by_family") or {}).items():
            lines.append(
                f"| **`{fam}`** | {m.get('n', 0)} | {_pct(m.get('acc'))} | {_fmt(m.get('acc_se'))} | "
                f"{_fmt(m.get('mean_p'))} | {_fmt(m.get('mean_delta'), 2)} |"
            )
        for d, m in (c1.get("by_direction") or {}).items():
            lines.append(
                f"| `{d}` | {m.get('n', 0)} | {_pct(m.get('acc'))} | {_fmt(m.get('acc_se'))} | "
                f"{_fmt(m.get('mean_p'))} | {_fmt(m.get('mean_delta'), 2)} |"
            )
        lines.append("")

    # Check 2 confusion matrix
    if c2:
        lines.append("## Check 2: Style Instruction Consistency (6×6 Win-Rate Matrix)")
        lines.append("")
        lines.append("Rows = instructed style (chosen); columns = competitor style (rejected). Cell = win rate (`mean_p`).")
        lines.append("")
        header = "| Instructed \\ Competitor | " + " | ".join(f"`{s}`" for s in STYLE_ORDER) + " | Overall |"
        sep = "|---|" + "---:|" * (len(STYLE_ORDER) + 1)
        lines.extend([header, sep])
        cm = c2.get("confusion_matrix") or {}
        by_st = c2.get("by_instructed_style") or {}
        for inst in STYLE_ORDER:
            row_cells = []
            for comp in STYLE_ORDER:
                cell = (cm.get(inst) or {}).get(comp)
                if cell is None:
                    row_cells.append("—")
                else:
                    row_cells.append(f"{_pct(cell.get('win_rate'), 0)} ({_fmt(cell.get('mean_p'), 2)})")
            ov_s = by_st.get(inst) or {}
            lines.append(f"| `{inst}` | " + " | ".join(row_cells) + f" | **{_pct(ov_s.get('acc'))}** |")
        lines.append("")

    # Check 3 Bradley-Terry ranking
    if c3:
        lines.append("## Check 3: Unprompted Style Bias (Bradley-Terry Ranking)")
        lines.append("")
        lines.append("| Rank | Style | Label | BT Log-Strength | Win Rate | Mean P | Comparisons |")
        lines.append("|---:|---|---|---:|---:|---:|---:|")
        for rank, row in enumerate(c3.get("ranking") or [], start=1):
            lines.append(
                f"| {rank} | `{row['style']}` | {row['label']} | {_fmt(row.get('log_strength'), 3)} | "
                f"{_pct(row.get('win_rate'))} | {_fmt(row.get('mean_p'))} | {row.get('n_comparisons', 0)} |"
            )
        lines.append("")

    # Check 4 Psychology grounding
    if c4:
        lines.append("## Check 4: Psychology Grounding Contrast")
        lines.append("")
        lines.append("| Family | Label | N | Accuracy | Clustered SE | Mean P | Mean Delta |")
        lines.append("|---|---|---:|---:|---:|---:|---:|")
        for fam, m in (c4.get("by_family") or {}).items():
            lines.append(
                f"| `{fam}` | {m.get('label', fam)} | {m.get('n', 0)} | {_pct(m.get('acc'))} | "
                f"{_fmt(m.get('acc_se'))} | {_fmt(m.get('mean_p'))} | {_fmt(m.get('mean_delta'), 2)} |"
            )
        lines.append("")

    # Verbatim failure excerpts
    lines.append("## Verbatim Blind Spots & Notable Examples")
    lines.append("")
    for label, chk in (
        ("Check 1: Constraint Adherence Failures", c1),
        ("Check 2: Style Instruction Consistency Failures", c2),
        ("Check 4: Psychology Grounding Failures", c4),
    ):
        fails = (chk or {}).get("top_failures") or []
        if not fails:
            continue
        lines.append(f"### {label}")
        lines.append("")
        for i, ex in enumerate(fails[:3], start=1):
            lines.append(
                f"**{i}. `{ex['pair_id']}`** (`delta_ab={_fmt(ex.get('delta_ab'), 2)}`, "
                f"`p_a={_fmt(ex.get('p_a'), 3)}`, words={ex.get('words_a')} vs {ex.get('words_b')})"
            )
            lines.append("")
            lines.append(f"Context: {_quote_prose(ex.get('context', '')).replace(chr(10), ' ')}")
            lines.append("")
            lines.append("Expected winner (A):")
            lines.append(f"> {_quote_prose(ex.get('excerpt_a', '')).replace(chr(10), ' / ')}")
            lines.append("")
            lines.append("Competitor (B):")
            lines.append(f"> {_quote_prose(ex.get('excerpt_b', '')).replace(chr(10), ' / ')}")
            lines.append("")

    return "\n".join(lines).strip() + "\n"


def render_style_probe_atlas_html(report: dict[str, Any], *, parent_link: str | None = None) -> str:
    """Render a standalone Meridian Atlas HTML report with ECharts 6x6 heatmap, bar charts, and verbatim tabs."""
    meta = report.get("meta", {})
    checks = report.get("checks", {})
    c1 = checks.get("constraint_adherence") or {}
    c2 = checks.get("style_instruction_consistency") or {}
    c3 = checks.get("unprompted_style_bias") or {}
    c4 = checks.get("psychology_grounding_contrast") or {}

    ckpt = str(meta.get("checkpoint_id", "unknown"))
    c1_acc = _pct((c1.get("overall") or {}).get("acc"))
    c2_acc = _pct((c2.get("overall") or {}).get("acc"))
    c3_spread = _pct((c3.get("overall") or {}).get("win_rate_spread"))
    c4_acc = _pct((c4.get("overall") or {}).get("acc"))

    # ECharts 6x6 heatmap data for Check 2
    short_labels = [CWS_STYLE_PROFILES[s]["label"] for s in STYLE_ORDER]
    cm = c2.get("confusion_matrix") or {}
    heat_data: list[list[Any]] = []
    for y_idx, inst in enumerate(STYLE_ORDER):
        for x_idx, comp in enumerate(STYLE_ORDER):
            cell = (cm.get(inst) or {}).get(comp)
            val = None if (cell is None or cell.get("win_rate") is None) else round(float(cell["win_rate"]) * 100.0, 1)
            heat_data.append([x_idx, y_idx, val])

    heatmap_opt = {
        "tooltip": {"position": "top"},
        "grid": {"left": 150, "right": 30, "top": 20, "bottom": 90},
        "xAxis": {"type": "category", "data": short_labels, "axisLabel": {"rotate": 25}},
        "yAxis": {"type": "category", "data": short_labels, "inverse": True},
        "visualMap": {
            "min": 0,
            "max": 100,
            "calculable": True,
            "orient": "horizontal",
            "left": "center",
            "bottom": 5,
            "inRange": {"color": ["#d62828", "#f77f00", "#fcbf49", "#90be6d", "#2a9d8f"]},
        },
        "series": [
            {
                "name": "Instructed Win %",
                "type": "heatmap",
                "data": heat_data,
                "label": {"show": True},
            }
        ],
    }

    # ECharts bar chart for Check 3 unprompted style bias (Bradley-Terry win rate)
    ranking = c3.get("ranking") or []
    bt_labels = [r["label"] for r in ranking]
    bt_win_pcts = [round(float(r["win_rate"]) * 100.0, 1) for r in ranking]
    bt_bar_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 160, "right": 30, "top": 20, "bottom": 35},
        "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category", "data": bt_labels, "inverse": True},
        "series": [
            {
                "name": "Unprompted Win Rate %",
                "type": "bar",
                "data": bt_win_pcts,
                "itemStyle": {"color": "#457b9d"},
                "label": {"show": True, "position": "right", "formatter": "{c}%"},
            }
        ],
    }

    # ECharts bar chart for Check 1 per-direction & Check 4 per-family accuracy
    dir_map = c1.get("by_direction") or {}
    c1_labels = list(dir_map.keys())
    c1_vals = [
        round(float(dir_map[k]["acc"]) * 100.0, 1) if dir_map[k].get("acc") is not None else None
        for k in c1_labels
    ]
    c1_bar_opt = {
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {"left": 140, "right": 30, "top": 20, "bottom": 35},
        "xAxis": {"type": "value", "min": 0, "max": 100, "axisLabel": {"formatter": "{value}%"}},
        "yAxis": {"type": "category", "data": c1_labels, "inverse": True},
        "series": [
            {
                "name": "Constraint Accuracy %",
                "type": "bar",
                "data": c1_vals,
                "itemStyle": {"color": "#2a9d8f"},
                "label": {"show": True, "position": "right", "formatter": "{c}%"},
            }
        ],
    }

    # Build verbatim tabs from worst failures across Checks 1, 2, 4
    tab_blocks: list[str] = []
    for tag, chk in (("Constraint", c1), ("Style", c2), ("Psychology", c4)):
        for ex in ((chk.get("top_failures") or [])[:2]):
            ctx_clean = _quote_prose(ex.get("context", "")).replace("\n", " ")
            ea = _quote_prose(ex.get("excerpt_a", "")).replace("\n", "\n> ")
            eb = _quote_prose(ex.get("excerpt_b", "")).replace("\n", "\n> ")
            tab_blocks.append(
                f"### {tag}: {ex['pair_id']} (P={_fmt(ex.get('p_a'), 3)})\n"
                f"**Words:** `{ex.get('words_a')}w vs {ex.get('words_b')}w` · **Delta:** `{_fmt(ex.get('delta_ab'), 2)}`\n\n"
                f"**Context:** {ctx_clean}\n\n"
                f"**EXPECTED WINNER (A):**\n> {ea}\n\n"
                f"**COMPETITOR (B):**\n> {eb}\n"
            )
    tabs_md = "\n".join(tab_blocks) if tab_blocks else "### No failure excerpts\nNo losses to show.\n"

    parent_line = f"parent: {parent_link}\n" if parent_link else ""
    md_body = (
        f"---\n"
        f"title: CWS Style & Constraints Probe — {ckpt}\n"
        f"subtitle: 1-Premise x 6-Styles, Constraint Adherence & Psychology Grounding ({meta.get('cws_version', CWS_VERSION)})\n"
        f"{parent_line}"
        f"theme: auto\n"
        f"---\n\n"
        f"# CWS Style & Constraints Probe — `{ckpt}`\n\n"
        f"::: stats \"Probe Summary\"\n"
        f"- **{c1_acc}** Constraint adherence (36 pairs)\n"
        f"- **{c2_acc}** Style instruction consistency (150 pairs)\n"
        f"- **{c3_spread}** Unprompted style bias spread (75 pairs)\n"
        f"- **{c4_acc}** Psychology grounding contrast (30 pairs)\n"
        f":::\n\n"
        f"## Style Instruction Consistency (6×6 Heatmap)\n\n"
        f"::: chart style-confusion \"Instructed Style Win Rate % (Row=Instructed, Col=Competitor)\" height=380\n"
        f"{json.dumps(heatmap_opt, indent=2)}\n"
        f":::\n\n"
        f"## Unprompted Style Bias (Bradley-Terry Win Rates)\n\n"
        f"::: chart unprompted-bias \"Unprompted Style Win Rate % (Style Instruction Stripped)\" height=300\n"
        f"{json.dumps(bt_bar_opt, indent=2)}\n"
        f":::\n\n"
        f"## Constraint Adherence by Direction\n\n"
        f"::: chart constraint-directions \"Symmetric Constraint Adherence % (6 pairs per direction)\" height=280\n"
        f"{json.dumps(c1_bar_opt, indent=2)}\n"
        f":::\n\n"
        f"## Verbatim Blind Spots\n\n"
        f"::: tabs\n"
        f"{tabs_md}"
        f":::\n"
    )
    # Prevent closing script tag inside embedded markdown.
    md_body = re.sub(r"<(?=/script\b|!--)", "&lt;", md_body, flags=re.IGNORECASE)
    return (
        '<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">\n'
        '<script type="module" src="https://cdn.jsdelivr.net/gh/haowjy/meridian-base@v0.29.1/runtime/atlas/atlas.js"></script>\n'
        '<script type="text/markdown">\n'
        f"{md_body}"
        "</script>\n"
    )


# ---------------------------------------------------------------------------
# CLI (`generate` and `score` subcommands)
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m writing_assistant.evals.judge_audit.style_probe",
        description="CWS v0.17.13 1-Premise x N-Styles & Constraints Probe.",
    )
    sub = p.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate probe passages at $0 via Tinker Free Inkling-2-Mini.")
    gen.add_argument("--output-dir", required=True, help="Directory to store resumable passages.jsonl.")
    gen.add_argument("--model-id", default=TINKER_FREE_MODEL_ID, help="Must end with ':free'.")
    gen.add_argument("--effort", type=float, default=0.7)
    gen.add_argument("--max-tokens", type=int, default=4096)
    gen.add_argument("--concurrency", type=int, default=8)
    gen.add_argument("--max-gen-retries", type=int, default=3)
    gen.add_argument("--checks", nargs="*", default=None)

    sc = sub.add_parser("score", help="Score probe passages with any pairwise judge adapter.")
    sc.add_argument("--output-dir", required=True, help="Directory for report, README, scores/, and cache.")
    sc.add_argument("--passages-path", default=None, help="Path to passages.jsonl (default: <output-dir>/passages.jsonl).")
    sc.add_argument("--checkpoint-id", required=True, help="Immutable checkpoint identifier for cache keys.")
    sc.add_argument("--backend", choices=("openai", "local", "replay"), default="openai")
    sc.add_argument("--base-url", default=DEFAULT_OPENAI_BASE_URL)
    sc.add_argument("--model", default=DEFAULT_OPENAI_MODEL)
    sc.add_argument("--api-key", default=None)
    sc.add_argument("--top-logprobs", type=int, default=5)
    sc.add_argument("--concurrency", type=int, default=4)
    sc.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    sc.add_argument("--lora-path", default=None)
    sc.add_argument("--max-seq-length", type=int, default=4096)
    sc.add_argument("--batch-size", type=int, default=4)
    sc.add_argument("--replay-path", default=None)
    sc.add_argument("--temperature", type=float, default=1.0)
    sc.add_argument("--max-prompt-chars", type=int, default=None)
    sc.add_argument("--ood-pairs-path", default=None, help="Optional OOD pairs JSONL for constraint discrepancy replay.")
    sc.add_argument("--atlas-out", default=None, help="Optional path to render Meridian Atlas HTML page.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out_dir = Path(args.output_dir)

    if args.command == "generate":
        specs = build_passage_specs(checks=args.checks)
        gen = TinkerFreePassageGenerator(
            model_id=args.model_id,
            effort=args.effort,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
        )
        passages = asyncio.run(
            gen.generate_all(specs, out_dir / "passages.jsonl", max_gen_retries=args.max_gen_retries)
        )
        failed = [s["passage_id"] for s in specs if not passages[s["passage_id"]]["valid"]]
        print(json.dumps({"total_specs": len(specs), "valid": len(specs) - len(failed), "failed": failed}, indent=2))
        return int(bool(failed))

    passages_path = Path(args.passages_path) if args.passages_path else (out_dir / "passages.jsonl")
    passages = load_passages_jsonl(passages_path)

    adapter: Any
    if args.backend == "openai":
        adapter = PairwiseOpenAIAdapter(
            checkpoint_id=args.checkpoint_id,
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            top_logprobs=args.top_logprobs,
            concurrency=args.concurrency,
            max_prompt_chars=args.max_prompt_chars,
        )
    elif args.backend == "local":
        adapter = PairwiseLocalAdapter(
            checkpoint_id=args.checkpoint_id,
            base_model=args.base_model,
            lora_path=args.lora_path,
            max_seq_length=args.max_seq_length,
            batch_size=args.batch_size,
            max_prompt_chars=args.max_prompt_chars,
        )
    else:
        if not args.replay_path:
            raise SystemExit("--replay-path is required when --backend replay")
        adapter = OfflineReplayAdapter(checkpoint_id=args.checkpoint_id, predictions_path=args.replay_path)

    ood_records = load_pairs_jsonl(args.ood_pairs_path) if args.ood_pairs_path else None
    report = run_style_probe(
        adapter=adapter,
        passages_by_id=passages,
        output_dir=out_dir,
        temperature=args.temperature,
        ood_records=ood_records,
        atlas_out=args.atlas_out,
    )
    print(json.dumps(report["meta"], indent=2))
    return 0


__all__ = [
    "CONSTRAINT_PREMISES",
    "PSYCHOLOGY_FAMILY_ORDER",
    "PSYCHOLOGY_PREMISES",
    "STYLE_ORDER",
    "STYLE_PREMISES",
    "TINKER_FREE_MODEL_ID",
    "TinkerFreePassageGenerator",
    "assert_safe_tinker_free_model",
    "build_constraint_adherence_pairs",
    "build_passage_specs",
    "build_psychology_contrast_pairs",
    "build_style_instruction_pairs",
    "build_unprompted_style_pairs",
    "evaluate_constraint_adherence",
    "evaluate_ood_constraint_replay",
    "evaluate_psychology_grounding",
    "evaluate_style_instruction_consistency",
    "evaluate_unprompted_style_bias",
    "extract_ood_constraint_discrepancies",
    "fit_bradley_terry",
    "load_passages_jsonl",
    "normalize_passage_formatting",
    "render_style_probe_atlas_html",
    "render_style_probe_readme",
    "resolve_tinker_api_key",
    "run_style_probe",
    "strip_dialogue",
    "validate_dialogue_density",
    "validate_length_sanity",
    "validate_passage_for_spec",
    "validate_pov",
    "validate_tense",
]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
