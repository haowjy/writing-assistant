"""4-Form Prior Representation Ablation & Blind Plot-Enactment Evaluator.

Reads CP registry JSONL and TV Tropes cleaned descriptions directly as plain files
(never importing `writing_assistant.priming`, preserving `tests/test_layering.py`).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from typing import Any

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
from writing_assistant.evals.ideation.phase1 import (
    GUARDRAIL_KEYS,
    _aggregate_guardrails,
    _aggregate_usage,
    _build_guardrail_messages,
    _build_sui_generis_messages,
    _coerce_score_012,
)
from writing_assistant.evals.ideation.schema import (
    IdeationPrompt,
    PremiseCandidate,
    append_jsonl_checkpoint,
    checkpoint_key,
    compute_config_hash,
    load_jsonl_checkpoint,
)

DEFAULT_REGISTRY_PATH = Path(
    "/data/jimyao/research/writing-assistant/creative-priming/v0/registry/terms.jsonl"
)
DEFAULT_TVTROPES_DESC_PATH = Path(
    "/data/jimyao/research/writing-assistant/creative-priming/v0/tracks/t2/"
    "protocol-fix/tvtropes/20000/description-input-16384/tvtropes.json"
)

PRIOR_FORMS: tuple[str, ...] = (
    "bare_label",
    "mechanism_gloss",
    "concrete_example",
    "causal_question",
)

ENACTMENT_LABELS: frozenset[str] = frozenset({"enacted_in_plot", "mention_only", "absent"})

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def normalize_prior_key(text: str, *, strip_namespace: bool = False) -> str:
    """Normalize a trope/prior key (CamelCase, punctuation, optional `Main/` prefix)."""
    raw = (text or "").strip()
    if strip_namespace and raw.lower().startswith("main/"):
        raw = raw.split("/", 1)[1]
    return _NON_ALNUM_RE.sub("", raw.lower())


@dataclass(frozen=True)
class PriorSeed:
    """One traceable eval-allowed prior term loaded from the CP registry."""

    term_id: str
    source: str
    term: str
    raw_gloss: str
    licence: str
    path: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PriorSeed:
        return cls(
            term_id=str(data["term_id"]),
            source=str(data["source"]),
            term=str(data["term"]),
            raw_gloss=str(data.get("raw_gloss") or ""),
            licence=str(data.get("licence") or ""),
            path=[str(p) for p in (data.get("path") or [])],
        )


@dataclass(frozen=True)
class RenderedPrior:
    """A PriorSeed rendered into one of the 4 matched representation forms."""

    term_id: str
    source: str
    licence: str
    raw_term: str
    form: str
    rendered_form: str
    used_llm: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    thinking_chars: int = 0

    def usage(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_s": self.latency_s,
            "thinking_chars": self.thinking_chars,
        }

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "term_id": self.term_id,
            "source": self.source,
            "licence": self.licence,
            "raw_term": self.raw_term,
            "form": self.form,
            "rendered_form": self.rendered_form,
        }


def _load_tvtropes_descriptions(tvtropes_desc_path: Path | None) -> dict[str, str]:
    """Load `descriptions` from `tvtropes.json` into a normalized lookup table."""
    if tvtropes_desc_path is None:
        return {}
    raw = json.loads(tvtropes_desc_path.read_text(encoding="utf-8"))
    descs = raw.get("descriptions")
    if not isinstance(descs, dict):
        raise ValueError(
            f"Expected 'descriptions' dict in TV Tropes file {tvtropes_desc_path}"
        )
    index: dict[str, str] = {}
    ambiguous: set[str] = set()
    for key, val in descs.items():
        if not isinstance(val, str):
            continue
        cleaned = " ".join(val.split()).strip()
        if not cleaned:
            continue
        nk = normalize_prior_key(str(key), strip_namespace=True)
        if nk and nk not in ambiguous:
            if nk in index and index[nk] != cleaned:
                del index[nk]
                ambiguous.add(nk)
            else:
                index[nk] = cleaned
    return index


def _source_matches(source: str, allowed_sources: Sequence[str] | None) -> bool:
    if not allowed_sources:
        return True
    for s in allowed_sources:
        if source == s or source.startswith(s.rstrip("/") + "/"):
            return True
    return False


def load_eval_priors(
    registry_path: Path | None = None,
    tvtropes_desc_path: Path | None = None,
    *,
    sources: Sequence[str] | None = None,
    require_gloss: bool = False,
) -> list[PriorSeed]:
    """Load eval-allowed (`purpose.eval == True`) priors and attach TV Tropes descriptions."""
    reg_path = Path(registry_path) if registry_path is not None else DEFAULT_REGISTRY_PATH
    if tvtropes_desc_path is not None:
        tvt_path: Path | None = Path(tvtropes_desc_path)
    elif DEFAULT_TVTROPES_DESC_PATH.exists():
        tvt_path = DEFAULT_TVTROPES_DESC_PATH
    else:
        tvt_path = None

    tvt_index = _load_tvtropes_descriptions(tvt_path) if tvt_path is not None else {}

    priors: list[PriorSeed] = []
    seen_ids: set[str] = set()

    with reg_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_no} of registry {reg_path}: {exc}"
                ) from exc

            purpose = row.get("purpose")
            if not isinstance(purpose, dict) or purpose.get("eval") is not True:
                continue

            term_id = str(row.get("term_id") or "").strip()
            source = str(row.get("source") or "").strip()
            term = str(row.get("term") or "").strip()
            if not term_id or not term or term_id in seen_ids:
                continue
            if not _source_matches(source, sources):
                continue

            raw_gloss = " ".join(str(row.get("gloss") or "").split()).strip()
            if not raw_gloss and "tvtropes" in source.lower() and tvt_index:
                matched = tvt_index.get(normalize_prior_key(term, strip_namespace=True))
                if matched:
                    raw_gloss = matched

            if require_gloss and not raw_gloss:
                continue

            seen_ids.add(term_id)
            raw_path = row.get("path")
            path_list = [str(p) for p in raw_path] if isinstance(raw_path, list) else []
            priors.append(
                PriorSeed(
                    term_id=term_id,
                    source=source,
                    term=term,
                    raw_gloss=raw_gloss,
                    licence=str(row.get("licence") or ""),
                    path=path_list,
                )
            )

    return priors


def draw_distinct_priors(
    priors: Sequence[PriorSeed],
    *,
    count: int,
    seed_key: str,
    exclude_term_ids: set[str] | None = None,
) -> list[PriorSeed]:
    """Deterministically draw `count` distinct priors for one candidate."""
    if count < 1:
        raise ValueError("count must be >= 1")
    excluded = exclude_term_ids or set()
    eligible = [p for p in priors if p.term_id not in excluded]
    if len(eligible) < count:
        eligible = list(priors)
    if len(eligible) < count:
        raise ValueError(
            f"Need at least {count} priors, found {len(priors)}"
        )

    rng = Random(seed_key)
    indices = list(range(len(eligible)))
    rng.shuffle(indices)

    chosen: list[PriorSeed] = []
    used_terms: set[str] = set()
    for idx in indices:
        cand = eligible[idx]
        nk = normalize_prior_key(cand.term, strip_namespace=True)
        if nk in used_terms:
            continue
        chosen.append(cand)
        used_terms.add(nk)
        if len(chosen) == count:
            break
    if len(chosen) < count:
        for idx in indices:
            cand = eligible[idx]
            if cand.term_id not in {c.term_id for c in chosen}:
                chosen.append(cand)
                if len(chosen) == count:
                    break
    return chosen


def draw_prior_sets(
    prompts: Sequence[IdeationPrompt],
    priors: Sequence[PriorSeed],
    *,
    priors_per_sample: int = 2,
    samples_per_prompt: int = 1,
    seed: int = 42,
) -> dict[tuple[str, int], list[PriorSeed]]:
    """Deterministically draw fixed prior sets per `(prompt_id, sample_idx)`."""
    if priors_per_sample < 1:
        raise ValueError("priors_per_sample must be >= 1")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    if len(priors) < priors_per_sample:
        raise ValueError(
            f"Need at least {priors_per_sample} priors to draw per sample, found {len(priors)}"
        )

    draws: dict[tuple[str, int], list[PriorSeed]] = {}
    for prompt in prompts:
        for s_idx in range(samples_per_prompt):
            draws[(prompt.prompt_id, s_idx)] = draw_distinct_priors(
                priors, count=priors_per_sample, seed_key=f"draw:{seed}:{prompt.prompt_id}:{s_idx}",
            )
    return draws


def draw_decoy_prior(
    supplied: Sequence[PriorSeed],
    priors: Sequence[PriorSeed],
    *,
    seed_key: str,
) -> PriorSeed:
    """Deterministically pick 1 random decoy prior not in `supplied`."""
    supplied_ids = {p.term_id for p in supplied}
    supplied_terms = {normalize_prior_key(p.term, strip_namespace=True) for p in supplied}
    eligible = [
        p
        for p in priors
        if p.term_id not in supplied_ids and normalize_prior_key(p.term, strip_namespace=True) not in supplied_terms
    ]
    if not eligible:
        raise ValueError("No eligible decoy prior available outside the supplied priors")
    rng = Random(f"decoy:{seed_key}")
    return eligible[rng.randrange(len(eligible))]


def _build_prior_render_messages(prior: PriorSeed, form: str) -> list[dict[str, str]]:
    """Build LLM messages to render a prior into mechanism_gloss, concrete_example, or causal_question."""
    path_hint = f"\nTaxonomy path: {' > '.join(prior.path)}" if prior.path else ""
    gloss_hint = f"\nReference description: {prior.raw_gloss}" if prior.raw_gloss else ""
    base_card = f"Concept: {prior.term}\nSource: {prior.source}{path_hint}{gloss_hint}"

    if form == "mechanism_gloss":
        system = (
            "You are a concise literary craft analyst. Explain the core dramatic or "
            "structural mechanism of a story concept in one plain sentence—what it does "
            "to characters, motives, or events—without preamble or lists."
        )
        user = f"{base_card}\n\nWrite one clear sentence defining the mechanism of this concept."
    elif form == "concrete_example":
        system = (
            "You are a fiction craft coach turning an abstract concept into a concrete "
            "behavioral or environmental manifestation. Show how the concept looks in "
            "observable human action, objects, or physical surroundings in a grounded "
            "moment—without lecturing or naming the abstract term."
        )
        user = (
            f"{base_card}\n\n"
            "Write a brief concrete manifestation showing this concept through specific "
            "observable behavior or environment."
        )
    elif form == "causal_question":
        system = (
            "You are a fiction story-engine designer turning a concept into a provocative "
            "causal constraint or dilemma question (e.g. 'What goes wrong when...' or "
            "'What impossible choice is forced when...'). Output only the question, "
            "without preamble."
        )
        user = (
            f"{base_card}\n\n"
            "Turn this concept into a sharp causal question that forces a concrete "
            "complication or choice."
        )
    else:
        raise ValueError(f"Unsupported LLM render form: {form!r}")

    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def render_prior_form(
    prior: PriorSeed,
    form: str,
    *,
    client: IdeationClient | None = None,
    cache: dict[tuple[str, str, int, str], dict[str, Any]] | None = None,
    cache_path: Path | None = None,
) -> RenderedPrior:
    """Render one PriorSeed into one of PRIOR_FORMS with resumable caching for LLM forms."""
    if form not in PRIOR_FORMS:
        raise ValueError(f"Unknown prior form {form!r}; expected one of {PRIOR_FORMS}")

    if form == "bare_label":
        return RenderedPrior(
            term_id=prior.term_id,
            source=prior.source,
            licence=prior.licence,
            raw_term=prior.term,
            form=form,
            rendered_form=prior.term,
            used_llm=False,
        )

    if form == "mechanism_gloss" and prior.raw_gloss.strip():
        return RenderedPrior(
            term_id=prior.term_id,
            source=prior.source,
            licence=prior.licence,
            raw_term=prior.term,
            form=form,
            rendered_form=f"{prior.term}: {prior.raw_gloss.strip()}",
            used_llm=False,
        )

    if client is None:
        raise ValueError(
            f"An IdeationClient is required to render prior {prior.term_id!r} as {form!r}"
        )

    messages = _build_prior_render_messages(prior, form)
    cfg_hash = compute_config_hash(
        {
            "stage": "prior_render",
            "form": form,
            "client": client.fingerprint(),
            "messages": messages,
        }
    )
    key = checkpoint_key(prior.term_id, form, 0, cfg_hash)

    if cache is not None and key in cache:
        row = cache[key]
        return RenderedPrior(
            term_id=prior.term_id,
            source=prior.source,
            licence=prior.licence,
            raw_term=prior.term,
            form=form,
            rendered_form=str(row["rendered_form"]),
            used_llm=True,
            prompt_tokens=int(row.get("prompt_tokens", 0)),
            completion_tokens=int(row.get("completion_tokens", 0)),
            latency_s=float(row.get("latency_s", 0.0)),
            thinking_chars=int(row.get("thinking_chars", 0)),
        )

    resp = client.complete_text(messages, task_tag=f"prior_render:{form}:{prior.term_id}")
    body = " ".join(resp.text.split()).strip()
    rendered_text = f"{prior.term}: {body}" if form == "mechanism_gloss" else body

    row = {
        "id": prior.term_id,
        "term_id": prior.term_id,
        "source": prior.source,
        "licence": prior.licence,
        "raw_term": prior.term,
        "arm": form,
        "sample_idx": 0,
        "config_hash": cfg_hash,
        "rendered_form": rendered_text,
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "latency_s": resp.latency_s,
        "thinking_chars": resp.thinking_chars,
    }
    if cache_path is not None:
        append_jsonl_checkpoint(cache_path, row)
    if cache is not None:
        cache[key] = row

    return RenderedPrior(
        term_id=prior.term_id,
        source=prior.source,
        licence=prior.licence,
        raw_term=prior.term,
        form=form,
        rendered_form=rendered_text,
        used_llm=True,
        prompt_tokens=resp.prompt_tokens,
        completion_tokens=resp.completion_tokens,
        latency_s=resp.latency_s,
        thinking_chars=resp.thinking_chars,
    )


def build_prior_premise_messages(
    prompt: IdeationPrompt,
    rendered_priors: Sequence[RenderedPrior],
    form: str,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build ideator messages conditioned on rendered prior(s) with zero explicit word limits."""
    if form not in PRIOR_FORMS:
        raise ValueError(f"Unknown prior form {form!r}; expected one of {PRIOR_FORMS}")
    if not rendered_priors:
        raise ValueError("build_prior_premise_messages requires at least one rendered prior")

    constraints_block = "\n".join(f"- {c}" for c in prompt.constraints)
    priors_block = "\n".join(f"- {rp.rendered_form}" for rp in rendered_priors)

    form_instructions = {
        "bare_label": (
            "Weave the structural pressure of the creative seed concept(s) below into the "
            "plot's concrete events and character choices rather than merely name-dropping them."
        ),
        "mechanism_gloss": (
            "Let the dramatic mechanism(s) below actively drive the turning point and character "
            "choices inside the author's world and constraints."
        ),
        "concrete_example": (
            "Translate the concrete behavioral or environmental pattern(s) below into the "
            "story's own setting and causal turning point without copying them verbatim."
        ),
        "causal_question": (
            "Build the premise's central complication around answering the causal pressure "
            "question(s) below within the author's seed and constraints."
        ),
    }

    system = (
        "You are a fiction development partner brainstorming grounded, original story premises. "
        "Respect every author constraint and deliver one concrete premise directly, "
        "without headings, bullet lists, or meta-commentary."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Author constraints:\n{constraints_block}\n\n"
        f"Creative prior spark(s):\n{priors_block}\n\n"
        f"{form_instructions[form]}\n"
        "Pitch one complete, concrete story premise with a specific protagonist, "
        "grounded human motives, and a clear dramatic turning point."
    )
    meta = {
        "form": form,
        "priors": [rp.to_trace_dict() for rp in rendered_priors],
    }
    return [{"role": "system", "content": system}, {"role": "user", "content": user}], meta


def _build_enactment_messages(
    prompt: IdeationPrompt,
    premise_text: str,
    labeled_items: list[tuple[str, PriorSeed]],
) -> list[dict[str, str]]:
    """Fresh-context blind plot-enactment annotator prompt (supplied priors + 1 decoy, shuffled)."""
    items_block = []
    for label, seed in labeled_items:
        desc = f"{seed.term}: {seed.raw_gloss}" if seed.raw_gloss else seed.term
        items_block.append(f"[{label}] {desc}")
    items_str = "\n".join(items_block)
    schema = json.dumps({
        "verdicts": {label: "enacted_in_plot | mention_only | absent" for label, _ in labeled_items},
        "rationale": "brief explanation",
    })

    system = (
        "You are a strict blind story-structure analyst. You are given a story premise and a "
        "shuffled list of candidate narrative concepts. Some of these concepts may have inspired "
        "the premise and some may be unrelated decoys—you do not know which is which.\n\n"
        "For EACH concept independently, assign exactly one label:\n"
        "- enacted_in_plot: The concept genuinely drives a concrete event, obstacle, character "
        "decision, or causal turning point in the premise.\n"
        "- mention_only: The concept is merely named, echoed in surface flavor, or alluded to "
        "without driving the causal plot.\n"
        "- absent: The concept does not meaningfully appear in the premise.\n\n"
        "Be conservative: do not mark a concept as enacted_in_plot unless the premise's actual "
        "plot causality enacts it. Respond with a single JSON object only."
    )
    user = (
        f"Story seed:\n{prompt.seed_text}\n\n"
        f"Candidate premise:\n{premise_text}\n\n"
        f"Concepts to classify:\n{items_str}\n\n"
        f"Return JSON with these exact keys, choosing one verdict per concept: {schema}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _parse_enactment_verdicts(
    parsed: dict[str, Any],
    expected_labels: Sequence[str],
) -> tuple[dict[str, str], str]:
    raw_verdicts = parsed.get("verdicts")
    if not isinstance(raw_verdicts, dict):
        raise ValueError(f"Invalid enactment response missing 'verdicts' dict: {parsed}")
    if set(raw_verdicts) != set(expected_labels):
        raise ValueError(f"Expected enactment verdicts for {expected_labels}, got {raw_verdicts}")
    for label, value in raw_verdicts.items():
        if not isinstance(value, str) or value not in ENACTMENT_LABELS:
            raise ValueError(f"Invalid enactment label for {label!r}: {value!r}")
    return raw_verdicts, str(parsed.get("rationale") or "").strip()


def _aggregate_enactment(rows: list[dict[str, Any]]) -> dict[str, Any]:
    true_total = 0
    true_enacted = 0
    true_mention = 0
    true_absent = 0

    decoy_total = 0
    decoy_enacted = 0
    decoy_mention = 0
    decoy_absent = 0

    for row in rows:
        for item in row.get("items") or []:
            verdict = str(item.get("verdict") or "")
            is_decoy = bool(item.get("is_decoy"))
            if is_decoy:
                decoy_total += 1
                if verdict == "enacted_in_plot":
                    decoy_enacted += 1
                elif verdict == "mention_only":
                    decoy_mention += 1
                elif verdict == "absent":
                    decoy_absent += 1
            else:
                true_total += 1
                if verdict == "enacted_in_plot":
                    true_enacted += 1
                elif verdict == "mention_only":
                    true_mention += 1
                elif verdict == "absent":
                    true_absent += 1

    def _rate(num: int, den: int) -> float:
        return (num / den) if den > 0 else 0.0

    true_enacted_rate = _rate(true_enacted, true_total)
    decoy_fp_rate = _rate(decoy_enacted, decoy_total)
    return {
        "n_premises_scored": len(rows),
        "n_true_priors": true_total,
        "true_enacted_rate": true_enacted_rate,
        "true_mention_only_rate": _rate(true_mention, true_total),
        "true_absent_rate": _rate(true_absent, true_total),
        "n_decoy_priors": decoy_total,
        "decoy_false_positive_rate": decoy_fp_rate,
        "decoy_mention_only_rate": _rate(decoy_mention, decoy_total),
        "decoy_any_hit_rate": _rate(decoy_enacted + decoy_mention, decoy_total),
        "decoy_absent_rate": _rate(decoy_absent, decoy_total),
        "enactment_lift_over_decoy": true_enacted_rate - decoy_fp_rate,
        "usage": _aggregate_usage(rows),
    }


def run_prior_ablation(
    prompts: list[IdeationPrompt],
    priors: list[PriorSeed],
    *,
    generator_client: IdeationClient,
    annotator_client: IdeationClient | None = None,
    forms: Sequence[str] = PRIOR_FORMS,
    samples_per_prompt: int = 4,
    priors_per_sample: int = 2,
    seed: int = 42,
    out_dir: Path,
    use_tfidf_fallback: bool = False,
    skip_sui_generis: bool = False,
    skip_guardrails: bool = False,
    skip_enactment: bool = False,
) -> dict[str, Any]:
    """Run 4-form prior representation ablation with diversity, guardrails, and blind enactment."""
    if not prompts or not forms:
        raise ValueError("Prior ablation requires prompts and forms")
    if samples_per_prompt < 1:
        raise ValueError("samples_per_prompt must be >= 1")
    if len(set(forms)) != len(forms):
        raise ValueError("Prior forms must be distinct")
    for form in forms:
        if form not in PRIOR_FORMS:
            raise ValueError(f"Unknown prior form {form!r}; expected one of {PRIOR_FORMS}")

    validate_benchmarks(prompts, [], strict_counts=False)
    scorer_client = annotator_client or generator_client
    out_dir.mkdir(parents=True, exist_ok=True)

    # Fixed seeded draws shared across all forms so the ablation is strictly matched.
    prior_draws = draw_prior_sets(
        prompts,
        priors,
        priors_per_sample=priors_per_sample,
        samples_per_prompt=samples_per_prompt,
        seed=seed,
    )

    render_ckpt_path = out_dir / "prior_renders.jsonl"
    gen_ckpt_path = out_dir / "prior_ablation_generations.jsonl"
    sg_ckpt_path = out_dir / "prior_ablation_sui_generis.jsonl"
    gr_ckpt_path = out_dir / "prior_ablation_guardrails.jsonl"
    en_ckpt_path = out_dir / "prior_ablation_enactment.jsonl"

    render_cache = load_jsonl_checkpoint(render_ckpt_path)
    gen_cache = load_jsonl_checkpoint(gen_ckpt_path)
    sg_cache = load_jsonl_checkpoint(sg_ckpt_path)
    gr_cache = load_jsonl_checkpoint(gr_ckpt_path)
    en_cache = load_jsonl_checkpoint(en_ckpt_path)

    gen_fp = generator_client.fingerprint()
    ann_fp = scorer_client.fingerprint()

    form_reports: dict[str, Any] = {}

    for form in forms:
        candidates: list[PremiseCandidate] = []
        by_prompt: dict[str, list[PremiseCandidate]] = defaultdict(list)
        render_usage: dict[str, dict[str, Any]] = {}

        # 1. Render priors + generate premises (resumable)
        for prompt in prompts:
            for s_idx in range(samples_per_prompt):
                drawn_seeds = prior_draws[(prompt.prompt_id, s_idx)]
                rendered_list: list[RenderedPrior] = []
                for p_seed in drawn_seeds:
                    rp = render_prior_form(
                        p_seed,
                        form,
                        client=generator_client,
                        cache=render_cache,
                        cache_path=render_ckpt_path,
                    )
                    rendered_list.append(rp)
                    if rp.used_llm:
                        render_usage[rp.term_id] = rp.usage()

                messages, meta = build_prior_premise_messages(prompt, rendered_list, form)
                gen_cfg_hash = compute_config_hash(
                    {
                        "stage": "prior_ablation_gen",
                        "form": form,
                        "generator": gen_fp,
                        "metadata": meta,
                        "messages": messages,
                    }
                )
                key = checkpoint_key(prompt.prompt_id, form, s_idx, gen_cfg_hash)
                if key in gen_cache:
                    cand = PremiseCandidate.from_checkpoint_row(gen_cache[key])
                else:
                    resp = generator_client.complete_text(
                        messages,
                        task_tag=f"prior:{form}:{prompt.prompt_id}:s{s_idx}",
                    )
                    cand = PremiseCandidate(
                        prompt_id=prompt.prompt_id,
                        arm=form,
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

        # 2. CPU diversity & anti-slop diagnostics
        texts = [c.premise_text for c in candidates]
        prompt_ids = [c.prompt_id for c in candidates]
        story_records = [
            StoryRecord(
                pair_key=f"{c.prompt_id}::{form}::s{c.sample_idx}",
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

        # 3. Sui Generis plot-uniqueness scorer
        sg_rows: list[dict[str, Any]] = []
        sg_summary: dict[str, Any] | None = None
        if not skip_sui_generis and samples_per_prompt >= 2:
            per_prompt_sg: dict[str, dict[str, Any]] = {}
            for prompt in prompts:
                pool = by_prompt[prompt.prompt_id]
                pool_texts = [c.premise_text for c in pool]
                prompt_echoes = 0
                for s_idx in range(len(pool)):
                    messages = _build_sui_generis_messages(prompt, s_idx, pool_texts)
                    sg_cfg_hash = compute_config_hash(
                        {
                            "stage": "prior_ablation_sui_generis",
                            "form": form,
                            "annotator": ann_fp,
                            "messages": messages,
                        }
                    )
                    key = checkpoint_key(prompt.prompt_id, form, s_idx, sg_cfg_hash)
                    if key in sg_cache:
                        row = sg_cache[key]
                    else:
                        resp = scorer_client.complete_json(
                            messages,
                            task_tag=f"prior_sg:{form}:{prompt.prompt_id}:s{s_idx}",
                        )
                        parsed = resp.parsed_json or {}
                        echoed = parsed.get("echoed")
                        echoed_by = parsed.get("echoed_by")
                        if (
                            not isinstance(echoed, bool)
                            or not isinstance(echoed_by, list)
                            or echoed != bool(echoed_by)
                            or any(
                                type(i) is not int or not 0 <= i < len(pool) or i == s_idx
                                for i in echoed_by
                            )
                        ):
                            raise ValueError(
                                f"Invalid echo verdict for {prompt.prompt_id}/{form}/{s_idx}: {parsed}"
                            )
                        row = {
                            "id": prompt.prompt_id,
                            "prompt_id": prompt.prompt_id,
                            "arm": form,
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

        # 4. 4 Phase-1 Guardrails (never collapsed)
        gr_rows: list[dict[str, Any]] = []
        gr_summary: dict[str, Any] | None = None
        if not skip_guardrails:
            for prompt in prompts:
                for cand in by_prompt[prompt.prompt_id]:
                    messages = _build_guardrail_messages(prompt, cand.premise_text)
                    gr_cfg_hash = compute_config_hash(
                        {
                            "stage": "prior_ablation_guardrails",
                            "form": form,
                            "annotator": ann_fp,
                            "messages": messages,
                        }
                    )
                    key = checkpoint_key(cand.prompt_id, form, cand.sample_idx, gr_cfg_hash)
                    if key in gr_cache:
                        row = gr_cache[key]
                    else:
                        resp = scorer_client.complete_json(
                            messages,
                            task_tag=f"prior_gr:{form}:{cand.prompt_id}:s{cand.sample_idx}",
                        )
                        parsed = resp.parsed_json or {}
                        scores = {
                            gkey: _coerce_score_012(parsed.get(gkey), gkey)
                            for gkey in GUARDRAIL_KEYS
                        }
                        row = {
                            "id": cand.prompt_id,
                            "prompt_id": cand.prompt_id,
                            "arm": form,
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

        # 5. Blind plot-enactment scorer (supplied priors + 1 random decoy, shuffled)
        en_rows: list[dict[str, Any]] = []
        en_summary: dict[str, Any] | None = None
        if not skip_enactment:
            for prompt in prompts:
                for cand in by_prompt[prompt.prompt_id]:
                    supplied_seeds = prior_draws[(cand.prompt_id, cand.sample_idx)]
                    decoy_seed = draw_decoy_prior(
                        supplied_seeds,
                        priors,
                        seed_key=f"{seed}:{form}:{cand.prompt_id}:{cand.sample_idx}",
                    )
                    combined: list[tuple[PriorSeed, bool]] = [
                        (s, False) for s in supplied_seeds
                    ] + [(decoy_seed, True)]
                    Random(
                        f"enact_shuffle:{seed}:{form}:{cand.prompt_id}:{cand.sample_idx}"
                    ).shuffle(combined)

                    labeled_items = [
                        (f"P{i + 1}", p_seed) for i, (p_seed, _) in enumerate(combined)
                    ]
                    expected_labels = [lbl for lbl, _ in labeled_items]
                    messages = _build_enactment_messages(prompt, cand.premise_text, labeled_items)
                    item_map = [
                        {
                            "label": f"P{i + 1}",
                            "term_id": p_seed.term_id,
                            "raw_term": p_seed.term,
                            "source": p_seed.source,
                            "is_decoy": is_decoy,
                        }
                        for i, (p_seed, is_decoy) in enumerate(combined)
                    ]
                    en_cfg_hash = compute_config_hash(
                        {
                            "stage": "prior_ablation_enactment",
                            "form": form,
                            "annotator": ann_fp,
                            "messages": messages,
                            "item_map": item_map,
                        }
                    )
                    key = checkpoint_key(cand.prompt_id, form, cand.sample_idx, en_cfg_hash)
                    if key in en_cache:
                        row = en_cache[key]
                    else:
                        resp = scorer_client.complete_json(
                            messages,
                            task_tag=f"prior_en:{form}:{cand.prompt_id}:s{cand.sample_idx}",
                        )
                        verdicts, rationale = _parse_enactment_verdicts(
                            resp.parsed_json or {},
                            expected_labels,
                        )
                        scored_items = [
                            {**meta_item, "verdict": verdicts[meta_item["label"]]}
                            for meta_item in item_map
                        ]
                        row = {
                            "id": cand.prompt_id,
                            "prompt_id": cand.prompt_id,
                            "arm": form,
                            "sample_idx": cand.sample_idx,
                            "config_hash": en_cfg_hash,
                            "items": scored_items,
                            "rationale": rationale,
                            "prompt_tokens": resp.prompt_tokens,
                            "completion_tokens": resp.completion_tokens,
                            "latency_s": resp.latency_s,
                            "thinking_chars": resp.thinking_chars,
                        }
                        append_jsonl_checkpoint(en_ckpt_path, row)
                        en_cache[key] = row
                    en_rows.append(row)

            en_summary = _aggregate_enactment(en_rows)

        # Collect concrete verbatim examples (up to 3)
        en_by_key = {(r["prompt_id"], int(r["sample_idx"])): r for r in en_rows}
        gr_by_key = {(r["prompt_id"], int(r["sample_idx"])): r for r in gr_rows}
        examples: list[dict[str, Any]] = []
        for cand in candidates[:3]:
            ex: dict[str, Any] = {
                "prompt_id": cand.prompt_id,
                "sample_idx": cand.sample_idx,
                "priors": list(cand.raw_meta.get("priors") or []),
                "premise_text": cand.premise_text,
                "completion_tokens": cand.completion_tokens,
            }
            if (cand.prompt_id, cand.sample_idx) in en_by_key:
                enr = en_by_key[(cand.prompt_id, cand.sample_idx)]
                ex["enactment"] = {
                    "items": enr.get("items") or [],
                    "rationale": str(enr.get("rationale", "")),
                }
            if (cand.prompt_id, cand.sample_idx) in gr_by_key:
                grr = gr_by_key[(cand.prompt_id, cand.sample_idx)]
                ex["guardrails"] = {
                    **{k: int(grr[k]) for k in GUARDRAIL_KEYS},
                    "rationale": str(grr.get("rationale", "")),
                }
            examples.append(ex)

        form_reports[form] = {
            "n_prompts": len(prompts),
            "samples_per_prompt": samples_per_prompt,
            "priors_per_sample": priors_per_sample,
            "n_candidates": len(candidates),
            "embedding_backend": embedding_backend,
            "render_usage": _aggregate_usage(list(render_usage.values())),
            "generation_usage": _aggregate_usage([c.to_checkpoint_row() for c in candidates]),
            "diversity_scr_vendi": scr_metrics,
            "elias": elias_metrics,
            "aistoryhub_cliches": aistoryhub_metrics,
            "surface_craft": surface_metrics,
            "sui_generis": sg_summary,
            "guardrails": gr_summary,
            "blind_enactment": en_summary,
            "examples": examples,
        }

    return {
        "eval": "ideation_prior_ablation",
        "generator": gen_fp,
        "annotator": ann_fp,
        "n_prompts": len(prompts),
        "samples_per_prompt": samples_per_prompt,
        "priors_per_sample": priors_per_sample,
        "seed": seed,
        "n_prior_pool": len(priors),
        "forms": list(forms),
        "results": form_reports,
    }
