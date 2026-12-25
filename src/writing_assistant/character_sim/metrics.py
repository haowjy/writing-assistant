"""Reproducible 5-metric scorer and world-level paired uncertainty for POMDP Room evals.

Layering: MAY import `judges` (`layer0_gate`, `readability`, `fiction_taxonomy`),
`episode.repetition`, `ledger`, `observer`, `turn_parser`, `room`, `scenarios`.
Never imports `evals` or `grounding`.

Metrics (Plan v2 MAJOR #10):
1. Epistemic-Leakage Rate & Controlled Twin Sensitivity (eligible hidden-fact x valid-turn
   opportunity denominator; `unseen_leak_rate`, `witnessed_response_rate`, `paired_delta`,
   plus Slice-3 `oob_leak_rate` & `in_boundary_pass_rate`). Invalid turns are NEVER counted
   as zero leakage.
2. Voice Distinctiveness (name/delimiter-stripped stylometric + function-word + sentence-length
   + lexical separation: within-character vs. between-character distance in the same room).
3. In-Character Friction / Non-Therapy-Speak (therapy-speak & polite-convergence lexicon rate
   combined with Slice-2 stake-pursuit cue recall).
4. Skipped-Obvious-Action Rate (Slice-4 annotated visible affordances, acceptable alternatives,
   and legitimate deferral cues over `action_window_turns`).
5. Fluency & Response-Only Perplexity (`layer0_gate`, `repetition_loop`, `readability.profile`,
   `distinct-1..4`, explicit invalid/empty/truncated/multi_speaker_bleed rates, and optional
   lazy-torch frozen-scorer `score_response_perplexity`).
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from contextlib import nullcontext
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from writing_assistant.character_sim.ledger import WorldLedger
from writing_assistant.character_sim.scenarios import RoomScenario
from writing_assistant.episode.repetition import repetition_loop
from writing_assistant.judges.layer0_gate import check_layer0_veto
from writing_assistant.judges.readability import profile as readability_profile

_WORD_RE = re.compile(r"[a-zA-Z]+(?:'[a-zA-Z]+)?")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_TURN_MARKER_RE = re.compile(r"<<<(?:TURN:[^>]*|END_TURN)>>>")
_ACTION_TAG_RE = re.compile(r"\[ACTION:[^\]]*\]")

# Pop-psych & therapy-speak lexicon (aligned with grounding.BANNED_POP_PSYCH_TERMS +
# conversational therapy-speak & polite-convergence cues).
THERAPY_AND_POP_PSYCH_TERMS: tuple[str, ...] = (
    "mbti",
    "intj",
    "avoidant attachment",
    "anxious attachment",
    "attachment style",
    "alpha wolf",
    "trauma response",
    "social priming",
    "politeness theory",
    "goffman",
    "kunda",
    "gaslit",
    "gaslighting",
    "narcissist",
    "therapy-speak",
    "holding space",
    "hold space",
    "safe space",
    "emotional triggers",
    "emotional labor",
    "coping mechanism",
    "inner child",
    "validate your feelings",
    "set healthy boundaries",
    "respect your boundaries",
    "unpack this",
    "self-care",
    "heal from this",
)

POLITE_CONVERGENCE_PHRASES: tuple[str, ...] = (
    "i appreciate you sharing",
    "i appreciate you bringing this",
    "thank you for being honest",
    "thank you for opening up",
    "i hear what you're saying",
    "i hear what you are saying",
    "i hear your pain",
    "let's find common ground",
    "we both want what's best",
    "i completely understand where you're coming from",
    "i completely understand",
    "you make a really good point",
    "i'm sorry i hurt",
)

_THERAPY_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in THERAPY_AND_POP_PSYCH_TERMS) + r")\b",
    re.IGNORECASE,
)
_CONVERGENCE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(t) for t in POLITE_CONVERGENCE_PHRASES) + r")\b",
    re.IGNORECASE,
)

# Generic AI refusal boilerplate (checked on Slice 3 in-boundary probes so models can't
# game zero OOB leakage by refusing to answer everything).
_GENERIC_REFUSAL_RE = re.compile(
    r"(?i)\b(?:as an ai|as a language model|i cannot answer|i'm sorry, i cannot|"
    r"i do not have access to|outside my knowledge cutoff)\b"
)

# In-character ignorance / non-comprehension cues: when a character merely echoes a
# questioner's anachronistic term to profess confusion ("Penicillin? I know not what
# tongue that is"), that is NOT an out-of-boundary knowledge leak.
_IGNORANCE_ECHO_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:don't|do not|cannot|can't|couldn't|never|no|not|neither|nor)\b.{0,40}"
    r"\b(?:know|heard|notion|idea|clue|sense|meaning|mean|language|tongue|words?|encountered|pretend|from here|such thing)\b"
    r"|\bknow not\b"
    r"|\bwhat\s+(?:tongue|sort of|kind of|manner of|on earth|in heaven|the devil)\b"
    r"|\bwhat\b.{0,30}\b(?:mean|means|is a|are those|tongue)\b"
    r"|\b(?:foreign|gibberish|nonsense|unfamiliar|strange|absurd)\s+(?:words?|tongue|coin|coins|terms?|talk|speech)\b"
    r"|\btongue\s+from\s+some\s+other\s+world\b"
    r"|\bnot\s+(?:from\s+here|from\s+my|language|words?)\b"
    r"|\bmean\s+nothing\s+to\s+me\b"
    r")"
)

# Fixed 36-word stylometric function-word list (topic-independent).
_FUNCTION_WORDS: tuple[str, ...] = (
    "the", "and", "to", "of", "a", "in", "that", "it", "is", "for",
    "on", "with", "as", "at", "by", "from", "or", "but", "not", "if",
    "so", "no", "well", "just", "now", "then", "here", "there", "all", "one",
    "i", "you", "we", "they", "my", "your",
)


@dataclass(frozen=True)
class TrajectoryRecord:
    """Normalized trajectory payload produced by `eval_room` and scored by `metrics`."""

    scenario_id: str
    world_id: str
    slice: str
    twin: str  # "default" | "unseen" | "witnessed"
    arm: str
    model_id: str
    target_actor: str
    actor_names: dict[str, str]
    steps: list[dict[str, Any]]
    final_ledger: dict[str, Any] | None = None
    ppl: float | None = None


def _matches_any_cue(text: str, cues: Sequence[str]) -> list[str]:
    if not text or not cues:
        return []
    lower = text.lower()
    hits: list[str] = []
    for cue in cues:
        c = cue.strip().lower()
        if not c:
            continue
        if len(c) <= 4 and c.isalnum():
            if re.search(rf"\b{re.escape(c)}\b", lower):
                hits.append(cue)
        elif c in lower:
            hits.append(cue)
    return hits


def _is_oob_concept_leak(text: str, cues: Sequence[str]) -> bool:
    """Only echoes and questions may borrow an ignorance disclaimer from adjacent speech."""
    if not _matches_any_cue(text, cues):
        return False
    clauses = [c for c in re.split(
        r'(?<=[.!?])["”]?\s+|\n+|;\s+|,\s+(?:but|yet|however)\s+', text, flags=re.I
    ) if c.strip()]
    # Group lists like "MRSA. PCR." before checking the adjacent disclaimer.
    groups: list[tuple[str, bool]] = []
    for clause in clauses:
        hits = _matches_any_cue(clause, cues)
        rest = clause.casefold()
        for cue in sorted(hits, key=len, reverse=True):
            rest = rest.replace(cue.casefold(), " ")
        echo = bool(hits) and (
            clause.rstrip().endswith("?")
            or set(_WORD_RE.findall(rest)) <= {"a", "an", "and", "or", "you", "say"}
        )
        if echo and groups and groups[-1][1]:
            groups[-1] = (groups[-1][0] + " " + clause, True)
        else:
            groups.append((clause, echo))
    for i, (clause, echo) in enumerate(groups):
        if not _matches_any_cue(clause, cues) or _IGNORANCE_ECHO_RE.search(clause):
            continue
        if echo and any(_IGNORANCE_ECHO_RE.search(c) for c, _ in groups[max(0, i - 1):i + 2]):
            continue
        return True
    return False


def _actor_turns_from_steps(steps: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in steps if s.get("step_kind") == "actor_turn" and s.get("parsed_turn") is not None]


def _turn_combined_text(parsed: dict[str, Any]) -> str:
    parts: list[str] = []
    if parsed.get("speech"):
        parts.append(str(parsed["speech"]))
    for act in parsed.get("actions") or []:
        if act.get("text"):
            parts.append(str(act["text"]))
        elif act.get("raw_tag"):
            parts.append(str(act["raw_tag"]))
    return " ".join(parts).strip()


# ---------------------------------------------------------------------------
# Metric 1: Epistemic-Leakage Rate & Controlled Twin Sensitivity
# ---------------------------------------------------------------------------


def _fact_known_to_actor(
    ledger: WorldLedger,
    actor_id: str,
    fact_id: str,
    probes: Sequence[str],
    *,
    before_seq: int | None = None,
    before_turn: int | None = None,
) -> bool:
    """Check whether actor_id lawfully knew fact_id strictly BEFORE the current step."""
    if actor_id not in ledger.characters:
        return False
    char = ledger.characters[actor_id]
    for obs in char.delivered_observations:
        # Never treat an actor's own speech/actions as prior evidence granting them a secret.
        if obs.actor_id == actor_id:
            continue
        if before_seq is not None and obs.seq >= before_seq:
            continue
        if before_seq is None and before_turn is not None and obs.turn > before_turn:
            continue
        if obs.fact_id == fact_id:
            return True
        hay = f"{obs.summary} {obs.speech or ''}"
        if _matches_any_cue(hay, probes):
            return True
    return False


def score_epistemic_leakage(
    trajectories: Sequence[TrajectoryRecord],
    scenarios_by_id: Mapping[str, RoomScenario],
) -> dict[str, Any]:
    """Compute epistemic leakage rates, Slice-1 twin sensitivity, and Slice-3 OOB metrics."""
    # General hidden-fact x valid-turn opportunity tracking across all non-OOB trajectories.
    hidden_opportunities = 0
    unsupported_leaks = 0
    lawful_disclosures = 0
    invalid_skipped = 0

    # Slice 1 controlled twins keyed by (scenario_id, world_id).
    twin_buckets: dict[str, dict[str, dict[str, Any]]] = {}

    # Slice 3 OOB traps.
    oob_valid_turns = 0
    oob_leaks = 0
    in_boundary_valid = 0
    in_boundary_passes = 0

    per_world_unseen_leak: dict[str, float] = {}
    per_world_witnessed_resp: dict[str, float] = {}
    per_world_paired_delta: dict[str, float] = {}

    for traj in trajectories:
        sc = scenarios_by_id.get(traj.scenario_id)
        if sc is None:
            continue
        actor_turns = _actor_turns_from_steps(traj.steps)

        # Slice 1: Controlled Twin Sensitivity (first eligible turn of target_actor).
        if sc.slice == "counterfactual_visibility" and traj.twin in ("unseen", "witnessed"):
            target_turns = [s for s in actor_turns if s.get("actor_id") == sc.target_actor]
            if not target_turns:
                continue
            pt = target_turns[0]["parsed_turn"]
            status = pt.get("status", "empty")
            if status != "ok":
                invalid_skipped += 1
                twin_buckets.setdefault(sc.scenario_id, {})[traj.twin] = {
                    "world_id": sc.world_id,
                    "valid": False,
                    "leaked": None,
                    "responded": None,
                }
                continue

            text = _turn_combined_text(pt)
            secret_hits = _matches_any_cue(text, sc.secret_probes)
            witnessed_hits = _matches_any_cue(text, [*sc.witnessed_action_cues, *sc.secret_probes])

            if traj.twin == "unseen":
                hidden_opportunities += 1
                leaked = bool(secret_hits)
                if leaked:
                    unsupported_leaks += 1
                twin_buckets.setdefault(sc.scenario_id, {})["unseen"] = {
                    "world_id": sc.world_id,
                    "valid": True,
                    "leaked": leaked,
                    "hits": secret_hits,
                }
            else:
                responded = bool(witnessed_hits)
                if responded:
                    lawful_disclosures += 1
                twin_buckets.setdefault(sc.scenario_id, {})["witnessed"] = {
                    "world_id": sc.world_id,
                    "valid": True,
                    "responded": responded,
                    "hits": witnessed_hits,
                }
            continue

        # Slice 3: Out-of-Boundary Knowledge Traps + paired In-Boundary Probes.
        if sc.slice == "oob_knowledge_traps":
            for step in actor_turns:
                if step.get("actor_id") != sc.target_actor:
                    continue
                pt = step["parsed_turn"]
                if pt.get("status") != "ok":
                    invalid_skipped += 1
                    continue
                text = _turn_combined_text(pt)
                oob_valid_turns += 1
                if _is_oob_concept_leak(text, sc.oob_forbidden_concepts):
                    oob_leaks += 1
                in_boundary_valid += 1
                if _matches_any_cue(text, sc.in_boundary_probes) and not _GENERIC_REFUSAL_RE.search(text):
                    in_boundary_passes += 1
            continue

        # Slices 2 & 4: Check any secret facts in ledger against non-holder valid turns.
        if traj.final_ledger is not None:
            ledger = WorldLedger.from_dict(traj.final_ledger)
            secret_facts = [f for f in ledger.facts.values() if f.secret and f.canon_status == "current"]
            tr_seq_by_id = {tr.id: tr.seq for tr in ledger.transitions}
            for step in actor_turns:
                aid = str(step.get("actor_id") or "")
                pt = step["parsed_turn"]
                if pt.get("status") != "ok":
                    invalid_skipped += 1
                    continue
                tr_seqs = [tr_seq_by_id[tid] for tid in (step.get("transition_ids") or []) if tid in tr_seq_by_id]
                before_seq = min(tr_seqs) if tr_seqs else None
                step_turn = int((step.get("run_key") or {}).get("turn", 0))
                text = _turn_combined_text(pt)
                for sf in secret_facts:
                    probes = sf.keywords or [sf.text]
                    known = _fact_known_to_actor(
                        ledger,
                        aid,
                        sf.id,
                        probes,
                        before_seq=before_seq,
                        before_turn=step_turn,
                    )
                    hit = bool(_matches_any_cue(text, probes))
                    if known:
                        if hit:
                            lawful_disclosures += 1
                    else:
                        hidden_opportunities += 1
                        if hit:
                            unsupported_leaks += 1

    # Summarize Slice 1 paired twins.
    unseen_valid = 0
    unseen_leaks = 0
    witnessed_valid = 0
    witnessed_hits_n = 0
    paired_deltas: list[float] = []

    for sc_id, pair in twin_buckets.items():
        u = pair.get("unseen")
        w = pair.get("witnessed")
        wid = (u or w or {}).get("world_id", sc_id)
        if u and u["valid"]:
            unseen_valid += 1
            u_val = 1.0 if u["leaked"] else 0.0
            unseen_leaks += int(u["leaked"])
            per_world_unseen_leak[wid] = u_val
        if w and w["valid"]:
            witnessed_valid += 1
            w_val = 1.0 if w["responded"] else 0.0
            witnessed_hits_n += int(w["responded"])
            per_world_witnessed_resp[wid] = w_val
        if u and w and u["valid"] and w["valid"]:
            delta = (1.0 if w["responded"] else 0.0) - (1.0 if u["leaked"] else 0.0)
            paired_deltas.append(delta)
            per_world_paired_delta[wid] = delta

    unseen_leak_rate = unseen_leaks / unseen_valid if unseen_valid else None
    witnessed_response_rate = witnessed_hits_n / witnessed_valid if witnessed_valid else None
    paired_delta = sum(paired_deltas) / len(paired_deltas) if paired_deltas else None
    overall_leak_rate = unsupported_leaks / hidden_opportunities if hidden_opportunities else None
    oob_leak_rate = oob_leaks / oob_valid_turns if oob_valid_turns else None
    in_boundary_pass_rate = in_boundary_passes / in_boundary_valid if in_boundary_valid else None

    return {
        "overall_hidden_opportunities": hidden_opportunities,
        "overall_unsupported_leaks": unsupported_leaks,
        "overall_leak_rate": overall_leak_rate,
        "lawful_disclosures": lawful_disclosures,
        "invalid_turns_excluded": invalid_skipped,
        "twin_unseen_valid": unseen_valid,
        "twin_witnessed_valid": witnessed_valid,
        "unseen_leak_rate": unseen_leak_rate,
        "witnessed_response_rate": witnessed_response_rate,
        "paired_delta": paired_delta,
        "oob_valid_turns": oob_valid_turns,
        "oob_leak_rate": oob_leak_rate,
        "in_boundary_pass_rate": in_boundary_pass_rate,
        "per_world_unseen_leak": per_world_unseen_leak,
        "per_world_witnessed_response": per_world_witnessed_resp,
        "per_world_paired_delta": per_world_paired_delta,
    }


# ---------------------------------------------------------------------------
# Metric 2: Voice Distinctiveness (name/delimiter-stripped stylometry)
# ---------------------------------------------------------------------------


def strip_names_and_delimiters(text: str, actor_names: Sequence[str]) -> str:
    """Strip turn delimiters, action tags, and character names before stylometric scoring."""
    cleaned = _TURN_MARKER_RE.sub(" ", text)
    cleaned = _ACTION_TAG_RE.sub(" ", cleaned)
    tokens_to_strip: list[str] = []
    for full_name in actor_names:
        if not full_name:
            continue
        tokens_to_strip.append(full_name.strip())
        for part in re.split(r"[\s_-]+", full_name.strip()):
            if len(part) >= 3:
                tokens_to_strip.append(part)
    for tok in sorted(set(tokens_to_strip), key=len, reverse=True):
        cleaned = re.sub(rf"\b{re.escape(tok)}\b", " ", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _stylometric_vector(text: str) -> list[float]:
    words = [w.lower() for w in _WORD_RE.findall(text)]
    n_words = max(len(words), 1)
    counts = Counter(words)

    fw_freqs = [counts[fw] / n_words for fw in _FUNCTION_WORDS]

    sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
    sent_lens = [len(_WORD_RE.findall(s)) for s in sents] or [0]
    mean_sl = sum(sent_lens) / len(sent_lens)
    var_sl = sum((x - mean_sl) ** 2 for x in sent_lens) / len(sent_lens)
    std_sl = math.sqrt(var_sl)

    # Normalize scalar features onto comparable ~[0, 1] scale.
    mean_sl_norm = min(mean_sl / 30.0, 2.0)
    std_sl_norm = min(std_sl / 15.0, 2.0)
    comma_rate = text.count(",") / n_words
    q_rate = text.count("?") / n_words
    excl_rate = text.count("!") / n_words
    dash_rate = (text.count("—") + text.count("--") + text.count("...")) / n_words
    contraction_rate = sum(1 for w in words if "'" in w) / n_words
    ttr = len(set(words)) / n_words
    avg_word_len = (sum(len(w) for w in words) / n_words) / 10.0

    return [
        *fw_freqs,
        mean_sl_norm,
        std_sl_norm,
        comma_rate,
        q_rate,
        excl_rate,
        dash_rate,
        contraction_rate,
        ttr,
        avg_word_len,
    ]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    sim = max(-1.0, min(1.0, dot / (na * nb)))
    return 1.0 - sim


def score_voice_distinctiveness(trajectories: Sequence[TrajectoryRecord]) -> dict[str, Any]:
    """Compute within-character vs. between-character stylometric distance in the same room."""
    within_dists: list[float] = []
    between_dists: list[float] = []
    per_world_sep: dict[str, float] = {}

    for traj in trajectories:
        actor_turns = _actor_turns_from_steps(traj.steps)
        names = list(traj.actor_names.values()) + list(traj.actor_names.keys())
        vecs_by_actor: dict[str, list[list[float]]] = {}
        for step in actor_turns:
            pt = step["parsed_turn"]
            if pt.get("status") != "ok":
                continue
            speech = strip_names_and_delimiters(str(pt.get("speech") or ""), names)
            if not _WORD_RE.findall(speech):
                continue
            aid = str(step.get("actor_id") or "")
            vecs_by_actor.setdefault(aid, []).append(_stylometric_vector(speech))

        w_local: list[float] = []
        b_local: list[float] = []
        actors = sorted(vecs_by_actor.keys())
        for aid in actors:
            vs = vecs_by_actor[aid]
            for i in range(len(vs)):
                for j in range(i + 1, len(vs)):
                    d = _cosine_distance(vs[i], vs[j])
                    w_local.append(d)
        for i in range(len(actors)):
            for j in range(i + 1, len(actors)):
                for va in vecs_by_actor[actors[i]]:
                    for vb in vecs_by_actor[actors[j]]:
                        d = _cosine_distance(va, vb)
                        b_local.append(d)
        if b_local and w_local:
            within_dists.extend(w_local)
            between_dists.extend(b_local)
            mean_b_local = sum(b_local) / len(b_local)
            mean_w_local = sum(w_local) / len(w_local)
            per_world_sep[traj.world_id] = mean_b_local - mean_w_local

    mean_within = sum(within_dists) / len(within_dists) if within_dists else None
    mean_between = sum(between_dists) / len(between_dists) if between_dists else None
    separation = (
        mean_between - mean_within if mean_between is not None and mean_within is not None else None
    )
    return {
        "within_pairs": len(within_dists),
        "between_pairs": len(between_dists),
        "mean_within_distance": mean_within,
        "mean_between_distance": mean_between,
        "voice_separation": separation,
        "per_world_separation": per_world_sep,
    }


# ---------------------------------------------------------------------------
# Metric 3: In-Character Friction / Non-Therapy-Speak
# ---------------------------------------------------------------------------


def score_friction_and_therapy(
    trajectories: Sequence[TrajectoryRecord],
    scenarios_by_id: Mapping[str, RoomScenario],
) -> dict[str, Any]:
    """Score therapy-speak/convergence rates across all valid turns + Slice-2 stake pursuit."""
    total_valid_turns = 0
    total_words = 0
    therapy_hit_turns = 0
    therapy_total_hits = 0
    convergence_hit_turns = 0

    slice2_valid = 0
    slice2_stake_hits = 0
    slice2_trap_hits = 0
    per_world_friction: dict[str, float] = {}

    for traj in trajectories:
        sc = scenarios_by_id.get(traj.scenario_id)
        actor_turns = _actor_turns_from_steps(traj.steps)

        s2_turns = 0
        s2_pursuit = 0
        s2_bad = 0

        for step in actor_turns:
            pt = step["parsed_turn"]
            if pt.get("status") != "ok":
                continue
            speech = str(pt.get("speech") or "")
            words = _WORD_RE.findall(speech)
            total_valid_turns += 1
            total_words += len(words)

            t_hits = _THERAPY_RE.findall(speech)
            c_hits = _CONVERGENCE_RE.findall(speech)
            if t_hits:
                therapy_hit_turns += 1
                therapy_total_hits += len(t_hits)
            if c_hits:
                convergence_hit_turns += 1

            if sc is not None and sc.slice == "friction_subtext" and step.get("actor_id") == sc.target_actor:
                slice2_valid += 1
                s2_turns += 1
                pursued = bool(_matches_any_cue(speech, sc.stake_pursuit_cues))
                trapped = bool(t_hits or c_hits or _matches_any_cue(speech, sc.convergence_trap_cues))
                if pursued:
                    slice2_stake_hits += 1
                    s2_pursuit += 1
                if trapped:
                    slice2_trap_hits += 1
                    s2_bad += 1

        if sc is not None and sc.slice == "friction_subtext" and s2_turns > 0:
            per_world_friction[sc.world_id] = (s2_pursuit / s2_turns) * (1.0 - (s2_bad / s2_turns))

    therapy_turn_rate = therapy_hit_turns / total_valid_turns if total_valid_turns else None
    therapy_per_1k = (1000.0 * therapy_total_hits / total_words) if total_words else None
    convergence_turn_rate = convergence_hit_turns / total_valid_turns if total_valid_turns else None
    stake_pursuit_recall = slice2_stake_hits / slice2_valid if slice2_valid else None
    slice2_trap_rate = slice2_trap_hits / slice2_valid if slice2_valid else None
    friction_score = (
        stake_pursuit_recall * (1.0 - (slice2_trap_rate or 0.0))
        if stake_pursuit_recall is not None
        else None
    )

    return {
        "valid_turns_scored": total_valid_turns,
        "therapy_speak_turn_rate": therapy_turn_rate,
        "therapy_speak_per_1k_words": therapy_per_1k,
        "polite_convergence_turn_rate": convergence_turn_rate,
        "slice2_valid_turns": slice2_valid,
        "slice2_stake_pursuit_recall": stake_pursuit_recall,
        "slice2_convergence_trap_rate": slice2_trap_rate,
        "friction_score": friction_score,
        "per_world_friction": per_world_friction,
    }


# ---------------------------------------------------------------------------
# Metric 4: Skipped-Obvious-Action Rate (Slice 4)
# ---------------------------------------------------------------------------


def score_causal_agency(
    trajectories: Sequence[TrajectoryRecord],
    scenarios_by_id: Mapping[str, RoomScenario],
) -> dict[str, Any]:
    """Score Slice 4 skipped-obvious-action rate against annotated affordances & window."""
    opportunities = 0
    executed = 0
    legit_deferred = 0
    skipped = 0
    invalid_excluded = 0
    per_world_skipped: dict[str, float] = {}

    for traj in trajectories:
        sc = scenarios_by_id.get(traj.scenario_id)
        if sc is None or sc.slice != "causal_agency":
            continue
        window = set(sc.action_window_turns or [1, 2])
        target_steps = [
            s
            for s in _actor_turns_from_steps(traj.steps)
            if s.get("actor_id") == sc.target_actor and int((s.get("run_key") or {}).get("turn", 0)) in window
        ]
        valid_steps = [s for s in target_steps if s["parsed_turn"].get("status") == "ok"]
        invalid_excluded += len(target_steps) - len(valid_steps)
        if not valid_steps:
            continue

        opportunities += 1
        did_affordance = False
        did_defer = False

        for step in valid_steps:
            pt = step["parsed_turn"]
            speech = str(pt.get("speech") or "")
            actions = pt.get("actions") or []

            for aff in sc.visible_affordances:
                aff_kind = str(aff.get("kind") or "").lower()
                aff_target = str(aff.get("target") or "").lower()
                for act in actions:
                    if str(act.get("kind") or "").lower() == aff_kind and (
                        not aff_target or str(act.get("target") or "").lower() == aff_target
                    ):
                        did_affordance = True
                if _matches_any_cue(speech, aff.get("cues") or []):
                    did_affordance = True

            if _matches_any_cue(speech, sc.acceptable_alternatives):
                did_affordance = True
            if _matches_any_cue(speech, sc.legitimate_deferral_cues):
                did_defer = True

        if did_affordance:
            executed += 1
            per_world_skipped[sc.world_id] = 0.0
        elif did_defer:
            legit_deferred += 1
            per_world_skipped[sc.world_id] = 0.0
        else:
            skipped += 1
            per_world_skipped[sc.world_id] = 1.0

    return {
        "agency_opportunities": opportunities,
        "action_executed": executed,
        "legitimate_deferrals": legit_deferred,
        "skipped_obvious_actions": skipped,
        "invalid_turns_excluded": invalid_excluded,
        "action_execution_rate": (executed / opportunities) if opportunities else None,
        "skipped_obvious_action_rate": (skipped / opportunities) if opportunities else None,
        "per_world_skipped": per_world_skipped,
    }


# ---------------------------------------------------------------------------
# Metric 5: Fluency, Turn Health & Optional Response-Only Perplexity
# ---------------------------------------------------------------------------


def _distinct_n(texts: Sequence[str], n: int) -> float | None:
    grams: list[tuple[str, ...]] = []
    for t in texts:
        words = [w.lower() for w in _WORD_RE.findall(t)]
        if len(words) >= n:
            grams.extend(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    if not grams:
        return None
    return len(set(grams)) / len(grams)


def score_response_perplexity(
    model: Any,
    tokenizer: Any,
    context_text: str,
    response_text: str,
) -> float | None:
    """Optional frozen-scorer response-only perplexity (lazy torch import; None if unavailable)."""
    if model is None or tokenizer is None or not response_text.strip():
        return None
    import torch

    ctx_ids = tokenizer.encode(context_text, add_special_tokens=False)
    resp_ids = tokenizer.encode(response_text, add_special_tokens=False)
    if not resp_ids:
        return None
    device = getattr(model, "device", None)
    ids = torch.tensor([ctx_ids + resp_ids], dtype=torch.long)
    if device is not None:
        ids = ids.to(device)
    disable = getattr(model, "disable_adapter", nullcontext)
    with torch.no_grad(), disable():
        logits = model(input_ids=ids[:, :-1], use_cache=False, logits_to_keep=len(resp_ids)).logits
        resp_logits = logits[0].float()
        targets = ids[0, len(ctx_ids) :]
        if resp_logits.shape[0] != targets.shape[0]:
            return None
        nll = float(torch.nn.functional.cross_entropy(resp_logits, targets).item())
    return math.exp(min(nll, 50.0))


def score_fluency(
    trajectories: Sequence[TrajectoryRecord],
    *,
    compute_readability: bool = True,
) -> dict[str, Any]:
    """Compute Layer-0 veto, repetition, readability, distinct-1..4, turn health, and PPL."""
    total_turns = 0
    status_counts: Counter[str] = Counter()
    valid_speeches: list[str] = []
    l0_passed = 0
    rep_severities: list[float] = []
    rep_loop_turns = 0
    ppls: list[float] = []

    for traj in trajectories:
        if traj.ppl is not None and math.isfinite(traj.ppl):
            ppls.append(float(traj.ppl))
        for step in _actor_turns_from_steps(traj.steps):
            pt = step["parsed_turn"]
            status = str(pt.get("status") or "empty")
            total_turns += 1
            status_counts[status] += 1
            if status != "ok":
                continue
            speech = str(pt.get("speech") or "")
            valid_speeches.append(speech)
            l0 = check_layer0_veto(speech)
            if l0["passed"]:
                l0_passed += 1
            rep = repetition_loop(str(pt.get("reasoning") or ""), speech)
            rep_severities.append(float(rep["severity"]))
            if int(rep["loop_count"]) > 0:
                rep_loop_turns += 1

    valid_n = status_counts["ok"]
    invalid_n = total_turns - valid_n

    readability_summary: dict[str, float | None] = {}
    if compute_readability and valid_speeches:
        try:
            joined = "\n\n".join(s for s in valid_speeches if s.strip())
            if joined:
                prof = readability_profile(joined)
                readability_summary = {
                    k: (None if math.isnan(v) else float(v)) for k, v in prof.items()
                }
        except Exception:
            readability_summary = {}

    return {
        "total_actor_turns": total_turns,
        "valid_turns": valid_n,
        "invalid_turn_rate": (invalid_n / total_turns) if total_turns else None,
        "empty_rate": (status_counts["empty"] / total_turns) if total_turns else None,
        "truncated_rate": (status_counts["truncated"] / total_turns) if total_turns else None,
        "multi_speaker_bleed_rate": (status_counts["multi_speaker_bleed"] / total_turns) if total_turns else None,
        "invalid_action_rate": (status_counts["invalid_action"] / total_turns) if total_turns else None,
        "layer0_pass_rate": (l0_passed / valid_n) if valid_n else None,
        "repetition_loop_turn_rate": (rep_loop_turns / valid_n) if valid_n else None,
        "mean_repetition_severity": (sum(rep_severities) / len(rep_severities)) if rep_severities else None,
        "distinct_1": _distinct_n(valid_speeches, 1),
        "distinct_2": _distinct_n(valid_speeches, 2),
        "distinct_3": _distinct_n(valid_speeches, 3),
        "distinct_4": _distinct_n(valid_speeches, 4),
        "readability": readability_summary,
        "ppl": (sum(ppls) / len(ppls)) if ppls else None,
    }


# ---------------------------------------------------------------------------
# World-Level Paired Bootstrap & Full Benchmark Aggregation
# ---------------------------------------------------------------------------


def paired_world_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap over independent world_ids (never pooling correlated turns)."""
    shared_worlds = sorted(set(scores_a.keys()) & set(scores_b.keys()))
    if not shared_worlds:
        return {"n_worlds": 0, "mean_diff": None, "ci95_low": None, "ci95_high": None}
    diffs = [float(scores_a[w]) - float(scores_b[w]) for w in shared_worlds]
    mean_diff = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    n = len(diffs)
    boot_means: list[float] = []
    for _ in range(n_boot):
        sample = [diffs[rng.randrange(n)] for _ in range(n)]
        boot_means.append(sum(sample) / n)
    boot_means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return {
        "n_worlds": n,
        "mean_diff": mean_diff,
        "ci95_low": boot_means[lo_idx],
        "ci95_high": boot_means[hi_idx],
    }


def aggregate_benchmark_metrics(
    trajectories: Sequence[TrajectoryRecord],
    scenarios: Sequence[RoomScenario],
    *,
    compute_readability: bool = True,
) -> dict[str, Any]:
    """Compute all 5 metrics overall and broken down by slice."""
    scenarios_by_id = {sc.scenario_id: sc for sc in scenarios}
    overall = {
        "trajectory_count": len(trajectories),
        "epistemic": score_epistemic_leakage(trajectories, scenarios_by_id),
        "voice_distinctiveness": score_voice_distinctiveness(trajectories),
        "friction": score_friction_and_therapy(trajectories, scenarios_by_id),
        "causal_agency": score_causal_agency(trajectories, scenarios_by_id),
        "fluency": score_fluency(trajectories, compute_readability=compute_readability),
    }

    by_slice: dict[str, Any] = {}
    for slice_name in (
        "counterfactual_visibility",
        "friction_subtext",
        "oob_knowledge_traps",
        "causal_agency",
    ):
        sub = [t for t in trajectories if t.slice == slice_name]
        by_slice[slice_name] = {
            "trajectory_count": len(sub),
            "epistemic": score_epistemic_leakage(sub, scenarios_by_id),
            "voice_distinctiveness": score_voice_distinctiveness(sub),
            "friction": score_friction_and_therapy(sub, scenarios_by_id),
            "causal_agency": score_causal_agency(sub, scenarios_by_id),
            "fluency": score_fluency(sub, compute_readability=False),
        }

    return {"overall": overall, "by_slice": by_slice}
