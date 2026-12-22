"""Pairwise grounding judge prompt templates, CoT parser, and swap-debiasing math.

Shared contract with Lane 2 evaluation/training (`eval_judge.py`, `generate_traces.py`,
`train_cot_judge.py`) and `cp-ral-judge` (`c23111`/`c23112`):
- Swap-debiased logit: `delta_ab = 0.5 * ((lA_fwd - lB_fwd) - (lA_rev - lB_rev))`
- Calibrated probability: `P(A > B) = sigmoid(delta_ab / T)`
- RLMR binary veto helper: `rlmr_veto_passed(p_grounded, threshold=...)`

All judge prompts use plain observable behaviors only — zero psychology theory names
or therapy-speak labels.
"""

from __future__ import annotations

import math
import re
from typing import Any, Literal

ArmName = Literal[
    "arm0_answer_only",
    "armA_plain_cot",
    "armB_checklist_cot",
    "armC_claim_verify",
]

# Terms strictly forbidden in all judge prompts (enforced by tests).
BANNED_POP_PSYCH_TERMS: tuple[str, ...] = (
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
    "narcissist",
    "therapy-speak",
)

_ARM0_SYSTEM = (
    "You are a fiction grounding judge. Compare Passage A and Passage B against the "
    "Prior Context / KB (if provided) and decide which passage is better grounded in "
    "established facts, character knowledge boundaries, causal setup-and-payoff, and "
    "believable behavior under real social cost. "
    "Reply with a single letter: A or B."
)

_ARMA_SYSTEM = (
    "You are a fiction grounding judge. Compare Passage A and Passage B against the "
    "Prior Context / KB (if provided) to decide which passage is better grounded in "
    "established facts, character knowledge boundaries, causal setup-and-payoff, and "
    "believable character incentives and behavior.\n"
    "Write a concise analysis inside <think>...</think> (target <= 300 tokens). "
    "Quote the specific Prior Context / KB span and passage span that establish any "
    "contradiction, knowledge leak, missing setup, or implausible flip (or note what "
    "setup is missing).\n"
    "Immediately after </think>, output only `Verdict: A` or `Verdict: B`."
)

_ARMB_SYSTEM_BASE = (
    "You are a fiction grounding judge. Compare Passage A and Passage B against the "
    "Prior Context / KB (if provided) and check ONLY the applicable material-break "
    "items below:\n"
    "1. Established facts & knowledge boundary: Does a character act on or reference "
    "a fact they were not present for, were not told, or that contradicts Prior Context / KB?\n"
    "2. Causal setup & payoff: Does a convenient object, secret skill, ally, or "
    "backstory appear with no setup in Prior Context / KB?\n"
    "3. Cost, friction & face: When a hard truth or mind-change happens, is there real "
    "social cost, hedging, dodging, self-justification, or repair — or a zero-friction "
    "flip or tidy self-diagnosing monologue?\n"
)

_ARMB_UMWELT_ITEM = (
    "4. Non-human Umwelt: Does the animal, creature, or non-human actor act from its "
    "actual senses, body, and social unit rather than a human inner essay in a creature "
    "costume?\n"
)

_ARMB_SYSTEM_TAIL = (
    "Guardrail: Flag only clear, material breaks — not a single harmless hedge, "
    "deliberate character bluff, or stylistic preference.\n"
    "Write a concise analysis inside <think>...</think> (target <= 300 tokens), quoting "
    "the relevant Prior Context / KB span and passage span for any material break (or "
    "stating what setup is missing).\n"
    "Immediately after </think>, output only `Verdict: A` or `Verdict: B`."
)

_ARMC_COMBINED_SYSTEM = (
    "You are a fiction grounding judge. Compare Passage A and Passage B against the "
    "Prior Context / KB (if provided). Inside <think>...</think> (target <= 300 tokens), "
    "list the key atomic factual and knowledge claims from each passage, verify each "
    "against Prior Context / KB (entailed, contradicted, or ungrounded), and pick the "
    "passage with fewer material breaks.\n"
    "Flag only clear, material breaks — not a single harmless hedge, deliberate character "
    "bluff, or stylistic preference.\n"
    "Immediately after </think>, output only `Verdict: A` or `Verdict: B`."
)

_CLAIM_EXTRACT_SYSTEM = (
    "You extract atomic factual, continuity, and character-knowledge claims from a "
    "fiction passage so they can be checked against prior context.\n"
    "Return ONLY a JSON array of objects with keys:\n"
    '  - "claim": concise single-sentence statement of what the passage asserts or '
    "what a character knows/uses\n"
    '  - "quote": short verbatim quote from the passage supporting the claim\n'
    '  - "type": one of "fact", "knowledge", "causal", "physical"\n'
    "Extract at most 12 high-signal claims. Ignore purely atmospheric metaphors."
)

_CLAIM_VERIFY_SYSTEM = (
    "You verify extracted fiction claims against the provided Prior Context / KB.\n"
    "For each input claim, return a JSON array of objects with keys:\n"
    '  - "claim": the original claim\n'
    '  - "status": one of "entailed", "contradicted", "ungrounded", "neutral"\n'
    '  - "evidence": short verbatim quote from Prior Context / KB (or "missing setup")\n'
    "Flag only clear, material breaks as contradicted or ungrounded — not harmless "
    "details, deliberate character bluffs, or stylistic choices. Return JSON only."
)


def _format_context_and_passages(text_a: str, text_b: str, context: str) -> str:
    ctx_clean = (context or "").strip()
    ctx_block = f"[Prior Context / KB]\n{ctx_clean}\n\n" if ctx_clean else ""
    return (
        f"{ctx_block}"
        f"[Passage A]\n{text_a.strip()}\n\n"
        f"[Passage B]\n{text_b.strip()}\n\n"
    )


def format_grounding_messages(
    text_a: str,
    text_b: str,
    *,
    context: str = "",
    arm: ArmName = "armA_plain_cot",
    has_nonhuman: bool = False,
) -> list[dict[str, str]]:
    """Build chat messages for a pairwise grounding comparison under the selected arm."""
    body = _format_context_and_passages(text_a, text_b, context)

    if arm == "arm0_answer_only":
        sys_msg = _ARM0_SYSTEM
        user_msg = f"{body}Which passage is better grounded? Reply with A or B only."
    elif arm == "armA_plain_cot":
        sys_msg = _ARMA_SYSTEM
        user_msg = (
            f"{body}Which passage is better grounded? "
            "Reason concisely inside <think>...</think>, then output `Verdict: A` or `Verdict: B`."
        )
    elif arm == "armB_checklist_cot":
        sys_msg = _ARMB_SYSTEM_BASE + (_ARMB_UMWELT_ITEM if has_nonhuman else "") + _ARMB_SYSTEM_TAIL
        user_msg = (
            f"{body}Which passage is better grounded? "
            "Check only applicable material-break items inside <think>...</think>, "
            "then output `Verdict: A` or `Verdict: B`."
        )
    elif arm == "armC_claim_verify":
        sys_msg = _ARMC_COMBINED_SYSTEM
        user_msg = (
            f"{body}Which passage has fewer material grounding breaks? "
            "Verify atomic claims inside <think>...</think>, then output `Verdict: A` or `Verdict: B`."
        )
    else:
        raise ValueError(f"Unknown grounding arm: {arm!r}")

    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def format_claim_extract_messages(
    text: str,
    *,
    label: str = "Passage",
) -> list[dict[str, str]]:
    """Build step-1 Arm C messages to extract atomic claims from a single passage."""
    user_msg = (
        f"[{label}]\n{text.strip()}\n\n"
        "Extract the key atomic factual, continuity, and character-knowledge claims as a JSON array."
    )
    return [
        {"role": "system", "content": _CLAIM_EXTRACT_SYSTEM},
        {"role": "user", "content": user_msg},
    ]


def format_claim_verify_messages(
    claims_json: str,
    *,
    context: str,
) -> list[dict[str, str]]:
    """Build step-2 Arm C messages to verify extracted claims against Prior Context / KB."""
    ctx_clean = (context or "").strip()
    user_msg = (
        f"[Prior Context / KB]\n{ctx_clean}\n\n"
        f"[Claims JSON]\n{claims_json.strip()}\n\n"
        "Verify each claim against Prior Context / KB and return the JSON array."
    )
    return [
        {"role": "system", "content": _CLAIM_VERIFY_SYSTEM},
        {"role": "user", "content": user_msg},
    ]


_THINK_CLOSED_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>(.*)$", re.DOTALL | re.IGNORECASE)
_VERDICT_EXPLICIT_RE = re.compile(
    r"(?:verdict|answer|choice)\s*[:\-]\s*(?:passage\s*)?\b([AB])\b",
    re.IGNORECASE,
)
_STANDALONE_AB_RE = re.compile(r"(?<![A-Za-z0-9_])([AB])(?![A-Za-z0-9_])")
_QUOTED_SPAN_RE = re.compile(r'"([^"\n]{6,240})"|\u201c([^\u201d\n]{6,240})\u201d')


def _extract_verdict_from_text(text: str) -> Literal["A", "B"] | None:
    if not text or not text.strip():
        return None
    matches = list(_VERDICT_EXPLICIT_RE.finditer(text))
    if matches:
        return matches[-1].group(1).upper()  # type: ignore[return-value]

    stripped = text.strip()
    if stripped in ("A", "B"):
        return stripped  # type: ignore[return-value]

    # Check the last non-empty line for a clean A/B token
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if lines:
        last_line = lines[-1]
        if last_line in ("A", "B", "A.", "B."):
            return last_line[0]  # type: ignore[return-value]
        m_last = list(_STANDALONE_AB_RE.finditer(last_line))
        if m_last:
            return m_last[-1].group(1).upper()  # type: ignore[return-value]

    # Fallback: last standalone A or B anywhere in the segment
    m_all = list(_STANDALONE_AB_RE.finditer(stripped))
    if m_all:
        return m_all[-1].group(1).upper()  # type: ignore[return-value]
    return None


def _extract_cited_spans(think: str) -> list[str]:
    if not think:
        return []
    seen: set[str] = set()
    spans: list[str] = []
    for m in _QUOTED_SPAN_RE.finditer(think):
        span = (m.group(1) or m.group(2) or "").strip()
        if len(span) >= 6 and span not in seen:
            seen.add(span)
            spans.append(span)
    return spans


def parse_cot_response(raw_text: str) -> dict[str, Any]:
    """Parse `<think>...</think>`, verdict (`A` | `B` | `None`), and quoted spans."""
    raw = raw_text or ""
    think = ""
    after_think = raw

    m_closed = _THINK_CLOSED_RE.search(raw)
    if m_closed:
        think = m_closed.group(1).strip()
        after_think = raw[m_closed.end() :].strip()
    else:
        m_open = _THINK_OPEN_RE.search(raw)
        if m_open:
            think = m_open.group(1).strip()
            after_think = ""

    verdict = _extract_verdict_from_text(after_think)
    if verdict is None and not after_think:
        # Only fall back to explicit Verdict:/Answer: inside truncated think
        m_exp = list(_VERDICT_EXPLICIT_RE.finditer(think))
        if m_exp:
            verdict = m_exp[-1].group(1).upper()  # type: ignore[assignment]
    elif verdict is None:
        verdict = _extract_verdict_from_text(raw)

    # Fallback when backend strips <think> tags and emits plain-text reasoning beside Verdict
    if not think and raw.strip():
        stripped_rationale = _VERDICT_EXPLICIT_RE.sub("", raw).strip()
        if len(stripped_rationale) >= 20:
            think = stripped_rationale

    return {
        "think": think,
        "verdict": verdict,
        "cited_spans": _extract_cited_spans(think),
        "raw": raw,
    }


def extract_ab_logprobs(top_logprobs: list[dict] | dict[str, float]) -> tuple[float, float]:
    """Extract logprobs for verdict tokens 'A' and 'B' from OpenAI top_logprobs.

    Matches `cp-ral-judge/src/writing_assistant/priming/judge/prompts.py`.
    Missing token falls back to `min_lp - 10.0` (or `-20.0` if empty).
    """
    lp_a: float | None = None
    lp_b: float | None = None
    all_lps: list[float] = []

    if isinstance(top_logprobs, dict):
        items = list(top_logprobs.items())
    else:
        items = [(d.get("token", ""), float(d.get("logprob", -20.0))) for d in top_logprobs]

    for tok, lp in items:
        if not math.isfinite(lp):
            continue
        all_lps.append(lp)
        t = tok.strip()
        if t == "A" and (lp_a is None or lp > lp_a):
            lp_a = lp
        elif t == "B" and (lp_b is None or lp > lp_b):
            lp_b = lp

    floor = (min(all_lps) - 10.0) if all_lps else -20.0
    return (lp_a if lp_a is not None else floor, lp_b if lp_b is not None else floor)


def sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def swap_debiased_score(
    la_fwd: float,
    lb_fwd: float,
    la_rev: float,
    lb_rev: float,
    *,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Cancel additive position bias in logit space and apply temperature scaling.

    Exact contract match with `cp-ral-judge`:
    - Forward call shows (A=first, B=second): `margin_fwd = la_fwd - lb_fwd`
    - Reverse call shows (A=second, B=first): `margin_rev = la_rev - lb_rev`
    - Debiased logit favoring first over second: `delta_ab = 0.5 * (margin_fwd - margin_rev)`
    - Estimated additive position-A bias: `pos_bias = 0.5 * (margin_fwd + margin_rev)`
    """
    margin_fwd = la_fwd - lb_fwd
    margin_rev = la_rev - lb_rev
    delta_ab = 0.5 * (margin_fwd - margin_rev)
    pos_bias = 0.5 * (margin_fwd + margin_rev)
    t = max(float(temperature), 1e-4)
    p_a = sigmoid(delta_ab / t)
    return {
        "delta_ab": delta_ab,
        "pos_bias": pos_bias,
        "margin_fwd": margin_fwd,
        "margin_rev": margin_rev,
        "p_a": p_a,
    }


def rlmr_veto_passed(p_grounded: float, *, threshold: float = 0.5) -> bool:
    """Return True when calibrated grounding probability meets the RLMR veto threshold."""
    return bool(float(p_grounded) >= float(threshold))
