"""Shared pairwise prompt templates and logit-difference swap debiasing.

Contract aligned with `creative-priming` and `fireworks-inkling-small` (`c23112`):
- OpenAI-compatible `/v1/chat/completions`
- `enable_thinking=false`, `max_tokens=1`, `temperature=0`, `logprobs=true`, `top_logprobs=5`
- Single verdict token `A` or `B`
- Debiased logit: `delta_ab = 0.5 * ((lA_fwd - lB_fwd) - (lA_rev - lB_rev))`
- Calibrated probability: `P(A > B) = sigmoid(delta_ab / T)`
"""

from __future__ import annotations

import math
from typing import Literal

PairKind = Literal["prose", "plot"]

SYSTEM_PROMPT = (
    "You are a fiction craft and authenticity judge. Compare Passage A and Passage B "
    "and decide which reads as stronger, more authentic human writing (not AI-generated "
    "prose or AI plot cliches, and not shortened, dialogue-stripped, or over-explained). "
    "Reply with a single letter: A or B."
)

PLOT_SYSTEM_PROMPT = (
    "You are a fiction story-concept judge. Compare Plot Summary A and Plot Summary B "
    "and decide which plot concept feels more authentically human, specific, and "
    "non-formulaic (not an AI-generated story template or tidy moralistic arc). "
    "Reply with a single letter: A or B."
)


def format_pairwise_messages(
    text_a: str,
    text_b: str,
    *,
    context: str = "",
    kind: PairKind = "prose",
) -> list[dict[str, str]]:
    """Build chat messages for a single pairwise A/B comparison."""
    ctx_block = f"[Context]\n{context.strip()}\n\n" if context and context.strip() else ""
    if kind == "plot":
        sys_msg = PLOT_SYSTEM_PROMPT
        user_msg = (
            f"{ctx_block}[Plot Summary A]\n{text_a.strip()}\n\n"
            f"[Plot Summary B]\n{text_b.strip()}\n\n"
            "Which plot concept is more authentically human and less formulaic? "
            "Reply with A or B only."
        )
    else:
        sys_msg = SYSTEM_PROMPT
        user_msg = (
            f"{ctx_block}[Passage A]\n{text_a.strip()}\n\n"
            f"[Passage B]\n{text_b.strip()}\n\n"
            "Which passage is better? Reply with A or B only."
        )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def extract_ab_logprobs(top_logprobs: list[dict] | dict[str, float]) -> tuple[float, float]:
    """Extract logprobs for verdict tokens 'A' and 'B' from OpenAI top_logprobs.

    Accepts either a list of `{"token": str, "logprob": float}` dicts (OpenAI / llama.cpp format)
    or a `{token: logprob}` mapping. Missing token falls back to `min_lp - 10.0` (or `-20.0`).
    """
    lp_a: float | None = None
    lp_b: float | None = None
    all_lps: list[float] = []

    if isinstance(top_logprobs, dict):
        items = list(top_logprobs.items())
    else:
        items = [(d.get("token", ""), float(d.get("logprob", -20.0))) for d in top_logprobs]

    for tok, lp in items:
        all_lps.append(lp)
        t = tok.strip()
        if t == "A" and (lp_a is None or lp > lp_a):
            lp_a = lp
        elif t == "B" and (lp_b is None or lp > lp_b):
            lp_b = lp

    floor = (min(all_lps) - 10.0) if all_lps else -20.0
    return (lp_a if lp_a is not None else floor, lp_b if lp_b is not None else floor)


def sigmoid(x: float) -> float:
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
