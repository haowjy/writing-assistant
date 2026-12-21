"""Fiction prose and plot pairwise judge prompt templates.

Shared verdict scoring, swap debiasing, calibration, and training live in
`writing_assistant.judges.pairwise`.
"""

from __future__ import annotations

from typing import Any, Literal

from writing_assistant.judges.pairwise.scoring import (
    Order,
    extract_ab_logprobs,
    sigmoid,
    swap_debiased_score,
)

PairKind = Literal["prose", "plot", "continuity"]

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

CONTINUITY_NEXT_SYSTEM_PROMPT = (
    "You are a fiction continuity judge. Given the preceding context, compare Passage A "
    "and Passage B and decide which passage actually continues the story with consistent "
    "events, characters, and scene state. Reply with a single letter: A or B."
)

CONTINUITY_CONSISTENCY_SYSTEM_PROMPT = (
    "You are a fiction continuity judge. Compare Passage A and Passage B and decide "
    "which story is internally consistent without a plot hole or factual contradiction. "
    "Reply with a single letter: A or B."
)


def format_pairwise_messages(
    text_a: str,
    text_b: str,
    *,
    context: str = "",
    kind: PairKind = "prose",
) -> list[dict[str, str]]:
    """Build chat messages for a single fiction pairwise A/B comparison."""
    has_ctx = bool(context and context.strip())
    ctx_block = f"[Context]\n{context.strip()}\n\n" if has_ctx else ""
    if kind == "plot":
        sys_msg = PLOT_SYSTEM_PROMPT
        user_msg = (
            f"{ctx_block}[Plot Summary A]\n{text_a.strip()}\n\n"
            f"[Plot Summary B]\n{text_b.strip()}\n\n"
            "Which plot concept is more authentically human and less formulaic? "
            "Reply with A or B only."
        )
    elif kind == "continuity":
        if has_ctx:
            sys_msg = CONTINUITY_NEXT_SYSTEM_PROMPT
            question = "Which passage continues the context cleanly and consistently? Reply with A or B only."
        else:
            sys_msg = CONTINUITY_CONSISTENCY_SYSTEM_PROMPT
            question = "Which passage is internally consistent without a plot hole or contradiction? Reply with A or B only."
        user_msg = f"{ctx_block}[Passage A]\n{text_a.strip()}\n\n[Passage B]\n{text_b.strip()}\n\n{question}"
    else:
        sys_msg = SYSTEM_PROMPT
        user_msg = (
            f"{ctx_block}[Passage A]\n{text_a.strip()}\n\n"
            f"[Passage B]\n{text_b.strip()}\n\n"
            "Which passage is better? Reply with A or B only."
        )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def format_fiction_messages(pair: dict[str, Any], order: Order = "fwd") -> list[dict[str, str]]:
    """`MessageFormatter` adapter for fiction prose/plot/continuity pairs."""
    first = str(pair.get("chosen", pair.get("text_a", "")))
    second = str(pair.get("rejected", pair.get("text_b", "")))
    text_a, text_b = (first, second) if order == "fwd" else (second, first)
    raw_kind = pair.get("kind")
    kind: PairKind = raw_kind if raw_kind in ("prose", "plot", "continuity") else "prose"
    return format_pairwise_messages(text_a, text_b, context=str(pair.get("context") or ""), kind=kind)


__all__ = [
    "CONTINUITY_CONSISTENCY_SYSTEM_PROMPT",
    "CONTINUITY_NEXT_SYSTEM_PROMPT",
    "PLOT_SYSTEM_PROMPT",
    "PairKind",
    "SYSTEM_PROMPT",
    "extract_ab_logprobs",
    "format_fiction_messages",
    "format_pairwise_messages",
    "sigmoid",
    "swap_debiased_score",
]
