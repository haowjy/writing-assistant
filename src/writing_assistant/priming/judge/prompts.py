"""Fiction prose and plot pairwise judge prompt templates (re-exported from `judges.fiction_prompts`).

Shared verdict scoring, swap debiasing, calibration, and training live in
`writing_assistant.judges.pairwise`.
"""

from __future__ import annotations

from writing_assistant.judges.fiction_prompts import (
    CONTINUITY_CONSISTENCY_SYSTEM_PROMPT,
    CONTINUITY_NEXT_SYSTEM_PROMPT,
    PLOT_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    PairKind,
    format_fiction_messages,
    format_pairwise_messages,
)
from writing_assistant.judges.pairwise.scoring import (
    Order,
    extract_ab_logprobs,
    sigmoid,
    swap_debiased_score,
)

__all__ = [
    "CONTINUITY_CONSISTENCY_SYSTEM_PROMPT",
    "CONTINUITY_NEXT_SYSTEM_PROMPT",
    "Order",
    "PLOT_SYSTEM_PROMPT",
    "PairKind",
    "SYSTEM_PROMPT",
    "extract_ab_logprobs",
    "format_fiction_messages",
    "format_pairwise_messages",
    "sigmoid",
    "swap_debiased_score",
]
