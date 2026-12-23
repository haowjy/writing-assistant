"""Shared pairwise A/B judging: text-reply `ab` judges plus verdict-token scoring, calibration, and training."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from writing_assistant.judges.pairwise.ab import AUTHOR, CRAFT, EDIT, SECRET, ab
from writing_assistant.judges.pairwise.calibration import (
    apply_temperature,
    compute_ece,
    compute_pair_metrics,
    compute_parity,
    compute_roc_auc,
    compute_rollout_stats,
    find_latest_checkpoint,
    fit_temperature,
    load_pairs_jsonl,
    render_calibration_readme,
    run_calibration,
    run_parity_check,
    summarize_split,
    write_jsonl,
)
from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    LocalJudgeScorer,
    LogprobCache,
    MessageFormatter,
    Order,
    adapter_fingerprint,
    encode_verdict_prompt,
    extract_ab_logprobs,
    forward_verdict_logits,
    resolve_ab_token_ids,
    score_pairs_openai,
    score_pairs_openai_async,
    score_pairs_with_loaded_model,
    sigmoid,
    swap_debiased_score,
)

if TYPE_CHECKING:
    from writing_assistant.judges.pairwise.train_verdict import (
        DEFAULT_GGUF_BASE_MODEL_ID,
        DEFAULT_GGUF_CONVERTER,
        DEFAULT_LORA_TARGET_MODULES,
        LossMode,
        SwapDebiasedEvalCallback,
        VerdictDataCollator,
        VerdictPairwiseDataset,
        VerdictPairwiseTrainer,
        build_gguf_export_cmd,
        build_symmetric_examples,
        compute_verdict_loss,
        export_lora_to_gguf,
        train_pairwise_judge,
    )

# Keep `train_verdict` (torch/transformers) lazy so `bench`/`evals` installs can import
# `writing_assistant.judges` without the optional `train` extra.
_TRAIN_VERDICT_EXPORTS = frozenset(
    {
        "DEFAULT_GGUF_BASE_MODEL_ID",
        "DEFAULT_GGUF_CONVERTER",
        "DEFAULT_LORA_TARGET_MODULES",
        "LossMode",
        "SwapDebiasedEvalCallback",
        "VerdictDataCollator",
        "VerdictPairwiseDataset",
        "VerdictPairwiseTrainer",
        "build_gguf_export_cmd",
        "build_symmetric_examples",
        "compute_verdict_loss",
        "export_lora_to_gguf",
        "train_pairwise_judge",
    }
)


def __getattr__(name: str) -> Any:
    if name in _TRAIN_VERDICT_EXPORTS:
        from writing_assistant.judges.pairwise import train_verdict

        return getattr(train_verdict, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "AUTHOR",
    "CRAFT",
    "DEFAULT_BASE_MODEL",
    "DEFAULT_GGUF_BASE_MODEL_ID",
    "DEFAULT_GGUF_CONVERTER",
    "DEFAULT_LORA_TARGET_MODULES",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "EDIT",
    "LocalJudgeScorer",
    "LogprobCache",
    "LossMode",
    "MessageFormatter",
    "Order",
    "SECRET",
    "SwapDebiasedEvalCallback",
    "VerdictDataCollator",
    "VerdictPairwiseDataset",
    "VerdictPairwiseTrainer",
    "ab",
    "adapter_fingerprint",
    "apply_temperature",
    "build_gguf_export_cmd",
    "build_symmetric_examples",
    "compute_ece",
    "compute_pair_metrics",
    "compute_parity",
    "compute_roc_auc",
    "compute_rollout_stats",
    "compute_verdict_loss",
    "encode_verdict_prompt",
    "export_lora_to_gguf",
    "extract_ab_logprobs",
    "find_latest_checkpoint",
    "fit_temperature",
    "forward_verdict_logits",
    "load_pairs_jsonl",
    "render_calibration_readme",
    "resolve_ab_token_ids",
    "run_calibration",
    "run_parity_check",
    "score_pairs_openai",
    "score_pairs_openai_async",
    "score_pairs_with_loaded_model",
    "sigmoid",
    "summarize_split",
    "swap_debiased_score",
    "train_pairwise_judge",
    "write_jsonl",
]
