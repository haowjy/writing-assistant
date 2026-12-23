"""Paired Writer + Judge Reinforced Adversarial Learning (RAL) pilot.

Decomposed into:
- `rollout.py`: two-stage thinking/prose budget generation with `token_loss_mask`, Track 1
  gloss priming, human reference pool, and split-safe prompt loaders.
- `loop.py`: alternating-phase RAL loop, calibrated `JudgeUpdateGate` (`frozen_ema` vs
  `online_gated`), Polyak EMA blending, replay buffer, and masked Dr. GRPO update.
- `eval_before_after.py`: frozen before/after evaluation with persisted `pair_scores.jsonl`
  and paired register strata.
"""

from writing_assistant.priming.ral.eval_before_after import (
    assign_stratum,
    run_before_after_eval,
    summarize_and_render_eval,
)
from writing_assistant.priming.ral.loop import (
    JudgeUpdateGate,
    JudgeUpdateMode,
    RALConfig,
    RALState,
    ReplayBuffer,
    ReplayItem,
    blend_lora_checkpoints,
    compute_dr_grpo_advantages,
    compute_masked_dr_grpo_loss,
    effective_polyak_tau,
    find_latest_completed_step,
    polyak_blend_state_dicts,
    run_ral_pilot,
)
from writing_assistant.priming.ral.rollout import (
    DEFAULT_JUDGE_MODEL,
    DEFAULT_WRITER_MODEL,
    DESCRIPTIONS_PATH,
    REQUIRED_TEMPLATE,
    VOCAB_PATH,
    HumanReferencePool,
    RolloutRecord,
    Track1GlossSampler,
    assemble_two_stage_rollout,
    strip_thinking,
    surface_diagnostics,
    validate_rollout,
)

__all__ = [
    "DEFAULT_JUDGE_MODEL",
    "DEFAULT_WRITER_MODEL",
    "DESCRIPTIONS_PATH",
    "REQUIRED_TEMPLATE",
    "VOCAB_PATH",
    "HumanReferencePool",
    "JudgeUpdateGate",
    "JudgeUpdateMode",
    "RALConfig",
    "RALState",
    "ReplayBuffer",
    "ReplayItem",
    "RolloutRecord",
    "Track1GlossSampler",
    "assemble_two_stage_rollout",
    "assign_stratum",
    "blend_lora_checkpoints",
    "compute_dr_grpo_advantages",
    "compute_masked_dr_grpo_loss",
    "effective_polyak_tau",
    "find_latest_completed_step",
    "polyak_blend_state_dicts",
    "run_before_after_eval",
    "run_ral_pilot",
    "strip_thinking",
    "summarize_and_render_eval",
    "surface_diagnostics",
    "validate_rollout",
]
