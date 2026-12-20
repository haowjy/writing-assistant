"""Paired Writer + Judge Reinforced Adversarial Learning (RAL) pilot.

Implements the Edison RAL (`arXiv:2610.38851`, §3 & Appendix C.5) co-training loop
for local RTX 3090 (24 GB VRAM) with:
- Separate Writer LoRA (`Qwen/Qwen3-8B`) and Judge LoRA (`Qwen/Qwen3-14B`)
- Alternating-phase GPU execution to fit 24 GB VRAM cleanly
- Sliding-window replay buffer (replayed samples excluded from gate accuracy)
- Polyak EMA shadow copy of the Judge for reward scoring (with folded skip-streak decay)
- Accuracy-EMA judge update gate with warmup and max skip streak
- Dr. GRPO group advantage normalization (no std division, fixed-horizon token normalization)
- Track 1 uniform 1–2 idea + 1-line gloss priming
- Before/after frozen evaluation (`WQRM-PRE`, `Jina` diversity, frozen cold-start judge, surface diagnostics)
"""

from writing_assistant.priming.ral.pilot import (
    DESCRIPTIONS_PATH,
    REQUIRED_TEMPLATE,
    HumanReferencePool,
    JudgeUpdateGate,
    RALConfig,
    RALState,
    ReplayBuffer,
    ReplayItem,
    RolloutRecord,
    Track1GlossSampler,
    blend_lora_checkpoints,
    compute_dr_grpo_advantages,
    effective_polyak_tau,
    polyak_blend_state_dicts,
    run_before_after_eval,
    run_ral_pilot,
    strip_thinking,
    surface_diagnostics,
    validate_rollout,
)

__all__ = [
    "DESCRIPTIONS_PATH",
    "REQUIRED_TEMPLATE",
    "HumanReferencePool",
    "JudgeUpdateGate",
    "RALConfig",
    "RALState",
    "ReplayBuffer",
    "ReplayItem",
    "RolloutRecord",
    "Track1GlossSampler",
    "blend_lora_checkpoints",
    "compute_dr_grpo_advantages",
    "effective_polyak_tau",
    "polyak_blend_state_dicts",
    "run_before_after_eval",
    "run_ral_pilot",
    "strip_thinking",
    "surface_diagnostics",
    "validate_rollout",
]
