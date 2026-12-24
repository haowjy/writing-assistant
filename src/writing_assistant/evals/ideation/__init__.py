"""2-Phase Ideation & Pruning evaluation suite (Phase 1, Phase 2, Prior Ablation, Stage A Bridge, Race)."""

from __future__ import annotations

from writing_assistant.evals.ideation.bridge import STAGE_A_ARMS, run_stage_a_bridge
from writing_assistant.evals.ideation.priors import (
    PRIOR_FORMS,
    PriorSeed,
    RenderedPrior,
    load_eval_priors,
    run_prior_ablation,
)
from writing_assistant.evals.ideation.race import (
    DEFAULT_RACE_ARMS,
    RACE_ARMS,
    JEPAConcept,
    JEPAConceptBundle,
    load_jepa_bundles,
    run_ideation_race,
)
from writing_assistant.evals.ideation.schema import (
    IdeationPrompt,
    Phase2Batch,
    Phase2Candidate,
    Phase2Verdict,
    PremiseCandidate,
    assert_not_fireworks,
)

__all__ = [
    "DEFAULT_RACE_ARMS",
    "IdeationPrompt",
    "JEPAConcept",
    "JEPAConceptBundle",
    "PRIOR_FORMS",
    "Phase2Batch",
    "Phase2Candidate",
    "Phase2Verdict",
    "PremiseCandidate",
    "PriorSeed",
    "RACE_ARMS",
    "RenderedPrior",
    "STAGE_A_ARMS",
    "assert_not_fireworks",
    "load_eval_priors",
    "load_jepa_bundles",
    "run_ideation_race",
    "run_prior_ablation",
    "run_stage_a_bridge",
]
