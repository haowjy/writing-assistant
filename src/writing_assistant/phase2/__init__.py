"""Phase 2 character-sheet JEPA, trajectory dynamics, and Wave 2 ablation exports."""

from __future__ import annotations

import importlib
from typing import Any

_JEPA_ABLATION_EXPORTS: frozenset[str] = frozenset({
    "CHECKPOINT_SCHEMA_VERSION",
    "VARIANT_NAMES",
    "AblationConfig",
    "AblationDataset",
    "AblationTrajectory",
    "Flat512TCLeWMVariant",
    "JEPAAblationModel",
    "LRC2StreamVariant",
    "MacroEarlyStopper",
    "V5Slots6Variant",
    "V5Slots11Variant",
    "VariantName",
    "build_ablation_model",
    "build_synthetic_ablation_dataset",
    "compute_macro_source_metric",
    "compute_slot_provenance",
    "evaluate_ablation_decision",
    "has_per_id_residual_table",
    "infer_build_track",
    "is_real_semantic_embedder",
    "load_ablation_trajectories",
    "render_ablation_summary_md",
    "run_ablation_suite",
})

__all__ = sorted(_JEPA_ABLATION_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _JEPA_ABLATION_EXPORTS:
        mod = importlib.import_module(".jepa_ablations", __name__)
        value = getattr(mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _JEPA_ABLATION_EXPORTS)
