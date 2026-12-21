"""Audiobook prosody and "Read It Aloud" probe diagnostics (E0 + E2).

Held-out evaluation and scientific probe utilities only — never wire as training rewards.
Heavy optional dependencies (``torch``, ``transformers``) are lazy-imported so CPU-only
environments can import and test all alignment, baseline, E2, and probe code.
"""

from __future__ import annotations

import importlib
from typing import Any

from writing_assistant.evals.prosody.helsinki import (
    CONTENT_POS,
    FUNCTION_POS,
    STRATA,
    HelsinkiToken,
    HelsinkiUtterance,
    WordMeta,
    deduplicate_test_utterances,
    load_helsinki_split,
    reconstruct_utterance_text,
    stratum_mask,
    tag_utterances_pos,
    word_majority_baseline,
)

# Lazy-exported CLI submodules (PEP 562) so `python -m writing_assistant.evals.prosody.<mod>`
# does not trigger a runpy RuntimeWarning from eager package-init imports.
_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "AlignedWordPair": ("crowdsourced", "AlignedWordPair"),
    "CrowdsourcedUtterance": ("crowdsourced", "CrowdsourcedUtterance"),
    "align_crowdsourced_to_helsinki": ("crowdsourced", "align_crowdsourced_to_helsinki"),
    "compute_agreement_metrics": ("crowdsourced", "compute_agreement_metrics"),
    "load_crowdsourced_annotations": ("crowdsourced", "load_crowdsourced_annotations"),
    "run_e2": ("crowdsourced", "run_e2"),
    "ATTENTION_KEYS": ("e0_extract", "ATTENTION_KEYS"),
    "aggregate_subwords_surprisal": ("e0_extract", "aggregate_subwords_surprisal"),
    "aggregate_token_matrix_to_words": ("e0_extract", "aggregate_token_matrix_to_words"),
    "align_words_to_subwords": ("e0_extract", "align_words_to_subwords"),
    "compute_vwa_norm_numpy": ("e0_extract", "compute_vwa_norm_numpy"),
    "extract_shards": ("e0_extract", "extract_shards"),
    "identify_sink_positions": ("e0_extract", "identify_sink_positions"),
    "parse_hidden_layers": ("e0_extract", "parse_hidden_layers"),
    "LoadedShards": ("e0_probe", "LoadedShards"),
    "evaluate_attention_metric": ("e0_probe", "evaluate_attention_metric"),
    "evaluate_hidden_state_probes": ("e0_probe", "evaluate_hidden_state_probes"),
    "load_extracted_shards": ("e0_probe", "load_extracted_shards"),
    "partial_spearman_rho": ("e0_probe", "partial_spearman_rho"),
    "run_e0_probe": ("e0_probe", "run_e0_probe"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        submod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(f"writing_assistant.evals.prosody.{submod_name}")
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONTENT_POS",
    "FUNCTION_POS",
    "STRATA",
    "HelsinkiToken",
    "HelsinkiUtterance",
    "WordMeta",
    "deduplicate_test_utterances",
    "load_helsinki_split",
    "reconstruct_utterance_text",
    "stratum_mask",
    "tag_utterances_pos",
    "word_majority_baseline",
    *_LAZY_EXPORTS.keys(),
]
