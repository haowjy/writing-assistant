"""CPU-only anti-slop and corpus homogenization diagnostics.

Held-out evaluation diagnostics only — never wire these metrics as GRPO rewards.

Primary references:
- Shaib et al., EMNLP 2024, "Detection and Measurement of Syntactic Templates in
  Generated Text" (arXiv:2407.00211v2) and "Standardizing the Measurement of Text
  Diversity" (arXiv:2403.00553v3).
- Hamilton & Mimno, 2026, "Elias in the Lighthouse, Again? Diagnosing Low Diversity
  in LLM Stories" (arXiv:2605.26492v1).
- Alignment Tax, 2026 (arXiv:2603.24124v2); Hivemind reeval, Schaeffer et al. 2026
  (arXiv:2609.33936v2); Friedman & Dieng, 2022, Vendi Score (arXiv:2210.02410v2).
"""

from writing_assistant.evals.cpu_diagnostics.io import (
    LoadedCorpus,
    StoryRecord,
    atomic_write_json,
    load_embeddings,
    load_jsonl_corpus,
    pair_corpora,
)
from writing_assistant.evals.cpu_diagnostics.metrics import (
    ELIAS_CORE_TOKENS,
    EMOTION_LABELS,
    FILTER_VERBS_BROAD,
    FILTER_VERBS_PERCEPTION,
    LEXICAL_CONTENT_POS,
    compare_corpora,
    compute_aistoryhub_cliches,
    compute_elias_collapse,
    compute_filter_and_emotion_rates,
    compute_lexical_alternation,
    compute_moral_ending_rate,
    compute_scr_and_spread,
    compute_shaib_metrics,
    compute_surface_craft,
    encode_token_sequences,
    jaccard_bigram_sim_matrix,
    l2_normalize_rows,
    rougel_f1,
    score_corpus,
    tag_pos_documents,
    tfidf_cosine_matrix,
    tokenize_words,
)

__all__ = [
    "ELIAS_CORE_TOKENS",
    "EMOTION_LABELS",
    "FILTER_VERBS_BROAD",
    "FILTER_VERBS_PERCEPTION",
    "LEXICAL_CONTENT_POS",
    "LoadedCorpus",
    "StoryRecord",
    "atomic_write_json",
    "compare_corpora",
    "compute_aistoryhub_cliches",
    "compute_elias_collapse",
    "compute_filter_and_emotion_rates",
    "compute_lexical_alternation",
    "compute_moral_ending_rate",
    "compute_scr_and_spread",
    "compute_shaib_metrics",
    "compute_surface_craft",
    "encode_token_sequences",
    "jaccard_bigram_sim_matrix",
    "l2_normalize_rows",
    "load_embeddings",
    "load_jsonl_corpus",
    "pair_corpora",
    "rougel_f1",
    "score_corpus",
    "tag_pos_documents",
    "tfidf_cosine_matrix",
    "tokenize_words",
]
