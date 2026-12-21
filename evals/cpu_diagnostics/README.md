# CPU Anti-Slop & Corpus Homogenization Diagnostics (`evals/cpu_diagnostics`)

Fast, 100% CPU-only **held-out evaluation diagnostics** for paired fiction JSONLs (`dev41` or `pilot`).

> **Do not wire any of these metrics as GRPO rewards.** Optimizing POS rarity, banning Elias words,
> or maximizing embedding spread without a quality gate leads to Goodhart collapse.

## Supported inputs

- **Paired `dev41` JSONLs** (`--left`, `--right`): auto-detects `prose_text` (preferred) or `prose_excerpt`
  and pairs rows on `task_id` (falling back to `situation_id`). Also records full `prose_words` metadata
  when `prose_excerpt` is truncated.
- **Paired `pilot` JSONLs** (`before_generations.jsonl`, `after_generations.jsonl`): auto-detects `prose`,
  pairs rows on `(prompt_id, sample_idx)`, and groups multi-sample prompts for within-prompt SCR.
- **Optional precomputed embeddings** (`--left-embeddings`, `--right-embeddings`, `.npy` or `.npz`):
  reuses existing Jina embedding matrices when available, or falls back to CPU TF-IDF + TruncatedSVD.

## What each metric measures

| Metric | What it measures | What it compares against | What higher / lower means | Primary reference |
|---|---|---|---|---|
| **Shaib POS syntactic templates** (`template_rate`, `templates_per_token`) | Repeated 5-tag Penn Treebank POS patterns (`en_core_web_sm` tagger) across the corpus | Paired run (and ideally a length-matched human book floor) | **Lower** = fewer reused syntactic skeletons. Instruct-model fingerprint, not a binary slop score. | Shaib et al., EMNLP 2024 (`arXiv:2407.00211v2`); COLM 2026 (`arXiv:2509.19163v3`) |
| **Gzip compression ratio** (`orig / compressed`) | How compressible the concatenated corpus is | Paired run of matched length | **Lower** = less repetitive text | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **ROUGE-L homogenization** | Mean pairwise longest-common-subsequence F1 across stories | Paired run (plus within-prompt vs across-prompt when multi-sample) | **Lower** = less shared phrasing across stories | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **N-gram diversity** | Sum of `distinct-1 + distinct-2 + distinct-3 + distinct-4` | Paired run | **Higher** = more varied phrasing | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **Elias 11-token collapse rate** | Hit rate, rate per 1k words, and PPM for `lighthouse`, `mara`, `elias`, `elara`, `keeper`, `baker`, `mayor`, `clockmaker`, `fisherman`, `librarian`, `conductor` | Human WritingPrompts floor (42.42 PPM) vs unconstrained LLM dumps (88.3% story hit rate) | **Lower** = less post-training fiction mode collapse. Alarm only, never a banlist. | Hamilton & Mimno, 2026 (`arXiv:2605.26492v1`, Fig. 1 & Tables 5–6) |
| **Single-Cluster Rate (SCR) & cosine spread** | Agglomerative cosine clustering (`tau=0.85` + 0.70–0.90 sweep), word-bigram Jaccard SCR (`tau=0.40`), pairwise cosine stats, and Vendi score | Paired run + across-prompt cosine null (when multi-sample) | **Lower SCR / lower mean cosine / higher Vendi** = less collapse, broader spread | Alignment Tax (`arXiv:2603.24124v2`); Hivemind reeval (`arXiv:2609.33936v2`); Vendi (`arXiv:2210.02410v2`) |
| **Surface craft sanity checks** | Paired word-count delta, `not ..., but ...` rate per 1k words, and markdown heading rate | Paired run | Watch word delta for length gaming; **lower** `not ..., but ...` and markdown headings = cleaner fiction prose | Internal craft diagnostics |

## Usage

```bash
uv run python -m evals.cpu_diagnostics.score_jsonl \
  --left /data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/eval_before_after/before_generations.jsonl \
  --left-label before \
  --right /data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/eval_before_after/after_generations.jsonl \
  --right-label after \
  --out-dir /data/jimyao/research/writing-assistant/creative-priming/v0/evals/cpu-diagnostics-baseline/pilot-v2
```
