# CPU Anti-Slop & Corpus Homogenization Diagnostics (`writing_assistant.evals.cpu_diagnostics`)

Fast, 100% CPU-only **held-out evaluation diagnostics** for paired fiction JSONLs.
"Held-out" means these metrics are reported strictly for offline evaluation — **never wire
them into a GRPO reward loop**. Optimizing syntactic rarity, banning cliché names, or
maximizing embedding spread without a separate prose-quality gate causes models to game the
metric (Goodhart collapse) while degrading story quality.

## Install

```bash
uv sync --extra evals   # or: uv sync --group dev
```

This installs pure-CPU dependencies (`scikit-learn`, `spacy` + `en_core_web_sm`, `numpy`,
`pyarrow`, `xgboost-cpu`) with no CUDA/GPU packages.

## Supported inputs

- **Paired `dev41` JSONLs** (`--left`, `--right`): auto-detects `prose_text` when present,
  otherwise falls back to `prose_excerpt` (flagging the run as truncated). Pairs rows on
  `task_id` (falling back to `situation_id`), and compares only the matched pair intersection
  so unmatched rows cannot skew deltas. Also records full `prose_words` metadata when excerpts
  are truncated.
- **Paired `pilot` JSONLs** (e.g. `pilot-v2` `before_generations.jsonl` vs
  `after_generations.jsonl`, any filenames accepted): auto-detects the `prose` field, pairs
  rows on `(prompt_id, sample_idx)`, and groups samples that share a `prompt_id` to compute
  within-prompt Single-Cluster Rate (SCR).
- **Optional precomputed embeddings** (`--left-embeddings`, `--right-embeddings`): accepts
  2D float `.npy` arrays or `.npz` archives (auto-reads keys `embeddings`, `emb`, `matrix`,
  `X`, `arr_0`, or `--npz-key`), in the same row order as the matching JSONL. When omitted,
  computes a deterministic CPU TF-IDF + `TruncatedSVD` fallback (`random_state=42`, up to 128
  dims, L2-normalized).

## What each metric measures

| Metric | What it measures | What it compares against | What higher / lower means | Primary reference |
|---|---|---|---|---|
| **Shaib POS syntactic templates** (`template_rate`, `templates_per_token`) | Repeated 5-tag Penn Treebank POS sequences (`en_core_web_sm` CPU tagger) appearing at least `--min-template-count` times across the corpus. `template_rate` = mean distinct templates per story; `templates_per_token` normalizes by story token count. | Paired run (and ideally a length-matched human corpus floor, e.g. PG-19) | **Lower** = fewer reused syntactic skeletons. Acts as an instruct-model fingerprint, not a binary slop score; always compare at matched text length. | Shaib et al., EMNLP 2024 (`arXiv:2407.00211v2`); COLM 2026 (`arXiv:2509.19163v3`) |
| **Gzip compression ratio** (`orig_bytes / gzip_bytes`) | Compressibility of the concatenated corpus text (and per-story mean) | Paired run of matched length | **Lower** = less repetitive text | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **ROUGE-L homogenization** | Mean pairwise word-level longest-common-subsequence F1 across all story pairs within one run (plus within-prompt vs across-prompt breakdown when multi-sample) | Paired run | **Lower** = less shared phrasing across stories | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **N-gram diversity** | Sum of corpus-level `distinct-1 + distinct-2 + distinct-3 + distinct-4` (unique n-grams / total n-grams) | Paired run | **Higher** = more varied wording | Shaib et al., 2024 (`arXiv:2403.00553v3`) |
| **Elias 11-token collapse rate** | Whole-word, case-insensitive hit rate (% of stories containing ≥1 token), rate per 1k words, and parts per million (PPM = rate/1k × 1000) for: `lighthouse`, `mara`, `elias`, `elara`, `keeper`, `baker`, `mayor`, `clockmaker`, `fisherman`, `librarian`, `conductor` | Human WritingPrompts floor (`42.42 PPM` combined) vs unconstrained LLM dumps (`88.3%` of stories hit ≥1 token) | **Lower** = less post-training fiction mode collapse. Watch for spikes after training steps; never train a banlist on these tokens. | Hamilton & Mimno, 2026 (`arXiv:2605.26492v1`, Fig. 1 & Tables 5–6) |
| **Single-Cluster Rate (SCR), cosine spread, and Vendi score** | Average-linkage agglomerative clustering on cosine distance `1 - cos` at similarity threshold `--scr-tau` (default `0.85`, plus 0.70–0.90 sweep) and word-bigram Jaccard clustering (`tau=0.40`). SCR = fraction of multi-sample prompts whose samples merge into 1 cluster. Vendi = `exp(entropy)` of eigenvalues of the cosine Gram matrix (effective number of distinct stories). | Paired run, plus across-prompt pairwise cosine as a different-prompt null | **Lower SCR / lower mean pairwise cosine / higher Vendi** = less collapse and broader spread | Alignment Tax (`arXiv:2603.24124v2`); Hivemind reeval (`arXiv:2609.33936v2`); Vendi (`arXiv:2210.02410v2`) |
| **Surface craft sanity checks** | Paired word-count delta (catches length gaming that distorts per-1k rates or detector scores), `not <1–90 chars>, but` antithesis rate per 1k words (strict & broad contraction forms), and ATX Markdown heading (`# ...`) story hit rate + rate per 1k words | Paired run | Watch word delta for length drift; **lower** `not ..., but ...` and Markdown heading bleed = cleaner fiction prose | Surface prose sanity checks |

## Usage

```bash
# Paired pilot or dev41 JSONLs (TF-IDF/SVD CPU fallback)
uv run python -m writing_assistant.evals.cpu_diagnostics.score_jsonl \
  --left path/to/baseline.jsonl --left-label baseline \
  --right path/to/candidate.jsonl --right-label candidate \
  --out-dir path/to/output-dir

# Optional: pass precomputed Jina embeddings (.npy or .npz) aligned to JSONL rows
uv run python -m writing_assistant.evals.cpu_diagnostics.score_jsonl \
  --left path/to/baseline.jsonl --left-embeddings path/to/baseline_jina.npy \
  --right path/to/candidate.jsonl --right-embeddings path/to/candidate_jina.npy \
  --out-dir path/to/output-dir
```

## Outputs

Writes two files inside `--out-dir`:
- `report.json` — full structured metrics, top repeated POS templates, per-token Elias counts,
  threshold sweeps, and `right - left` deltas (`--report-name` overrides the filename).
- `README.md` — plain-English summary table with delta directions and metric explanations.
