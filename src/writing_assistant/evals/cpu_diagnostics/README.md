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
`pyarrow`, `wordfreq`, `xgboost-cpu`) with no CUDA/GPU packages.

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

## Reading the word-level rates

The rates for clichés, filter verbs, named emotions and moral endings have no correct value. They move with genre,
style, mood and what the scene needs: a quiet first-person scene uses `felt` more than a chase does.

- **A human average is not a target.** Our human passages mix many kinds of writing, much of it amateur. In the
  `data-v2` prose pairs, the middle 80% of human passages run from 1.8 to 14.5 filter verbs per 1,000 words,
  and 77% of the AI passages fall inside that range. For named emotions, 94% of AI passages fall inside the human range.
- **Compare two runs on the same prompts**, so that genre, tone and scene are held fixed.
- **When two runs differ, read the passages behind the gap.** Whether a word earns its place is a judgment about that scene.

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
| **AIStoryHub 758-entry clichés & stock names** | Whole-word counts, rates per 1k words, and story hit rates from the bundled MIT-licensed `AIStoryHub_LLM_Cliche_Corpus` v1.7 (generated 2026-07-15, 758 entries): 86 `names_and_personas` (case-sensitive) + 512 literal `words_and_phrases` & `Fiction structural tells` (case-insensitive; 160 non-literal meta-descriptions skipped). Reports `red_confidence`, `all_literal`, `fiction_phrases`, and `names_and_personas` separately. | Paired run (`calib_pairs.jsonl` `prose_*`: red 0.26 H vs 1.02 AI/1k = 3.95x; all literal 1.50 H vs 2.75 AI/1k = 1.83x) | Higher = more stock phrases and names on the list, which can suit the genre. **A low rate does not mean clean prose:** `red_confidence` is near or below the human rate for `claude-sonnet-4.6`, `gpt-5.4`, `glm-5.2`, `gemma-4-26b` and `inkling-2-mini`; `qwen3-8b`, `deepseek-v3.2`, `gemini-3-flash` and `kimi-k2.5` drive the gap. Expect literal false positives on words like `fabric`, `bridge`, `anchor`, and `horizon`. About 8 of 20 sampled `red_confidence` hits were false. Never train a banlist on it. | LeBlanc (2025–2026), MIT License (`AIStoryHub/AIStoryHub_LLM_Cliche_Corpus`, v1.7) |
| **Filter verbs & named emotions** *(weak / descriptive)* | Rate per 1k words of perception filter verbs (`felt`, `saw`, `heard`, `smelled`, `noticed`, `realized`, `seemed`, etc.), broad filter verbs, and named emotion labels. | Paired run (`calib_pairs.jsonl` `prose_*`: perception filters 7.48 H vs 9.18 AI/1k = 1.23x, tense-confounded; named emotions **inverted** 4.90 H vs 3.60 AI/1k = 0.73x) | **Weak separator.** Neither direction is better. Both depend on tense, genre and scene. | Standard fiction-craft filter-word & emotion-label heuristics |
| **Moral / aphorism endings** *(weak / low-recall)* | Share of passages whose last sentence matches 5 regex families: gnomic openings (`Sometimes`, `In the end`, `The truth was`), lesson/reminder formulas (`a reminder that`, `taught him that`, `the road ahead`), `wasn't about X, it was Y`, `It takes...` / `To X is to Y`, and abstract-noun gnomic claims (`Grief is...`, `Silence leaves...`). | Paired run (`calib_pairs.jsonl` `prose_*` mid-scene excerpts: 0.3% H vs 1.0% AI, mostly literal FPs) | **Weak / low-recall.** Misses implicit/ironic/image-based morals, triggers on literal phrases, and is unreliable on mid-scene excerpts. | Regex aphorism heuristic (held-out diagnostic only) |
| **Zero-TTS lexical alternation** (`content_lag1_autocorr`, `negzipf_lag1_autocorr`, `wordlen_lag1_autocorr`, `clause_final_negzipf_cv`) | Per-passage lag-1 autocorrelation of content-word class (`{NOUN, VERB, ADJ, ADV, PROPN, NUM, INTJ}`), word character length, and English Zipf frequency (`wordfreq`), plus coefficient of variation of Zipf frequency on clause-final words. | Paired run (`calib_pairs.jsonl` `prose_*`: `content_lag1` `d=+0.615`, `negzipf_lag1` `d=+0.502`, replicated across 8/8 AI families) | **More negative lag-1 autocorrelation** = more mechanical function/content or rare/common alternation. Held-out cadence diagnostic only; never a target rate or training reward. | Audiobook-prosody probe (`audiobook-prosody-probe`) |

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
