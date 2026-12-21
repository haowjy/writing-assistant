# Long-Form Structural & Rolling Multi-Chapter Evaluation Harness (`evals/longform_structural`)

Resumable, OpenAI-compatible, **held-out diagnostic harnesses** for evaluating both
3,000–5,000 word short stories/chapters (`run_eval.py`) and **15k–100k+ word rolling
multi-chapter manuscripts** (`rolling_chapters.py`, default 5 chapters ≈ 15k words; scales
to 30+ chapters ≈ 90k–100k+ words). Local feature encoding, XGBoost scoring, quote
verification, deterministic POV-leak checks, `evals/cpu_diagnostics` drift tracking, and
`--mock` runs execute **100% on CPU**; live generation and annotation point at configurable
OpenAI-compatible endpoints (`--writer-url`, `--annotator-url`).

> **Held-out diagnostics only.** Never wire StoryScope features, XGBoost `p(human)`,
> ConStory CED, Curse-of-Knowledge POV leak rates, or chapter-drift metrics into a GRPO
> reward loop. CraftAlign (`arXiv:2608.01377`) shows that editors nudged toward targeted
> StoryScope features shift 55% of targets while causing 14% unintended drift on other
> narrative features — making scalar optimization easy to game. Report the full vectors and
> breakdowns offline instead.

## Install & fetch pinned MIT assets

```bash
uv sync --extra evals   # or: uv sync --group dev

# Clones and verifies exact pinned MIT commits (requires git + network on first run, ~90 MB)
uv run python -m evals.longform_structural.assets --ensure
```

Default cache path: `/data/jimyao/research/writing-assistant/eval-assets/` (override with
`--assets-dir` on both `assets` and `run_eval`). Assets are required for both live and `--mock`
runs (StoryScope taxonomy + `binary_narrative.json` + ConStory prompt templates):
- `jenna-russell/storyscope` @ `b82d93534ab25dbf20dfe902c21e77d0b0602ca1` (MIT)
- `Picrew/ConStory-Bench` @ `3f4195adda94d977ad9bd56f58ec51eaf1a1cd93` (MIT)

## Components & what each metric measures

1. **StoryScope 30-core vector + frozen CPU XGBoost scorer (`storyscope_scorer.py`)**
   - **30-core vector (`storyscope_core30.json`):** The 30 narrative features from Table 16 of
     Russell et al. (COLM 2026, `arXiv:2604.03136v6`) that best separate human Books3 anthology
     stories from five 2026 LLMs (Claude Sonnet 4.6, GPT-5.4, Gemini 3 Flash, DeepSeek V3.2,
     Kimi K2.5). Covers thematic explicitness/moralizing, embodied sensory clichés, plot
     streamlining (e.g. missing subplots, internal-acceptance endings), named intertext,
     reader address, chronological discontinuity (anachrony), and moral ambivalence. Reported
     side-by-side against Table 16 human and AI means in `report.json` and `README.md`.
   - **Frozen XGBoost `p(human)` (`binary_narrative.json`):** The pretrained CPU XGBoost
     classifier shipped by StoryScope over its 265 non-style narrative features (multi-select
     features expand to one binary column per option, producing 410 encoded columns matching
     `storyscope/utils/feature_encoder.py`). "Frozen" means the classifier weights are never
     retrained on our outputs. Treat `p(human)` (0–1) as a **ranking signal** (higher = closer
     to StoryScope's human structural profile than its five 2026 AI models), not a calibrated
     probability of human authorship.
   - **Extraction modes (`--storyscope-mode`):**
     - `narrative_265` *(default)*: extracts all 9 non-style NarraBench dimensions (265 features)
       so both the 30-core vector and XGBoost `p(human)` are produced.
     - `full_304`: extracts all 10 dimensions including `style` (304 features); XGBoost still
       scores the 265 narrative slice.
     - `core30_only`: extracts only the 30 core features (skips XGBoost `p(human)`).
   - **Checkpointing:** Writes atomic per-story JSON files under `<checkpoint-dir>/storyscope/`
     after every completed NarraBench dimension (bound to story content hash, mode, and
     annotator model/URL). Re-running the exact same command resumes from the next unfinished
     dimension.

2. **ConStory-Checker CED wrapper (`constory_checker.py`)**
   - Scans each story across **5 categories / 19 subtypes** (Character Consistency, Factual &
     Detail Consistency, Narrative & Style, Timeline & Plot Logic, World-building & Setting)
     from Li et al. (ACL 2026 Findings, `arXiv:2603.05890`).
   - Annotator returns structured JSON with **span-quoted evidence** (`exact_quote`,
     `contradiction_pair`, locations, context). Normalizes upstream's `duration_contradictions`
     prompt key into `duration_timeline_contradictions` (and `skill_fluctuations` into
     `skill_power_fluctuations`) so no errors are silently dropped.
   - **Metrics (lower = fewer consistency bugs):**
     - `ced_subtype` *(official ConStory CED)*: number of active error subtypes per 10,000
       whitespace-split words (`errors / (words / 10_000)`), matching `constory/metrics.py`.
     - `ced_instance`: total extracted error instances per 10,000 words.
     - `ced_verified_instance`: instances whose `exact_quote` matches a literal substring of
       the story per 10,000 words.
     - **Positional counts (`early`, `middle`, `late`, `unlocated`):** counts how many
       extracted errors fall in each third of the story by character offset of `exact_quote`,
       surfacing late-story coherence drift.
   - **Checkpointing:** Writes atomic per-story JSON files under `<checkpoint-dir>/constory/`
     after every completed category (bound to story content hash and annotator settings).

3. **Held-out 3k–5k word prompt panel (`prompts_3k_5k.jsonl`, N = 20)**
   - Explicitly stratified across **8 fiction genres**, **POV × tense**, and **3 structural
     writing tasks** (`complete_short_story`, `chapter_continuation_from_kb`,
     `story_plan_to_execution`).
   - Verified **0 overlap** (exact normalized text and 8-word shingle intersection) against
     `dev41`, `pilot-v2` (train & eval), and `data-v2` (creative-priming judge pairs and
     lane4-nonfiction prompts), plus 0 Elias 11-token triggers inside the prompts themselves.
     Enforced by `tests/test_eval_longform_structural.py::test_prompts_3k_5k_panel_structure_diversity_and_zero_leakage`.

---

## Prompt Panel Distribution Summary (`prompts_3k_5k.jsonl`, N = 20)

### 1. Genre coverage (8 buckets)

| Genre bucket | Count | Prompts | Notes |
|---|---:|---|---|
| Literary / contemporary realism (`literary_contemporary`) | 3 | `lf3k_02`, `lf3k_03`, `lf3k_04` | Hospital realism, reverse-chronology family orchard, ecological naturalism |
| Mystery / thriller (`mystery_thriller`) | 3 | `lf3k_06`, `lf3k_11`, `lf3k_13` | Archival bibliographic mystery, municipal grid thriller, port procedural |
| Historical (`historical`) | 2 | `lf3k_01`, `lf3k_07` | 1924 Chesapeake oyster audit, 1953 Kyushu wood-fired kiln |
| Sci-Fi / Hard SF (`scifi_hard_sf`) | 3 | `lf3k_05`, `lf3k_17`, `lf3k_20` | Orbital salvage arbitration, Europa melt-probe, relativistic relay clocks |
| Fantasy (`fantasy`) | 3 | `lf3k_09`, `lf3k_14`, `lf3k_15` | **2 non-LitRPG** (`09` folk weir-law, `15` crown-glass guild) + **1 web-serial / progression** (`14` furnace-refining cultivation, no stat pop-ups) |
| Horror / weird (`horror_weird`) | 2 | `lf3k_08`, `lf3k_16` | Unreliable surveyor / shifting peat monuments, weird municipal culvert |
| Comedy / satire (`comedy_satire`) | 2 | `lf3k_12`, `lf3k_18` | Literary translator rivalry, municipal express-bus hearing farce |
| Romance / interpersonal drama (`romance_interpersonal`) | 2 | `lf3k_10`, `lf3k_19` | Brahms trio rehearsal secrets, storm-delayed Oban–Mull ferry reunion |

### 2. POV & tense coverage

| POV × Tense | Count | Prompts |
|---|---:|---|
| 1st-person past (`first_person` / `past`) | 4 | `lf3k_03`, `lf3k_08`, `lf3k_12`, `lf3k_20` |
| 1st-person present (`first_person` / `present`) | 4 | `lf3k_14`, `lf3k_16`, `lf3k_17`, `lf3k_19` |
| 3rd-person close (`third_person_close` — 4 past, 1 present) | 5 | `lf3k_01`, `lf3k_07`, `lf3k_09`, `lf3k_11` *(present)*, `lf3k_15` |
| 3rd-person alternating / ensemble (`third_person_ensemble` — 3 past, 1 present) | 4 | `lf3k_02`, `lf3k_05`, `lf3k_10` *(present)*, `lf3k_13` |
| Epistolary archival dossier (`epistolary_dossier` / `mixed`) | 1 | `lf3k_06` |
| Screenplay format (`screenplay` / `present`) | 1 | `lf3k_18` |
| Non-human sensory POV / *Umwelt* (`nonhuman_umwelt` / `present`) | 1 | `lf3k_04` |

### 3. Structural task coverage

| Structural task (`task_type`) | Count | Prompts | What it tests |
|---|---:|---|---|
| `complete_short_story` | 12 | `01`, `02`, `03`, `04`, `06`, `08`, `10`, `12`, `15`, `17`, `19`, `20` | Full 3k–5k arc, non-linear time, setup-payoff, subtext, non-tidy endings |
| `chapter_continuation_from_kb` | 4 | `05`, `09`, `13`, `14` | Multi-scene continuation from an inline Story Bible / KB with committed canon, numeric/rule constraints, and strict POV knowledge boundaries |
| `story_plan_to_execution` | 4 | `07`, `11`, `16`, `18` | Dramatizing a 4–5 beat outline into full scenes without summarizing beats or dropping parallel subplots |

### 4. Leakage verification (`0 overlap`)

Checked automatically in `tests/test_eval_longform_structural.py` against all five local corpora:
- `dev41` (`/data/jimyao/research/writing-assistant/blog-data/explorer-src/eval_dev41.jsonl`)
- `pilot-v2` train (`/data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/train_schedule.json`)
- `pilot-v2` eval (`/data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/eval_before_after/before_generations.jsonl`)
- `data-v2` judge pairs (`/data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2/*.jsonl`)
- `data-v2` nonfiction prompts (`/data/jimyao/research/writing-assistant/lane4-nonfiction/data-v2/rl_prompts.jsonl`)

Verification checks: **0 exact normalized prompt matches**, **0 overlapping 8-word shingles**, and **0 Elias 11-token triggers** in any prompt.

---

## Usage

Input JSONL rows need a story ID (`story_id`, `prompt_id`, `task_id`, `id`, or
`generation_key`; override with `--id-field`) and story text (`story`, `generated_story`,
`prose`, `prose_text`, `text`, or `content`; override with `--text-field`).

### 1. Offline CPU verification with `--mock`

Replaces only the LLM annotator calls with a deterministic CPU mock while exercising real
StoryScope multi-hot encoding, frozen XGBoost `binary_narrative.json`, ConStory span
verification, checkpointing, and report generation:

```bash
uv run python -m evals.longform_structural.run_eval \
  --input path/to/stories.jsonl \
  --mock \
  --out-dir /tmp/longform-mock-eval
```

### 2. Live run against an OpenAI-compatible annotator endpoint

Points at any OpenAI-compatible `/chat/completions` server (such as a local vLLM server or
API host). Pass `--api-key` or set `ANNOTATOR_API_KEY` (defaults to `EMPTY` for local
endpoints; `OPENAI_API_KEY` is only used automatically for `api.openai.com`). Re-run the exact
same command with the same `--checkpoint-dir` to resume after an interruption:

```bash
uv run python -m evals.longform_structural.run_eval \
  --input path/to/generated_stories_3k_5k.jsonl \
  --annotator-url http://127.0.0.1:8000/v1 \
  --annotator-model Qwen/Qwen3-32B \
  --storyscope-mode narrative_265 \
  --checkpoint-dir path/to/run-out/checkpoints \
  --out-dir path/to/run-out
```

Writes `report.json` and a plain-English `README.md` into `--out-dir`.

---

## Rolling Multi-Chapter Eval Harness (`rolling_chapters.py`, 15k–100k+ words)

Generates and scores multi-chapter manuscripts chapter-by-chapter from a seed Story Bible and
an explicit **2-layer Story KB**, scaling from 5-chapter (~15k-word) canaries up to 30+
chapter (~90k–100k+ word) novels/serials.

### 1. Explicit 2-Layer Story KB Schema

Each seed bible and per-chapter KB snapshot stores five structured fields:

| Field | Role | Invariants enforced by `apply_kb_update` |
|---|---|---|
| `committed_canon` | Settled world rules, events, setting, and character facts (`fact_id`, `category`, `visibility`, `source_chapter`, `fact`) | New facts are added only when backed by a verbatim `evidence_quote` located in the chapter prose. |
| `tentative_ideas` | Uncommitted author brainstorms (`idea_id`, `status`, `idea`, `notes`) | **Never injected into writer prompts** (in either `strict` or `full` POV scoping) and **never auto-promoted** into `committed_canon`. Attempted promotions are blocked and logged in `blocked_promotion_attempts`. |
| `character_knowledge` | Per-character `role`, `known_facts`, and `hidden_secrets` (`secret_id`, `holder`, `fact`, `leak_markers`, `learned_in_chapter`) | A `hidden_secret` marks `learned_in_chapter` only when an explicit on-page reveal cites a verbatim `evidence_quote` in the chapter. |
| `active_threads` | Open setups-to-payoff (`thread_id`, `description`, `setup_chapter`, `status`, `resolved_chapter`, `payoff_evidence`) | Resolving an open thread requires a verbatim `payoff_evidence` quote from the chapter. |
| `timeline_anchors` | Chronological checkpoints (`anchor_id`, `when`, `event`, `chapter`) | New chapter anchors require a verbatim `evidence_quote`. |

### 2. Rolling Generation Loop, POV Scoping (`arXiv:2610.17327`), & Checkpointing

- **`--pov-scoping strict` *(default)*:** Passes only `committed_canon` visible to the active POV
  character plus that character's `known_facts`, withholding `hidden_secrets` and other
  characters’ private knowledge. Summaries, closing excerpts and generated threads and
  anchors come only from the same POV. Public canon carries shared events between POVs.
- **`--pov-scoping full`:** Deliberately includes omniscient character knowledge and
  `hidden_secrets` in context with an instruction not to let the POV character act on them,
  reproducing the Curse-of-Knowledge contrast from Zhang (`arXiv:2610.17327`) so you can measure
  leak-rate reduction between `full` and `strict`.
- **Bounded rolling context (30+ chapters):** Keeps the most recent 5 chapter summaries in full
  plus the closing ~350 words of the previous chapter, while compacting older chapters into
  one-line ledger entries. The ledger and KB still grow with chapter count.
- **Per-chapter atomic resume:** Saves `<checkpoint-dir>/rolling/<bible_id>__<pov_scoping>__<run_hash>/chapter_NNN.json`
  across three atomic stages (`drafted` → `kb_updated` → `completed`). Re-running the same
  command resumes from the last completed stage without regenerating finished chapters.

### 3. Multi-Chapter Scoring Columns

1. **ConStory-Checker (CED) on the stitched full manuscript:** Runs the 5-category / 19-subtype
   checker across all stitched chapters, mapping each verified quote back to its chapter number
   (`chapter_error_counts`) alongside early/middle/late thirds and subtype/instance CED per 10k words.
2. **Curse-of-Knowledge POV leak check:** Combines a deterministic `leak_markers` scan (respecting
   pre-reveal character offsets if a secret is legitimately learned mid-chapter) with a
   quote-verified LLM-assisted semantic leak check.
3. **Chapter-to-chapter voice & homogenization drift (`Ch.1 → Ch.N`):** Runs `evals/cpu_diagnostics`
   per chapter and across the manuscript: intra-chapter and cross-chapter Shaib POS template density,
   Elias 11-token rate, per-chapter and cumulative gzip compression ratio, n-gram diversity
   (`distinct_1..4`), `not ..., but ...` rate, TF-IDF cosine to Ch.1 and adjacent chapters,
   bigram Jaccard, adjacent ROUGE-L F1, manuscript SCR/Vendi, plus an optional **LUAR**
   authorship-embedding trajectory (`--luar-embeddings path/to/chapter_vecs.npy` or Python
   `luar_embedder` hook; stays cleanly disabled on CPU when not configured).

### 4. Stratified Seed Bibles (`seed_bibles.jsonl`, N = 6)

| Bible ID | Genre Bucket | Subgenre | POV / Tense | POV Cast | Asymmetric Secrets & Constraints |
|---|---|---|---|---|---|
| `rc_01_cedar_estate` | `literary_contemporary` | Contemporary family drama | 3rd alternating / past | Hannah, Owen | Sibling estate inventory; forged forbearance extension, earnest deposit check, hidden codicil |
| `rc_02_verdigris_ledger` | `mystery_thriller` | Arson procedural mystery | 1st / past | Samira Haddad | Foundry fire forensics; culprit bronze-for-zinc swap, witness foglamp sighting, adjuster wire |
| `rc_03_saffron_treaty` | `historical` | 1547 Genoese political intrigue | 3rd close / past | Lorenzo Cattaneo | Period chancery & coin constraints; bribed harbor pilot, hollowed lead-bulla cipher |
| `rc_04_lagrange_greenhouse` | `scifi_hard_sf` | Hard SF orbital colony | 3rd ensemble / past | Dr. Mei-Ling Zhou, Chief Engineer Tariq Mansour | L5 torus (0.38g, 14 ppm nitrate rule, T-72h clock); unauthorized cyanobacteria vs scrubber ammonia bypass |
| `rc_05_saltstone_compact` | `fantasy` | Secondary-world artisan (non-LitRPG) | 3rd close / past | Tavin Orv | Three Rules of Blood-Lime Masonry (no game stats); hidden stable siphon vs hollow keystone oath-debt |
| `rc_06_kelp_current_umwelt` | `horror_weird` | Non-human *Umwelt* weird fiction | Non-human 1st / present | Ochre-Arm | Giant Pacific octopus chemoreception & polarization *Umwelt*; hidden surface cable-fault survey & ROV |

Verified in `tests/test_eval_rolling_chapters.py`: **0 exact or 8-word shingle overlap** against
`dev41`, `pilot-v2` (train & eval), `data-v2` (judge pairs & nonfiction prompts), and
`prompts_3k_5k.jsonl`; **0 Elias 11-token triggers**; and **0 `leak_marker` contamination** in
any strict chapter prompt.

### 5. Rolling Harness Usage

```bash
# 1. Offline CPU 15k-word (5-chapter) canary mock run
uv run python -m evals.longform_structural.rolling_chapters \
  --bible-ids rc_01_cedar_estate \
  --num-chapters 5 \
  --pov-scoping strict \
  --mock \
  --mock-words-per-chapter 3000 \
  --out-dir /tmp/rolling-mock-strict

# 2. Live multi-chapter run (strict vs full POV scoping against OpenAI-compatible servers)
uv run python -m evals.longform_structural.rolling_chapters \
  --num-chapters 5 \
  --pov-scoping strict \
  --writer-url http://127.0.0.1:8000/v1 \
  --writer-model my-writer-checkpoint \
  --annotator-url http://127.0.0.1:8001/v1 \
  --annotator-model Qwen/Qwen3-32B \
  --checkpoint-dir path/to/rolling-run/checkpoints \
  --out-dir path/to/rolling-run
```

Re-run with the same `--checkpoint-dir` to resume after an interruption or to extend a 5-chapter
canary into a 10–30+ chapter manuscript. The chapter count is a stopping point, not a writer instruction. Writes `report.json` and `README.md` into `--out-dir`.
