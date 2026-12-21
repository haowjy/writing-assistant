# 3k–5k Word Long-Form Structural Evaluation Harness (`evals/longform_structural`)

Resumable, OpenAI-compatible, **held-out diagnostic harness** for evaluating 3,000–5,000 word
short stories and chapters once post-RL checkpoints are ready.

> **Held-out diagnostics only.** Do not wire StoryScope features, XGBoost `p(human)`, or
> ConStory CED into a GRPO reward loop. CraftAlign (`arXiv:2608.01377`) shows that targeted
> StoryScope features are farmable with 14% non-target drift; report the 30-core vector and
> CED category breakdown instead.

## Components

1. **StoryScope 30-core + frozen CPU XGBoost scorer (`storyscope_scorer.py`)**
   - Uses MIT `jenna-russell/storyscope` pinned at `b82d93534ab25dbf20dfe902c21e77d0b0602ca1`
     cached under `/data/jimyao/research/writing-assistant/eval-assets/storyscope/`.
   - **What it measures:**
     - **30-core vector** (`storyscope_core30.json`, Table 16 of Russell et al., COLM 2026,
       `arXiv:2604.03136v6`): 30 structural features across thematic explicitness, embodied
       sensory performativity, structural streamlining, intertextual richness, reader address,
       temporal complexity (anachrony), and narrative diversity. Compares your model's vector
       against Table 16's Books3 human and 5-LLM AI means.
     - **Frozen XGBoost `p(human)` (`binary_narrative.json`)**: CPU-only XGBoost score over
       the 265 non-style narrative features (410 multi-hot encoded columns matching
       `storyscope/utils/feature_encoder.py`). **Higher (closer to 1.0)** means the story's
       narrative structure resembles human short stories more than the five 2026 AI models in
       StoryScope.
   - **Checkpointing:** Atomic per-story JSON checkpoints updated after every completed dimension
     so an interrupted run resumes without re-querying completed dimensions.

2. **ConStory-Checker CED wrapper (`constory_checker.py`)**
   - Uses MIT `Picrew/ConStory-Bench` pinned at `3f4195adda94d977ad9bd56f58ec51eaf1a1cd93`
     cached under `/data/jimyao/research/writing-assistant/eval-assets/constory-bench/`.
   - **What it measures:** Span-quoted narrative consistency bugs across **5 categories / 19 subtypes**
     (Character Consistency, Factual & Detail Consistency, Narrative & Style, Timeline & Plot Logic,
     World-building & Setting), normalized to **Consistency Error Density (`CED = errors / (words / 10,000)`)**
     from Li et al. (ACL 2026 Findings, `arXiv:2603.05890`).
   - Reports official subtype-level CED (matching upstream `constory/metrics.py`), instance-level CED,
     quote-verified CED (checks whether each `exact_quote` actually appears in the story), and
     early/middle/late third positional counts. Handles upstream's `duration_contradictions` prompt
     key alias cleanly. **Lower CED means fewer contradictions.**

3. **Held-out 3k–5k word prompt panel (`prompts_3k_5k.jsonl`)**
   - 16 original prompts designed for 3,000–5,000 word stories spanning historical realism,
     hard sci-fi, epistolary mystery, folk fantasy, civic thriller, domestic tragicomedy, and
     non-human Umwelt fiction across 1st-person (unreliable & retrospective), 3rd-person close,
     3rd-person rotating ensemble, epistolary dossier, and non-human sensory POVs.
   - Verified **0 overlap** against `dev41`, `pilot-v2` (train & eval), and `data-v2`.

## Usage

### 1. Ensure pinned MIT assets are cached locally

```bash
uv run python -m evals.longform_structural.assets --ensure
```

### 2. Offline CPU verification with `--mock`

```bash
uv run python -m evals.longform_structural.run_eval \
  --input stories.jsonl \
  --mock \
  --out-dir /tmp/longform-mock-eval
```

### 3. Live run against an OpenAI-compatible annotator endpoint

```bash
uv run python -m evals.longform_structural.run_eval \
  --input generated_stories_3k_5k.jsonl \
  --annotator-url http://127.0.0.1:8000/v1 \
  --annotator-model Qwen/Qwen3-32B \
  --storyscope-mode narrative_265 \
  --checkpoint-dir /data/jimyao/research/writing-assistant/eval-runs/my-run/checkpoints \
  --out-dir /data/jimyao/research/writing-assistant/eval-runs/my-run
```
