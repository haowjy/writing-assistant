# Track 2 tag matrices

Build locally from the pinned archives; each command can be repeated to resume:

```sh
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build ao3
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build goodreads
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build tvtropes
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build games
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2 uv run python -m writing_assistant.priming.tags baseline ao3
```

The commands use `WA_DATA/creative-priming/v0/tags-v2/` (v2 regrouped matrices; v1 stays untouched under `tags/`), beneath the normal data root.
The game sources each have their own matrix under `tags-v2/games/`; their build and
baseline can also be called by source name. Steam consumes only a supplied `inbox/steam/apps.jsonl` and its receipt.
The source matrix waits until all IDs in the frozen top-25,000 `app_list.json`
are present in either `apps.jsonl` or `skipped.jsonl`, then pins the receipt and
inputs, excludes out-of-list apps, and retains vote counts keyed by tag ID. The importer pilot
under `tags/games/steam/pilot-181/` is not a source matrix or a loop surface.
BoardGameGeek is vocabulary-only and always logged absent here.
Wikidata reads the pinned QLever P136 export and receipt in
`tags/games/wikidata-input/` (or `tags-v2/games/wikidata-input/`) plus the pinned P179 series
export (`tags-v2/games/wikidata-input/game_series_p179.tsv`) to group games by series. IFDB uses
the locally staged registry zip and its receipt, grouping games by `seriesname` and `author`
(multi-author community anthologies with ≥10 distinct authors keep their series together without
transitively bridging unrelated authors).

Each `<split>/*.jsonl.gz` is the sparse binary matrix in row-list form: the source
work record ID, group ID, split, sorted tag IDs, and hash of that canonical set.
Each source also writes `group-sizes.json` (quantiles and top-20 largest groups) alongside
`receipt.json`. The source receipt is written last; don't consume an unfinished matrix. Checkpoints
are atomic by shard (100,000 source records); compressed inputs replay to reach the
next shard, but published shards aren't rewritten. `build.log` records counts and
errors. Rebuild in a fresh version directory if the input or parsing rules change.

- AO3 row IDs are archive SHA-256 plus one-based data-row ordinal. Redacted tags
  and excluded fandom, character and relationship types never enter the matrix.
  Visible aliases map to canonical tags. Only Freeforms feed fit, masks or
  candidates. Rating, ArchiveWarning and Category are typed sidecar columns
  in each row, never targets, candidates or model inputs.
  Works with at least five distinct freeforms group by their sorted canonical
  freeform set hash (`ao3:signature:<sha256>`), dropping creation date and word
  count so identical multi-tag sets stay in one split. Anonymized AO3 cannot
  isolate same-author/same-series works whose tag sets differ.
  Split-local `dates/*.jsonl.gz` sidecars map each work ID to the upstream
  creation date; a resumed build can backfill these without changing the matrix.
- Goodreads rows are editions; present work IDs win (fallback: unambiguous ISBN,
  normalized title + exact author IDs, or edition ID). Works are then grouped by
  canonical primary author (excluding Anonymous/Unknown placeholder IDs) and
  parenthetical title series `(Series, #N)` (multi-author anthology series with
  ≥2 distinct authors keep their series together without bridging unrelated
  authors).
  Administrative, reading-year, ownership and format shelves are removed by
  fixed rules. Candidate and target shelves must then appear in at least 75
  distinct train work groups. Goodreads has no unseen cohort under this
  eligibility rule.
- TV Tropes rows are media work-page keys. Canonical redirect destinations and
  matching canonical slugs across media group together. Declared `Franchise/`
  indexes (the middle slot of a work page’s Previous/Index/Next navigation)
  link related work IDs and aliases transitively before the split. Canonical
  work keys with more than one distinct franchise parent are quarantined as
  crossover bridges rather than connecting otherwise separate franchises.
  v2 supplements franchise grouping with sequel/remake slug-root clustering
  (stripping trailing years, numerals, and part/volume suffixes) and individual
  `Creator/` indexes (≤30 works, not bridging distinct franchises). The largest
  families are written to `family-sizes.json` (and `group-sizes.json`) before
  publishing shards.
  Main trope links come from
  article bodies, resolved through the pinned dump vocabulary, excluding the
  vocabulary's index-marked targets and Main media-index titles. No cross-source
  disjointness is claimed.

Train support counts binary occurrences in train **rows**, including Goodreads
editions. Tags with fewer than five train rows are rare; zero-support tags are
unseen, not training vocabulary. Root `vocab.json` is an operator inventory; never
give it to the loop. Give the loop only `train/` and `loop-dev/`. Neither includes
audit-only tags or held-out support counts.

The CPU baseline fits popularity, conditional co-occurrence, smoothed positive
PMI, and unordered SGNS (item2vec) from a fixed hash sample of at most 20,000
**train groups**, unioning each group's editions/aliases and capping its fit set
at 32 tags. The conditional score is the sum of pair support divided by visible
tag support. PMI uses 0.75 context-distribution smoothing; both PMI and SGNS add
a train-popularity prior. SGNS trains for five epochs, with context sampled across
the whole tag set and minimum support two.
Per-tag mean gradients prevent highly repeated genres from destabilizing a batch. `baseline-v2/models.npz` stores train
counts, sparse pairs, and item vectors.

The frozen evaluator (`priming/tags/eval.py`) takes one deterministic masked
example per loop-dev group, up to 5,000 groups, and reports micro recall@5/10/20
separately for train-seen and unseen targets in `baseline-v2/loop-dev.json`. The
report includes the visible tags, masked targets and top-10 rankings for the
first three selected groups (IDs and names). Closed-vocabulary baselines cannot recover unseen
labels; their recall is zero if the cohort is nonempty. No branch-holdout or
cross-source transfer inference follows from these results. Pin the evaluator
from outside the loop.

## CPU tag-set JEPA experiment

Run with the harness's locked `train` extra (the same PyTorch install); this experiment
does not require CUDA. From a checkout with that extra installed:

```sh
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2 uv run --extra train python \
  -m writing_assistant.priming.tags.jepa ifdb --run jepa-v1 --seed 17
```

Repeat for seeds 17 and 29 and sources `ifdb`, `tvtropes`, `ao3`, `goodreads` and
`wikidata`. When the harness packaging change is not yet in the checkout, run the
same module with its virtualenv's Python and `PYTHONPATH=src`.

The fitter reads the train shards on the loop surface; the frozen evaluator alone
uses loop-dev rows. Both arms use the same hash sample of at most 20,000 train work
groups and cap the group union at 32 tags. Like item2vec, JEPA fits tags with support
at least two in that sample; groups with fewer than two such tags give no training
example. Conditional co-occurrence can also rank sampled singleton tags.

This is a set adaptation of T-JEPA, not a reproduction of its tabular Transformer.
A mean-pooled 32-dimensional tag encoder with a 64-wide MLP predictor is the smallest
order-invariant model for a CPU trial. Each epoch randomly holds out one third of
each set (at least one tag), and the predictor regresses the mean of those teachers'
tag vectors. The teacher is an EMA of the online tag table and sees only the masked
subset; the target IDs are not supplied to the predictor. Held-out singleton vectors
are consequently in the same space as the predicted set means. The VICReg
variance and covariance terms operate on uniform samples from the online table so
they guard the space used at retrieval without letting frequent labels dominate the
regularizer. Retrieval is by cosine similarity to individual teacher tag vectors
with no popularity prior. If no visible tags were fitted, the ranking is empty.

Each source caches the train sample under `CP/tracks/t2/jepa/<run>/<source>/`;
`seed-<seed>/` holds the atomic epoch checkpoint, config, build log,
`loop-dev.json` (recalls and three worked examples), and `blend.json`. Rerun the
same command to continue from the last completed epoch. Changing the inputs,
code or config requires a new run name; completed results are not rewritten.
The blend probe compares the same 20 pairs in both models' train-only vocabularies.
Endpoints are among the 500 most supported fitted tags, with cosine in the bottom
quartile of endpoint-pair cosines in both spaces. It ranks the five nearest other
tags to the midpoint of unit endpoint vectors in the EMA and item2vec input
embedding spaces. This is a qualitative probe, not a test of primer quality.

The separate AO3 scaling sweep keeps epochs fixed across data sizes (five by
default; the 40-epoch matched runs above are a different comparison). It uses
nested hash samples; a train-only inverted index returns the same conditional
co-occurrence scores without precomputing unqueried pairs:

```sh
for groups in 20000 200000 2000000; do
  CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2 uv run --extra train python \
    -m writing_assistant.priming.tags.jepa_scale "$groups" --seed 17
done
```

Results are under `CP/tracks/t2/jepa/ao3-scale-v1/`. The `6000000` cap is
available for a full AO3 train sample (fewer than six million train rows).
`writing_assistant.priming.tags.jepa_diagnostics` reloads the two TV Tropes
checkpoints from `jepa-v1` to compare cosine retrieval with and without the SGNS
log-support prior, audit rankings, and report per-dimension standard deviations
and effective rank (entropy of the normalized centered singular values).

After both scaling seeds finish, run
`writing_assistant.priming.tags.jepa_bands <groups>` in the same CPU environment.
It replays the saved checkpoints through the unchanged evaluator and checks that
the recall equals the saved scores. The supplemental top-10 rankings and masked
targets are saved as `rankings.jsonl.gz`; `frequency-bands.json` counts hits from
that file. Bands are fixed across scales using full train row support, breaking
ties by tag ID: the first 1%, the next 9%, the rest of train, and unseen.

## Round 2: contrastive tag reconstruction

The second round replaces latent-mean regression with discrimination: every hidden
tag is a positive against a shared panel of 192 noise draws per batch. The noise
distribution is proportional to square-root sampled tag support; panel labels that
actually occur in a group's basket are not negatives for that group. The encoder's
attention query depends on the visible set, without positional input. One set
representation scores all candidates, but each hidden tag gets its own contrastive
loss term. The target table is learned directly, not by EMA, so this is contrastive
tag reconstruction rather than a second EMA JEPA. No popularity prior is added
at inference. A fixed blend adds 0.25 times the latent reciprocal rank to the
counting reciprocal rank, each with offset 10 and a depth of 100. Neither blend
weights nor other settings are selected on loop-dev.

Using the locked training environment, run both seeds (17 and 29), once per
source at the default 20,000 cap (40 epochs), and for AO3 at the two larger caps
(five epochs). For example:

```sh
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 uv run --extra train python \
  -m writing_assistant.priming.tags.jepa_contrast ao3 --groups 2000000 --seed 17
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=1 uv run --extra train python \
  -m writing_assistant.priming.tags.jepa_bands 2000000 --contrast
```

The second command needs both seeds and also accepts `200000`. It replays all
rankings through the same frozen evaluator, verifies recall against the original
reports, and records up to three counting misses recovered per method and band.
Samples, epoch checkpoints, logs and outputs are under
`CP/tracks/t2/jepa/contrast-v1/<source>/groups-<limit>/`. This round reads only the
train and loop-dev tag surface, not the operator inventories. Rerun the same
command to resume the last completed epoch; use a fresh output version if inputs
or fit settings change.

## Qwen3 rerank of counting's candidates

Does a stock Qwen3 know which tags go together beyond what counting finds?
`priming/tags/qwen_rerank.py` takes conditional co-occurrence's top 50 per loop-dev
group (AO3: the 200,000-group sample JEPA round 1 fit, so the counting row equals
that round's; IFDB: the frozen `baseline-v2` fit) and reranks them by the log-likelihood
of `" <tag>,"` after a plain tag list (`Archive of Our Own fanfiction tags: A, B,`),
alone, minus the same tag's likelihood with no visible tags (`qwen-pmi`), or added to
the log counting score. No chat template; no parameter is tuned. A control,
`count-pmi`, reranks the same pool by log counting score minus log full-train
support: dividing out popularity with no LM. Every ranking goes through the frozen
evaluator; the report adds hits per full-train frequency band, the ceiling (hidden
tags anywhere in the pool of 50), and the hits an LM ranking finds that neither
`conditional` nor `count-pmi` has in its top 10.

```sh
uv sync --extra train   # torch + transformers; then `uv run --no-sync`, which keeps them
uv run --no-sync python -m writing_assistant.priming.tags.qwen_rerank candidates ao3   # CPU, also ifdb
uv run --no-sync python -m writing_assistant.priming.tags.qwen_rerank score ao3 qwen3-8b   # GPU; resumes by 250-group shard
uv run --no-sync python -m writing_assistant.priming.tags.qwen_rerank report ao3       # every model with all shards
```

Outputs are under `CP/tracks/t2/qwen-rerank-v1/<source>/`. Qwen3 was likely trained
on web pages that include AO3 work pages, so a gain on AO3 may be memorized tag lists
rather than knowledge of what fits together.
