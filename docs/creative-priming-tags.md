# Track 2 tag matrices

Build locally from the pinned archives; each command can be repeated to resume:

```sh
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build ao3
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build goodreads
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build tvtropes
CUDA_VISIBLE_DEVICES= uv run python -m writing_assistant.priming.tags build games
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=2 uv run python -m writing_assistant.priming.tags baseline ao3 \
  --matrix-root "$WA_DATA/creative-priming/v0/tags-v2"
```

The commands use `WA_DATA/creative-priming/v0/tags-v2/` (v2 regrouped matrices; v1 stays untouched under `tags/`), beneath the normal data root.
The game sources each have their own matrix under `tags-v2/games/`; their build and
baseline can also be called by source name. Steam consumes only a supplied `inbox/steam/apps.jsonl` and its receipt.
The source matrix waits until all IDs in the frozen top-25,000 `app_list.json`
are present in either `apps.jsonl` or `skipped.jsonl`, then pins the receipt and
inputs, excludes out-of-list apps, groups apps by series via pinned Wikidata P1733/P179
exports (`tags-v2/games/wikidata-input/game_steam_p1733.tsv` and `game_series_p179.tsv`)
plus a conservative name-stem fallback (trailing sequel/edition markers and multi-word
colon subtitles that never bridge distinct Wikidata series), and retains vote counts keyed
by tag ID. The importer pilot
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
  parenthetical title series `(Series, #N)` or `(Series #N)` (optional comma).
  Every work stays attached to its canonical primary author; series shared by
  ≥3 distinct canonical authors (publisher lines and generic titles) are dropped
  from cross-author linking so they stay scoped to each author without detaching
  works or chaining unrelated authors.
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
`scripts/priming/t2/jepa_diagnostics.py` reloads the two TV Tropes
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
alone, minus the same tag's likelihood with no visible tags (`qwen-pmi`), or fused
with log counting using within-row z-scores. No chat template. The original report
added raw scores and is historical; the legacy report command writes a separate
fixed-weight `report-zscore.json`. Use the review protocol below for selected results. A control,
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

Outputs are under `CP/tracks/t2/qwen-rerank-v1/<source>/`. The study did not
audit Qwen3 pretraining data; a hit does not distinguish memorization from
generalization.

## Track 2 review: train-fold selection

Plain conditional is a reference, not the bar. The comparator candidates are
full fitted vocabulary conditional, asymmetric item cosine, BM25-weighted
conditional, a popularity-adjusted conditional, and EASE. Asymmetric cosine
uses `C(o,t) / (support(o)^(1-beta) * support(t)^beta)` and sums over visible
tags. BM25 uses binary term frequency, visible-tag IDF, and basket length
normalization (k1=1.2, b=.75, fixed); EASE uses the exact binary co-occurrence
Gram matrix within the 4,096 most supported fitted tags. Its bounded fit and
candidate scope avoid allocating the square of the entire AO3 vocabulary.

The fold is the groups whose first 32 SHA-256 bits of
`track2-validation-v1:<group>` are 0 modulo 10. All of those groups are
excluded before hash-sampling fit baskets. Up to 1,000 held-out groups are
scored with the frozen evaluator's representative-work, group order and
mask rules. Fold band membership uses fit group support; final reporting
uses the unchanged full-train row-support bands. Validation chooses the
highest recall@10 in each band and in seen overall (ties go to the first
declared candidate). Only validation curves include unselected choices.
Loop-dev is replayed in evaluator order, not keyed by visible set.

`review_baselines SOURCE GROUPS` runs the baseline curves.
`review_contrast GROUPS --dim DIM` resumes one CPU fit (AO3 200k/2M,
dimensions 32/64), checks seen validation recall every five epochs, and
stops after three checks without a new best (80-epoch ceiling). Its selected
checkpoint is the earliest best validation checkpoint. Run the same command
without `--dim` after both fits to select dimensions and report on loop-dev.
The plateau criterion concerns reconstruction recall, not optimization loss.

`review_qwen candidates SOURCE` builds fold-only proposals. Queue
`review_qwen score SOURCE MODEL` under track 2; it scores the validation
fold only. `review_qwen report SOURCE MODEL ...` selects Qwen model and
fusion weight from validation curves and reports them once on loop-dev.
It reuses only the cached v1 LM scores, not the cached counting scores:
the fold-only proposer determines the entire pool. A cached Qwen score
not in the new pool is ignored, and a new pool candidate with no cache
entry gets zero standardized LM adjustment (and is absent from LM-only
rankings). The report records the score overlap; the blend is a cached-score
test, not a fresh complete rescore.

Each module is run via
`uv run --no-sync python -m writing_assistant.priming.tags.<module>` in
the locked training environment. The inputs, validation curves, selections,
and final evaluation artifacts are under `CP/tracks/t2/review-v1/`.

For another matrix version, pass its tags root and a fresh output directory to
every command. For example, with absolute `MATRIX` and `RUN` paths and the
training environment already installed:

```sh
tagrun() { module=$1; shift; uv run --no-sync python -m "writing_assistant.priming.tags.$module" "$@"; }
# CPU: choose per-band baseline settings; both contrastive fits must finish before reporting.
tagrun review_baselines ao3 200000 --matrix-root "$MATRIX" --run-dir "$RUN"
for dim in 32 64; do
  tagrun review_contrast 200000 --dim "$dim" --cap 60 --matrix-root "$MATRIX" --run-dir "$RUN"
done
tagrun review_contrast 200000 --matrix-root "$MATRIX" --run-dir "$RUN"

# CPU, then queue the score command under track2 (the example scopes v2 to Qwen3-8B).
tagrun review_qwen candidates ao3 --matrix-root "$MATRIX" --run-dir "$RUN"
tagrun review_qwen score ao3 qwen3-8b --matrix-root "$MATRIX" --run-dir "$RUN"
tagrun review_qwen select ao3 qwen3-8b --matrix-root "$MATRIX" --run-dir "$RUN"
tagrun review_qwen loop-candidates ao3 --matrix-root "$MATRIX" --run-dir "$RUN"
tagrun review_qwen loop-score ao3 qwen3-8b --matrix-root "$MATRIX" --run-dir "$RUN"
tagrun review_qwen report ao3 qwen3-8b --matrix-root "$MATRIX" --run-dir "$RUN"
```

Repeat with `ifdb 20000` for the IFDB baseline and `ifdb` for Qwen; use
`ao3 2000000` and `2000000` for the larger baseline and contrastive fit.
Do not reuse the v0 loop cache on differently grouped masks.

### Results on the original matrices (v0)

Each column represents its own train-fold selection; these aren't a single
ranker's counts across all four columns. The regrouped matrix version is a
separate comparison. These are tag recovery results, not a test of primer
quality. The numbers and examples below come from the matching
`baseline-loop-dev.json`, `qwen-loop-dev.json`, `contrast-loop-dev.json`
and `contrast-*/validation.json` files under
`CP/tracks/t2/review-v1/<source>/<fit cap>/`.

| Fit | Seen recall@10 | Head hits | Torso hits | Tail hits |
| --- | ---: | ---: | ---: | ---: |
| AO3 200k baseline | EASE λ200 .2398 | EASE λ200 2,259 | popularity .35 259 | popularity .5 60 |
| AO3 200k count + Qwen PMI | 4B .2252 | 0.6B 2,017 | 4B 216 | 8B 35 |
| AO3 200k contrastive | DIM32 .1328 | DIM32 1,223 | DIM32 71 | DIM32 0 |
| AO3 2M baseline | EASE λ200 .2512 | EASE λ200 2,320 | popularity .35 365 | popularity .5 121 |
| AO3 2M contrastive | DIM32 .1643 | DIM32 1,448 | DIM32 145 | DIM64 17 |
| IFDB baseline | EASE λ10 .4369 | EASE λ50 773 | EASE λ10 387 | popularity .5 82 |
| IFDB count + Qwen PMI | 8B .3759 | 0.6B 786 | 4B 256 | 4B 54 |

AO3 has 7,056 head, 2,082 torso and 606 tail targets. IFDB has 1,048,
1,037 and 655 respectively. AO3's Qwen PMI fusion found *The Summer Court
(ACoTaR)* from *The Day Court (Acotar)*, *Velaris (ACoTaR)*, *Illyrians
(ACoTaR)* and other visible tags; it lost to the selected full-vocabulary
tail baseline overall. The AO3 count + raw likelihood fusion also fell
short in all bands. The cache covered 92.9% of fold-fit proposals.

On IFDB the count + PMI blend topped the selected head comparator (786
vs 773 hits), but not plain conditional (787); no gain over the selected
overall, torso or tail comparator. The torso selection retrieved *trans
protagonist* at #9 given *smoochie jam* and *smoochie jam 2025* where the
torso comparator missed. Cache overlap was 94.3%.

At 2M both contrastive widths peaked in seen validation recall at epoch
20 and stopped at 35; widening improves tail retrieval (17 at DIM64,
8 at DIM32). DIM64 recovered *Bad Boy Zayn Malik* at #5 from a visible set
including *Shy Liam*, *Hurt Harry Styles*, *High School* and *Bullying*,
which the tail comparator missed. The tail gap to the comparator remains
large. At 200k the DIM32 selection peaked at epoch 20 and stopped at 35;
it still found no tail tags.

`weighted_seen_recall@10` sums `1/sqrt(full_train_support)` over seen hits
and divides by the same weight summed over seen targets. Unseen targets
have no train support and stay in the frozen evaluator's unseen recall.
No setting is selected using the new metric. On AO3 200k the seen-selected
Qwen PMI blend scores .0697, above the seen-selected EASE (.0436) but
below the validation-selected popularity .35 (.1008). On IFDB the
seen-selected blend scores .1612 versus EASE .2091. On AO3 2M, the
tail-selected DIM64 scores .0617 vs the tail-selected popularity .5 at
.1647 (matching `*-weighted.json` files or `weighted_seen_recall@10` in
`*-loop-dev.json`). For older review outputs,
`--weighted-replay` recomputes the selected ranks from their pinned inputs
without fitting a new checkpoint or rescoring the LM.

The validation `validation-frontiers.tsv` tables pair head hits with
torso-plus-tail hits for every swept setting (also retaining the two
non-head counts). A point is Pareto-undominated if no candidate on that
fold improves one axis without reducing the other. For example on AO3
200k, popularity exponents 0, .2, .35, and .5 give pairs
`(409,36), (361,62), (283,85), (165,85)`; asymmetric cosine β=.25
gives `(396,57)` (`review-v1/ao3/200000/validation-frontiers.tsv`). Increasing the popularity penalty can trade away
head recall without buying anything in the torso and tail combined.

### Exact-copy sensitivity on v0

Without changing selection or retraining, remove a frozen evaluator trial if
its representative work’s `tag_sha256` occurs in any train row. Keep all
other representative choices, masks, and selected rankings unchanged.
This removes 911/5,000 AO3 trials (605 had two tags) and 169/1,182 IFDB
trials (77 had two tags); these are evaluator trials, not rates over all
works in each source. See `CP/tracks/t2/review-v1/{ao3,ifdb}/exact-copy-groups.json`.

The largest observed hit count among the already validation-selected
configurations stays with the same baseline in every band. Some lower
ranks change, especially IFDB torso. For example, 4B Qwen PMI alone moves
from behind kNN β=.25 (241 vs 250 torso hits) to ahead (210 vs 201),
while EASE λ10 is still first (327). At AO3 2M the tail comparison
changes from 17 contrastive vs 121 popularity-adjusted hits to 15 vs 115,
out of 591 rather than 606 targets. This simple filter does not address
near-duplicates or shared series. Reproduction and before/after tables:
`CP/tracks/t2/review-v1/replay_exact_copies.py` and the corresponding
`*-exact-copy-audit.json` files.

A qualitative audit of the original AO3 selected torso/tail hits found
few portable ideas in the recovered tail: one in the popularity baseline
(2M), none in the learned tail hits. The 200k 8B blend's two tail hits
missed by the popularity comparator were a character descriptor and a
named franchise location; the 2M contrastive model's three were character
descriptors. Torso included some portable recoveries. This uses rough
single-label rules (59/60 agreement on an in-corpus hand-checked sample),
not a writer usefulness evaluation. See
`CP/tracks/t2/review-v1/ao3/HIT-KINDS.md` and its referenced labeled hits
and visible-context examples. There was no 2M Qwen score cache.

### Replaying historical commands after the matrix switch

The legacy baseline, JEPA fit/scale/contrast, diagnostics, band replay, and
Qwen rerank commands default to the original `CP/tags` matrix, not the
moving `CP/surface/loop/tags` symlink tree. They accept `--matrix-root`;
choose the actual version's directory with its matching split files and
operator receipts. For legacy JEPA, give another version a fresh `--run`
name, and for scale, band replay, diagnostics, contrast and Qwen use a
matching or fresh `--run-dir` as appropriate. For scientific comparisons on
regrouped splits, use the `review_*` commands instead.

`review_contrast 20000 --source SOURCE` is the same train-fold-selected fit
and report for a smaller sample; run both widths as for the two larger AO3
caps. The default source is AO3.

### Regrouped matrices (v2)

Runs are in `CP/tracks/t2/review-v2`; each row below is supported by the
matching source/fit-cap `*-loop-dev.json` and `*-selected.json`. Each
column uses its own validation-selected configuration. v2 changes the
trial set, so the v0/v2 counts are not a matched before/after ablation.
The v2 LM grid is Qwen3-8B only. The 0.6B, 1.7B and 4B passes were
omitted to fit the track budget. All selected candidates received scores
on these new loop splits (see `coverage` in both Qwen reports).

| Fit | Method | Seen recall@10 | Head hits | Torso hits | Tail hits |
| --- | --- | ---: | ---: | ---: | ---: |
| AO3 200k | Baseline | EASE λ50 .2356 | EASE λ1000 2,147 | popularity .2 241 | popularity .35 51 |
| AO3 200k | Count + Qwen PMI | .2234 | 2,027 | 236 | 36 |
| AO3 200k | Contrastive | DIM32 .1203 | 1,145 | 124 | 0 |
| AO3 2M | Baseline | kNN β=.125 .2410 | EASE λ1000 2,275 | popularity .35 370 | popularity .5 107 |
| AO3 2M | Contrastive | DIM32 .1572 | 1,382 | 208 | 10 |
| IFDB 20k | Baseline | EASE λ10 .4023 | EASE λ200 365 | EASE λ10 155 | kNN β=.625 42 |
| IFDB 20k | Count + Qwen PMI | .3469 | 352 | 91 | 24 |

Neither fused Qwen method beats its comparator overall or in any band.
Pure PMI gets 243 torso hits on AO3 vs 241 for the selected torso baseline,
but loses overall and in the other bands. In weighted seen recall@10 the
AO3 seen-selected blend is above seen-selected EASE (.0710 vs .0465)
but below the torso- and tail-selected popularity configurations (.0878,
.0937). IFDB’s seen-selected blend is below EASE (.1392 vs .1898).

At AO3 2M, DIM32 peaked at epoch 25 and stopped at 40; DIM64 peaked at
20 and stopped at 35 (seen validation recall; `contrast-*/validation.json`).
DIM64 selected for torso and tail retrieves 10/634 tail tags, well short
of 107 for the selected baseline. The matched 20k runs on AO3, IFDB, TV
Tropes and Wikidata have both baseline and contrastive reports in the
same run tree. Wikidata contrastive is an exception for the rare-weighted
metric: .5397 vs .5135 for the seen-selected conditional comparator,
and 16 vs 9 tail hits against the tail-selected EASE, despite lower seen
recall. Goodreads was not rerun in this round.

AO3's tag-kind audit (`review-v2/ao3/HIT-KINDS.md`) found no rule-labelled
portable ideas in the learned tail hits. The Qwen blend recovered
*BloodClan (Warriors)* at #6 from a visible set naming several other clans
and *Chara (Undertale) Has Issues* at #3 with *Female Chara (Undertale)*
visible. IFDB’s blend retrieved *sports* at #8 with *football* among the
visible tags; the selected tail baseline missed this example
(`ifdb/20000/qwen-loop-dev.json` in the run tree). The manually labelled
AO3 target sample contains 30 portable torso ideas and one portable tail
idea out of 80 targets sampled per band; none of the selected methods hit
that one tail idea. The sample cannot establish comparative tail idea
recall. The v2 audit also includes selected hit lists and visible contexts.

## Corrected Track 2 comparison

`CP/tracks/t2/review-v2/EXAMPLES.md` shows the visible and hidden tags and ten
guesses per available method. It separates the fixed-hash sample from works
selected because a learned method found an idea the overall baseline missed.
Those examples explain the old run; they are not evidence for the revised
protocol below.

The corrected outputs go under `CP/tracks/t2/protocol-fix/`. Train groups
still control the split and the hash sample, but every selected work now
contributes its own uncapped basket. No franchise union invents co-occurrences
between different works. The revised fold reserves one fifth of train groups
by a fixed hash and masks up to 5,000 eligible validation groups. Both validation
and loop-dev use full-train support to define the frequency bands. TV Tropes
and IFDB are projected onto filtered read surfaces without rewriting `tags-v2`.
The projection logs its exclusions, preserves parent work/group/split IDs, and
uses the frozen evaluator again after removing the excluded tags. It is a
conservative metadata filter, not a classifier of every remaining tag.

A report gives exact recall and the fraction of the work-level ceiling
recovered: `hits / sum(min(10, hidden targets on that work))`. The ceiling for
a band assumes all ten guesses could go to that band, so the band ceilings
are not additive. Candidate-specific ceilings for capped EASE, L³AE, and Qwen's
proposal set are separate. A closed-vocabulary method cannot hit an unseen
tag, so its seen-selected setting also maximizes overall validation recall.
Use the hand-labelled sample only to describe idea hits; the machine labelers
did not pass their blind checks.

One-off studies and diagnostics are scripts, not package modules: `fair_qwen`,
`round3_near`, `contrast_ablation`, `fair_dropout`, `idea_audit`,
`review_examples`, `review_round3`, `jepa_diagnostics` and the topic study
(`topics_fair`, `topics_structure`, `topics_latent`, `topics_inspect`) live in
`scripts/priming/t2/` and run as
`uv run --extra train python scripts/priming/t2/<name>.py ...` with the
arguments given below. The package keeps the parsers, the evaluator and the
methods those studies share.

```sh
CP="$WA_DATA/creative-priming/v0"
FIX="$CP/tracks/t2/protocol-fix"
PKG=writing_assistant.priming.tags
source=tvtropes cap=20000
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 uv run --extra train python -m "$PKG.fair_review" \
  baselines "$source" "$cap" --matrix-root "$CP/tags-v2" --out "$FIX"
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 uv run --extra train python -m "$PKG.fair_l3ae" \
  fit "$source" "$cap" --matrix-root "$CP/tags-v2" --out "$FIX"
CUDA_VISIBLE_DEVICES= OPENBLAS_NUM_THREADS=4 uv run --extra train python -m "$PKG.fair_l3ae" \
  report "$source" "$cap" --matrix-root "$CP/tags-v2" --out "$FIX"
```

[L³AE](https://arxiv.org/html/2508.13500v1) uses the same candidate cap as EASE.
It uses Jina v5 small on tag names instead of the paper's product-text encoder.
The semantic inverse uses a solve in the embedding dimension; the collaborative
solve keeps total ridge strength fixed at the train-fold choice for EASE.
The report compares with both the ordinary baselines and paired EASE with
the same population post-scaling search, so an exponent alone is not credited
as a gain from semantic distillation.

The revised Qwen scorer, `fair_qwen`, pools top candidates from the
train-selected conditional, popularity, kNN, BM25 and EASE settings. Run
`pool`, `score`, then `report` with `--split train` before doing the same on
`--split loop-dev`. The search includes token-normalized scoring, a
popularity adjustment, and a same-pool baseline. The candidate oracle says how
many hidden tags a perfect reranker could get using that pool. Use owner
`track="2"` for any GPU stage and keep `HF_HUB_OFFLINE=1`.

After the linear comparison, `fair_review contrast-fit` can refit the
existing contrastive architecture on work baskets. Its validation curve pairs
each saved checkpoint with a log-support adjustment; `contrast-report`
selects width, epoch and adjustment separately per target before scoring
loop-dev. Do not reuse a v2 checkpoint as though it were fitted on the new
validation partition. The separate tag-name and competing-query prototypes
are paused; old-protocol CPU checkpoints in `round3/cpu-tvtropes` are not
revised comparison results.

`round3_near` makes a separate blind near-match audit. The weak 4B judge is
not a decision metric. The `--check-thinking --gold PATH` trial uses Qwen3-8B
with thinking enabled and a fresh hand sample biased toward plausible matches.
It reports precision and recall by grade, and balanced accuracy across grades
represented in the hand sample. Cut-off and unparseable answers are ungraded,
not unrelated. None of these grades converts a retrieval miss to an exact hit.

The TV Tropes follow-up holds the revised masks and fit groups fixed.
`contrast_ablation fit` compares the uncapped work reference, capped
per-work baskets, capped franchise unions, and uncapped works with uniform
negatives. The reference resumes its existing checkpoint. Every arm selects
checkpoint and log-support adjustment on the same train fold; the finish
receipt distinguishes a plateau from the epoch cap. `contrast_ablation report`
scores the finished arms only. The contrastive diagnosis precedes any new
neural arm.

For the wider linear comparison, run `fair_l3ae wider-ease --items 16384`
first, then `fit` and `report` with the same cap. The wider EASE scan locks
the pure, unadjusted ridge per target before the semantic fit, and both
the semantic arm and paired pure EASE can select a popularity exponent.
The exact CPU solve caches precision matrices under the run directory to
reuse across name and description studies. This costs disk space; it does
not turn the capped method into a full-vocabulary retriever.

`trope_descriptions` streams the receipt-pinned local archive and collects
bounded lead paragraphs before example lists, skipping quoted blocks,
captions and links to individual media works. The result is private source
text under `CP`, not a file to commit. Pass it as `--description-json` to
`fair_l3ae fit` and `report` to compare descriptions with names on the same
catalog and train-fold grid. Missing introductions fall back to the tag
name and are counted. Lead text may still include incidental references
to works; this is not a guarantee of work-anonymous semantic input.

For the final basket comparison, `contrast_ablation fit --plateau` resumes
the completed uncapped-work and capped-union checkpoints with no epoch cap.
It stops on the same validation patience rule; `report --plateau` keeps the
result separate from the bounded diagnostic. Widened linear studies wait for
those two receipts before the 16,384-item EASE/name/description sequence.

The 16,384-ID experiment exposed a coarse popularity-grid failure: the
same boost that helped rare tags at 8,192 admitted almost nothing but
new candidates at 16,384. Keep the original score, and use `--fine-post`
for a separate exploratory train-fold grid closer to zero, for both EASE
and its paired semantic study. Because the coarse loop-dev run was already
seen, the fine-grid replay is not a new audit.

`fair_dropout` tests larger constant ridges and the full-rank [DLAE and
full-emphasis EDLAE formulas](https://proceedings.neurips.cc/paper_files/paper/2020/file/e33d974aae13e4d877477d51d8bafdc4-Paper.pdf).
Their dropout-style penalty scales with the Gram diagonal, which is fit
support for binary work/tag rows. Full-emphasis EDLAE uses the same
zero-diagonal constraint as EASE; DLAE has different column scaling, and
its self-weight is immaterial because visible tags are never guesses.
The paper's low-rank recommendation experiments do not establish a gain on
this exact reconstruction task. Run the original grid first; `--fine-post`
reuses its cached solves and prior validation metrics.

Read the semantic report's `paired_vs_wide_ease` alongside
`paired_vs_ease`. The former lets pure EASE choose its own ridge and
popularity setting on the train fold, at the same candidate cap; the
latter controls for the semantic fit's ridge. A gain against the
matched-ridge control alone can be real without beating the strongest
pure EASE. For descriptions, `paired_vs_name` compares to the finished
name run on those same groups. These group-resampled intervals do not
measure variation between training seeds or account for the exploratory
choice to use the finer popularity grid. All scores are exact
completion, not a measure of idea quality or usefulness to writers.

The final portable-idea audit is a separate, prediction-blind survey.
After the two fine-grid EASE runs and the wide description L³AE report,
build it with `python scripts/priming/t2/idea_audit.py panel --matrix-root "$CP/tags-v2"
--study "$FIX" --out "$FIX/idea-panel"`. Give the annotator only the rubric
and `blank.tsv`, not `design.json`. Save the annotated sheet as
`labels.tsv`. Run the same command with `score` instead of `panel`
to produce recall estimates and paired intervals (`--matrix-root` is not
required when scoring). The rubric and published panel are beside the run
output. The settings are those selected on train-fold all-tag weighted
recall; loop-dev idea labels never select a setting.

## Topic structure study: tree vs graph vs hierarchy-shaped latent (`topics-v1`)

`scripts/priming/t2/topics_structure.py`, `topics_latent.py`, and `topics_inspect.py` compare
strict trees (projected from given TV Tropes / Wikidata hierarchies, or induced via SVD +
recursive spherical 2-means), multi-parent graphs (given index DAG and 2-hop co-occurrence
RWR), and hierarchy-shaped latent spaces (Lorentz hyperboloid, softplus Box embeddings, and
zero-shot WordNet HiT) against the `review-v2` flat bars on `CP/tags-v2` (`tvtropes`,
`ifdb`, `wikidata`, 20k fit cap). Outputs and plain-English findings live in
`CP/tracks/t2/topics-v1/README.md` and `inspection.json`.

Key results on `tvtropes/20000` (86,805 seen story-trope targets):
- Multi-parent DAG (`graph_given_dag`, 4.16 parents/trope) beats its single-parent tree
  projection (`tree_given`) by 2.7× standalone (`0.0178` vs `0.0066` seen recall@10; 313 vs
  254 tail hits) and reaches `0.0460` overall when blended with `ease:200` (vs `0.0448` flat
  bar, winning all three bands).
- 2-hop co-occurrence graph propagation (`graph_cooc`) reaches 343 tail hits standalone
  (beating `review-v2`'s `knn:0.75` tail bar of 312) and raises popularity-weighted recall by
  +9.3% when blended with `ease:200` (`0.0164` vs `0.0150`).
- Standalone `box-hier-64` (`0.0247`) and `lorentz-cooc-32` (`0.0199`) beat Euclidean
  `contrast-64` (`0.0168`) and recover generality-ordered geometry (`r = +0.788` box volume
  vs log-support; `r = -0.394` Lorentz `x_0` vs log-support), but do not beat `ease:200`
  on sparse 29k-tag TV Tropes; on denser 751-genre Wikidata, `box-hier-32` beats `ease:10`
  on overall (`0.9273` vs `0.9246`), weighted (`0.5392` vs `0.5283`), and tail (19 vs 9).
- Zero-shot HiT (`Hierarchy-Transformers/HiT-MiniLM-L12-WordNetNoun`) is the only method
  with non-zero cold-start unseen recall on IFDB (`0.0213`) and orders 79.6% of sampled
  Thompson Motif-Index parent edges closer than random motifs (64.8% child norm > parent).

### Revised work-basket protocol (`topics-v2`, supersedes `topics-v1`)

`scripts/priming/t2/topics_fair.py` re-runs the comparison directly on `cp-t2-round3`'s
`CP/tracks/t2/protocol-fix/` inputs (per-work uncapped baskets, metadata-projected
matrices, 5,000-group full-train-band validation, oracle-normalized recall, matched `POST`
log-support scaling for every model, and `ease8192:200` on TV Tropes / `ease4096:50` on
IFDB), testing curated registry hierarchies first (`CP/tracks/t2/topics-v2/README.md` and
`curated-registry-audit.json`):
- Curated registry trees: zero-shot HiT orders parent closer than random on 79.6% of
  Thompson (39,821 edges), 88.2% of Getty AAT (45,296 edges), and 96.8% of LCSH (44,190
  edges).
- On `protocol-fix` TV Tropes (85,342 seen targets, oracle ceiling 37,119), against Round 3's
  strongest per-band bars (`ease16384/200/0.0` = 4,456 seen; `l3ae-16384` = 3,335 head, 0.0252
  weighted; `ease8192/200/-0.025` = 1,493 torso; `ease8192/50/-0.1` = 657 tail, `ease8192/10/-0.25`
  = 519 coarse), and the final wide description L³AE (4,560 seen, 3,336 head, 0.02608 weighted),
  **no topic-structure method or blend beats the flat/autoencoder bars in any band**
  (`curated_dag_full` gets 270 tail at propagation 0; `curated_dag_full+flat` gets 4,378
  seen / 1,286 torso / 179 tail / 0.0195 weighted). `graph_cooc` (2,835 seen, 174 tail) beats
  `tree_induced` (1,975 seen, 51 tail) by +43.5% overall and 3.4× on tail, as two configurations
  (graph RWR 0.35, tree propagation 0.3). Leakage audit of `tvtropes_index_edges.csv` confirms
  126,930/126,930 edges are `Main/` namespace index/trope pages only (0 overlap with the 6,625
  `loop-dev` work IDs; `tvtropes_pages.csv` `count` is never read).
- **Withdrawn (review `p24093`, 2026-12-19): "multi-parent DAG beats the strict tree 2.32×".** The
  tree ran at propagation 0.3 and `curated_dag_full` at 0. At 0.3, the only setting both ran, each
  at its own train-fold-selected popularity adjustment, the DAG gets 859 seen / 855 head / 27 torso /
  22 tail hits / 0.0026 weighted vs the tree's 953 / 592 / 273 / 165 / 0.0050. The 2,208 comes from
  switching propagation off, which the tree never tried, so it says nothing about multiple parents
  (matched table: `CP/tracks/t2/topics-v2/README.md`, section 2a).
- **Withdrawn: every popularity-scaled or blended Lorentz/Box result.** The study filled unsupported
  candidates with -1e4 before z-scoring rows, so any non-zero `a` or `+flat` blend ranks by
  popularity alone (995/1,000 TV Tropes and 1,000/1,000 IFDB guesses in the reviewer's replay).
  Unscaled (`a=0`) rows stand: Box 2,349 / 2,165 seen on TV Tropes, well below the bars.
- On `protocol-fix` IFDB (959 metadata-filtered targets across 564 `loop-dev` works; 923-group
  validation fold), paired 95% bootstrap CIs over works show `graph_cooc+flat` vs
  `ease4096:50/a=-1.0` is within noise on overall (320 vs 319, diff `+1 [-8, +10]`) and weighted
  recall (0.2009 vs 0.1887, diff `+0.0123 [-0.0071, +0.0339]`); on tail, `graph_cooc` (37) and
  `graph_cooc+flat` (35) beat `ease4096:50/a=-1.0` (26, CI `[+3, +20]` / `[+2, +17]`). Against
  Round 3's tail methods, the reported graph (RWR `alpha=0.35`, 2 hops) gets 37 vs `knn:0.625` 32
  vs `popularity:0.5` 30; graph minus kNN `[-1, +11]` (crosses 0), minus popularity `[+2, +13]`
  (review `p24093`'s replay, 10,000 paired draws; the intervals first published here were from a
  separate `alpha=0.5` run).
