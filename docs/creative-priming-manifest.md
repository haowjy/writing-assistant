# Creative-priming split manifest

`priming/manifest.py` builds the immutable prompt and PG-19 split manifest under
`$WA_DATA/creative-priming/v0/manifest/<name>/` and publishes the two read surfaces
(`surface/loop/` for `train` + `loop-dev`, `surface/audit/` for `audit-dev` + `test`).

## Commands (CPU only)

```bash
# Build a new manifest version inheriting splits from the highest m<N> manifest (default),
# then rewrite surface/{loop,audit}/:
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest build --name m6

# Name the parent explicitly (or pass --parent none for a fresh root with no parent):
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest build --name m5 --parent m3

# Rebuild a manifest beside itself using the parent recorded in MANIFEST.json and compare bytes:
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest check --name m5

# Rewrite surface/{loop,audit}/ from a built manifest (e.g. after rebuilding tag shards):
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest surfaces --name m5
```

## Lineage and split preservation

The manifest lineage is anchored at `m3` (`dedup-v1`, `fiction-kw-v1`). Built manifests are
never overwritten.

- **Default parent:** `build()` defaults to `parent="latest"`, which selects the highest-numbered
  built `m<N>` manifest under `CP/manifest/` (having a `MANIFEST.json`; non-`m<N>` diagnostic
  dirs are ignored and mtime is not used). The resolved parent is recorded in both
  `MANIFEST.json` (`"parent"`) and `report.json` (`"parent"` and `"lineage"`).
- **Parent assignments are primary:** For each merged text component, parent `(split, subrole)`
  assignments are collected over every member before any claim drop. Every surviving group
  present in the parent keeps its parent `split`, `subrole`, and `group_id`. Label changes
  (such as a new `fiction` rule) or added sources never reshuffle existing `loop-dev`,
  `audit-dev`, `test`, or `train` (including train subrole) assignments.
- **New members in an inherited group:** A new member whose claim is stricter than the inherited
  split (e.g. a new `dev` prompt colliding with a parent `train` group) is dropped as
  `parent_conflict:new_<claim>><split>` (never demoted to train or given a fresh held-out split).
  A new member whose claim is looser than the surviving parent's claim is dropped as
  `conflict:<claim><<parent_claim>`.
- **New groups:** Claim priority (`test` > `dev` > `train`) and fresh assignment apply only to
  groups with no parent members, using the same stratification among themselves (`dev` alternates
  `loop-dev` / `audit-dev` within `fiction x length` by `rank(group_id)`; WritingPrompts-only
  `train` groups top up the 600-group reserve within `tag x year` by `rank(group_id)`; remaining
  new groups go to `train` with a subrole from `SUBROLE_EDGES`).
- **Merge conflict rule (`strictest_split_drops_looser`):** If a dedup or grouping change
  merges groups with differing parent `(split, subrole)` assignments, the merged component takes
  the strictest parent assignment (`test` > `audit-dev` > `loop-dev` > `train/label-holdout` >
  `train/cal-check` > `train/reward-ref` > `train/cal-fit` > `train/fit`) and every differing parent member is dropped
  as `parent_conflict:<looser><stricter>` regardless of its claim (recorded in `dropped.jsonl`,
  `report.json["lineage"]["parent_conflict_dropped"]`, and `report.json["dropped"]`). No row
  ever moves between splits or train subroles in either direction.
- **Textless rows (PG-19, bench-1a):** If a textless row's source `(split, subrole)` disagrees
  with its parent assignment, it is dropped as `parent_conflict:<parent>!=<source>` rather than
  silently overridden, unless `manifest.REASSIGN` names that source for the manifest being built,
  with the reason the move is safe: then the row takes its source's assignment and is counted in
  `report.json["lineage"]["reassigned"]`. The entry applies to that one build.
- **m6 (parent m5): PG-19 roles.** In m5 the conditioning and reward-reference books shared
  `train/fit`, so the lineage check could not keep a book a model fits on out of what its reward
  compares against, and PG-19 had no loop-dev book. m6 gives each seen author a reward-reference
  in `train/reward-ref`, a loop-reference and a loop-target in `loop-dev`, and keeps the rest of
  its conditioning books in `train/fit`. Only train books move (8 reward-reference rows change
  subrole; 8 conditioning rows move to loop-dev, one loop-reference and one loop-target work per
  seen author); nothing leaves audit-dev or enters train. Safe because no PG-19 book had been
  trained on or used as a training reward: every training run under `CP/jobs/` used scratch data
  in `/tmp` and no export receipt existed (checked 2026-12-19). PG-19 books were scored, by the
  preflight probes (`preflight-av-ceiling-floor`, the flattery probe's part C and
  `preflight2-within-book-{121,102}`); under m6 the records reader quarantines the 160 flattery-probe
  generations from reward-reference books as `moved`. The reason string in `REASSIGN` was
  corrected after m6 was built, so `CP/manifest/m6/report.json` still holds the older wording.
- **Disappeared parent rows:** Parent rows absent from the current build's inputs are counted by
  split in `report.json["lineage"]["missing_parent_rows_by_split"]` (and total in
  `missing_parent_rows`).
- **Un-merged groups:** Because inheritance looks up each row's `row_id` first, splitting a
  previously merged parent group keeps both halves in their parent `(split, subrole)` without
  colliding on `group_id`.
- **Reproducibility check:** `cp-manifest check` reads `"parent"` from the built manifest's
  `MANIFEST.json`, rebuilds into `.check-<name>` with that same parent, compares every file's
  size and SHA-256, and deletes `.check-<name>`.
