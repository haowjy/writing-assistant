# Creative-priming split manifest

`priming/manifest.py` builds the immutable prompt and PG-19 split manifest under
`$WA_DATA/creative-priming/v0/manifest/<name>/` and publishes the two read surfaces
(`surface/loop/` for `train` + `loop-dev`, `surface/audit/` for `audit-dev` + `test`).

## Commands (CPU only)

```bash
# Build a new manifest version inheriting splits from the newest built manifest (default),
# then rewrite surface/{loop,audit}/:
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest build --name m5

# Name the parent explicitly (or pass --parent none for a fresh root with no parent):
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest build --name m4 --parent m3

# Rebuild a manifest beside itself using the parent recorded in MANIFEST.json and compare bytes:
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest check --name m4

# Rewrite surface/{loop,audit}/ from a built manifest (e.g. after rebuilding tag shards):
CUDA_VISIBLE_DEVICES= uv run wa-bench cp-manifest surfaces --name m4
```

## Lineage and split preservation

The manifest lineage is anchored at `m3` (`dedup-v1`, `fiction-kw-v1`). Built manifests are
never overwritten.

- **Default parent:** `build()` defaults to `parent="latest"`, which selects the newest built
  manifest under `CP/manifest/` (having a `MANIFEST.json`, ignoring dot-prefixed temp dirs).
  The resolved parent is recorded in both `MANIFEST.json` (`"parent"`) and `report.json`
  (`"parent"` and `"lineage"`).
- **Existing groups keep their split:** Every item or group present in the parent manifest
  inherits its parent split. Label changes (such as a new `fiction` rule) or added sources
  never reshuffle existing `loop-dev`, `audit-dev`, `test`, or `train` assignments.
- **New groups:** Only groups not present in the parent are assigned fresh, using the same
  stratification among themselves (`dev` alternates `loop-dev` / `audit-dev` within
  `fiction x length` by `rank(group_id)`; WritingPrompts-only `train` groups top up the
  600-group reserve within `tag x year` by `rank(group_id)`; remaining new groups go to
  `train` with a subrole from `SUBROLE_EDGES`).
- **Merge conflict rule (`strictest_split_drops_looser`):** If a dedup or grouping change
  merges groups that the parent assigned to different splits, the merged component takes the
  strictest parent split (`test` > `audit-dev` > `loop-dev` > `train`) and every row from a
  looser parent split is dropped (`dropped.jsonl` with
  `reason="parent_conflict:<looser><stricter>"`, counted in
  `report.json["lineage"]["parent_conflict_dropped"]` and `report.json["dropped"]`). No row
  ever moves between `loop-dev` and `audit-dev`/`test` (or any other pair of splits) in either
  direction.
- **Un-merged groups:** Because inheritance looks up each row's `row_id` before falling back to
  `upstream`, splitting a previously merged parent group keeps both halves in their parent
  split rather than reassigning one half fresh.
- **Reproducibility check:** `cp-manifest check` reads `"parent"` from the built manifest's
  `MANIFEST.json`, rebuilds into `.check-<name>` with that same parent, compares every file's
  size and SHA-256, and deletes `.check-<name>`.
