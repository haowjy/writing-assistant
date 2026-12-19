# priming/ — what the code doesn't show

Shared contract (`contract.py`), prompt dedup (`dedup.py`), split manifest (`manifest.py`),
and source importers (`sources/`). Harness and trainer notes live in
`priming/harness/.context/CONTEXT.md`; tag-matrix commands live in
`docs/creative-priming-tags.md`; manifest build commands live in
`docs/creative-priming-manifest.md`.

## Building a manifest

- Never rebuild a manifest without a parent unless you are intentionally starting a brand-new
  root split (`--parent none`). `wa-bench cp-manifest build --name <N>` defaults to
  `--parent latest` (the newest built manifest under `CP/manifest/`).
- The active lineage is anchored at `m3` (`dedup-v1`, `fiction-kw-v1`). `m1 -> m2` and
  `m2 -> m3` were pre-lineage rebuilds that reshuffled held-out splits before any experiment
  read held-out prompts; from `m4` onward, every build preserves its parent's splits.
- When dedup or grouping merges groups from different parent splits, `manifest.assign()` applies
  `strictest_split_drops_looser` (`test` > `audit-dev` > `loop-dev` > `train`): the merged
  component keeps the strictest parent split and drops rows from looser parent splits as
  `parent_conflict:<looser><stricter>`, so no row ever crosses between `loop-dev` and
  `audit-dev`/`test`.
- `wa-bench cp-manifest check --name <N>` reads `"parent"` from `<N>/MANIFEST.json` and
  rebuilds beside `<N>` with that exact parent (not `latest`, which would otherwise resolve to
  `<N>` itself).
- `wa-bench cp-manifest build` also rewrites `CP/surface/{loop,audit}/`. For throwaway or
  diagnostic builds that must not move the live surfaces, call `manifest.build(...)` directly
  in Python and delete the throwaway directory and `.log` when done.
