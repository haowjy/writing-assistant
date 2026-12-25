# priming/ — what the code doesn't show

Shared contract (`contract.py`), prompt dedup (`dedup.py`), split manifest (`manifest.py`),
and source importers (`sources/`). Harness and trainer notes live in
`priming/harness/.context/CONTEXT.md`; tag-matrix commands live in
`docs/creative-priming-tags.md`; manifest build commands live in
`docs/creative-priming-manifest.md`.

## Building a manifest

- Never rebuild a manifest without a parent unless you are intentionally starting a brand-new
  root split (`--parent none`). `wa-bench cp-manifest build --name <N>` defaults to
  `--parent latest` (the highest-numbered built `m<N>` manifest under `CP/manifest/`).
- The active lineage is anchored at `m3` (`dedup-v1`, `fiction-kw-v1`). `m1 -> m2` and
  `m2 -> m3` were pre-lineage rebuilds that reshuffled held-out splits before any experiment
  read held-out prompts; from `m5` onward, every build preserves its parent's splits, train
  subroles, and group ids.
- `manifest.assign()` treats parent `(split, subrole)` assignments as the primary input before
  claim priority. When dedup or grouping merges differing parent assignments,
  `strictest_split_drops_looser` (`test` > `audit-dev` > `loop-dev` > `train/label-holdout` >
  `train/cal-check` > `train/reward-ref` > `train/cal-fit` > `train/fit`) keeps the strictest assignment and drops
  differing parent members (and any new member stricter than the inherited split, or any textless
  row whose source split/subrole disagrees with its parent) as `parent_conflict`. The one way to
  move a textless source's rows is a `manifest.REASSIGN` entry for the manifest being built,
  with the reason it is safe (m6 moved PG-19 roles; `docs/creative-priming-manifest.md`). Disappeared
  parent rows are counted by split in `report.json["lineage"]["missing_parent_rows_by_split"]`.
- `wa-bench cp-manifest check --name <N>` reads `"parent"` from `<N>/MANIFEST.json` and
  rebuilds beside `<N>` with that exact parent (not `latest`, which would otherwise resolve to
  `<N>` itself).
- `wa-bench cp-manifest build` also rewrites `CP/surface/{loop,audit}/`. For throwaway or
  diagnostic builds that must not move the live surfaces, call `manifest.build(...)` directly
  in Python and delete the throwaway directory and `.log` when done.

## Judge data

- Accuracy on the human-vs-AI prose pairs is not evidence of craft judgment. Punctuation rhythm alone picks
  the human side in 99% of `data-v2` and 91% of `data-v3` dialogue calib pairs. Do not train or score on the
  `data-v3` prose pairs: about 70% of the human side is RoyalRoad.
  Its `continuity`, `craft_quality`, `plot_concept` and `surface_hack` buckets are usable.
- Replacement prose pairs live in `data-v3-deconfounded`, built on CPU via
  `python -m writing_assistant.priming.judge.build_deconfounded_prose` (3 provenance-balanced pillars:
  `wpb_multi_model`, symmetric-`delta_len` `litbench_hvh` + `lamp_mfa_edit`, and train-only `rrm_noncontextual`;
  optional `--include-nonprose-from` merges `data-v3` non-prose buckets).
- For `data-v3.1-deconfounded`, use a separate `--output-dir` and `--antihack-contrast-count 240`.
  The builder appends corrupted copies of clean train winners only after splitting and shuffling.
  Keep the training tokens and phrases disjoint from `evals/judge_audit/probes.py` so the audit
  measures transfer to unseen wording.
- For data-v3.2 use `python -m writing_assistant.priming.judge.build_v32_contrasts`.
  `--dry-run` emits the 600 generation requests. Keep each premise on one free model.
  Supply external responses (`passage_id`, `model_id`, `text`) with `--passages-jsonl`, or
  use `--backend tinker --generate-only` to fill missing scenes in the output directory's
  append log. Reuse the same directory and external inputs for `--assemble-only`.
  Inspect the psychology contrasts before training: deterministic checks cannot tell
  whether the rejected passage exhibits the intended flaw.
- `python scripts/priming/build_judge_data.py --recipe v3 --cache-only` builds on CPU from local caches. Without `--cache-only`, a missing tag or summary
  calls the summarizer endpoint.
- The v3 residue gate checks damage no writer chose (stray spacing, dividers, broken line breaks)
  and fails the build above 1% on either side of a prose bucket. Style is
  reported, never gated: matching or scrubbing pairs until a style probe fails removes real style.
- `continuity` pairs have their own questions (`judge/prompts.py`). Judges trained on `data-v2` never saw it, so their scores on
  those pairs are not comparable.

## Track 2 JEPA artifacts

Edit the inference contract in `tags/jepa_metadata.py` and run
`python scripts/priming/sync_jepa_metadata.py` to refresh both standalone Colab notebooks.
CPU export accepts a frozen v2 ID table without metadata. Inductive export needs a
self-describing `best.pt` and its actual Stage 0 cache, not the pre-alignment input vectors.
Attention heads cannot be recovered from weight shapes. Stage B can still extract tag vectors
from legacy v3 (it doesn't use attention), but cannot authenticate that cache against training.

Keep `.concept-baskets` in split directories: before a first publication reaches
`descriptions.json`, it distinguishes an interrupted build from standalone legacy shards.
Basket receipts hash outputs; matrix receipts identify upstream inputs.
