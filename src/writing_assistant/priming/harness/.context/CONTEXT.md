# priming/harness/ — what the code doesn't show

Design: work item `creative-priming`, `portfolio.md` and `shared-base-plan.md`. Commands:
`python -m writing_assistant.priming.harness -h`; training: `python -m writing_assistant.priming.train`.

## Environments

- GPU code (scorers, trainer) needs the `train` extra. `uv run` re-syncs the venv to the
  default groups and **uninstalls the extra**: while a queue job runs from this venv, run
  tests with `uv run --no-sync pytest` (or `uv run --extra train ...`), never plain `uv run`.
- `train` is an extra in the project's one lock, not a separate environment: Unsloth 2026.12,
  TRL 1.20, torch 2.14 (cu130), transformers 5.18 resolved beside `bench` with one change to
  a shared pin (typer 0.29.2 -> 0.28.0, a spaCy dependency). A Colab or other GPU box runs
  `uv sync --extra train` (or `pip install -e '.[train]'`) and gets the same pins.
- vLLM lives in its own environment, `/data/llm-engines/vllm/.venv` (vLLM 0.35, torch 2.14
  cu130): it pins its own torch, and the harness only talks to it over HTTP.

## Inference engine: vLLM, FP8 weights

Measured 2026-12-18 on the 3090, Qwen3-8B, temperature 1, top-p 1, max 4096 tokens, 8 creative
prompts; tokens/s is generated tokens over wall time of the batch:

| Engine | Concurrency | Thinking off | Thinking on |
|---|---|---|---|
| llama.cpp (llamAmpere v0.9.0.5), Q8_0 GGUF, 16 slots, 98k ctx | 1 | 83 | 90 |
| | 16 | 361 | 363 |
| vLLM 0.35, `--quantization fp8` (W8A16 on Ampere), 8k ctx, 83k-token KV | 1 | 81 | 83 |
| | 16 | 741 | 669 |
| | 64 | 1,935 | 1,455 |

The real pilot-refs job sustained ~1,630 tok/s (~56 references/min, 1,745 tokens mean, thinking
on). The GPU-hour calendar assumed 50 tok/s; at these rates generation is ~30x cheaper.
llama.cpp's batching tops out near 360 tok/s here, so it lost on the workload that matters (64
samples per prompt). bf16 weights in vLLM leave ~4 GB of KV on 24 GB, hence FP8; the recipe's
`writer_quant` names it, so FP8 and any other quant never share a cache entry. The endpoint is
`cp-qwen3-8b` in models.toml; its `serve` argv starts the server when a job finds nothing on
the port, and the job stops it before loading scorers (they share the card).

The writer is pinned once, by the endpoint's `weights` (`repo@revision`): the recipe records
it, `{weights}` in `serve` becomes the local snapshot path, and a job refuses a server already
on the port whose `/v1/models` `root` is not that path. Changing the writer is one edit to that
entry (download the snapshot first; jobs run with `HF_HUB_OFFLINE=1`).

With thinking on and a 4,096-token cap (the paper's evaluation setting), about 1.3–3.5% of
stock generations stop at the cap inside the thinking span and have an empty answer. They are
kept in the cache (`row.meta["finish"] == "length"`), but `metrics.prompt_table` excludes empty
references before computing the quality bar, reference SD and deviation, logs the count, and
flags prompts with fewer than `MIN_VALID_REFS` (4) valid references (`refs_insufficient = 1.0`)
so `table1` and `auditor` drop them.

## Metrics: where they follow the paper and where they don't

- Partition: NoveltyBench `src/partition.py` at `64a23be6`, classifier variant. Batched over a
  response's heads with an attention mask; checked equal to NoveltyBench's single-pair call on
  real text (scores identical to 4 decimals). The tokenizer is `microsoft/deberta-v3-large`
  (pinned), which the similarity repo does not ship.
- Jina v5 is called with task `text-matching`; the paper does not say which adapter it used.
- Grading is separate from the training reward (tech lead, 2026-12-19). Trainers optimise
  `scorers.TRAINING_REWARD` (Skywork-V2-Llama-3.1-8B; the 4B failed the agreement gate: 0.55
  within-prompt Spearman on cal-check, `CP/jobs/preflight-skywork-spearman/README.md`); the
  quality column of every per-prompt table comes from `scorers.grader()` (`GRADER`), which
  refuses the training reward. Each `Score` records its grader, `Track.reward` declares what a
  trained track optimises, and the auditor refuses a trained track's arm graded by that
  reward. `10-av`
  leaves its reward undeclared, so the auditor refuses it: as planned it trains on a WQRM gate
  and is floored by WQRM.
- The training reward is not validated for fiction (`REWARD_VALIDATED = False`). It resists surface
  hacks (`CP/jobs/preflight-flattery-probe/README.md`, 2026-12-19: prefers the flattery / list /
  padded rewrite 5.0% / 18.3% / 8.3% vs Flattery/Fluff/Fog v0.2's 89.5% list / 60.1% verbose).
  But it has zero within-prompt agreement with WQRM on fiction (rho = -0.035) and prefers
  stock Qwen3-8B over PG-19 literature (AUC 0.127). Track 10 uses `harness/style.py`
  (`WqrmScorer`, PG-19 human-vs-model AUC 0.994; `LuarEmbedder` 5v5 floor 0.880 / ceiling 0.909;
  `StyleDistanceEmbedder` 5v5 floor 0.942 / ceiling 0.975;
  `CP/jobs/preflight-av-ceiling-floor/README.md`). The `av-ceiling-floor` job reads the loop
  surface's train PG-19 books only (reward-reference vs conditioning for the ceiling); it ran
  under m5, before m6 moved 8 conditioning books to loop-dev.
- The draw-rule premise test (`scripts/priming/draws.py`) uses frozen `Salesforce/WQRM-PRE`
  alongside Skywork, as two separate measures. It uses the same paragraph scoring code as
  `Salesforce/WQRM`, but the checkpoint and its scores are not interchangeable with the
  WQRM calibration above. Neither score is used as a training reward in this test.
- The grader is provisional (`GRADER_VALIDATED`). No candidate is validated yet: the Mac mini Qwen3-14B judge
  takes ~33 s a response and the Qwen3-32B story judge flips 19 of 90 calls when the order is swapped
  (`docs/creative-priming-preflight2.md`). A grader is adopted only after it passes a blind check on fiction.
  The placeholder, `judge:qwen3-32b-mini`, is the paper's Figure 17 judge (six universal components, mean, 0-100)
  on the Mac mini: on Qwen3-14B there it took ~33 s per response at 4 in flight, far too slow
  for Table 1's 12,800 responses. `tracks.QUALITY` expresses its noninferiority margin in
  baseline within-prompt SD units (`unit="within_prompt_sd"`, `calibrated=False`):
  `spread-and-sizing` sized 0.25 SD on Skywork-8B (1.28 pts, pooled RMS SD 5.136,
  `CP/jobs/preflight-spread-and-sizing/README.md`), the training reward's scale, not the grader's.
- Distinct clusters on fiction use a full-context judge. NoveltyBench v1.0's DeBERTa reads the
  first 128 tokens of each response; 95% of our stock responses are longer (review `p24069`).
  `scorers.LLMEquivalence` asks NoveltyBench v1.1's equivalence definition of one response
  against the current class heads, behind the same `metrics.Equivalent` interface;
  `evaluate.score_arm(fiction_equivalent=...)` uses it for prompts with `meta["fiction"]` and
  records `partition_full_context`. DeBERTa stays for the rest and for Table 1 (published
  numbers). v1.1 itself partitions a set in one call; ours is one call per response. Neither is
  validated as a whole-story keep rule: on 90 loop-dev pairs Qwen3-32B and DeBERTa disagreed on
  29 of 78 binary calls, and a spot-check found Qwen right on 4-5 of 6 narrative calls
  (`docs/creative-priming-preflight2.md`, `scripts/priming/preflight2_judge.py`).
- Deviation is the expected distance to the nearest of `metrics.DEVIATION_REFS` (4) references
  drawn from the valid ones, computed exactly from all of them. The paper's nearest of 64 falls
  as the reference count grows, and empty references leave 4..8 per prompt here, so a plain
  minimum would let the reference count decide survivors: on 20 loop-dev prompts (160 untrained
  primed responses, 14 references each) 10.0% passed 0.2 against 4 references and 5.6% against
  14; the fixed-4 form gives 9.4% from 8 references and 8.75% from 14
  (`CP/checks/base-fixes-2026-12-19/README.md`). Every prompt needs 4 valid references. The
  preflight probe (`scripts/priming/preflight2.py deviation`) measured the same drift with the
  plain minimum on three arms (Verbalized Sampling 29.4/25.4/21.8% at 4/8/16 references) and
  proposed freezing 8 references; the fixed-4 expected minimum replaced that proposal.
- Thinking stays **ON** with a **4,096-token cap** for evaluation (`preflight-spread-and-sizing`:
  turning thinking off failed the arm-order gate with Kendall tau = 0.667 on `filtered_distinct`
  and 0.333 on `distinct`; at 4,096 with thinking on, p99 is 3,777 tokens and cap-hit rate is
  0.68%).
- In the Table 1 reproduction the grader stands in for the paper's Qwen3-235B judge, so quality
  and the filtered columns are a local adaptation; raw diversity alone confirms Table 1. The
  reproduction is deferred (not run); `runs.table1` stages grader, Jina and DeBERTa one at a
  time, each saved before the next loads. Grading is one shard per prompt and arm (a judge
  takes ~30 s a response), under the grader the job pinned in its `grader` shard on its first
  run, so a resumed job never mixes graders when `GRADER` changes.
- LLM judges (`LLMJudge`, `LLMEquivalence`) call their endpoint on a private event loop in a
  daemon thread: jobs are `asyncio.run(...)` and grade after generating, inside the running
  loop, where driving a second loop in the same thread raises.
- Diversity and deviation are reported x100 as in the paper's tables; the deviation threshold
  (0.2) applies before scaling.
- Preflight and calibration jobs (`refs`, `rm-bridge`) default to
  `--source writingprompts,infinite-chats` (divided evenly) so WritingPrompts fiction premises
  are included alongside Infinite-Chats.

## Queue

- Hours are charged once a minute while a job runs and at its end: a killed runner loses at
  most a minute of accounting. A budget is checked when a job starts, so the job that crosses
  a cap finishes.
- A job's process (and the vLLM server it starts) dies with the runner through
  PR_SET_PDEATHSIG, so nothing keeps the card after a kill; the next runner restarts the job.
- Jobs run in submission order (ties by id). `Job` has no env field: wrap argv in `env K=V`.
- A job names its owner (`track`: a track key, `base` or `auditor`); the budget follows
  from it. `queue submit-fake` is CPU-only so trying the queue never spends a real budget.
- JSONL files (queue log, hours, records, ledger, audit log) are appended with
  `episode.store.append_jsonl`, which cuts a line a killed writer left unfinished before it
  writes. It takes no lock: one runner runs one job at a time, so each file has one writer.

## Auditor

- `queue submit-audit TRACK COMMIT --seed S -- <job args>` exports the commit (`git archive`)
  to `CP/audit/checkouts/<sha>/` and queues the job there with `--surface audit`, owner
  `auditor`, one job id per seed. Only such a job gets `CP_AUDITOR=1`, and `--surface audit`
  refuses to run without it. Table 1 (`submit-preflight table1-repro`) goes the same way.
- Checkouts share a virtualenv per `uv.lock` hash (`CP/audit/envs/<hash>/`, through
  `UV_PROJECT_ENVIRONMENT`): the train extra is several GB, and most audited commits change
  no dependency. Not yet run end to end (the first audit job builds that env).
- `CP/audit-uses.jsonl` (written by `manifest.read`) is the one record of audit and test
  reads: job id, purpose, splits read.
- A gate needs `auditor.MIN_UNITS` (20) bootstrap units: the percentile bootstrap's one-sided
  false-positive rate is 24.7% with 2 families and 3.4% with 20 (nominal 2.5%). Smaller slices
  (bench-1a audit-dev: 2 families; NoveltyBench test: 9 fiction prompts) get `describe`. A track
  that resamples by family or group needs a unit for every prompt; an empty or partial map is
  refused, not read as prompt resampling.
- A comparison names each arm by the run that scored it (`ArmRun(arm, run)`; run = queue job
  id). `auditor.resolve` takes those `Score` lines from the audit store and refuses lines from
  another split, prompts not live on that split in the manifest, a run with two seeds,
  candidates sharing a seed, a generation scored under two arms, and arms with different
  graders or partition judges. `verdict` decides on audit-dev; `confirm` applies the same rule
  on test and labels the `Verdict` `split="test"`: it confirms a default, never allocates.

## Records and the live manifest

Every `Score` line carries its run (queue job id), the prompt's split, the arm's generation seed
and the generation ids scored; a line without them does not validate. No score line had been
written before these fields existed (2026-12-19: no `scores.jsonl` in either store).

A record keeps the split and subrole its prompt had when it was generated. `Records` checks
each generation's manifest-row parents against the live surface and never serves one whose
prompt was dropped or moved; the lines stay in the file, and a rerun regenerates the prompt
under the same cache key. `python -m writing_assistant.priming.harness records check` counts
them per recipe file (2026-12-19, refs under m5: 312 dropped, 240 moved, all written under m1).

## Training data

Rows reach a trainer only through `harness/export.py`: train-split stock generations
(`Records.generations(track, "train")`) or train prompts, every ancestor checked with
`manifest.check_lineage`, and a `<data>.receipt.json` naming the data's sha256 and recipes.
A `to_row` callback reads every other row it uses (a rejected response, a reference, the prompt
text) through `export.Drawn`, and each one is checked too. `train()` refuses data without a
matching receipt.

## Seams with other lanes

- Prompts come from `manifest.read` (Lane A); text is `row.meta["text"]`. `evaluate.select`
  takes fixed counts by `contract.rank`, one row per group.
- Track 2's eval version is Lane C's `priming/tags/eval.py` pinned by sha256; if that file is
  present and differs, `Track.eval_version` raises.
- Tracks 3, 8 and 9 name `harness/pairs.py`, not written yet; it hashes as absent until it
  lands, which changes those versions. Track 10's `harness/style.py` (WQRM, LUAR, StyleDistance
  scorers) landed with the preflight calibrations; no Track 10 score predates it.

## Trainer (`priming/train/`)

Smoke-tested on the 3090 through the queue (Qwen3-0.6B, scratch data; READMEs in
`CP/jobs/smoke-train-*/`): SFT trains, resumes from its last checkpoint, and halves on OOM
(512 -> 256 -> 128); GRPO runs with thinking off and 0% truncation on primer-length prompts
(`smoke-train-grpo-fit`), and recovers from a generation-time OOM by shrinking
`generation_batch_size = lcm(batch, num_generations)` alongside `batch`
(`smoke-train-grpo-oom-halving`: 512 -> 256 with accumulation 1 -> 2).
- Models load from the pinned local snapshot path: given a Hub name, Unsloth swaps in its own
  `unsloth/...` re-upload (another revision, not cached).
- Qwen3 thinks by default; GRPO sets `enable_thinking` from the run (off unless asked), or a
  short completion budget never reaches an answer.
- Each run keeps its own datasets cache (`<out>/datasets-cache`): part of the shared HF cache is
  root-owned.
- `Run.model` is `repo@<40-hex revision>` or a local directory (a trained checkpoint).
- Not exercised yet: a run on Qwen3-8B in 4-bit. Unsloth is frugal: 64 sequences of 2,048 tokens
  on the 0.6B fit in 24 GB, so start a run's batch high.
