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
- Quality defaults to Skywork-V2-Llama-3.1-8B (the 4B failed the agreement gate: 0.55
  within-prompt Spearman and 0.42 within-prompt R² on cal-check;
  `CP/jobs/preflight-skywork-spearman/README.md`). Validated on surface-hack resistance in
  `CP/jobs/preflight-flattery-probe/README.md` (2026-12-19: flattery 5.0%, list 18.3%, padded
  8.3% vs v0.2 89.5% / 60.1%), so `scorers.QUALITY_SCORER_VALIDATED = True` for idea-track
  coherence/prompt-following gating; `tracks.QUALITY` is calibrated at 0.25 within-prompt SD
  (1.28 Skywork pts with thinking on; pooled RMS SD 5.136 in
  `CP/jobs/preflight-spread-and-sizing/README.md`). **Caveat:** Skywork-8B has zero within-prompt
  agreement with WQRM on fiction (rho = -0.035) and prefers stock Qwen3-8B over PG-19 literature
  (AUC 0.127). Track 10 uses `harness/style.py` (`WqrmScorer`, PG-19 AUC 0.994; `LuarEmbedder`
  5v5 floor 0.880 / ceiling 0.909; `StyleDistanceEmbedder` 5v5 floor 0.942 / ceiling 0.975;
  `CP/jobs/preflight-av-ceiling-floor/README.md`).
- Thinking stays **ON** with a **4,096-token cap** for evaluation (`preflight-spread-and-sizing`:
  turning thinking off failed the arm-order gate with Kendall tau = 0.667 on `filtered_distinct`
  and 0.333 on `distinct`; at 4,096 with thinking on, p99 is 3,777 tokens and cap-hit rate is
  0.68%).
- In the Table 1 reproduction Skywork-8B stands in for the paper's Qwen3-235B judge, so quality
  and the filtered columns are a local adaptation; raw diversity alone confirms Table 1.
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
  reads: job id, purpose, splits read. `auditor.verdict` takes the per-arm scores from the
  audit store to `decide`.

## Training data

Rows reach a trainer only through `harness/export.py`: train-split stock generations
(`Records.generations(track, "train")`) or train prompts, every ancestor checked with
`manifest.check_lineage`, and a `<data>.receipt.json` naming the data's sha256 and recipes.
`train()` refuses data without a matching receipt.

## Seams with other lanes

- Prompts come from `manifest.read` (Lane A); text is `row.meta["text"]`. `evaluate.select`
  takes fixed counts by `contract.rank`, one row per group.
- Track 2's eval version is Lane C's `priming/tags/eval.py` pinned by sha256; if that file is
  present and differs, `Track.eval_version` raises.
- Tracks 3, 8, 9 and 10 name metric files not written yet (`harness/pairs.py`,
  `harness/style.py`); they hash as absent until they land, which changes those versions.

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
