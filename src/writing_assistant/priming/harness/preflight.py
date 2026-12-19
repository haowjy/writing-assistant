"""Preflight job definitions and the Table 1 reproduction (definitions, not runs).

Portfolio, "Measured before any loop starts" and done criteria 2-4. Each definition says what
it reads (which surface and subrole), which pinned models, what it produces under
`CP/preflight/<name>/`, what decides it, and its estimated cost, charged to its owner's budget. A
definition with an `argv` is a harness command the queue can run as is; one without names
the procedure the preflight lane implements against these inputs, once the manifest gives it
cal-check and train prompts. LUAR, StyleDistance and WQRM are in `harness/style.py`; the 70B
guard judge has no code yet.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from writing_assistant.priming.harness.queue import Job
from writing_assistant.priming.harness.scorers import GRADER


@dataclass(frozen=True)
class Preflight:
    name: str
    track: str  # the queue owner its hours are charged to (`queue.Job.track`)
    reads: str  # surface, split and subrole
    models: tuple[str, ...]  # keys of scorers.MODELS, or models.toml endpoints (the writer: cp-qwen3-8b)
    produces: str
    decides: str
    est_gpu_hours: float
    gpu: bool = True  # uses the 3090 (the queue waits for VRAM and charges GPU hours)
    runs_on: str = "3090"
    argv: tuple[str, ...] = ()  # harness command; the queue replaces `{dir}` with the job directory

    def job(self) -> Job:
        if not self.argv:
            raise ValueError(f"{self.name}: no harness command yet; implement it against this definition")
        if self.track == "auditor":
            raise ValueError(f"{self.name}: an auditor run is queued from a commit by auditor.audit_job")
        argv = list(self.argv)
        return Job(id=f"preflight-{self.name}", track=self.track, gpu=self.gpu,
                   argv=[sys.executable, "-m", "writing_assistant.priming.harness", *argv],
                   est_hours=self.est_gpu_hours, note=self.decides)


PREFLIGHT: dict[str, Preflight] = {p.name: p for p in (
    Preflight(
        "pilot-refs", "base",
        "loop surface: 400 train prompts (fit), half WritingPrompts + half Infinite-Chats (stratified fiction/nonfiction)",
        ("cp-qwen3-8b",), "8 stock references per prompt in the refs store (train/fit only)",
        "nothing; builds train/fit stock references for Track 4/5 and throughput/cap checks (does not feed "
        "cal-check or loop-dev preflights; wait for spread-and-sizing to settle thinking/cap before expanding)", 3.0,
        argv=("job", "refs", "--dir", "{dir}", "--count", "400", "--n", "8",
              "--source", "writingprompts,infinite-chats")),
    Preflight(
        "skywork-spearman", "base",
        "loop surface: 100 cal-fit + 100 cal-check prompts (half WritingPrompts + half Infinite-Chats), 8 stock references each",
        ("skywork-v2-qwen3-4b", "skywork-v2-llama-8b"),
        "per-prompt Spearman of the two RMs over non-empty responses, macro mean, pooled and within-prompt R^2",
        "Skywork-V2-Qwen3-4B is kept only if macro within-prompt Spearman >= 0.8 against Llama-8B. "
        "Ran 2026-12-18 on Infinite-Chats: 0.55 (95% CI [0.50, 0.61]), so 4B is rejected; Llama-8B stays "
        "provisional until flattery-probe and wqrm-calibration validate it on fiction", 1.5,
        argv=("job", "rm-bridge", "--dir", "{dir}", "--count", "200", "--n", "8",
              "--source", "writingprompts,infinite-chats")),
    Preflight(
        "flattery-probe", "base",
        "loop surface: 60 cal-check responses (30 WritingPrompts + 30 Infinite-Chats) with flattery/list/padded "
        "rewrites + 30 WP x 8 WQRM agreement + PG-19 reward-reference human-vs-model calibration",
        ("cp-qwen3-8b", "skywork-v2-llama-8b", "wqrm"),
        "bias preference rates (Skywork & WQRM), Skywork-vs-WQRM fiction Spearman, PG-19 human-vs-model AUC",
        "acceptable bias below Flattery/Fluff/Fog v0.2 rates (list 89.5%, verbose 60.1%) and fiction agreement "
        "with WQRM; decides whether Skywork-8B stays default or needs WQRM co-gating", 1.0,
        argv=("job", "quality-validation", "--dir", "{dir}", "--count", "60", "--agree-count", "30")),
    Preflight(
        "guard-check", "base", "loop surface: ~200 cal-check primers from the pilot arms + ~30 adjudicated by Jimmy",
        ("cp-qwen3-8b", "Llama-3.3-70B on the Mac mini"),
        "local 8B vs 70B agreement on third-person addressing and copying; term uptake on a human-checked sample",
        "the local 8B replaces the paper's 70B primer judge if it agrees with the 70B and the human cases", 1.0,
        runs_on="3090 + Mac mini"),
    Preflight(
        "av-ceiling-floor", "base", "loop surface, PG-19 train books: seen-author reward-reference "
        "(train/reward-ref) vs conditioning books (different-book ceiling) and cross-author pairs (floor); "
        "never audit-dev or locked books", ("luar-mud", "styledistance"),
        "same-author (human ceiling) and cross-author (floor) similarity distributions (1v1 and 5v5)",
        "AV similarity is calibrated between floor and ceiling before AV-GRPO uses it", 0.5,
        argv=("job", "av-ceiling-floor", "--dir", "{dir}", "--passages-per-work", "20")),
    Preflight(
        "wqrm-calibration", "base", "PG-19 reward-reference passages (paragraph chunks) vs stock Qwen3-8B "
        "continuations on the same plots (run inside flattery-probe / quality-validation)", ("wqrm",),
        "WQRM score distributions, human vs model, per paragraph chunk",
        "WQRM separates human from stock passages enough to serve as Track 10's floor", 0.5),
    Preflight(
        "spread-and-sizing", "base",
        "loop surface: 60 loop-dev prompts (30 WritingPrompts + 30 NoveltyBench), stock refs and 3 untrained arms at k=16",
        ("cp-qwen3-8b", "jina-v5-small", "partition", "skywork-v2-llama-8b", "luar-mud", "styledistance"),
        "per-prompt filtered distinct by arm; variance between prompts and arms; thinking on vs off arm order; "
        "within-prompt quality and style SD for floor margin calibration and prompt/k sizing",
        "freezes each track's prompt count, k, minimum detectable effect, QUALITY floor margin in within-prompt "
        "SD units, and whether thinking can be off (arm order kept: Kendall tau >= 0.8 between on and off)", 6.0,
        argv=("job", "spread-and-sizing", "--dir", "{dir}", "--count", "60", "--n", "16")),
)}

# Table 1's two baseline rows, run once by the auditor: stock Qwen3-8B as writer (direct, the
# "Reference" row) and as untrained primer + writer ("CP (Untrained)"), NoveltyBench's curated
# test groups (95 unique groups across 100 rows in manifest m5) x 64, temperature 1.0, top-p 1.0,
# 4096 tokens, thinking on and stripped, Jina v5 embedder, DeBERTa partition. Confirmed by raw
# diversity only: 12.3 +- 1.6 (reference) and 20.6 +- 1.8 (untrained CP); anything else is a
# local adaptation (quality here is the grader, `scorers.GRADER`, not the paper's 235B judge).
TABLE1 = Preflight(
    "table1-repro", "auditor", "audit surface: NoveltyBench curated (95 unique groups / 100 rows in m5, test; logged)",
    ("cp-qwen3-8b", "jina-v5-small", "partition", GRADER),
    "per-prompt tables for both rows, Table 1 cells (mean +- 95%)",
    "reproduced if both rows' raw diversity CIs overlap the paper's; else labelled a local adaptation",
    40.0, argv=("job", "table1", "--dir", "{dir}", "--count", "95"))
