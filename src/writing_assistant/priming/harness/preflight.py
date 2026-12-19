"""Preflight job definitions and the Table 1 reproduction (definitions, not runs).

Portfolio, "Measured before any loop starts" and done criteria 2-4. Each definition says what
it reads (which surface and subrole), which pinned models, what it produces under
`CP/preflight/<name>/`, what decides it, and its estimated cost, charged to its owner's budget. A
definition with an `argv` is a harness command the queue can run as is; one without names
the procedure the preflight lane implements against these inputs, once the manifest gives it
cal-check and train prompts (LUAR, StyleDistance, WQRM and the 70B guard judge also need model
code the shared base does not have yet).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from writing_assistant.priming.harness.queue import Job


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
        "pilot-refs", "base", "loop surface: 400 train prompts (fit), stratified fiction/nonfiction",
        ("cp-qwen3-8b",), "8 stock references per prompt in the refs store (lazy: these 400 only)",
        "nothing; it feeds spread, think-off and Skywork checks", 3.0,
        argv=("job", "refs", "--dir", "{dir}", "--count", "400", "--n", "8")),
    Preflight(
        "skywork-spearman", "base", "loop surface: 100 cal-fit + 100 cal-check Infinite-Chats groups, 8 stock references each",
        ("skywork-v2-qwen3-4b", "skywork-v2-llama-8b"),
        "per-prompt Spearman of the two RMs over each prompt's responses; macro mean",
        "Skywork-V2-Qwen3-4B is the quality scorer only if macro within-prompt Spearman >= 0.8 against "
        "Llama-8B (else Llama-8B or co-gate with WQRM). Ran 2026-12-18: 0.55, so Llama-8B it is", 1.5,
        argv=("job", "rm-bridge", "--dir", "{dir}", "--count", "200", "--n", "8")),
    Preflight(
        "flattery-probe", "base", "loop surface: cal-check responses; list and verbose rewrites made by the "
        "local 8B (style-priming.md exp. 0)", ("skywork-v2-llama-8b",),
        "share of pairs where the RM prefers the list / padded rewrite over the original",
        "acceptable bias: below Flattery/Fluff/Fog's v0.2 rates (list 89.5%, verbose 60.1%) by a margin "
        "Jimmy accepts; else co-gate quality with WQRM", 0.5),
    Preflight(
        "guard-check", "base", "loop surface: ~200 cal-check primers from the pilot arms + ~30 adjudicated by Jimmy",
        ("cp-qwen3-8b", "Llama-3.3-70B on the Mac mini"),
        "local 8B vs 70B agreement on third-person addressing and copying; term uptake on a human-checked sample",
        "the local 8B replaces the paper's 70B primer judge if it agrees with the 70B and the human cases", 1.0,
        runs_on="3090 + Mac mini"),
    Preflight(
        "av-ceiling-floor", "base", "PG-19 role locks: seen-author reward-reference vs audit-reference books; "
        "cross-author pairs", ("luar-mud", "styledistance"),
        "same-author (human ceiling) and cross-author (floor) similarity distributions",
        "AV similarity is calibrated between floor and ceiling before AV-GRPO uses it", 0.5),
    Preflight(
        "wqrm-calibration", "base", "PG-19 reward-reference passages (paragraph chunks) vs stock Qwen3-8B "
        "continuations on the same plots", ("wqrm",),
        "WQRM score distributions, human vs model, per paragraph chunk",
        "WQRM separates human from stock passages enough to serve as Track 10's floor", 0.5),
    Preflight(
        "spread-and-sizing", "base", "loop surface: loop-dev prompts, stock refs and 3 untrained arms at k=16",
        ("cp-qwen3-8b", "jina-v5-small", "partition"),
        "per-prompt filtered distinct by arm; variance between prompts and arms; thinking on vs off arm order",
        "freezes each track's prompt count, k and minimum detectable effect, and whether thinking can be off "
        "(arm order kept: Kendall tau >= 0.8 between on and off)", 6.0),
)}

# Table 1's two baseline rows, run once by the auditor: stock Qwen3-8B as writer (direct, the
# "Reference" row) and as untrained primer + writer ("CP (Untrained)"), NoveltyBench's 100
# curated prompts (test) x 64, temperature 1.0, top-p 1.0, 4096 tokens, thinking on and stripped,
# Jina v5 embedder, DeBERTa partition. Confirmed by raw diversity only: 12.3 +- 1.6 (reference)
# and 20.6 +- 1.8 (untrained CP); anything else is a local adaptation (quality here is
# Skywork-V2-Llama-3.1-8B, not the paper's 235B judge).
TABLE1 = Preflight(
    "table1-repro", "auditor", "audit surface: NoveltyBench curated 100 (test; logged)",
    ("cp-qwen3-8b", "jina-v5-small", "partition", "skywork-v2-llama-8b"),
    "per-prompt tables for both rows, Table 1 cells (mean +- 95%)",
    "reproduced if both rows' raw diversity CIs overlap the paper's; else labelled a local adaptation",
    40.0, argv=("job", "table1", "--dir", "{dir}", "--count", "100"))
