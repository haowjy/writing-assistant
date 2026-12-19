"""The frozen declaration of every track: primary metric, floors, keep rule, budget.

Design: `portfolio.md` of the work item `creative-priming` ("Per-track metrics, floors and keep
rules", the track table, the GPU-hour allowances). A loop imports `TRACKS` and cannot change
it: the declarations are frozen dataclasses in a read-only mapping, and a change here is a
commit the auditor sees (`TRACKS_VERSION` is the hash of this file, `Track.eval_version` of
the track's metric code, `HARNESS_VERSION` of the whole harness; score records and ledger
lines carry them).

Floor margins below are v0 defaults chosen before any measurement. The preflight's spread
and sizing job replaces them once (done criterion 4 of the portfolio), as one commit.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.harness.scorers import GRADER, TRAINING_REWARD

PRIMING = Path(__file__).resolve().parents[1]


def source_hash(*paths: str) -> str:
    """sha256 over the named files under `priming/`, in order (first 16 hex). A file not yet
    merged into this checkout hashes as "absent:<path>", so its arrival changes the version."""
    def part(p: str) -> bytes:
        f = PRIMING / p
        return f.read_bytes() if f.exists() else f"absent:{p}".encode()
    return sha256(b"".join(part(p) for p in paths))[:16]


IDEA_EVAL = ("harness/evaluate.py", "harness/metrics.py", "harness/scorers.py")
# Metric code not written yet has its place here and hashes as absent until it lands:
# `harness/pairs.py` (Jimmy's blind pairs, pair accuracy, rank stability). `harness/style.py`
# (LUAR/StyleDistance AV similarity, WQRM) has landed; EQ slop rate is not in it yet.
TRACKS_VERSION = source_hash("harness/tracks.py")
# The code that decides what a generation or a score contains; the queue, CLI and auditor
# don't, so editing them leaves stored records current.
HARNESS_VERSION = source_hash("contract.py", "harness/generate.py", "harness/runs.py", *IDEA_EVAL)


@dataclass(frozen=True)
class Floor:
    """`noninferior`: the paired 95% CI of (candidate - baseline) has its low end above -margin
    (signs flipped for a lower-is-better metric). `at_least`: the candidate's mean is >= value.

    `unit="within_prompt_sd"` expresses a `noninferior` margin in units of the baseline's pooled
    within-prompt SD (`refs_<metric>_sd`), so the floor does not depend on an arbitrary RM scale.
    `calibrated=False` marks a provisional margin awaiting `spread-and-sizing` calibration.
    """

    metric: str
    rule: Literal["noninferior", "at_least"]
    value: float
    higher_is_better: bool = True
    unit: Literal["raw", "within_prompt_sd"] = "raw"
    calibrated: bool = True


@dataclass(frozen=True)
class Track:
    key: str
    name: str
    form: Literal["sweep", "loop", "probe", "planned", "fixed-test", "validation"]
    primary: str  # a metric column of the track's per-prompt table
    higher_is_better: bool
    floors: tuple[Floor, ...]
    # `paired-ci`: the paired 95% bootstrap CI of the primary excludes zero in the good
    # direction, every floor holds, and a trained candidate does so on both seeds.
    # `preregistered`: a fixed test, reported as run; nothing is kept or tuned from it.
    keep: Literal["paired-ci", "preregistered"]
    budget: str  # key of BUDGETS the track's GPU jobs are charged to
    trained: bool = False  # trained candidates are audited on two seeds
    # The scorer a trained candidate optimises (a `scorers.MODELS` key; "" when no model scores
    # it, e.g. FTPO's fixed preference pairs). It may not be the grader; None is undeclared,
    # which the auditor refuses for a trained track.
    reward: str | None = ""
    unit: Literal["prompt", "family", "group"] = "prompt"  # bootstrap unit; bench tasks resample by template family
    eval_code: tuple[str, ...] = IDEA_EVAL  # files under priming/ that compute the primary and floors
    # Evaluators frozen by another lane: path -> full sha256. The version is computed from the
    # pin, and a present file that differs from it raises: the protocol moved under the track.
    pinned: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.reward and self.reward == GRADER:
            raise ValueError(f"track {self.key} trains against {self.reward}, which grades it")

    @property
    def eval_version(self) -> str:
        for path, digest in self.pinned:
            f = PRIMING / path
            if f.exists() and sha256(f.read_bytes()) != digest:
                raise RuntimeError(f"track {self.key}: {path} is not the pinned evaluator {digest[:12]}")
        if self.pinned:
            return sha256(":".join(d for _, d in self.pinned))[:16]
        return source_hash(*self.eval_code)


# Quality is the grader's (`scorers.GRADER`, provisional until the preflight lane validates
# one), never the training reward. Margin is in baseline within-prompt SD units, provisional
# until calibrated on the grader's own scale: `spread-and-sizing` (2026-12-19) sized 0.25 SD on
# Skywork-8B (1.28 pts, pooled RMS SD 5.136, thinking on), the training reward, not the grader.
QUALITY = Floor("quality", "noninferior", 0.25, unit="within_prompt_sd", calibrated=False)
UPTAKE = Floor("term_uptake", "at_least", 0.5)  # bound arms only; an unbound arm reports it
DISTINCT = Floor("filtered_distinct", "noninferior", 1.0)
WQRM = Floor("wqrm", "noninferior", 0.1)


def _idea(key: str, name: str, form, budget: str, trained: bool, reward: str = "") -> Track:
    return Track(key, name, form, "filtered_distinct", True, (QUALITY, UPTAKE), "paired-ci", budget, trained,
                 reward=reward)


TRACKS: MappingProxyType[str, Track] = MappingProxyType({t.key: t for t in (
    _idea("1", "untrained arms", "sweep", "track1", False),
    # Lane C's frozen protocol `tag-reconstruction-v0` (priming/tags/eval.py): one deterministic
    # mask per loop-dev work group; recall@5/10/20 with seen and unseen targets reported apart.
    # The bars to beat are Round 3's train-fold-selected per-band bars under protocol-fix (tuned
    # EASE and the wide description L3AE; docs/creative-priming-tags.md), not conditional
    # co-occurrence (baseline-v2), which tuned EASE beats.
    Track("2", "sampler and concept space", "loop", "recall.seen.10", True, (), "paired-ci", "track2",
          unit="group", eval_code=("tags/eval.py",),
          pinned=(("tags/eval.py", "663c5cb5bc58809c451e3800e35d441e2a130257d80424cd024267c5906fd673"),)),
    Track("3", "predicting creativity and surprise", "fixed-test", "pair_accuracy", True, (), "preregistered", "cpu",
          eval_code=("harness/pairs.py",)),
    _idea("4", "offline primer training", "loop", "track4", True, TRAINING_REWARD),
    _idea("5", "online RL (concept primer)", "planned", "track5", True, TRAINING_REWARD),
    _idea("6", "inside the model", "probe", "track6", True),
    Track("7", "writer diversity variants", "probe", "filtered_distinct", True, (QUALITY,), "paired-ci", "track7"),
    # Jimmy's blind pairs on the 20 real requests; rank stability of primer arms on a variant writer.
    Track("8", "real tasks and composed stack", "validation", "blind_pair_winrate", True,
          (Floor("rank_stability", "at_least", 0.6),), "paired-ci", "auditor", eval_code=("harness/pairs.py", *IDEA_EVAL)),
    # The planner's reward gates on quality (portfolio, "Track 9 structure-planner reward").
    Track("9", "story structure and emotion", "sweep", "blind_pair_winrate", True, (DISTINCT, QUALITY), "paired-ci",
          "track9", trained=True, eval_code=("harness/pairs.py", *IDEA_EVAL), reward=TRAINING_REWARD),
    # Track 10 is never one scalar: FTPO and AV-GRPO are declared apart and share a budget.
    Track("10-ftpo", "anti-slop (FTPO)", "probe", "slop_rate", False, (WQRM, DISTINCT), "paired-ci", "track10",
          trained=True, eval_code=("harness/style.py", *IDEA_EVAL)),
    # AV-GRPO as planned optimises AV similarity x a WQRM gate and is graded by AV similarity and a
    # WQRM floor: its reward stays undeclared (the auditor refuses it) until Track 10 picks graders
    # it does not train against.
    Track("10-av", "author voice (AV-GRPO)", "planned", "av_similarity", True, (WQRM, DISTINCT), "paired-ci", "track10",
          trained=True, eval_code=("harness/style.py", *IDEA_EVAL), reward=None),
)})

# Queue owners that are not tracks: the shared base work (references, preflights, smokes) and
# the auditor's held-out runs. A track's jobs are charged to its own budget.
OWNERS = frozenset({"base", "auditor"})

# GPU hours are logged per owner but not capped: Jimmy removed the allowances on 2026-12-19 (the 3090 is
# local and free). The keys stay so every job is charged to an owner. `cpu` takes no GPU job.
BUDGETS: MappingProxyType[str, float] = MappingProxyType({
    b: float("inf") for b in ("base", "track1", "track2", "track4", "track5", "track6", "track7", "track9",
                              "track10", "auditor", "cpu")
})
