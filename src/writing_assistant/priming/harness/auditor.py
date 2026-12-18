"""The auditor: reruns a claimed win from its commit on audit-dev and decides it.

Portfolio, "The auditor": the claimed win is rerun from the git commit on `audit-dev` against
the track's frozen baseline (not the loop's previous best). It counts when the paired 95%
bootstrap interval over prompts (resampled by template family for bench tasks) excludes zero
in the good direction and every floor holds; a trained candidate runs two seeds and both must
win; a winner among several arms must beat the runner-up by the same rule. Test-split runs are
logged in `CP/test-uses.jsonl`, and never feed track allocation.

`checkout` exports the commit's tree (`git archive`) so the rerun uses the claimed code, not
the working tree's; `audit_job` is the queue job that runs it there.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from writing_assistant.priming.contract import CP
from writing_assistant.priming.harness.queue import Job
from writing_assistant.priming.harness.records import append_jsonl, now
from writing_assistant.priming.harness.tracks import TRACKS, Floor, Track

REPO = Path(__file__).resolve().parents[4]
PerPrompt = Mapping[str, Mapping[str, float]]  # prompt row id -> metric -> value


def paired_bootstrap(cand: Sequence[float], base: Sequence[float], units: Sequence[str] | None = None,
                     n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (cand - base) and its 95% percentile interval, resampling whole units (prompts,
    or the template family each prompt belongs to) with replacement."""
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    labels = np.asarray(units if units is not None else range(len(diff)))
    groups = [diff[labels == u] for u in dict.fromkeys(labels.tolist())]
    sums = np.array([g.sum() for g in groups])
    sizes = np.array([len(g) for g in groups])
    pick = np.random.default_rng(seed).integers(0, len(groups), size=(n, len(groups)))
    means = sums[pick].sum(1) / sizes[pick].sum(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


@dataclass
class Check:
    metric: str
    mean_diff: float
    lo: float
    hi: float
    passed: bool
    rule: str


@dataclass
class Verdict:
    track: str
    seeds: list[list[Check]]  # per seed: the primary first, then each floor
    won: bool = field(init=False)

    def __post_init__(self) -> None:
        self.won = bool(self.seeds) and all(c.passed for checks in self.seeds for c in checks)


def _check(metric: str, higher: bool, cand: PerPrompt, base: PerPrompt, units: Mapping[str, str] | None,
           rule: str, margin: float = 0.0) -> Check:
    ids = sorted(set(cand) & set(base))
    if set(cand) != set(base):
        raise ValueError(f"{metric}: candidate and baseline ran on different prompts")
    sign = 1.0 if higher else -1.0
    m, lo, hi = paired_bootstrap([sign * cand[i][metric] for i in ids], [sign * base[i][metric] for i in ids],
                                 [units[i] for i in ids] if units else None)
    # Decided in the good direction (sign); reported in the metric's own units.
    ends = sorted((sign * lo, sign * hi))
    return Check(metric, sign * m, ends[0], ends[1], lo > -margin if rule == "noninferior" else lo > 0, rule)


def _floor(f: Floor, cand: PerPrompt, base: PerPrompt, units) -> Check:
    if f.rule == "noninferior":
        return _check(f.metric, f.higher_is_better, cand, base, units, "noninferior", f.value)
    v = float(np.mean([cand[i][f.metric] for i in cand]))
    return Check(f.metric, v, v, v, v >= f.value, f"at_least {f.value}")


def decide(track: Track, candidate_seeds: Sequence[PerPrompt], baseline: PerPrompt,
           units: Mapping[str, str] | None = None, floors: Sequence[str] | None = None) -> Verdict:
    """The keep rule on audit-dev results. `floors` limits which declared floors apply (an
    unbound arm has no term-uptake floor); `units` maps prompt id -> bootstrap unit."""
    if track.keep != "paired-ci":
        raise ValueError(f"track {track.key} is {track.keep}: reported as run, not decided")
    if track.trained and len(candidate_seeds) < 2:
        raise ValueError(f"track {track.key} trains: audit two seeds")
    if track.unit != "prompt" and units is None:
        raise ValueError(f"track {track.key} resamples by {track.unit}: pass units")
    declared = [f for f in track.floors if floors is None or f.metric in floors]
    return Verdict(track.key, [
        [_check(track.primary, track.higher_is_better, c, baseline, units, "excludes-zero")]
        + [_floor(f, c, baseline, units) for f in declared]
        for c in candidate_seeds])


def winner(track: Track, arms: Mapping[str, PerPrompt], baseline: PerPrompt,
           units: Mapping[str, str] | None = None) -> str | None:
    """The best arm by primary mean, if it wins against the baseline and beats the runner-up
    by the same paired rule (single-seed arms, e.g. Track 1's sweep)."""
    sign = 1.0 if track.higher_is_better else -1.0
    ranked = sorted(arms, key=lambda a: -sign * np.mean([v[track.primary] for v in arms[a].values()]))
    best = ranked[0]
    if not decide(track, [arms[best]], baseline, units).won:
        return None
    if len(ranked) > 1 and not _check(track.primary, track.higher_is_better, arms[best], arms[ranked[1]],
                                      units, "excludes-zero").passed:
        return None
    return best


# --- reruns from a commit -------------------------------------------------------------------

def checkout(commit: str, root: Path | None = None) -> Path:
    """The commit's tree, exported once to `CP/audit/checkouts/<sha>/` (idempotent)."""
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", commit], capture_output=True, text=True,
                         check=True).stdout.strip()
    dest = (root or CP / "audit" / "checkouts") / sha
    if not (dest / ".complete").exists():
        dest.mkdir(parents=True, exist_ok=True)
        archive = subprocess.Popen(["git", "-C", str(REPO), "archive", sha], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            raise RuntimeError(f"git archive {sha} failed")
        (dest / ".complete").write_text(now())
    return dest


def audit_job(track: str, commit: str, argv: list[str], *, test: bool = False, vram_gb: float = 20.0,
              est_hours: float = 0.0, note: str = "") -> Job:
    """A queue job that runs a harness job command (`argv` after `job`, `{dir}` the job
    directory) inside the commit's checkout, in that checkout's own locked environment. The
    command reads the audit surface itself (`manifest.read("audit", auditor=True, ...)`, logged
    there); a run on `test` is also logged here when queued."""
    if track not in TRACKS:
        raise KeyError(track)
    dest = checkout(commit)
    if test:
        log_test_use(track, dest.name, note)
    return Job(id=f"audit-{track}-{dest.name[:10]}-{argv[0]}", budget="auditor", cwd=str(dest),
               argv=["uv", "run", "--frozen", "--extra", "train", "--project", str(dest), "python", "-m",
                     "writing_assistant.priming.harness", "job", *argv],
               vram_gb=vram_gb, est_hours=est_hours, note=note)


def log_test_use(track: str, commit: str, note: str, path: Path | None = None) -> None:
    append_jsonl(path or CP / "test-uses.jsonl",
                 [json.dumps({"track": track, "commit": commit, "note": note, "at": now(), "argv": sys.argv})])
