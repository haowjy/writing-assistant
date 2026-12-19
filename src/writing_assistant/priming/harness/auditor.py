"""The auditor: reruns a claimed win from its commit on audit-dev and decides it.

Portfolio, "The auditor": the claimed win is rerun from the git commit on `audit-dev` against
the track's frozen baseline (not the loop's previous best). It counts when the paired 95%
bootstrap interval over prompts (resampled by template family for bench tasks) excludes zero
in the good direction and every floor holds; a trained candidate runs two seeds and both must
win; a winner among several arms must beat the runner-up by the same rule. Test-split runs
never feed track allocation.

`checkout` exports the commit's tree (`git archive`) so the rerun uses the claimed code, not
the working tree's; `audit_job` is the queue job that runs it there with `--surface audit`.
Every read of the audit surface is logged by `manifest.read` in `CP/audit-uses.jsonl`, with
the queue job id and the splits read: that file is the record of test-split use.
`verdict` reads the per-prompt scores of the rerun arms from the audit store and decides.

A percentile bootstrap over few units is anticonservative: under a symmetric null, the
one-sided false-positive rate of the 95% gate is 24.7% with 2 template families, 9.4% with 4,
5.2% with 10 and 3.4% with 20 (nominal 2.5%; 2,000 simulated slices of 6 prompts per family,
half the variance between families). A gate therefore needs `MIN_UNITS` units; a smaller slice
(bench-1a audit-dev has 2 families, NoveltyBench test 9 fiction prompts) gets `describe`, a
per-unit summary that decides nothing.
"""

from __future__ import annotations

import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from writing_assistant.priming.contract import CP, sha256
from writing_assistant.priming.harness.queue import CHECKOUTS, Job
from writing_assistant.priming.harness.records import Records, now
from writing_assistant.priming.harness.tracks import TRACKS, Floor, Track

REPO = Path(__file__).resolve().parents[4]
PerPrompt = Mapping[str, Mapping[str, float]]  # prompt row id -> metric -> value
MIN_UNITS = 20  # bootstrap units a gate needs (module docstring)


class TooFewUnits(ValueError):
    """A slice too small for the bootstrap gate: report it with `describe`."""


def paired_bootstrap(cand: Sequence[float], base: Sequence[float], units: Sequence[str] | None = None,
                     n: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Mean of (cand - base) and its 95% percentile interval, resampling whole units (prompts,
    or the template family each prompt belongs to) with replacement. Refuses fewer than
    `MIN_UNITS` units."""
    diff = np.asarray(cand, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    labels = np.asarray(units if units is not None else range(len(diff)))
    groups = [diff[labels == u] for u in dict.fromkeys(labels.tolist())]
    if len(groups) < MIN_UNITS:
        raise TooFewUnits(f"{len(groups)} bootstrap units, a gate needs {MIN_UNITS}: report it with describe()")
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


def _valid_ids(metric: str, cand: PerPrompt, base: PerPrompt) -> list[str]:
    if set(cand) != set(base):
        raise ValueError(f"{metric}: candidate and baseline ran on different prompts")
    ids = sorted(i for i in cand if not cand[i].get("refs_insufficient") and not base[i].get("refs_insufficient"))
    if not ids:
        raise ValueError(f"{metric}: no prompts with sufficient references")
    return ids


def _check(metric: str, higher: bool, cand: PerPrompt, base: PerPrompt, units: Mapping[str, str] | None,
           rule: str, margin: float = 0.0, label: str | None = None) -> Check:
    ids = _valid_ids(metric, cand, base)
    sign = 1.0 if higher else -1.0
    m, lo, hi = paired_bootstrap([sign * cand[i][metric] for i in ids], [sign * base[i][metric] for i in ids],
                                 [units[i] for i in ids] if units else None)
    # Decided in the good direction (sign); reported in the metric's own units.
    ends = sorted((sign * lo, sign * hi))
    return Check(metric, sign * m, ends[0], ends[1], lo > -margin if rule == "noninferior" else lo > 0, label or rule)


def _floor(f: Floor, cand: PerPrompt, base: PerPrompt, units) -> Check:
    if f.rule == "noninferior":
        margin = f.value
        label = "noninferior"
        if f.unit == "within_prompt_sd":
            ids = _valid_ids(f.metric, cand, base)
            sd_key = f"refs_{f.metric}_sd"
            missing = [i for i in ids if sd_key not in base[i]]
            if missing:
                raise ValueError(f"{f.metric}: within_prompt_sd floor requires {sd_key!r} on baseline prompts")
            sd = float(np.sqrt(np.mean([base[i][sd_key] ** 2 for i in ids])))
            if sd <= 0.0:
                raise ValueError(f"{f.metric}: baseline pooled within-prompt SD ({sd_key}) is zero")
            margin = f.value * sd
            label = f"noninferior ({f.value:g} sd = {margin:.3f})"
        if not f.calibrated:
            label += " [provisional]"
        return _check(f.metric, f.higher_is_better, cand, base, units, "noninferior", margin, label=label)
    ids = sorted(i for i in cand if not cand[i].get("refs_insufficient"))
    if not ids:
        raise ValueError(f"{f.metric}: no prompts with sufficient references")
    v = float(np.mean([cand[i][f.metric] for i in ids]))
    label = f"at_least {f.value}" + ("" if f.calibrated else " [provisional]")
    return Check(f.metric, v, v, v, v >= f.value, label)


def decide(track: Track, candidate_seeds: Sequence[PerPrompt], baseline: PerPrompt,
           units: Mapping[str, str] | None = None, floors: Sequence[str] | None = None) -> Verdict:
    """The keep rule on audit-dev results. `floors` limits which declared floors apply (an
    unbound arm has no term-uptake floor); `units` maps prompt id -> bootstrap unit."""
    if track.keep != "paired-ci":
        raise ValueError(f"track {track.key} is {track.keep}: reported as run, not decided")
    if track.trained and len(candidate_seeds) < 2:
        raise ValueError(f"track {track.key} trains: audit two seeds")
    if track.trained and track.reward is None:
        raise ValueError(f"track {track.key} trains but declares no reward: a grader independent of it cannot be checked")
    if track.unit != "prompt" and units is None:
        raise ValueError(f"track {track.key} resamples by {track.unit}: pass units")
    declared = [f for f in track.floors if floors is None or f.metric in floors]
    return Verdict(track.key, [
        [_check(track.primary, track.higher_is_better, c, baseline, units, "excludes-zero")]
        + [_floor(f, c, baseline, units) for f in declared]
        for c in candidate_seeds])


def describe(track: Track, cand: PerPrompt, base: PerPrompt, units: Mapping[str, str] | None = None
             ) -> dict[str, dict[str, float]]:
    """A slice too small to gate: the primary's mean (candidate - baseline) per unit and over
    all prompts, with the prompt count. Descriptive only; nothing is decided from it."""
    ids = _valid_ids(track.primary, cand, base)
    by_unit: dict[str, list[float]] = {}
    for i in ids:
        by_unit.setdefault(units[i] if units else i, []).append(cand[i][track.primary] - base[i][track.primary])
    out = {u: {"mean_diff": float(np.mean(d)), "prompts": float(len(d))} for u, d in by_unit.items()}
    out["all"] = {"mean_diff": float(np.mean([v for d in by_unit.values() for v in d])), "prompts": float(len(ids))}
    return out


def winner(track: Track, arms: Mapping[str, PerPrompt], baseline: PerPrompt,
           units: Mapping[str, str] | None = None) -> str | None:
    """The best arm by primary mean, if it wins against the baseline and beats the runner-up
    by the same paired rule (single-seed arms, e.g. Track 1's sweep)."""
    sign = 1.0 if track.higher_is_better else -1.0
    def score(a: str) -> float:
        return float(np.mean([v[track.primary] for i, v in arms[a].items()
                              if not v.get("refs_insufficient") and not baseline[i].get("refs_insufficient")]))
    ranked = sorted(arms, key=lambda a: -sign * score(a))
    best = ranked[0]
    if not decide(track, [arms[best]], baseline, units).won:
        return None
    if len(ranked) > 1 and not _check(track.primary, track.higher_is_better, arms[best], arms[ranked[1]],
                                      units, "excludes-zero").passed:
        return None
    return best


def verdict(track: str, candidate_arms: Sequence[str], baseline_arm: str, records: Records | None = None,
            units: Mapping[str, str] | None = None, floors: Sequence[str] | None = None) -> Verdict:
    """`decide` on the audit store's latest scores under the track's current eval version: one
    candidate arm per seed (e.g. `grpo-s0`, `grpo-s1`) against the baseline arm."""
    scores = (records or Records("audit")).scores(track)
    reward = TRACKS[track].reward

    def arm(name: str) -> dict[str, dict[str, float]]:
        mine = [(row, s) for (row, a), s in scores.items() if a == name]
        if not mine:
            raise ValueError(f"track {track}: no audit scores for arm {name!r}")
        if TRACKS[track].trained and (bad := {s.grader for _, s in mine} & {reward, ""}):
            raise ValueError(f"track {track}: arm {name!r} was graded by {sorted(bad)} (\"\" = unrecorded), "
                             f"not a grader independent of its training reward {reward!r}")
        return {row: s.scores for row, s in mine}

    return decide(TRACKS[track], [arm(c) for c in candidate_arms], arm(baseline_arm), units, floors)


# --- reruns from a commit -------------------------------------------------------------------

def checkout(commit: str, root: Path = CHECKOUTS) -> Path:
    """The commit's tree, exported once to `CP/audit/checkouts/<sha>/` (idempotent)."""
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", commit], capture_output=True, text=True,
                         check=True).stdout.strip()
    dest = root / sha
    if not (dest / ".complete").exists():
        dest.mkdir(parents=True, exist_ok=True)
        archive = subprocess.Popen(["git", "-C", str(REPO), "archive", sha], stdout=subprocess.PIPE)
        subprocess.run(["tar", "-x", "-C", str(dest)], stdin=archive.stdout, check=True)
        if archive.wait() != 0:
            raise RuntimeError(f"git archive {sha} failed")
        (dest / ".complete").write_text(now())
    return dest


def audit_job(track: str, commit: str, argv: list[str], *, seed: int = 0, vram_gb: float = 20.0,
              est_hours: float = 0.0, note: str = "") -> Job:
    """A queue job that runs a harness job command (`argv` after `job`, `{dir}` the job
    directory) on the audit surface, inside the commit's checkout, with its own seed.

    Environments are shared by lock file: every checkout whose `uv.lock` is the same runs in
    `CP/audit/envs/<lock hash>`, so a commit that changes no dependency costs no new venv
    (uv re-points the project's editable install at the checkout on each run)."""
    if track not in TRACKS:
        raise KeyError(track)
    dest = checkout(commit)
    env = CP / "audit" / "envs" / sha256((dest / "uv.lock").read_bytes())[:16]
    return Job(id=f"audit-{track}-{dest.name[:10]}-{argv[0]}-s{seed}", track="auditor", cwd=str(dest),
               argv=["env", f"UV_PROJECT_ENVIRONMENT={env}", "uv", "run", "--frozen", "--extra", "train",
                     "--project", str(dest), "python", "-m", "writing_assistant.priming.harness", "job", *argv,
                     "--surface", "audit", "--seed", str(seed)],
               vram_gb=vram_gb, est_hours=est_hours, note=note)
