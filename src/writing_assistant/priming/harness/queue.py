"""The 3090 job queue: file-backed, one job at a time, GPU hours charged to the job's owner.

Layout under `CP/queue/`: `jobs/<id>.json` (spec and state), `runner.lock` (held by the one
runner), `hours.jsonl` (hours charged, a line per minute of a running job and one at its
end), `queue.log` (events). Each job writes under `CP/jobs/<id>/` (`job.log`, its outputs).

- One runner at a time: `run` takes `runner.lock` without waiting and exits if it is held.
- Budgets follow the owner: a job names its `track` (a key of `TRACKS`, or `base` for the
  shared calibration, or `auditor`), and its GPU hours go to that owner's budget
  (`Job.budget`). A track whose budget is `cpu` cannot own a GPU job. A job whose budget is
  spent is not started; a running job finishes. CPU jobs are recorded under `cpu`, uncapped.
- VRAM: a GPU job starts only when `nvidia-smi` reports its `vram_gb` free; until then the
  runner waits and polls. It never stops another process.
- Resume: a job's child dies with the runner (PR_SET_PDEATHSIG), so a killed runner leaves the
  job `running` with no process; the next runner puts it back to pending and starts it again.
  A job resumes from what it already wrote (`shards.Shards`, the generation cache), so the
  restart redoes at most the work in flight.
- A job owned by `auditor` and run from a commit checkout (`auditor.checkout`) gets
  `CP_AUDITOR=1`; only such a job may read the audit surface (`runs.prompts_for`).
"""

from __future__ import annotations

import ctypes
import fcntl
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from writing_assistant.episode.store import append_jsonl, read_jsonl
from writing_assistant.priming.contract import CP
from writing_assistant.priming.harness.records import now
from writing_assistant.priming.harness.tracks import BUDGETS, OWNERS, TRACKS

State = Literal["pending", "running", "done", "failed"]
HEARTBEAT = 60.0
CHECKOUTS = CP / "audit" / "checkouts"


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    track: str  # the owner: a key of TRACKS, "base" or "auditor"
    argv: list[str]  # run with cwd=`cwd`; `{dir}` is replaced by the job's output directory
    cwd: str = ""  # a commit checkout (the auditor's); default: the current project
    gpu: bool = True
    vram_gb: float = 20.0
    est_hours: float = 0.0
    note: str = ""
    state: State = "pending"
    attempts: int = 0
    submitted: str = Field(default_factory=now)

    @model_validator(mode="after")
    def _owned(self) -> Job:
        if self.track not in TRACKS and self.track not in OWNERS:
            raise ValueError(f"{self.id}: unknown owner {self.track!r}")
        if self.gpu and self.budget == "cpu":
            raise ValueError(f"{self.id}: track {self.track} has no GPU budget")
        return self

    @property
    def budget(self) -> str:
        if not self.gpu:
            return "cpu"
        return TRACKS[self.track].budget if self.track in TRACKS else self.track

    @property
    def auditor(self) -> bool:
        return self.track == "auditor" and bool(self.cwd) and Path(self.cwd).parent == CHECKOUTS


class Queue:
    def __init__(self, root: Path | None = None, jobs_root: Path | None = None) -> None:
        self.root = root or CP / "queue"
        self.jobs_root = jobs_root or CP / "jobs"
        (self.root / "jobs").mkdir(parents=True, exist_ok=True)

    # --- jobs -----------------------------------------------------------------------------

    def _path(self, job_id: str) -> Path:
        return self.root / "jobs" / f"{job_id}.json"

    def _save(self, job: Job) -> None:
        tmp = self._path(job.id).with_suffix(".tmp")
        tmp.write_text(job.model_dump_json(indent=1))
        os.replace(tmp, self._path(job.id))

    def submit(self, job: Job) -> bool:
        """Add a job; a job id already in the queue is left as it is (resubmitting is a no-op)."""
        if self._path(job.id).exists():
            return False
        self._save(job)
        self.log("submitted", job=job.id, track=job.track, budget=job.budget)
        return True

    def jobs(self) -> list[Job]:
        jobs = [Job.model_validate_json(p.read_text()) for p in (self.root / "jobs").glob("*.json")]
        return sorted(jobs, key=lambda j: (j.submitted, j.id))

    def requeue(self, job_id: str) -> None:
        """Put a finished or failed job back to pending (a running one is the runner's)."""
        job = Job.model_validate_json(self._path(job_id).read_text())
        if job.state == "running":
            raise ValueError(f"{job_id} is running")
        job.state = "pending"
        self._save(job)
        self.log("requeued", job=job_id)

    # --- accounting -------------------------------------------------------------------------

    def charge(self, job: Job, hours: float) -> None:
        append_jsonl(self.root / "hours.jsonl", [{"job": job.id, "track": job.track, "budget": job.budget,
                                                  "gpu": job.gpu, "hours": round(hours, 6), "at": now()}])

    def used(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for d in read_jsonl(self.root / "hours.jsonl"):
            out[d["budget"]] = out.get(d["budget"], 0.0) + d["hours"]
        return out

    def hours(self, job_ids: list[str]) -> dict[str, float]:
        """GPU and CPU hours charged to these jobs (a ledger line's cost)."""
        out = {"gpu": 0.0, "cpu": 0.0}
        for d in read_jsonl(self.root / "hours.jsonl"):
            if d["job"] in job_ids:
                out["gpu" if d["gpu"] else "cpu"] += d["hours"]
        return out

    def log(self, event: str, **fields) -> None:
        append_jsonl(self.root / "queue.log", [{"event": event, "at": now(), "pid": os.getpid(), **fields}])

    # --- the runner -----------------------------------------------------------------------

    def run(self, *, wait: bool = False, poll: float = 60.0, free_gb: Callable[[], float] | None = None) -> int:
        """Run pending jobs one at a time until none is runnable (or forever with `wait`).
        Returns the number of jobs that finished."""
        lock = open(self.root / "runner.lock", "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("runner already active", file=sys.stderr)
            return 0
        free_gb = free_gb or gpu_free_gb
        for job in self.jobs():
            if job.state == "running":  # its runner died, and the child with it
                job.state = "pending"
                self._save(job)
                self.log("resumed", job=job.id, attempts=job.attempts)
        finished, noted = 0, set()
        while True:
            used = self.used()
            pending = [j for j in self.jobs() if j.state == "pending"]
            ready = [j for j in pending if used.get(j.budget, 0.0) < BUDGETS[j.budget]]
            for j in pending:
                if j not in ready and j.id not in noted:
                    noted.add(j.id)
                    self.log("over-budget", job=j.id, budget=j.budget, used=round(used.get(j.budget, 0.0), 3))
            if not ready:
                if not wait:
                    return finished
                time.sleep(poll)
                continue
            job = ready[0]
            if job.gpu and free_gb() < job.vram_gb:
                self.log("waiting-vram", job=job.id, need=job.vram_gb)
                while free_gb() < job.vram_gb:
                    time.sleep(poll)
            finished += self._run_one(job)

    def _run_one(self, job: Job) -> int:
        out = self.jobs_root / job.id
        out.mkdir(parents=True, exist_ok=True)
        job.state, job.attempts = "running", job.attempts + 1
        self._save(job)
        argv = [a.replace("{dir}", str(out)) for a in job.argv]
        env = os.environ | {"CP_JOB_DIR": str(out), "CP_JOB_ID": job.id}
        env.pop("CP_AUDITOR", None)
        if job.auditor:
            env["CP_AUDITOR"] = "1"
        self.log("started", job=job.id, attempt=job.attempts)
        start = last = time.monotonic()
        with (out / "job.log").open("a") as log:
            try:
                child = subprocess.Popen(argv, cwd=job.cwd or None, stdout=log, stderr=subprocess.STDOUT,
                                         env=env, preexec_fn=die_with_parent)
            except OSError as e:  # a bad argv or cwd: this job fails, the queue goes on
                job.state = "failed"
                self._save(job)
                self.log("failed", job=job.id, error=f"{type(e).__name__}: {e}")
                return 0
            while True:
                try:
                    rc = child.wait(timeout=HEARTBEAT)
                    break
                except subprocess.TimeoutExpired:
                    t = time.monotonic()
                    self.charge(job, (t - last) / 3600)
                    last = t
        self.charge(job, (time.monotonic() - last) / 3600)
        job.state = "done" if rc == 0 else "failed"
        self._save(job)
        self.log(job.state, job=job.id, rc=rc, hours=round((time.monotonic() - start) / 3600, 4))
        return 1


def die_with_parent() -> None:
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGTERM)  # PR_SET_PDEATHSIG


def gpu_free_gb() -> float:
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    return float(out.split()[0]) / 1024
