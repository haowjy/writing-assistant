"""The 3090 job queue: file-backed, one job at a time, GPU hours charged per budget.

Layout under `CP/queue/`: `jobs/<id>.json` (spec and state), `runner.lock` (held by the one
runner), `hours.jsonl` (hours charged, a line per minute of a running job and one at its
end), `queue.log` (events). Each job writes under `CP/jobs/<id>/` (`job.log`, its outputs).

- One runner at a time: `run` takes `runner.lock` without waiting and exits if it is held.
- Budgets: a job whose budget (`tracks.BUDGETS`) is spent is not started; a running job
  finishes. Charged hours are wall-clock hours on the card; CPU jobs are charged to `cpu`,
  which is uncapped and refuses GPU jobs (at submit, and at start for older job files).
- VRAM: a GPU job starts only when `nvidia-smi` reports its `vram_gb` free; until then the
  runner waits and polls. It never stops another process.
- Resume: a job's child dies with the runner (PR_SET_PDEATHSIG), so a killed runner leaves the
  job `running` with no process; the next runner puts it back to pending and starts it again.
  A job resumes from what it already wrote (`jobs.Shards`), so the restart redoes at most
  the shard in progress.
"""

from __future__ import annotations

import ctypes
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.priming.contract import CP
from writing_assistant.priming.harness.records import append_jsonl, now, read_jsonl
from writing_assistant.priming.harness.tracks import BUDGETS

State = Literal["pending", "running", "done", "failed"]
HEARTBEAT = 60.0


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    budget: str
    argv: list[str]  # run with cwd=`cwd`; `{dir}` is replaced by the job's output directory
    cwd: str = ""  # a checkout (the auditor's); default: the current project
    gpu: bool = True
    vram_gb: float = 20.0
    est_hours: float = 0.0
    note: str = ""
    state: State = "pending"
    attempts: int = 0
    submitted: str = Field(default_factory=now)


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
        if job.budget not in BUDGETS:
            raise KeyError(f"unknown budget {job.budget!r}")
        if job.gpu and job.budget == "cpu":
            raise ValueError(f"{job.id}: a GPU job is charged to a GPU budget, not 'cpu'")
        if self._path(job.id).exists():
            return False
        self._save(job)
        self.log("submitted", job=job.id, budget=job.budget)
        return True

    def jobs(self) -> list[Job]:
        jobs = [Job.model_validate_json(p.read_text()) for p in (self.root / "jobs").glob("*.json")]
        return sorted(jobs, key=lambda j: (j.submitted, j.id))

    def requeue(self, job_id: str) -> None:
        job = Job.model_validate_json(self._path(job_id).read_text())
        job.state = "pending"
        self._save(job)
        self.log("requeued", job=job_id)

    # --- accounting -------------------------------------------------------------------------

    def charge(self, job: Job, hours: float) -> None:
        append_jsonl(self.root / "hours.jsonl", [json.dumps({"job": job.id, "budget": job.budget, "gpu": job.gpu,
                                                             "hours": round(hours, 6), "at": now()})])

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
        append_jsonl(self.root / "queue.log", [json.dumps({"event": event, "at": now(), "pid": os.getpid(), **fields})])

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
            for j in self.jobs():  # written before the rule, or by hand
                if j.state == "pending" and j.gpu and j.budget == "cpu":
                    j.state = "failed"
                    self._save(j)
                    self.log("refused", job=j.id, reason="gpu job on the cpu budget")
            ready = [j for j in self.jobs() if j.state == "pending" and used.get(j.budget, 0.0) < BUDGETS[j.budget]]
            for j in self.jobs():
                if j.state == "pending" and j not in ready and j.id not in noted:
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
        self.log("started", job=job.id, attempt=job.attempts)
        start = last = time.monotonic()
        with (out / "job.log").open("a") as log:
            child = subprocess.Popen(argv, cwd=job.cwd or None, stdout=log, stderr=subprocess.STDOUT,
                                     env=os.environ | {"CP_JOB_DIR": str(out)}, preexec_fn=die_with_parent)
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
