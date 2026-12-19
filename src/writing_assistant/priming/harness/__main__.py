"""`python -m writing_assistant.priming.harness <command>`: the queue and the jobs it runs.

    queue run [--wait]              run pending jobs one at a time (one runner; resumes a killed job)
    queue status                    jobs, states and hours charged per budget
    queue submit-fake ID [--shards N --seconds S]       (CPU only: charges no GPU budget)
    queue submit-preflight NAME                         (table1-repro goes through the auditor)
    queue submit-audit TRACK COMMIT [--seed S] -- JOB ARGS   (JOB ARGS as for `job`, `{dir}` included)
    queue requeue ID
    job fake --dir D [--shards N --seconds S]
    job refs --dir D --count N [--source S --split SPLIT --subroles fit --stratify fiction --n 8]
    job rm-bridge --dir D --count N [--n 8]             (half cal-fit, half cal-check)
    job table1 --dir D --count N [--n 64]               (audit surface: NoveltyBench curated, test)
    records check [TRACK ...]       per recipe file: generations matching the live manifest, and quarantined
Every generation job takes --surface loop|audit (audit: auditor jobs only), --split, --seed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from writing_assistant.priming.harness.queue import Job, Queue
from writing_assistant.priming.harness.scorers import MODELS_TOML
from writing_assistant.priming.harness.tracks import BUDGETS


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m writing_assistant.priming.harness")
    sub = ap.add_subparsers(dest="group", required=True)

    q = sub.add_parser("queue").add_subparsers(dest="cmd", required=True)
    r = q.add_parser("run")
    r.add_argument("--wait", action="store_true")
    r.add_argument("--poll", type=float, default=60.0)
    q.add_parser("status")
    f = q.add_parser("submit-fake")
    f.add_argument("id")
    f.add_argument("--shards", type=int, default=10)
    f.add_argument("--seconds", type=float, default=1.0)
    p = q.add_parser("submit-preflight")
    p.add_argument("name")
    au = q.add_parser("submit-audit")
    au.add_argument("track")
    au.add_argument("commit")
    au.add_argument("--seed", type=int, default=0)
    au.add_argument("argv", nargs=argparse.REMAINDER)
    rq = q.add_parser("requeue")
    rq.add_argument("id")

    rc = sub.add_parser("records").add_subparsers(dest="cmd", required=True).add_parser("check")
    rc.add_argument("tracks", nargs="*", help="default: every track directory in the loop store")

    j = sub.add_parser("job").add_subparsers(dest="cmd", required=True)
    jf = j.add_parser("fake")
    jf.add_argument("--dir", required=True, type=Path)
    jf.add_argument("--shards", type=int, default=10)
    jf.add_argument("--seconds", type=float, default=1.0)

    js = j.add_parser("spread-and-sizing")
    js.add_argument("--dir", required=True, type=Path)
    js.add_argument("--count", type=int, default=60)
    js.add_argument("--n", type=int, default=16)
    js.add_argument("--endpoint", default="cp-qwen3-8b")
    js.add_argument("--seed", type=int, default=0)

    jq = j.add_parser("quality-validation")
    jq.add_argument("--dir", required=True, type=Path)
    jq.add_argument("--count", type=int, default=60)
    jq.add_argument("--agree-count", type=int, default=30)
    jq.add_argument("--thinking", choices=("on", "off"), default="on")
    jq.add_argument("--endpoint", default="cp-qwen3-8b")
    jq.add_argument("--seed", type=int, default=0)

    ja = j.add_parser("av-ceiling-floor")
    ja.add_argument("--dir", required=True, type=Path)
    ja.add_argument("--passages-per-work", type=int, default=20)
    ja.add_argument("--seed", type=int, default=0)

    for name in ("refs", "rm-bridge", "table1"):
        t1 = name == "table1"
        g = j.add_parser(name)
        g.add_argument("--dir", required=True, type=Path)
        g.add_argument("--count", required=True, type=int, help="prompts")
        g.add_argument("--endpoint", default="cp-qwen3-8b")
        g.add_argument("--n", type=int, default=64 if t1 else 8)
        g.add_argument("--seed", type=int, default=0)
        g.add_argument("--surface", choices=("loop", "audit"), default="audit" if t1 else "loop")
        g.add_argument("--split", default="test" if t1 else None, help="default: train, or audit-dev on the audit surface")
        g.add_argument("--source", default="noveltybench" if t1 else "writingprompts,infinite-chats",
                       help="comma-separated manifest sources (divided evenly)")
        g.add_argument("--subroles", default="fit", help="train split only")
        g.add_argument("--stratify", default="" if t1 else "fiction")

    a = ap.parse_args(argv)
    if a.group == "queue":
        queue = Queue()
        if a.cmd == "run":
            print(json.dumps({"finished": queue.run(wait=a.wait, poll=a.poll)}))
        elif a.cmd == "status":
            used = queue.used()
            for job in queue.jobs():
                print(f"{job.state:8} {job.id:40} {job.track:8} {job.budget:8} attempts={job.attempts}")
            print(json.dumps({b: [round(used.get(b, 0.0), 3), BUDGETS[b]] for b in BUDGETS if b in used}))
        elif a.cmd == "submit-fake":
            print(queue.submit(Job(id=a.id, track="base", gpu=False, vram_gb=0.0,
                                   argv=[sys.executable, "-m", "writing_assistant.priming.harness", "job", "fake",
                                         "--dir", "{dir}", "--shards", str(a.shards), "--seconds", str(a.seconds)])))
        elif a.cmd == "submit-preflight":
            from writing_assistant.priming.harness.auditor import audit_job
            from writing_assistant.priming.harness.preflight import PREFLIGHT, TABLE1

            if a.name == TABLE1.name:  # the paper's rows on test: an auditor run from this commit
                job = audit_job("1", "HEAD", list(TABLE1.argv[1:]), est_hours=TABLE1.est_gpu_hours, note=TABLE1.decides)
            else:
                job = PREFLIGHT[a.name].job()
            print(queue.submit(job))
        elif a.cmd == "submit-audit":
            from writing_assistant.priming.harness.auditor import audit_job

            argv = a.argv[1:] if a.argv[:1] == ["--"] else a.argv
            print(queue.submit(audit_job(a.track, a.commit, argv, seed=a.seed)))
        elif a.cmd == "requeue":
            queue.requeue(a.id)
        return 0

    if a.group == "records":
        from writing_assistant.priming.harness.records import Records

        store = Records("loop")
        for track in a.tracks or sorted(d.name for d in store.root.iterdir() if d.is_dir()):
            print(json.dumps({"track": track, "files": store.check(track)}))
        return 0
    if a.cmd == "fake":
        from writing_assistant.priming.harness.runs import fake

        print(json.dumps(fake(a.dir, a.shards, a.seconds)), flush=True)
        return 0
    if a.cmd == "spread-and-sizing":
        from writing_assistant.priming.harness.calibrations import run_spread_and_sizing

        return asyncio.run(run_spread_and_sizing(a, MODELS_TOML))
    if a.cmd == "quality-validation":
        from writing_assistant.priming.harness.calibrations import run_quality_validation

        return asyncio.run(run_quality_validation(a, MODELS_TOML))
    if a.cmd == "av-ceiling-floor":
        from writing_assistant.priming.harness.calibrations import run_av_ceiling_floor

        return run_av_ceiling_floor(a)
    from writing_assistant.priming.harness import runs

    return asyncio.run(runs.main(a, MODELS_TOML))


if __name__ == "__main__":
    sys.exit(main())
