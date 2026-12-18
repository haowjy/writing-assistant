"""`python -m writing_assistant.priming.harness <command>`: the queue and the jobs it runs.

    queue run [--wait]              run pending jobs one at a time (one runner; resumes a killed job)
    queue status                    jobs, states and hours charged per budget
    queue submit-fake ID [--shards N --seconds S --gpu --vram GB]
    queue submit-preflight NAME
    queue requeue ID
    job fake --dir D [--shards N --seconds S]
    job refs --dir D --count N [--source S --subroles fit --stratify fiction --n 8]
    job rm-bridge --dir D [--count 200 --n 8]   (half cal-fit, half cal-check)
    job table1 --dir D [--count 100 --n 64]     (auditor: NoveltyBench curated, test)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from writing_assistant.priming.harness.queue import Job, Queue
from writing_assistant.priming.harness.tracks import BUDGETS

MODELS_TOML = Path(__file__).resolve().parents[4] / "models.toml"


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
    f.add_argument("--gpu", action="store_true")
    f.add_argument("--vram", type=float, default=0.0)
    p = q.add_parser("submit-preflight")
    p.add_argument("name")
    rq = q.add_parser("requeue")
    rq.add_argument("id")

    j = sub.add_parser("job").add_subparsers(dest="cmd", required=True)
    jf = j.add_parser("fake")
    jf.add_argument("--dir", required=True, type=Path)
    jf.add_argument("--shards", type=int, default=10)
    jf.add_argument("--seconds", type=float, default=1.0)
    for name in ("refs", "rm-bridge", "table1"):
        g = j.add_parser(name)
        g.add_argument("--dir", required=True, type=Path)
        g.add_argument("--endpoint", default="cp-qwen3-8b")
        g.add_argument("--n", type=int, default=64 if name == "table1" else 8)
        g.add_argument("--count", type=int, default=0, help="prompts (refs: required; rm-bridge: 200; table1: 100)")
        g.add_argument("--source", default="infinite-chats")
        g.add_argument("--subroles", default="fit")
        g.add_argument("--stratify", default="fiction")

    a = ap.parse_args(argv)
    if a.group == "queue":
        queue = Queue()
        if a.cmd == "run":
            print(json.dumps({"finished": queue.run(wait=a.wait, poll=a.poll)}))
        elif a.cmd == "status":
            used = queue.used()
            for job in queue.jobs():
                print(f"{job.state:8} {job.id:40} {job.budget:8} attempts={job.attempts}")
            print(json.dumps({b: [round(used.get(b, 0.0), 3), BUDGETS[b]] for b in BUDGETS if b in used}))
        elif a.cmd == "submit-fake":
            print(queue.submit(Job(id=a.id, budget="base" if a.gpu else "cpu", gpu=a.gpu, vram_gb=a.vram,
                                   argv=[sys.executable, "-m", "writing_assistant.priming.harness", "job", "fake",
                                         "--dir", "{dir}", "--shards", str(a.shards), "--seconds", str(a.seconds)])))
        elif a.cmd == "submit-preflight":
            from writing_assistant.priming.harness.preflight import PREFLIGHT, TABLE1

            spec = TABLE1 if a.name == TABLE1.name else PREFLIGHT[a.name]
            print(queue.submit(spec.job()))
        elif a.cmd == "requeue":
            queue.requeue(a.id)
        return 0

    if a.cmd == "fake":
        from writing_assistant.priming.harness.jobs import fake

        print(json.dumps(fake(a.dir, a.shards, a.seconds)), flush=True)
        return 0
    from writing_assistant.priming.harness import runs

    return asyncio.run(runs.main(a, MODELS_TOML))


if __name__ == "__main__":
    sys.exit(main())
