import json
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

import pytest

from writing_assistant.cli import parser
from writing_assistant.cli.view import make_handler
from writing_assistant.cli.view_summary import SUMMARY_POINTS
from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library


@pytest.mark.parametrize("origin", ["metrics", "run.json", "override"])
def test_view_training_summary(tmp_path, origin):
    lib = Library(tmp_path / "library")
    name = "batch-000"
    root = Episode(name, name, "situations", "train")
    lib.create(root)
    start = root.begin(f"{name}/build_world", "build_world", "situations")
    rollout = start.rollout(at=0, i=0, group="build")
    rollout.status = "completed"
    with lib.writing(name) as store:
        store.add_starts(start)
        store.close(rollout)
    at = "2026-12-01T12:30:00Z"
    log = lib.root / "build-worlds" / "batch" / "log.jsonl"
    log.parent.mkdir(parents=True)
    log.write_text(json.dumps({"event": "world_gate", "world": name, "ep_id": rollout.ep_id, "at": at,
                               "status": "completed", "passed": True, "checks": {"word_budget": True}}) + "\n")
    (lib.root / "batch-sft.jsonl").write_text('{}\n\n{}\n')
    metrics = tmp_path / "metrics.jsonl"
    expected_url = f"https://wandb.ai/team/project/runs/{origin}"
    row = {"step": 4, "loss": 0.5, "reward": 0.25, "total_steps": 10, "at": at,
           "current_rollout": {"world": name, "ep_id": rollout.ep_id}}
    if origin == "metrics":
        row["wandb_url"] = expected_url
    else:
        (tmp_path / "run.json").write_text(json.dumps({
            "wandb_url": expected_url if origin == "run.json" else "https://wandb.ai/other"
        }))
    if origin == "override":
        row["wandb_url"] = "https://wandb.ai/from-metrics"
    metrics.write_text(json.dumps(row) + "\n" + json.dumps({
        "current_rollout": {"world": name, "ep_id": "not-pushed"}
    }) + "\n")
    args = parser().parse_args(["view", "--train", str(metrics), *(
        ["--wandb-url", expected_url] if origin == "override" else []
    )])
    handler = make_handler({}, True, None, lib=lib, discover=True, train=[metrics],
                           auto_train=lib.root / "training", wandb_url=args.wandb_url)
    request = handler.__new__(handler)
    request.path = "/api/summary"
    request.headers = {"Host": "localhost"}
    responses = []
    request._send = lambda status, body, _: responses.append((status, json.loads(body)))
    request.do_GET()

    [(status, summary)] = responses
    assert status == 200
    assert summary["wandb_url"] == expected_url
    assert summary["training"][0]["total_steps"] == 10
    assert summary["training"][0]["latest"]["reward"] == 0.25
    ref = {"world": name, "ep_id": rollout.ep_id, "situation": "build_world", "at": at}
    assert summary["current_rollout"] == ref
    assert summary["latest_rollouts"] == [ref]
    assert summary["exports"] == [{"name": "batch-sft.jsonl", "rows": 2}]
    assert summary["batches"] == [{"name": "batch", "passed": 1, "failed": 0, "broken": 0, "total": 1}]


def test_view_tails_a_growing_training_log_and_pages_it_on_threads(tmp_path):
    """A live trainer's log: the summary carries a bounded curve that keeps its spike, the
    steps and errors come a page at a time, a half-written line is read once whole, a
    rewritten log is read from its start, and requests on many threads agree."""
    lib = Library(tmp_path / "library")
    metrics = lib.root / "training" / "run1" / "metrics.jsonl"
    metrics.parent.mkdir(parents=True)
    (lib.root / "training" / "run1" / "notes.jsonl").write_text('{"step": 1, "loss": 9}\n')  # not a training log
    rows = [{"step": i, "loss": 100.0 if i == 777 else 1.0, "reward": 0.5, "kl": 0.1, "lr": 1e-5} for i in range(5000)]
    metrics.write_text("".join(json.dumps(r) + "\n" for r in rows))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(
        {}, True, None, lib=lib, discover=True, train=[], auto_train=lib.root / "training"))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def get(path):
        with urlopen(f"http://127.0.0.1:{server.server_address[1]}{path}") as response:
            return json.loads(response.read())

    try:
        [run] = get("/api/summary")["training"]
        assert run["step_count"] == 5000 and len(run["steps"]) <= SUMMARY_POINTS + 2
        assert {"step": 777, "loss": 100.0, "reward": 0.5, "kl": 0.1} in run["steps"]
        assert run["steps"][-1] == run["latest"] == {"step": 4999, "loss": 1.0, "reward": 0.5, "kl": 0.1}

        with metrics.open("a") as log:
            log.write('{"step": 5000, "loss": 2.0')
        assert get("/api/summary")["training"][0]["step_count"] == 5000
        with metrics.open("a") as log:
            log.write('}\n{"status": "failed", "error": "CUDA out of memory"}\n')
        page = get("/api/training?run=run1&limit=3&offset=1")
        assert page["total"] == 5001 and [s["step"] for s in page["steps"]] == [4999, 4998, 4997]

        def poll(path):
            return path, get(path)

        paths = ["/api/summary", "/api/counts", "/api/errors?phase=train", "/api/training?run=run1&limit=1"] * 8
        with ThreadPoolExecutor(8) as pool:
            answers = list(pool.map(poll, paths))
        for path, answer in answers:
            if path == "/api/summary":
                assert answer["counts"]["errors_total"] == 1 and answer["errors_by_phase"] == {"train": 1}
                assert answer["counts"]["error_kinds"] == 1 and "errors" not in answer
                assert answer["recent_issues"][0]["places"][0]["error"]["summary"] == "CUDA out of memory"
            elif path == "/api/counts":
                assert answer == {"library": str(lib.root), "errors_total": 1}
            elif path.startswith("/api/errors"):
                [issue] = answer["issues"]
                assert answer["total"] == 1 and issue["count"] == 1 and issue["places"][0]["error"]["run"] == "run1"
            else:
                assert answer["steps"] == [{"step": 5000, "loss": 2.0, "reward": None, "kl": None}]
        assert get("/api/errors?phase=build")["total"] == 0

        metrics.write_text(json.dumps({"step": 1, "loss": 3.0}) + "\n")  # a new run in the same place
        [run] = get("/api/summary")["training"]
        assert run["step_count"] == 1 and run["status"] == "running"
    finally:
        server.shutdown()
