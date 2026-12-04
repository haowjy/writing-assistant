import json

import pytest

from writing_assistant.cli import parser
from writing_assistant.cli.view import make_handler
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
                           auto_train=tmp_path / "runs", wandb_url=args.wandb_url)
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
    assert summary["batches"] == [{"name": "batch", "passed": 1, "total": 1}]
