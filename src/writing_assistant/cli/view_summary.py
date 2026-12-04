"""Log-backed viewer indexes; the overview does not read episode histories."""

import json
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlsplit

from writing_assistant.episode.store import LOCAL_DEV
from writing_assistant.run import LOG_FILE


def signature(paths: Iterable[Path]) -> tuple[tuple[Path, int, int], ...]:
    out = []
    for path in paths:
        try:
            stat = path.stat()
        except FileNotFoundError:
            continue  # WAL and logs can come and go while a reader polls.
        out.append((path, stat.st_mtime_ns, stat.st_size))
    return tuple(out)


def natural(name: str) -> tuple:
    return tuple(int(s) if s.isdigit() else s.casefold() for s in re.split(r"([0-9]+)", name))


def error_row(id_, source, kind, detail, event, *, world=None, run=None, severity="error"):
    phase = ("gate" if kind == "gate_fail" else
             {"world": "build", "build": "build", "proposal": "propose", "training": "train"}.get(source, "rollout"))
    return {
        "phase": phase, "id": id_, "source": source, "severity": severity, "world": world, "run": run,
        "ep_id": event.get("ep_id") or event.get("position") or event.get("name"),
        "kind": kind, "summary": detail.splitlines()[0] if detail else kind.replace("_", " "),
        "detail": detail, "at": event.get("at") or event.get("timestamp"),
    }


def failure_kind(detail, default="rollout_error"):
    return "timeout" if re.search(r"timeout|timed out", detail, re.I) else default


def web_url(value: object) -> str | None:
    if isinstance(value, str):
        value = value.strip()
        try:
            url = urlsplit(value)
            if url.scheme in ("https", "http") and url.hostname:
                return value
        except ValueError:
            pass
    return None


def batch_prefix(world: str) -> str:
    return re.sub(r"-[0-9]+$", "", world)


def rollout_ref(world: str, ep_id: str, at: str | None) -> dict:
    situation = ep_id.removeprefix(world + "/").split("@", 1)[0]
    return {"world": world, "ep_id": ep_id, "situation": situation, "at": at}


class Logs:
    def __init__(self, library: Path) -> None:
        self.library = library
        self._jsonl = {}
        self._batches = ()
        self._worlds = {}
        self._training = {}
        self._exports = {}

    def rows(self, path: Path) -> list[dict]:
        sig = signature((path,))
        if not sig:
            return []
        cached = self._jsonl.get(path)
        if cached and cached[0] == sig:
            return cached[1]
        rows = []
        try:
            with path.open(encoding="utf-8", errors="replace") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A trainer can leave its last line unfinished.
                    if isinstance(row, dict):
                        rows.append(row)
        except FileNotFoundError:
            return []
        self._jsonl[path] = sig, rows
        return rows

    def refresh_batches(self) -> None:
        paths = sorted((self.library / "build-worlds").glob(f"*/{LOG_FILE}"))
        sig = signature(paths)
        if sig != self._batches:
            worlds = defaultdict(list)
            for path in paths:
                split = None
                for row in self.rows(path):
                    if row.get("event") == "started":
                        split = row.get("split")
                    if name := row.get("world"):
                        worlds[name].append({"split": split} | row)
            self._worlds, self._batches = dict(worlds), sig

    def batch(self, world: str) -> list[dict]:
        return self._worlds.get(world, [])

    def exports(self) -> list[dict]:
        exports = []
        for path, mtime, size in signature(sorted(self.library.glob("*.jsonl"))):
            sig = mtime, size
            cached = self._exports.get(path)
            if cached is None or cached[0] != sig:
                try:
                    with path.open("rb") as stream:
                        cached = self._exports[path] = (sig, sum(bool(line.strip()) for line in stream))
                except FileNotFoundError:
                    continue
            exports.append((mtime, {"name": path.name, "rows": cached[1]}))
        return [row for _, row in sorted(exports, key=lambda item: item[0], reverse=True)]

    def training(self, roots: list[Path], auto: Path, loopback: bool) -> tuple[list[dict], list[dict]]:
        explicit = {p.resolve() for root in roots for p in (root.rglob("*.jsonl") if root.is_dir() else [root])}
        paths = explicit | {p.resolve() for p in auto.rglob("*.jsonl")}
        runs, errors = [], []
        for path, mtime, _ in signature(sorted(paths)):
            rows = self.rows(path)
            sidecar = path.with_name("run.json")
            sig = signature((sidecar,))
            cached = self._training.get(path)
            if cached is None or cached[0] is not rows or cached[1] != sig:
                if not loopback and any(row.get("split") == LOCAL_DEV for row in rows):
                    continue
                cached = self._training[path] = (rows, sig, *_training_run(path, rows, known=path in explicit))
            _, _, run, error = cached
            if run:
                runs.append((run["status"] == "running", mtime, run))
            if error:
                errors.append(error)
        return [run for _, _, run in sorted(runs, key=lambda item: item[:2], reverse=True)], errors


_TRAIN_METRICS = ("loss", "reward", "kl")


def _training_run(path: Path, rows: list[dict], *, known: bool) -> tuple[dict | None, dict | None]:
    steps = {}
    status = "running"
    failure = None
    wandb_url = None
    total_steps = None
    rollouts = {}
    for row in rows:
        wandb_url = web_url(row.get("wandb_url")) or wandb_url
        total = row.get("total_steps")
        if type(total) is int and total > 0:
            total_steps = total
        ref = row.get("current_rollout", row)
        if isinstance(ref, dict):
            world, ep_id = ref.get("world"), ref.get("ep_id")
            if isinstance(world, str) and isinstance(ep_id, str):
                at = row.get("at") or row.get("timestamp")
                rollouts.pop((world, ep_id), None)
                rollouts[world, ep_id] = rollout_ref(world, ep_id, at if isinstance(at, str) else None)
        event = row.get("status") or row.get("event") or ("error" if row.get("error") else None)
        if event in ("completed", "finished", "failed", "error", "running", "started", "resumed"):
            status = ("completed" if event in ("completed", "finished") else
                      "failed" if event in ("failed", "error") else "running")
            failure = row if status == "failed" else None
        step = row.get("step", row.get("global_step"))
        nested = row.get("metrics")
        metrics = {**row, **(nested if isinstance(nested, dict) else {})}
        nums = {k: v for k, v in metrics.items() if k not in ("step", "global_step", "timestamp", "total_steps")
                and type(v) in (int, float) and math.isfinite(v)}
        if type(step) in (int, float) and math.isfinite(step) and nums:
            steps.setdefault(step, {}).update(nums)
    if not steps and (not rows or (not known and path.name != "metrics.jsonl" and not any(
        row.get("source") == "training" or row.get("phase") == "training" for row in rows
    ))):
        return None, None
    points = [{"step": step, **{k: nums.get(k) for k in _TRAIN_METRICS},
               "metrics": {k: v for k, v in nums.items() if k not in _TRAIN_METRICS}}
              for step, nums in sorted(steps.items())]
    name = path.parent.name if path.stem in ("log", "metrics", "train", "training", "trainer_state") else path.stem
    try:
        metadata = json.loads(path.with_name("run.json").read_text())
    except (FileNotFoundError, ValueError):
        metadata = None
    if isinstance(metadata, dict):
        wandb_url = wandb_url or web_url(metadata.get("wandb_url"))
        total = metadata.get("total_steps")
        if total_steps is None and type(total) is int and total > 0:
            total_steps = total
    run = {"name": name, "path": str(path), "status": status, "steps": points,
           "latest": points[-1] if points else None, "wandb_url": wandb_url,
           "total_steps": total_steps, "rollouts": list(rollouts.values())}
    error = None
    if failure:
        detail = str(failure.get("error") or failure.get("message") or "Training failed")
        error = error_row(f"training:{path}", "training", failure_kind(detail, "training_error"),
                          detail, failure, run=name)
    return run, error
