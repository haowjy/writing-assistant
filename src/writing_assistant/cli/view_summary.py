"""Log-backed viewer indexes; the overview does not read episode histories.

Every log here is append-only JSONL, so each is read from where the last read stopped
(`_Tail`); a training log is folded into a running aggregate (`_Run`) and its rows are not
kept. Everything shared is guarded by `Logs`'s lock: the server answers on several threads.
"""

import json
import math
import re
import threading
from bisect import insort
from collections import defaultdict
from collections.abc import Iterable, Sequence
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


def same(a: Sequence, b: Sequence) -> bool:
    """Whether two sequences hold the very same objects: how a cache made of cached parts
    knows that none of them was rebuilt."""
    return len(a) == len(b) and all(x is y for x, y in zip(a, b))


class _Tail:
    """Where the last read of an append-only JSONL file stopped. A file that shrank or was
    replaced (another inode) is read again from its start."""

    def __init__(self) -> None:
        self.inode: int | None = None
        self.offset = 0
        self.mtime = 0

    def read(self, path: Path) -> tuple[bool, list[dict]] | None:
        """(whether this read starts over, the object rows appended since the last read);
        None when the file is gone."""
        try:
            stat = path.stat()
            self.mtime = stat.st_mtime_ns
            restart = stat.st_ino != self.inode or stat.st_size < self.offset
            if not restart and stat.st_size == self.offset:
                return False, []
            with path.open("rb") as stream:
                stream.seek(0 if restart else self.offset)
                data = stream.read()
        except FileNotFoundError:
            return None
        if restart:
            self.inode, self.offset = stat.st_ino, 0
        whole = data.rfind(b"\n") + 1
        rows = [row for line in data[:whole].split(b"\n") if isinstance(row := _parse(line), dict)]
        # A writer can be mid-line: an unfinished last line that does not parse is read again
        # once it is whole.
        rest = data[whole:]
        last = _parse(rest) if rest.strip() else None
        if isinstance(last, dict):
            rows.append(last)
        self.offset += len(data) if last is not None or not rest.strip() else whole
        return restart, rows


def _parse(line: bytes) -> object:
    try:
        return json.loads(line)
    except ValueError:  # bad JSON, or bytes that are not UTF-8
        return None


class Logs:
    def __init__(self, library: Path) -> None:
        self.library = library
        self._lock = threading.RLock()
        self._jsonl: dict[Path, tuple[_Tail, list[dict]]] = {}
        self._batches = ()
        self._worlds = {}
        self._training: dict[Path, _Run] = {}
        self._runs: tuple[list[dict], list[dict]] = ([], [])
        self._exports = {}
        self._export_list: list[dict] = []

    def rows(self, path: Path) -> list[dict]:
        """The file's rows, read on from where the last call stopped. The list is the cache's
        own: read it, do not keep it."""
        with self._lock:
            tail, rows = self._jsonl.get(path) or (_Tail(), [])
            read = tail.read(path)
            if read is None:
                self._jsonl.pop(path, None)
                return []
            restart, new = read
            if restart:
                rows = []
            rows.extend(new)
            self._jsonl[path] = tail, rows
            return rows

    def refresh_batches(self) -> None:
        with self._lock:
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
        with self._lock:
            return self._worlds.get(world, [])

    def exports(self) -> list[dict]:
        """Top-level library JSONL files, newest first, with their nonblank rows; the same
        list object while no file changed."""
        with self._lock:
            exports = []
            for path, mtime, size in signature(sorted(self.library.glob("*.jsonl"))):
                sig = mtime, size
                cached = self._exports.get(path)
                if cached is None or cached[0] != sig:
                    try:
                        with path.open("rb") as stream:
                            cached = self._exports[path] = (sig, {"name": path.name, "rows": sum(bool(line.strip()) for line in stream)})
                    except FileNotFoundError:
                        continue
                exports.append((mtime, cached[1]))
            out = [row for _, row in sorted(exports, key=lambda item: item[0], reverse=True)]
            if not same(out, self._export_list):
                self._export_list = out
            return self._export_list

    def training(self, explicit: list[Path], auto: Path, loopback: bool) -> tuple[list[dict], list[dict]]:
        """(runs, their errors), running runs first, then the latest log first; the same
        lists while no log changed. `explicit` are the `--train` paths: a file, or every
        JSONL under a directory. Under `auto` (the library's `training/`) only
        `metrics.jsonl` is a training log."""
        with self._lock:
            explicit_files: set[Path] = set()
            named: set[Path] = set()
            for root in explicit:
                if root.is_dir():
                    for p in root.rglob("*.jsonl"):
                        if p.is_file():
                            named.add(p.resolve())
                else:
                    resolved = root.resolve()
                    explicit_files.add(resolved)
                    named.add(resolved)
            paths = named | {p.resolve() for p in auto.rglob("metrics.jsonl") if p.is_file()}
            runs, errors = [], []
            for path in sorted(paths):
                agg = self._training.get(path) or _Run()
                tail = agg.tail.read(path)
                if tail is None:
                    self._training.pop(path, None)
                    continue
                restart, rows = tail
                if restart or path not in self._training:
                    agg = self._training[path] = _Run(agg.tail)
                for row in rows:
                    agg.add(row)
                if agg.local_dev and not loopback:
                    continue
                run, error = agg.view(path, known=path in explicit_files)
                if run:
                    runs.append((run["status"] == "running", agg.tail.mtime, run))
                if error:
                    errors.append(error)
            out = [run for _, _, run in sorted(runs, key=lambda item: item[:2], reverse=True)]
            if not (same(out, self._runs[0]) and same(errors, self._runs[1])):
                self._runs = out, errors
            return self._runs

    def steps(self, path: str, offset: int, limit: int) -> dict:
        """A page of a training run's steps, latest first."""
        with self._lock:
            agg = self._training.get(Path(path))
            order = agg.order if agg else []
            end = max(len(order) - offset, 0)
            page = [_point(step, agg.steps[step]) for step in reversed(order[max(end - limit, 0):end])]
            return {"total": len(order), "offset": offset, "steps": page}


_TRAIN_METRICS = ("loss", "reward", "kl")
_ROLLOUT_REFS = 16  # the overview shows the last 4 of these that the library holds
SUMMARY_POINTS = 480  # a curve's points in the summary; a chart is a few hundred pixels wide


def _point(step: float, values: list) -> dict:
    return {"step": step, **dict(zip(_TRAIN_METRICS, values, strict=True))}


class _Run:
    """A training log folded row by row: what the page shows of the run, without its rows.
    Each step keeps only the charted metrics."""

    def __init__(self, tail: _Tail | None = None) -> None:
        self.tail = tail or _Tail()
        self.rows = 0
        self.marked = False  # a row says it is of training
        self.local_dev = False
        self.steps: dict[float, list] = {}
        self.order: list[float] = []  # the steps, ascending
        self.status, self.failure = "running", None
        self.wandb_url = None
        self.total_steps = None
        self.rollouts: dict[tuple[str, str], dict] = {}
        self.version = 0
        self._view: tuple = (None, None, None)

    def add(self, row: dict) -> None:
        self.rows += 1
        self.version += 1
        self.marked = self.marked or row.get("source") == "training" or row.get("phase") == "training"
        self.local_dev = self.local_dev or row.get("split") == LOCAL_DEV
        self.wandb_url = web_url(row.get("wandb_url")) or self.wandb_url
        total = row.get("total_steps")
        if type(total) is int and total > 0:
            self.total_steps = total
        ref = row.get("current_rollout", row)
        if isinstance(ref, dict):
            world, ep_id = ref.get("world"), ref.get("ep_id")
            if isinstance(world, str) and isinstance(ep_id, str):
                at = row.get("at") or row.get("timestamp")
                self.rollouts.pop((world, ep_id), None)
                self.rollouts[world, ep_id] = rollout_ref(world, ep_id, at if isinstance(at, str) else None)
                if len(self.rollouts) > _ROLLOUT_REFS:
                    del self.rollouts[next(iter(self.rollouts))]
        event = row.get("status") or row.get("event") or ("error" if row.get("error") else None)
        if event in ("completed", "finished", "failed", "error", "running", "started", "resumed"):
            self.status = ("completed" if event in ("completed", "finished") else
                           "failed" if event in ("failed", "error") else "running")
            self.failure = row if self.status == "failed" else None
        step = row.get("step", row.get("global_step"))
        if type(step) not in (int, float) or not math.isfinite(step):
            return
        nested = row.get("metrics")
        metrics = {**row, **(nested if isinstance(nested, dict) else {})}
        nums = {k: v for k, v in metrics.items() if k not in ("step", "global_step", "timestamp", "total_steps")
                and type(v) in (int, float) and math.isfinite(v)}
        if not nums:
            return
        values = self.steps.get(step)
        if values is None:
            values = self.steps[step] = [None] * len(_TRAIN_METRICS)
            if self.order and step < self.order[-1]:
                insort(self.order, step)
            else:
                self.order.append(step)
        for i, key in enumerate(_TRAIN_METRICS):
            if key in nums:
                values[i] = nums[key]

    def view(self, path: Path, *, known: bool) -> tuple[dict | None, dict | None]:
        """(the run as the summary shows it, its error row); the same objects while neither
        the log nor its `run.json` changed."""
        sidecar = signature((path.with_name("run.json"),))
        if self._view[0] == (self.version, sidecar, known):
            return self._view[1], self._view[2]
        self._view = ((self.version, sidecar, known), *self._build(path, known))
        return self._view[1], self._view[2]

    def _build(self, path: Path, known: bool) -> tuple[dict | None, dict | None]:
        if not self.steps and (not self.rows or (not known and path.name != "metrics.jsonl" and not self.marked)):
            return None, None
        parent = path.parent.parent if path.parent.name == path.name else path.parent
        name = parent.name if path.stem in ("log", "metrics", "train", "training", "trainer_state") else path.stem
        wandb_url, total_steps = self.wandb_url, self.total_steps
        try:
            metadata = json.loads(path.with_name("run.json").read_text())
        except (FileNotFoundError, ValueError):
            metadata = None
        if isinstance(metadata, dict):
            wandb_url = wandb_url or web_url(metadata.get("wandb_url"))
            total = metadata.get("total_steps")
            if total_steps is None and type(total) is int and total > 0:
                total_steps = total
        points = [_point(step, self.steps[step]) for step in downsample(self.order, self.steps, SUMMARY_POINTS)]
        run = {"name": name, "path": str(path), "status": self.status, "steps": points, "step_count": len(self.order),
               "latest": _point(self.order[-1], self.steps[self.order[-1]]) if self.order else None,
               "wandb_url": wandb_url, "total_steps": total_steps, "rollouts": list(self.rollouts.values())}
        error = None
        if self.failure:
            detail = str(self.failure.get("error") or self.failure.get("message") or "Training failed")
            error = error_row(f"training:{path}", "training", failure_kind(detail, "training_error"),
                              detail, self.failure, run=name)
        return run, error


def downsample(order: list[float], steps: dict[float, list], limit: int) -> list[float]:
    """At most about `limit` of the steps in `order` for a curve: in each of `limit / 6`
    buckets, the steps holding each charted metric's lowest and highest value, so a spike
    survives, and always the first and the latest step."""
    if len(order) <= limit:
        return order
    buckets = max(limit // (2 * len(_TRAIN_METRICS)), 1)
    keep = {0, len(order) - 1}
    for b in range(buckets):
        lo, hi = b * len(order) // buckets, (b + 1) * len(order) // buckets
        for i in range(len(_TRAIN_METRICS)):
            found = [(steps[order[j]][i], j) for j in range(lo, hi) if steps[order[j]][i] is not None]
            if found:
                keep.add(min(found)[1])
                keep.add(max(found)[1])
    return [order[j] for j in sorted(keep)]
