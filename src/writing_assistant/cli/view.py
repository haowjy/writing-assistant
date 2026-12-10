"""Serve the read-only Rollout Viewer for library worlds, training runs, and build/run errors.

The overview reads store metadata, build and run logs, and training metrics. Opening a world
loads its rollouts on demand; the call inspector returns the recorded exchange and can
reconstruct its full context.

Build the page with `bun run build` in `viewer/` (into `view_dist/`). The server checks the
Host header on loopback to prevent DNS rebinding and never serves local_dev worlds off loopback.
"""

from __future__ import annotations

import argparse
import difflib
import json
import mimetypes
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import islice
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, urlsplit

from pydantic_ai.messages import ModelMessagesTypeAdapter

from writing_assistant.cli.view_grpo import GrpoStore
from writing_assistant.cli.view_summary import (
    Logs, batch_prefix, error_row, failure_kind, natural, rollout_ref, same, signature, web_url,
)
from writing_assistant.episode import Episode
from writing_assistant.episode.library import NAME, Damaged, Library
from writing_assistant.episode.model import files_at
from writing_assistant.episode.replay import replay
from writing_assistant.episode.segments import (
    Unreadable,
    judge_trace_key,
    judging,
    split_judging,
)
from writing_assistant.episode.store import LOCAL_DEV
from writing_assistant.judges.findings import PROMPTS as RUBRIC_PROMPTS
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import prepare_context
from writing_assistant.suites import listed_rubrics
from writing_assistant.suites.registry import SUITES
from writing_assistant.suites.situations.world import opening_title, public_files

# The built page; any path that is not an API call or a built file is the page's own route.
DIST = Path(__file__).with_name("view_dist")
BUILD = "cd viewer && bun install && bun run build"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
JSON = "application/json; charset=utf-8"
# Metrics the page folds into a "prose profile" (length, readability and copy overlap of every
# prose output): the same for every task kind, so they would bury the outcome metrics.
PROSE = ("readability_", "overlap_")


def is_prose(metric: str) -> bool:
    return metric.startswith(PROSE) and metric != "overlap_flagged"



def model_actors(ep: Episode) -> set[str]:
    return {a for a, endpoint in ep.actors.items() if endpoint != "scripted"}


def written(ep: Episode) -> list[dict[str, str]]:
    """What the model wrote: the files a model actor wrote, else its reply to each delivery
    (the last call of each turn). Display only: scoring reads its own artifact per task kind."""
    models = model_actors(ep)
    paths = list(dict.fromkeys(e.data["path"] for e in ep.events if e.kind == "file_write" and e.actor in models))
    if paths:
        return [{"label": p, "text": ep.files.get(p, "")} for p in paths]
    turns = [(e.actor, e.data["turn_idx"]) for e in ep.events if e.kind == "deliver" and e.actor in models]
    out = []
    for actor, turn in turns:
        calls = [c for c in ep.calls if c.actor == actor and c.turn_idx == turn]
        if calls and calls[-1].response.strip():
            label = f"turn {turn + 1}" if len(turns) > 1 else "reply"
            out.append({"label": f"{actor}, {label}" if len(models) > 1 else label, "text": calls[-1].response})
    return out


def _tool_result(content: Any) -> dict[str, Any] | None:
    """Expose the recorded outcome and keep a read's file text separate from the JSON."""
    if content is None:
        return None
    try:
        data = json.loads(content) if isinstance(content, str) else content
    except json.JSONDecodeError:
        return {"ok": None, "error": None, "summary": "", "text": content}
    fields = data if isinstance(data, dict) else {}
    ok = fields.get("ok")
    error = fields.get("error")
    body = fields.get("text")
    if isinstance(body, str):
        data = {k: v for k, v in fields.items() if k != "text"}
    return {"ok": ok if isinstance(ok, bool) else None, "error": error if isinstance(error, str) else None,
            "summary": json.dumps(data, ensure_ascii=False, indent=2), "text": body if isinstance(body, str) else ""}


def _retry_line(error: dict[str, Any]) -> str:
    loc = ".".join(map(str, error.get("loc", ())))
    return f"{loc}: {error.get('msg')}" if loc else str(error.get("msg"))


def _retry_text(content: Any) -> str:
    """A retry's feedback as lines: a schema failure is a list of pydantic errors."""
    if isinstance(content, list):
        return "\n".join(_retry_line(e) if isinstance(e, dict) else str(e) for e in content)
    return str(content)


def _call_view(ep: Episode, idx: int) -> dict[str, Any]:
    c = ep.calls[idx]
    end = ep.calls[idx + 1].at_event if idx + 1 < len(ep.calls) else len(ep.events)
    events = [e for e in ep.events[c.at_event:end] if e.kind == "tool" and e.actor == c.actor]
    # An output tool (final_result) logs no tool event; the validator's rejection reaches the
    # model as a retried tool return in the next call's request.
    retries = {p.get("tool_call_id"): _retry_text(p.get("content"))
               for m in (ep.calls[idx + 1].request if idx + 1 < len(ep.calls) else ())
               for p in m.get("parts", ())
               if p.get("tool_call_id") and (p.get("outcome") == "retried" or p.get("part_kind") == "retry-prompt")}
    tools = []
    for t in c.tool_calls:
        name, args = t.get("name"), t.get("arguments")
        matched = next((i for i, e in enumerate(events)
                        if e.data.get("name") == name and e.data.get("args") == args), None)
        result = _tool_result(events.pop(matched).data.get("result")) if matched is not None else None
        if result is None and (feedback := retries.get(t.get("id"))):
            result = {"ok": False, "error": feedback, "summary": "", "text": ""}
        tools.append(t | {"args": args, "result": result})
    return {"call_idx": idx, "at_event": c.at_event, "actor": c.actor, "endpoint": c.endpoint,
            "finish_reason": c.finish_reason, "usage": c.usage, "reasoning": c.reasoning,
            "reply": c.response, "response": c.response, "tool_calls": tools,
            "served": c.ext.get("served"), "error": c.ext.get("error"),
            "reasoning_chars": len(c.reasoning or ""), "response_chars": len(c.response or "")}


def _turns(ep: Episode) -> list[dict[str, Any]]:
    """Each delivery with the calls that served it; calls outside a delivery come last."""
    by_turn = defaultdict(list)
    loose = []
    for i, call in enumerate(ep.calls):
        view = _call_view(ep, i)
        if call.turn_idx is None:
            loose.append(view)
        else:
            by_turn[call.actor, call.turn_idx].append((call, view))
    out = []
    for e in ep.events:
        if e.kind == "deliver":
            idx = e.data["turn_idx"]
            mine = by_turn[e.actor, idx]
            available = list(dict.fromkeys(name for c, _ in mine for name in c.tools_advertised))
            out.append({"actor": e.actor, "turn_idx": idx, "message": e.data["message"],
                        "available_tools": available, "calls": [item for _, item in mine]})
    if loose:
        out.append({"actor": "", "turn_idx": None, "message": None, "available_tools": [], "calls": loose})
    return out


def _system(ep: Episode) -> dict[str, str]:
    """Each model actor's system prompt."""
    return ep.state.get("system_prompts", {})


def _event_text(e: Any) -> str:
    d = e.data
    if e.kind == "file_write":
        action = "deletes" if d["after"] is None else "writes"
        return f"{action} {d['path']} (rev {d['rev']})"
    if e.kind == "tool":
        return f"{d.get('name')} {json.dumps(d.get('args'), ensure_ascii=False)[:200]}"
    if e.kind == "deliver":
        return d.get("message", "")
    return d.get("text") or json.dumps(d, ensure_ascii=False)[:300]



def diff_lines(a: str, b: str, context: int = 1) -> list[list[str]]:
    """[op, line] for a unified line diff; op is " ", "-", "+" or "@" (a gap between hunks)."""
    out = []
    for line in difflib.unified_diff(a.splitlines(), b.splitlines(), n=context, lineterm=""):
        if line.startswith(("---", "+++")):
            continue
        out.append(["@", ""] if line.startswith("@@") else [line[0], line[1:]])
    return out


def _mounted(ep: Episode) -> dict[str, str]:
    """Each file as the benchmark mounted it: its text before the first write, else as it is."""
    return {p: text for p, (text, _) in files_at(ep, 0).items()}



def _outcome(metrics: dict[str, float]) -> dict[str, float]:
    return {k: v for k, v in metrics.items() if not k.startswith("n_") and not is_prose(k)}


def _score_view(row: dict | None) -> dict[str, Any]:
    """A scores row as the page shows it: why there are no metrics, or the metrics in two parts."""
    if row is None:
        return {"not_scored": "no scores row"}
    if "error" in row:
        return {"not_scored": f"scorer error: {row['error']}"}
    if "skipped" in row:
        return {"not_scored": f"not scored: the episode failed ({row['skipped']})"}
    if "baseline_of" in row or "metrics" not in row:
        return {}
    m = row["metrics"]
    return {"metrics": _outcome(m), "prose": {k: v for k, v in m.items() if is_prose(k)},
            "counts": {k: v for k, v in m.items() if k.startswith("n_")}, "code": row.get("code")}


@dataclass(frozen=True)
class _Rollout:
    """What the world screen lists of one closed rollout. A closed episode never changes,
    so this is made once per rollout for the life of the server."""

    summary: dict[str, Any]  # `_rollout_summary` without scores
    seg: str
    parent: str | None  # the parent's seg
    rollout_of: str | None
    group: str | None
    meta: dict[str, Any]
    files: int
    build: bool  # a completed build_world rollout
    title: str | None  # its opening title


def _digest(ep: Episode) -> _Rollout:
    build = ep.meta.get("task_kind") == "build_world" and ep.status == "completed"
    return _Rollout(_rollout_summary(ep), ep.seg, ep.parent[0] if ep.parent else None,
                    ep.rollout_of[0] if ep.rollout_of else None, ep.group,
                    {k: ep.meta.get(k) for k in ("group_size", "round", "endpoint", "model", "run", "cast",
                                                  "task_kind", "kept", "dropped")},
                    len(ep.files), build, opening_title(public_files(ep)) if build else None)


class World:
    """One library world: its starts, its rollouts' listing, scores and findings, read from
    the world file and cached until the file changes. A rollout is loaded whole once, when
    it is first listed (`_Rollout`), and again only when it is opened. The server answers
    on several threads: every cache here is read and swapped under the world's lock."""

    def __init__(self, lib: Library, name: str) -> None:
        self.lib, self.name, self.path = lib, name, lib.path(name)
        self._store_paths = (self.path, self.path.with_name(self.path.name + "-wal"))
        self._lock = threading.RLock()
        self._diag_sig = None
        self._diagnostics: tuple[dict, list[dict]] | None = None
        self._sig: tuple = ()
        self._cache: dict[Any, Any] = {}
        self._inode: int | None = None
        self._rollouts: dict[str, _Rollout] = {}

    def _read(self, key: Any, read: Any) -> Any:
        with self._lock:
            # A world keeps a log beside it: a push or a judging pass moves that file first.
            sig = signature(self._store_paths)
            if sig != self._sig:
                self._sig, self._cache = sig, {}
            if key not in self._cache:
                with self.lib.open(self.name) as store:
                    self._cache[key] = read(store)
            return self._cache[key]

    def starts(self) -> dict[str, Episode]:
        """The root and the situations, loaded."""
        return self._read("starts", lambda store: {name: store.load(name) for name in store.starts()})

    def situations(self) -> dict[str, Episode]:
        return {name: ep for name, ep in self.starts().items() if ep.parent}

    def rollouts(self) -> dict[str, _Rollout]:
        """Each closed rollout, in the order first saved. Only those not listed before are
        loaded, so a push costs what it added."""
        with self._lock:
            names = self._read("names", lambda store: store.names())
            inode = self.path.stat().st_ino
            if inode != self._inode:  # another file under the name: what was listed is not in it
                self._inode, self._rollouts = inode, {}
            if missing := [name for name in names if name not in self._rollouts]:
                with self.lib.open(self.name) as store, store.reading():
                    for name in missing:
                        self._rollouts[name] = _digest(store.load(name))
            if len(self._rollouts) > len(names):
                self._rollouts = {name: self._rollouts[name] for name in names}
            return {name: self._rollouts[name] for name in names}

    def files(self, ep_id: str) -> dict[str, str]:
        """A start's or a closed rollout's files."""
        if ep := self.starts().get(ep_id):
            return ep.files
        return self._read(("files", ep_id), lambda store: store.load(ep_id).files)

    def profiles(self) -> list[str]:
        return sorted({split_judging(name)[0] for name in self.judgings()})

    def judgings(self) -> list[str]:
        return self._read("judgings", lambda store: store.judgings())

    def rubrics(self, profile: str) -> list[str]:
        return [r for p, r in map(split_judging, self.judgings()) if p == profile]

    def scores(self, name: str) -> dict[str, dict]:
        return self._read(("scores", name), lambda store: store.scores(name))

    def judgments(self, name: str, ep_id: str) -> list[dict]:
        return self._read(("judgments", name, ep_id), lambda store: store.judgments(name, scored=ep_id))

    def points(self, name: str) -> dict[str, dict[str, dict[str, Any]]]:
        """ep_id -> `_points` of its findings under the judging `name`, in one query."""
        return self._read(("points", name), lambda store: {
            ep_id: _points(items) for ep_id, items in store.judgments_by_episode(name)})

    def profile(self, asked: str | None) -> str:
        have = self.profiles()
        return asked if asked in have else (have[0] if have else "")

    def metadata(self) -> dict:
        def read(store):
            with store.reading():
                source = f"{self.name}/build_world"
                return {"split": self.lib.root_split(store), "situations": len(store.situations()),
                        "rollouts": store.play_counts()["rollouts"], "profiles": sorted({
                            split_judging(name)[0] for name in store.judgings()}),
                        "build_start": store.is_closed(source),
                        "build_rollout": next((n for n in reversed(store.rollouts(source)) if store.is_played(n)), None)}
        return self._read("metadata", read)

    def played(self, names: Iterable[str], limit: int | None = None) -> list[str]:
        """Of `names`, in order, the first `limit` (all: None) the world lists as closed
        played episodes; none when the store cannot be read."""
        try:
            with self.lib.open(self.name) as store, store.reading():
                return list(islice((n for n in names if store.is_played(n)), limit))
        except (Damaged, LookupError, OSError, ValueError, Unreadable, sqlite3.Error):
            return []

    def log(self, logs: Logs) -> list[dict]:
        return sorted(logs.rows(self.lib.log_path(self.name)) + logs.batch(self.name),
                      key=lambda r: r.get("at") or "")

    def diagnostics(self, logs: Logs) -> tuple[dict, list[dict]]:
        """(the world's summary row, its errors); the same object while nothing it is made
        of changed."""
        with self._lock:
            sig = signature((*self._store_paths, self.lib.log_path(self.name), self.path.with_suffix(".proposals.jsonl")))
            batch = logs.batch(self.name)
            if self._diagnostics is None or self._diag_sig != (sig, batch):
                self._diagnostics = self._diagnose(logs, batch)
                self._diag_sig = (sig, batch)
            return self._diagnostics

    def _diagnose(self, logs: Logs, batch: list[dict]) -> tuple[dict, list[dict]]:
        events = self.log(logs)
        gate_row = next((r for r in reversed(batch) if r.get("event") == "world_gate"), {})
        fields = {}
        for row in reversed(events):
            for k in ("mode", "endpoint", "model", "depth", "split"):
                if k not in fields and row.get(k):
                    fields[k] = row[k]
        split = fields.get("split")
        metadata, store_error = {}, None
        try:
            metadata = self.metadata()
            split = metadata["split"]
        except (Damaged, LookupError, OSError, ValueError, Unreadable, sqlite3.Error) as exc:
            store_error = str(exc)

        has_build = metadata.get("build_start") or any(
            r.get("event") == "opened" or r.get("phase") == "build" for r in batch)
        build_incomplete = (gate_row.get("status") not in (None, "completed")
                            or (not gate_row and has_build and not metadata.get("build_rollout")))
        errors = []
        gate = None
        if gate_row:
            checks = gate_row["checks"]
            gate = {"passed": gate_row["passed"], "checks": checks,
                    "failed_checks": [k for k, value in checks.items() if not value]}
            if not gate["passed"]:
                detail = "Failed world checks: " + ", ".join(gate["failed_checks"])
                errors.append(error_row(f"world:{self.name}:gate", "world", "gate_fail", detail,
                                        gate_row, world=self.name, severity="warn"))
        failure = None
        if store_error or build_incomplete:
            failed = [r for r in events if r.get("event") == "failed" and (
                r.get("phase") in ("build", "resume") or "/build_world@" in (r.get("name") or ""))]
            # The controller's timeout is more useful than the batch's pointer back to it.
            event = next((r for r in reversed(failed) if failure_kind(r.get("error", "")) == "timeout"),
                         failed[-1] if failed else {})
            failure = str(event.get("error") or store_error or "No completed build rollout")
            errors.append(error_row(f"world:{self.name}:build", "build" if build_incomplete or event else "world",
                                    failure_kind(failure, "build_error"), failure, event, world=self.name))

        for i, row in enumerate(events):
            phase, event = row.get("phase"), row.get("event")
            ep = row.get("name") or row.get("ep_id") or ""
            if event == "failed" and phase == "propose":
                detail = str(row.get("error") or "Proposal failed")
                errors.append(error_row(f"world:{self.name}:proposal:{i}", "proposal",
                                        "proposal_error", detail, row, world=self.name))
            elif ((event == "failed" and phase not in ("build", "resume", "propose"))
                  or (event == "closed" and row.get("status") in ("failed", "truncated"))) and "/build_world@" not in ep:
                detail = str(row.get("error") or f"Rollout {row.get('status', 'failed')}")
                errors.append(error_row(f"world:{self.name}:rollout:{i}", "run",
                                        failure_kind(detail), detail, row, world=self.name))
        drops = logs.rows(self.path.with_suffix(".proposals.jsonl"))
        for i, row in enumerate(drops):
            if row.get("event") == "dropped":
                detail = str(row.get("reason") or "Proposal rejected")
                errors.append(error_row(f"world:{self.name}:drop:{i}", "proposal", "proposal_rejected",
                                        detail, row, world=self.name, severity="warn"))
        completed = {
            row["ep_id"]: rollout_ref(self.name, row["ep_id"], row.get("at"))
            for row in events
            if row.get("event") in ("closed", "world_gate") and row.get("status") == "completed"
            and not row.get("skipped") and row.get("ep_id")
        }
        newest = sorted(completed.values(), key=lambda r: r["at"] or "", reverse=True)
        latest = {name: completed[name] for name in self.played((r["ep_id"] for r in newest), 4)}
        # An error links its rollout only when the world holds it.
        linked = set(self.played({e["ep_id"] for e in errors if e["ep_id"]}))
        for error in errors:
            if error["ep_id"] not in linked:
                error["ep_id"] = None
        wave = batch_prefix(self.name)
        mode = fields.get("mode")
        tags = list(dict.fromkeys(t for t in (split, wave if wave != self.name else None, mode) if t))
        return {
            "name": self.name, "batch": wave, "tags": tags, "title": gate_row.get("title") or self.name, "split": split,
            "endpoint": gate_row.get("endpoint") or fields.get("endpoint"),
            "model": gate_row.get("model") or fields.get("model"),
            "depth": fields.get("depth"), "mode": mode, "words": gate_row.get("words"),
            "at": events[-1].get("at") if events else None, "build_rollout": metadata.get("build_rollout"),
            "latest_rollouts": list(latest.values()),
            "situations": metadata.get("situations", 0), "rollouts": metadata.get("rollouts", 0),
            "profiles": metadata.get("profiles", []), "gate": gate, "error": failure,
            "status": "error" if failure else "gate_fail" if gate and not gate["passed"] else "ok",
        }, errors

    def rollout(self, ep_id: str) -> Episode | None:
        def read(store):
            with store.reading():
                return store.load(ep_id) if store.is_played(ep_id) else None
        try:
            # Do not retain a cache entry for each clicked episode or missing ID.
            with self.lib.open(self.name) as store:
                return read(store)
        except (LookupError, Unreadable, sqlite3.Error):
            return None


def _points(judgments: list[dict]) -> dict[str, dict[str, Any]]:
    """metric -> what its rate in a score row's `metrics` was made of: the scored findings'
    summed `value`, its `max` (2 each), their `count`, and the first cited note."""
    points: dict[str, dict[str, Any]] = {}
    for j in judgments:
        if "criterion" in j and "value" in j:
            p = points.setdefault(j["metric"], {"value": 0, "max": 0, "count": 0, "note": None})
            p["value"] += j["value"]
            p["max"] += 2
            p["count"] += 1
            p["note"] = p["note"] or next((c["note"] for c in j.get("cites", []) if c.get("note")), None)
    return points


def _rubric_scores(world: World, profile: str, ep_id: str,
                   points: Callable[[str], dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """rubric -> the episode's row under it as the page shows it, for the rubrics it has a row
    under; `points(judging)` gives the episode's `_points` there."""
    out = {}
    for rubric in world.rubrics(profile):
        name = judging(profile, rubric)
        row = world.scores(name).get(ep_id)
        if row is not None:
            out[rubric or "(unnamed)"] = _score_view(row) | {
                "judges": row.get("judges") or [],
                "scored_at": row.get("scored_at"),
                "code": row.get("code"),
                "error": "error" in row,
                "points": points(name),
            }
    return out


def _rubric_docs() -> dict[str, dict[str, str]]:
    """Each rollout-reading rubric's prompt as the page shows it: its title (the first `# `
    heading), the markdown, and where it lives."""
    return {name: {"title": next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
                                 name.replace("_", " ").capitalize()),
                   "markdown": text, "path": f"judges/rubrics/{name}.md"}
            for name, text in RUBRIC_PROMPTS.items()}


def _rollout_summary(ep: Episode) -> dict[str, Any]:
    """Compact diagnostic summary of one rollout for group triage and variance inspection."""
    finishes: dict[str, int] = defaultdict(int)
    in_tok = out_tok = tool_calls = tool_errors = 0
    for c in ep.calls:
        if c.finish_reason:
            finishes[c.finish_reason] += 1
        in_tok += int((c.usage or {}).get("input_tokens", 0))
        out_tok += int((c.usage or {}).get("output_tokens", 0))
        tool_calls += len(c.tool_calls)
        if c.finish_reason == "unparseable_tool_call" or c.ext.get("error"):
            tool_errors += 1
    for e in ep.events:
        if e.kind == "tool":
            res = e.data.get("result")
            if isinstance(res, dict) and res.get("ok") is False:
                tool_errors += 1
    models = model_actors(ep)
    files_changed = list(dict.fromkeys(e.data["path"] for e in ep.events if e.kind == "file_write" and e.actor in models))
    return {
        "ep_id": ep.ep_id,
        "status": ep.status,
        "failure": ep.failure_reason,
        "ended_by": (ep.state.get("converse") or {}).get("ended"),
        "words": sum(len(w["text"].split()) for w in written(ep)),
        "turns": sum(1 for e in ep.events if e.kind == "deliver"),
        "private_lines": sum(1 for e in ep.events if e.kind == "say" and e.data.get("to")),
        "calls": len(ep.calls),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "finish_reasons": dict(finishes),
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "files_changed": files_changed,
        "has_thinking": any(bool(c.reasoning) for c in ep.calls),
    }


def _scores_summary(scores: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {
        rubric: {
            "metrics": sc.get("metrics", {}),
            "not_scored": sc.get("not_scored"),
            "judged": bool(sc.get("judges")),
            "error": bool(sc.get("error")),
            "points": sc.get("points", {}),
            "unscored": _unscored(sc.get("counts", {})),
        }
        for rubric, sc in scores.items()
    }


def _unscored(counts: dict[str, float]) -> dict[str, dict[str, int]]:
    """metric -> {why no judge score was given: how many items}, from `n_unscored.<metric>.<reason>`."""
    out: dict[str, dict[str, int]] = {}
    for k, n in counts.items():
        if k.startswith("n_unscored."):
            metric, reason = k.removeprefix("n_unscored.").rsplit(".", 1)
            out.setdefault(metric, {})[reason] = int(n)
    return out


def world_view(world: World, asked: str | None, logs: Logs) -> dict[str, Any]:
    """A world's situations, each with its groups of rollouts and diagnostic/score summaries
    under every rubric the profile has rows for."""
    summary, errors = world.diagnostics(logs)
    detail = summary | {"log": world.log(logs), "errors": errors}
    try:
        world.metadata()
        profile = world.profile(asked)
        starts = world.starts()
        rollouts = world.rollouts()
    except (Damaged, LookupError, OSError, ValueError, Unreadable, sqlite3.Error):
        return detail | {"profile": "", "rubrics": [], "rubric_docs": {}, "root": None,
                         "states": [], "situations": []}
    situations = world.situations()
    seg_to_id = {ep.seg: ep.ep_id for ep in starts.values()} | {r.seg: name for name, r in rollouts.items()}
    parent_seg = {name: ep.parent[0] if ep.parent else None for name, ep in starts.items()} | {
        name: r.parent for name, r in rollouts.items()}
    root = next((ep for ep in starts.values() if ep.parent is None), None)
    by_source: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for name, r in rollouts.items():
        if r.rollout_of and r.group:
            by_source[r.rollout_of][r.group].append(name)
    out = []
    for name, sit in situations.items():
        task = sit.state.get("task", {})
        groups = []
        for group, members in by_source.get(name, {}).items():
            ordered = sorted(members)
            first = rollouts[ordered[0]].meta
            r_items = [rollouts[ep_id].summary | {"scores": _scores_summary(_rubric_scores(
                world, profile, ep_id, lambda judging_, ep_id=ep_id: world.points(judging_).get(ep_id, {})))}
                for ep_id in ordered]
            metric_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            for r in r_items:
                for rub, sc in r["scores"].items():
                    for m, val in sc["metrics"].items():
                        if isinstance(val, int | float):
                            metric_vals[rub][m].append(float(val))
            metric_stats = {
                rub: {m: {"mean": sum(vs) / len(vs), "min": min(vs), "max": max(vs), "n": len(vs)}
                      for m, vs in metrics.items()}
                for rub, metrics in metric_vals.items()
            }
            groups.append({
                "group": group,
                "size": first["group_size"],
                "round": first["round"],
                "endpoint": first["endpoint"],
                "model": first["model"],
                "run": first["run"],
                "cast": first["cast"] or {},
                "stats": {
                    "completed": sum(1 for r in r_items if r["status"] == "completed"),
                    "truncated": sum(1 for r in r_items if r["status"] == "truncated"),
                    "failed": sum(1 for r in r_items if r["status"] == "failed"),
                    "calls": sum(r["calls"] for r in r_items),
                    "input_tokens": sum(r["input_tokens"] for r in r_items),
                    "output_tokens": sum(r["output_tokens"] for r in r_items),
                    "tool_errors": sum(r["tool_errors"] for r in r_items),
                },
                "metric_stats": metric_stats,
                "rollouts": r_items,
            })
        payload = task.get("payload", {})
        parent_id = seg_to_id.get(sit.parent[0])
        parent_files = world.files(parent_id) if parent_id else None
        extra_files = sorted(p for p in sit.files if parent_files is None or sit.files[p] != parent_files.get(p))
        rows = payload.get("actors", {})
        heard_by = sit.state.get("heard_by", {})
        out.append({
            "name": name,
            "suite": sit.suite,
            "kind": task["kind"],
            "title": payload.get("title"),
            "description": payload.get("description"),
            "request": payload.get("request"),
            "parent_ep": parent_id,
            "extra_files": extra_files,
            "actors_info": [{"id": actor, "name": rows.get(actor, {}).get("name"), "cast": cast,
                             "reads": rows.get(actor, {}).get("reads", []), "heard_by": heard_by.get(actor),
                             "brief": (rows.get(actor, {}).get("brief") or "").strip() or None}
                            for actor, cast in sit.actors.items()],
            "actor_names": sit.state.get("actor_names", {}),
            "max_turns": payload.get("max_turns"),
            "rubrics": listed_rubrics(SUITES[sit.suite], sit) if sit.suite in SUITES else [],
            # What the Task Maker set up, under the payload's own names; hand-written situations have none.
            **{k: payload.get(k) for k in ("opening", "script", "request_met", "reference_notes", "pen_scope",
                                           "deterministic_checks", "secret", "seed", "tags", "proposed_by")},
            "files": sorted(sit.files),
            "groups": groups,
        })
    # World states: the root plus every closed position that hosts at least one situation (and its ancestors).
    sits_by_state: dict[str, list[str]] = defaultdict(list)
    for s in out:
        if s["parent_ep"]:
            sits_by_state[s["parent_ep"]].append(s["name"])
    # Task Maker runs, by the state they proposed situations at. A crashed run has no counts.
    proposals: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for name, r in rollouts.items():
        if r.meta["task_kind"] == "propose" and (at := seg_to_id.get(r.parent)):
            proposals[at].append({"ep_id": name, "kept": r.meta["kept"] or 0, "dropped": r.meta["dropped"] or 0,
                                  "model": r.meta["endpoint"] or r.meta["model"]})
    state_ids: list[str] = []
    seen_states: set[str] = set()

    def _add_state(ep_id: str | None) -> None:
        if ep_id is None or ep_id in seen_states:
            return
        # Walk parent state first so ancestors always precede descendants.
        if (pid := seg_to_id.get(parent_seg[ep_id])) is not None:
            # If parent is a situation (start with parent), its state is its own parent.
            if pid in situations:
                _add_state(seg_to_id.get(parent_seg[pid]))
            else:
                _add_state(pid)
        seen_states.add(ep_id)
        state_ids.append(ep_id)

    _add_state(root.ep_id if root else None)
    _add_state(summary["build_rollout"] if summary["build_rollout"] in rollouts else None)
    for pid in sits_by_state:
        _add_state(pid if pid in starts or pid in rollouts else None)
    # A state where a Task Maker run kept nothing still shows, so the run can be opened.
    for pid in proposals:
        _add_state(pid if pid in starts or pid in rollouts else None)

    def _parent_state_of(ep_id: str) -> str | None:
        pid = seg_to_id.get(parent_seg[ep_id])
        if pid is None:
            return None
        if pid in situations and parent_seg[pid] in seg_to_id:
            return seg_to_id[parent_seg[pid]]
        return pid if pid in seen_states else None

    states = []
    depth_of: dict[str, int] = {}
    for sid in state_ids:
        ps = _parent_state_of(sid)
        depth = 0 if ps is None else depth_of.get(ps, 0) + 1
        depth_of[sid] = depth
        start, rollout = starts.get(sid), rollouts.get(sid)
        states.append({
            "ep_id": sid,
            "kind": "root" if root and sid == root.ep_id else "rollout",
            "parent_state": ps,
            "depth": depth,
            "files_count": len(start.files) if start else rollout.files,
            "situations": sits_by_state.get(sid, []),
            "proposals": proposals.get(sid, []),
            "endpoint": start.meta.get("endpoint") if start else rollout.meta["endpoint"],
            "status": rollout.summary["status"] if rollout else None,
            "rollout_of": (start.rollout_of[0] if start.rollout_of else None) if start else rollout.rollout_of,
        })
    build = next((r for r in reversed(rollouts.values()) if r.build), None)
    title = build.title if build else opening_title(public_files(root)) if root else None
    return detail | {
        "title": title or summary["title"],
        "profile": profile,
        "rubrics": world.rubrics(profile),
        "rubric_docs": _rubric_docs(),
        "root": {"ep_id": root.ep_id, "files": sorted(root.files), "split": root.split} if root else None,
        "states": states,
        "situations": out,
    }


def _workspace(ep: Episode) -> dict[str, Any]:
    """Initial files, final files, every write diff and file read stamped with event/turn index,
    and per-actor file readability so the viewer can scrub workspace state per turn."""
    initial = _mounted(ep)
    writes: list[dict[str, Any]] = []
    reads: list[dict[str, Any]] = []
    cur_turn: int | None = None
    for e in ep.events:
        if e.kind == "deliver":
            cur_turn = e.data.get("turn_idx")
        elif e.kind == "file_write":
            before = e.data.get("before")
            after = e.data["after"]
            writes.append({
                "event_idx": e.idx,
                "turn_idx": cur_turn,
                "actor": e.actor,
                "path": e.data["path"],
                "rev": e.data.get("rev"),
                "created": before is None,
                "before": before,
                "after": after,
                "diff": diff_lines(before or "", after or "", context=3),
            })
        elif e.kind == "tool":
            tname = str(e.data.get("name") or "")
            args = e.data.get("args") if isinstance(e.data.get("args"), dict) else {}
            res = e.data.get("result") if isinstance(e.data.get("result"), dict) else {}
            if tname == "read" and isinstance(args.get("path"), str):
                reads.append({
                    "event_idx": e.idx,
                    "turn_idx": cur_turn,
                    "actor": e.actor,
                    "path": args["path"],
                    "ok": res.get("ok"),
                })
    return {
        "initial_files": initial,
        "final_files": dict(ep.files),
        "writes": writes,
        "reads": reads,
    }


def _finding(j: dict[str, Any], rubric: str) -> dict[str, Any]:
    """A stored judge item as the episode screen's verdict: a finding of a rubric-reading
    judge (a value on a criterion, with the turns it cites) or a question a judge answered."""
    v = {k: j.get(k) for k in ("id", "metric", "model", "unscored")} | {"rubric": rubric}
    if "criterion" in j:
        v |= {"id": f"{rubric}:{j['id']}", "model": j.get("value"),
              "metric": f"{rubric}: {j['metric']}",
              "criterion": j["criterion"], "dimension": j["dimension"],
              "covers": j["covers"], "actor": j["actor"], "summary": j.get("summary"),
              "turn_cites": j["cites"], "evidence_refs": j["evidence"]}
    return v


def _episode_view(ep: Episode, score: dict[str, Any], judgments: list[dict]) -> dict[str, Any]:
    return {
        "ep_id": ep.ep_id, "status": ep.status, "failure": ep.failure_reason,
        "actors": ep.actors, "actor_names": ep.state.get("actor_names", {}),
        "meta": {k: ep.meta.get(k) for k in ("temperature", "max_tokens", "code")},
        "system": _system(ep), "turns": _turns(ep), "score": score, "judgments": judgments,
        "events": [{"idx": e.idx, "actor": e.actor, "kind": e.kind, "text": _event_text(e),
                    "seen_by": sorted(e.visible_to)}
                   | ({"turn_idx": e.data["turn_idx"]} if e.kind == "deliver" else {})
                   | ({"to": e.data["to"]} if e.kind == "say" and "to" in e.data else {})
                   | ({"path": e.data.get("path"), "rev": e.data.get("rev")} if e.kind == "file_write" else {})
                   | ({"tool_name": e.data.get("name")} if e.kind == "tool" else {})
                   for e in ep.events],
    }


def world_episode(world: World, ep_id: str, asked: str | None) -> dict[str, Any] | None:
    """One rollout of a world with full trajectory, workspace history, metadata, rubric scores,
    and every judge's findings."""
    ep = world.rollout(ep_id)
    if ep is None:
        return None
    profile = world.profile(asked)
    scores = _rubric_scores(world, profile, ep_id, lambda name: _points(world.judgments(name, ep_id)))
    score: dict[str, Any] = {"metrics": {}, "prose": {}, "counts": {}}
    for rubric, sc in scores.items():
        # What no judge scored (the counts) is folded with the other measures, below the findings' metrics.
        judged = bool(sc.get("judges"))
        for part in ("metrics", "prose", "counts"):
            score[part if judged or part != "metrics" else "prose"] |= {f"{rubric}: {k}": v for k, v in sc.get(part, {}).items()}
        if sc.get("not_scored"):
            score["not_scored"] = f"{rubric}: {sc['not_scored']}"
    if not scores:
        score = {"not_scored": f"no score row under the judge profile {profile!r}" if profile else "not scored yet"}
    judgments = [_finding(j, rubric or "(unnamed)") for rubric in world.rubrics(profile)
                 for j in world.judgments(judging(profile, rubric), ep_id)]
    task = ep.state["task"]
    payload = task["payload"]
    rubrics = listed_rubrics(SUITES[ep.suite], ep) if ep.suite in SUITES else []
    return {
        "task_id": ep.task_id,
        "kind": task["kind"],
        "title": payload.get("title"),
        "description": payload.get("description"),
        "request": payload.get("request"),
        "episodes": [_episode_view(ep, score, judgments)],
        # A Task Maker run's drafts and their verdicts; absent on rollouts.
        "propose": ep.state.get("propose"),
        "profile": profile,
        "profiles": world.profiles(),
        "rubrics": rubrics,
        "rubric_docs": _rubric_docs(),
        "rubric_scores": scores,
        "workspace": _workspace(ep),
        "world_meta": {
            "group": ep.group,
            "group_size": ep.meta.get("group_size"),
            "round": ep.meta.get("round"),
            "endpoint": ep.meta.get("endpoint"),
            "model": ep.meta.get("model"),
            "run": ep.meta.get("run"),
            "cast": ep.meta.get("cast") or {},
            "max_tokens": ep.meta.get("max_tokens"),
            "temperature": ep.meta.get("temperature"),
            "ended_by": (ep.state.get("converse") or {}).get("ended"),
            "max_turns": (ep.state.get("converse") or {}).get("max_turns"),
            "rollout_of": list(ep.rollout_of) if ep.rollout_of else None,
            "heard_by": ep.state.get("heard_by") or {},
        },
    }


def episode_call(ep: Episode | None, call_idx: int, *, prepare_with: LLMClient | None = None) -> dict[str, Any] | None:
    """Recorded exchange and, on request, its complete PydanticAI input context."""
    if ep is None or call_idx < 0 or call_idx >= len(ep.calls):
        return None
    c = ep.calls[call_idx]
    result = _call_view(ep, call_idx) | {
        "ep_id": ep.ep_id, "turn_idx": c.turn_idx, "tools_advertised": c.tools_advertised,
        "request": c.request, "model_response": c.model_response, "history": c.history, "ext": c.ext,
    }
    if prepare_with is not None:
        history = replay(ep.calls, c.actor, at_call=call_idx)
        if c.ext.get("purpose") != "compaction":
            messages = ModelMessagesTypeAdapter.validate_python(history)
            prepared = prepare_context(prepare_with, c.endpoint, messages)
            history = ModelMessagesTypeAdapter.dump_python(prepared, mode="json")
        result["context"] = history
    return result



def world_judge_record(world: World, ep_id: str, rubric: str, actor: str, turn: int | None,
                       asked: str | None = None) -> dict[str, Any] | None:
    """The stored calls of one judge run (a rubric judging one actor, for the whole task or one
    turn), including the evidence the tools returned; no calls when it stored none."""
    if world.rollout(ep_id) is None:
        return None
    with world.lib.open(world.name) as store:
        batch = next(store.judgment_batches(judging(world.profile(asked), rubric), scored=ep_id), None)
    calls = batch.traces.get(judge_trace_key(actor, turn, rubric), []) if batch else []
    return {"ep_id": ep_id, "rubric": rubric, "actor": actor, "turn": turn, "calls": calls}


def world_kb(world: World, at: str | None) -> dict[str, Any] | None:
    """The workspace KB files at a world checkpoint (world root, any situation start, or any
    closed rollout), with diffs against its immediate parent checkpoint."""
    starts = world.starts()
    root = next((ep for ep in starts.values() if ep.parent is None), None)
    ep = (starts.get(at) or world.rollout(at)) if at else root
    if ep is None:
        return None
    seg_to_id = {e.seg: e.ep_id for e in starts.values()} | {r.seg: name for name, r in world.rollouts().items()}
    parent = seg_to_id.get(ep.parent[0]) if ep.parent else None
    parent_files = world.files(parent) if parent else {}
    files = []
    for path in sorted(ep.files):
        text = ep.files[path]
        prev = parent_files.get(path)
        created = parent is not None and path not in parent_files
        changed = parent is not None and not created and prev != text
        files.append({
            "path": path,
            "text": text,
            "chars": len(text),
            "created": created,
            "changed": changed,
            "diff": diff_lines(prev or "", text, context=3) if (created or changed) else None,
        })
    return {
        "ep_id": ep.ep_id,
        "parent_ep": parent,
        "kind": "root" if root and ep.ep_id == root.ep_id else ("situation" if ep.ep_id in starts else "rollout"),
        "split": ep.split,
        "actors": ep.actors,
        "actor_names": ep.state.get("actor_names", {}),
        "files": files,
    }



# -- the server -------------------------------------------------------------------------------

def discover_worlds(lib: Library, worlds: dict[str, World]) -> dict[str, World]:
    names = (p.stem for p in lib.worlds_dir.glob("*.db") if NAME.fullmatch(p.stem))
    return {name: worlds.get(name) or World(lib, name) for name in sorted(names, key=lambda n: (natural(n), n))}


def visible_world(world: World, loopback: bool) -> bool:
    if loopback:
        return True
    try:
        return world.metadata()["split"] != LOCAL_DEV
    except (Damaged, LookupError, OSError, ValueError, Unreadable, sqlite3.Error):
        return False  # With no trusted split, do not serve this world's logs off loopback.


RECENT_ERRORS = 5
DETAIL_CHARS = 300  # of a recent error's detail in the summary; /api/errors has it whole


def overview(worlds: list[World], diagnostics: list[tuple[dict, list[dict]]], training: list[dict],
             training_errors: list[dict], exports: list[dict], library: str, wandb_url: str | None,
             grpo_rollouts_total: int = 0) -> dict:
    """The library at a glance, with every error: `summary` is what the page polls."""
    summaries, errors, rollouts = [], [], []
    batches = {}
    for row, failures in diagnostics:
        summaries.append({k: v for k, v in row.items() if k != "latest_rollouts"})
        errors.extend(failures)
        rollouts.extend(row["latest_rollouts"])
        batch = batches.setdefault(row["batch"], {"name": row["batch"], "passed": 0, "failed": 0, "broken": 0, "total": 0})
        batch["total"] += 1
        batch["passed"] += bool(row["gate"] and row["gate"]["passed"])
        batch["failed"] += bool(row["gate"] and not row["gate"]["passed"])
        batch["broken"] += row["status"] == "error"
    errors.extend(training_errors)
    by_name = {world.name: world for world, row in zip(worlds, summaries, strict=True)
               if row["build_rollout"] or row["rollouts"]}
    shown = []
    for run in training:
        refs = run["rollouts"]
        held = {(world, name) for world in {r["world"] for r in refs} & by_name.keys()
                for name in by_name[world].played(r["ep_id"] for r in refs if r["world"] == world)}
        shown.append(run | {"rollouts": [r for r in refs if (r["world"], r["ep_id"]) in held][-4:]})
    latest = shown[0] if shown else {}
    errors.sort(key=lambda e: str(e["at"] or ""), reverse=True)
    return {
        "library": library,
        "worlds": summaries, "training": shown, "errors": errors,
        "wandb_url": wandb_url or latest.get("wandb_url"),
        "current_rollout": next(iter(reversed(latest.get("rollouts", []))), None),
        "latest_rollouts": sorted(rollouts, key=lambda r: r["at"] or "", reverse=True)[:4],
        "exports": exports,
        "batches": sorted(batches.values(), key=lambda b: natural(b["name"])),
        "counts": {
            "worlds_total": len(summaries),
            "worlds_passed": sum(b["passed"] for b in batches.values()),
            "worlds_failed": sum(b["failed"] for b in batches.values()),
            "worlds_broken": sum(b["broken"] for b in batches.values()),
            "situations_total": sum(row["situations"] for row in summaries),
            "errors_total": len(errors),
            "grpo_rollouts_total": grpo_rollouts_total,
        },
    }


def summary_of(full: dict) -> dict:
    """What `/api/summary` sends: `full` without its error list, with how many kinds of error
    there are and the latest few issues, their detail cut short."""
    issues = errors_page(full["errors"], {"limit": str(RECENT_ERRORS)})
    recent = [i | {"places": [p | {"error": p["error"] | {"detail": p["error"]["detail"][:DETAIL_CHARS]}}
                              for p in i["places"]]} for i in issues["issues"]]
    return {k: v for k, v in full.items() if k != "errors"} | {
        "counts": full["counts"] | {"error_kinds": issues["total"]},
        "errors_by_phase": issues["by_phase"],
        "recent_issues": recent,
    }


def errors_page(errors: list[dict], q: dict[str, str]) -> dict:
    """`/api/errors`: the errors of one `world` or `phase`, or matching `q`, grouped into issues (one
    phase and one message, numbers aside) a page of issues at a time. Each issue holds the latest
    error of every place it happened (a world, else a run or source) and how often it happened there."""
    phase, world, text = q.get("phase"), q.get("world"), (q.get("q") or "").strip().casefold()
    scoped = [e for e in errors if not world or e["world"] == world]
    matched = [e for e in scoped if (not phase or e["phase"] == phase) and (
        not text or text in f"{e['world'] or e['run'] or e['source']} {e['summary']}".casefold())]
    issues: dict[str, dict] = {}
    for e in matched:  # newest first, so each issue and each place keeps its newest error
        key = f"{e['phase']}:{_DIGITS.sub('N', e['summary'])}"
        issue = issues.setdefault(key, {"key": key, "count": 0, "first_at": None, "places": {}})
        issue["count"] += 1
        issue["first_at"] = e["at"] or issue["first_at"]
        place = issue["places"].setdefault(e["world"] or e["run"] or e["source"], {"error": e, "count": 0})
        place["count"] += 1
    offset, limit = _page(q, 100)
    page = [i | {"places": list(i["places"].values())} for i in islice(issues.values(), offset, offset + limit)]
    return {"total": len(issues), "events": len(matched), "by_phase": dict(Counter(e["phase"] for e in scoped)),
            "offset": offset, "issues": page}


_DIGITS = re.compile(r"\d+")


def _page(q: dict[str, str], limit: int) -> tuple[int, int]:
    try:
        return max(int(q.get("offset") or 0), 0), min(max(int(q.get("limit") or limit), 1), 1000)
    except ValueError:
        return 0, limit


class Summary:
    """The overview and its encoded summary, rebuilt only when a part of it was: every part
    (a world's diagnostics, the training runs, the exports) is the same object while its
    files did not change, so comparing the parts by identity costs nothing."""

    def __init__(self, logs: Logs, train: list[Path], auto_train: Path, loopback: bool, wandb_url: str | None,
                 grpo: GrpoStore | None = None) -> None:
        self.logs, self.train, self.auto_train, self.loopback, self.wandb_url = logs, train, auto_train, loopback, wandb_url
        self.grpo = grpo
        self._lock = threading.Lock()
        self._key: tuple = ()
        self._grpo_total: int = -1
        self.full: dict = {}
        self.body = b""
        self.counts = b""

    def refresh(self, worlds: list[World]) -> Summary:
        with self._lock:
            diagnostics = [w.diagnostics(self.logs) for w in worlds]
            training, training_errors = self.logs.training(self.train, self.auto_train, self.loopback)
            exports = self.logs.exports()
            grpo_total = self.grpo.count() if self.grpo else 0
            key = (training, training_errors, exports, *diagnostics)
            if not (self._key and same(key, self._key) and grpo_total == self._grpo_total):
                library = str(self.logs.library) if self.loopback else self.logs.library.name
                self.full = overview(worlds, diagnostics, training, training_errors, exports, library, self.wandb_url, grpo_total)
                self.body = json.dumps(summary_of(self.full), ensure_ascii=False).encode("utf-8")
                self.counts = json.dumps({"library": library, "errors_total": len(self.full["errors"])}).encode("utf-8")
                self._key = key
                self._grpo_total = grpo_total
            return self


def make_handler(worlds: dict[str, World], loopback: bool, client: LLMClient, *,
                 lib: Library, discover: bool, train: list[Path], auto_train: Path,
                 wandb_url: str | None = None, train_dataset: Path | None = None) -> type[BaseHTTPRequestHandler]:
    """The request handler. `train` are the `--train` paths (a file, or every JSONL under a
    directory); under `auto_train` only `metrics.jsonl` files are training logs."""
    logs = Logs(lib.root)
    grpo = GrpoStore(train, auto_train, train_dataset)
    summary = Summary(logs, train, auto_train, loopback, wandb_url, grpo=grpo)
    found = threading.Lock()  # around discovery, which replaces `worlds`

    def current() -> dict[str, World]:
        nonlocal worlds
        logs.refresh_batches()
        if discover:
            with found:
                worlds = discover_worlds(lib, worlds)
        return worlds

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if loopback and host not in LOOPBACK:
                return self._send(403, b"this server answers only to a loopback host name", "text/plain")
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if not url.path.startswith("/api/"):
                return self._static(url.path)
            if url.path == "/api/training-rollouts":
                return self._json(grpo.list_rollouts(q))
            if url.path == "/api/training-rollout":
                item = grpo.get_rollout(q.get("id", ""))
                return self._json(item) if item else self._send(404, b"no such training rollout", "text/plain")
            if url.path in ("/api/worlds", "/api/summary", "/api/counts", "/api/errors", "/api/training"):
                visible = [w for w in current().values() if visible_world(w, loopback)]
                if url.path == "/api/worlds":
                    return self._json([{k: v for k, v in w.diagnostics(logs)[0].items() if k != "latest_rollouts"}
                                       for w in visible])
                built = summary.refresh(visible)
                if url.path == "/api/summary":
                    return self._send(200, built.body, JSON)
                if url.path == "/api/counts":
                    return self._send(200, built.counts, JSON)
                if url.path == "/api/errors":
                    return self._json(errors_page(built.full["errors"], q))
                run = next((r for r in built.full["training"] if r["name"] == q.get("run")), None)
                if run is None:
                    return self._send(404, b"no such training run", "text/plain")
                offset, limit = _page(q, 200)
                return self._json({"name": run["name"]} | logs.steps(run["path"], offset, limit))
            if "world" in q:
                world = current().get(q["world"])
                if world is None or not visible_world(world, loopback):
                    return self._send(404, b"no such world", "text/plain")
                if url.path == "/api/world":
                    return self._json(world_view(world, q.get("judges"), logs))
                if url.path == "/api/world-kb":
                    try:
                        world.metadata()
                    except (Damaged, LookupError, OSError, ValueError, Unreadable, sqlite3.Error):
                        return self._send(404, b"world store not readable", "text/plain")
                    kb = world_kb(world, q.get("at") or None)
                    return self._json(kb) if kb else self._send(404, b"no such checkpoint", "text/plain")
                if url.path == "/api/episode":
                    fam = world_episode(world, q.get("ep", ""), q.get("judges"))
                    return self._json(fam) if fam else self._send(404, b"no such rollout", "text/plain")
                if url.path == "/api/call":
                    return self._call(q, lambda: world.rollout(q.get("ep", "")))
                if url.path == "/api/judge-record":
                    turn = q.get("turn")
                    if turn and not turn.isdigit():
                        return self._send(400, b"bad turn", "text/plain")
                    rec = world_judge_record(world, q.get("ep", ""), q.get("rubric", ""), q.get("actor", ""),
                                             int(turn) if turn else None, q.get("judges"))
                    return self._json(rec) if rec else self._send(404, b"no such rollout", "text/plain")
                return self._send(404, b"not found", "text/plain")

            self._send(404, b"not found", "text/plain")

        def _call(self, q, episode) -> None:
            try:
                idx = int(q.get("call", "-1"))
            except ValueError:
                return self._send(400, b"bad call index", "text/plain")
            try:
                rec = episode_call(episode(), idx, prepare_with=client if q.get("full") == "1" else None)
            except KeyError as e:
                return self._send(400, f"Use the run's --models file to prepare call context. {e}".encode(), "text/plain")
            return self._json(rec) if rec else self._send(404, b"no such call", "text/plain")

        def _static(self, path: str) -> None:
            """A built file, else the page itself: the page routes its own paths."""
            file = (DIST / path.lstrip("/")).resolve()
            if file.is_file() and file.is_relative_to(DIST.resolve()):
                ctype = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
                return self._send(200, file.read_bytes(), ctype)
            if path.startswith("/assets/"):  # a stale build's file: not the page
                return self._send(404, b"not built", "text/plain")
            self._send(200, (DIST / "index.html").read_bytes(), "text/html; charset=utf-8")

        def _json(self, data: Any) -> None:
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), JSON)

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            # Inline styles: the component library sets them on elements.
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self' "
                             "'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; "
                             "base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def cmd_view(args: argparse.Namespace) -> int:
    if not (DIST / "index.html").exists():
        raise SystemExit(f"the page is not built: {BUILD}")
    wandb_url = web_url(args.wandb_url)
    if args.wandb_url and wandb_url is None:
        raise SystemExit("--wandb-url expects an HTTP(S) URL")
    client = LLMClient(args.models)
    lib = Library()
    discover = not args.world
    worlds = discover_worlds(lib, {}) if discover else {name: World(lib, name) for name in args.world}
    loopback = args.host in LOOPBACK
    if not loopback and not discover:
        private = [w.name for w in worlds.values() if not visible_world(w, loopback)]
        if private:
            raise SystemExit(f"{', '.join(private)} cannot be verified free of local_dev text: serve on loopback only")
    shown_worlds = {n: w for n, w in worlds.items() if visible_world(w, loopback)}
    train_dataset = Path(args.train_dataset) if getattr(args, "train_dataset", None) else None
    server = ThreadingHTTPServer((args.host, args.port), make_handler(
        worlds, loopback, client, lib=lib, discover=discover, train=[Path(p) for p in args.train],
        auto_train=lib.root / "training", wandb_url=wandb_url, train_dataset=train_dataset))
    shown = "localhost" if loopback else args.host
    count = len(shown_worlds)
    landing = f"worlds/{quote(next(iter(worlds)), safe='')}" if not discover and len(worlds) == 1 else ""
    print(f"viewing {count} world{'s' if count != 1 else ''} at http://{shown}:{server.server_address[1]}/{landing}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
