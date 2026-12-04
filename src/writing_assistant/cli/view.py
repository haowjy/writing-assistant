"""Read-only viewer for benchmark runs and library worlds.

The overview reads store metadata, build and run logs, and training metrics. Episode
histories are read on demand; the episode view shows replies, reasoning, and tool results.
The call inspector can also return the recorded exchange and reconstruct its full context.

The frontend is built from `viewer/` into `view_dist/`. The server checks the Host header
on loopback to prevent DNS rebinding and never serves local_dev worlds or runs off loopback.
"""

from __future__ import annotations

import argparse
import asyncio
import difflib
import json
import mimetypes
import sqlite3
from dataclasses import asdict
import sys
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pydantic_ai.messages import ModelMessagesTypeAdapter

from writing_assistant.cli.report import build_report, guardrails_line
from writing_assistant.cli.view_summary import Logs, error_row, failure_kind, natural, signature
from writing_assistant.corpus import Corpus
from writing_assistant.episode import CallRecord, Episode, strings
from writing_assistant.episode.library import Damaged, Library, NAME
from writing_assistant.episode.model import files_at
from writing_assistant.episode.replay import replay
from writing_assistant.episode.segments import STORE_FILE, Unreadable, closed_episodes, judge_trace_key, judging, read_run, split_judging
from writing_assistant.episode.store import LOCAL_DEV, RUN_FILE, SPLITS, Task, task_rows
from writing_assistant.judges.findings import PROMPTS as RUBRIC_PROMPTS
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import prepare_context
from writing_assistant.run import ERRORS_FILE, LOG_FILE, row_meta
from writing_assistant.suites import PROSE_ABOUT, Services, listed_rubrics, play
from writing_assistant.suites.registry import SUITES
from writing_assistant.suites.situations.world import opening_title, public_files

# The built page; any path that is not an API call or a built file is the page's own route.
DIST = Path(__file__).with_name("view_dist")
BUILD = "cd viewer && bun install && bun run build"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
# Metrics the page folds into a "prose profile" (length, readability and copy overlap of every
# prose output): the same for every task kind, so they would bury the outcome metrics.
PROSE = ("readability_", "overlap_")


def is_prose(metric: str) -> bool:
    return metric.startswith(PROSE) and metric != "overlap_flagged"


class Run:
    """One run directory; what is read from it is cached until a file in it changes."""

    def __init__(self, path: Path, passed: set[str]) -> None:
        self.path, self.name, self.passed = path, path.name, passed
        self._sig: tuple = ()
        self._cache: dict[Any, Any] = {}

    def _cached(self, key: Any, make: Any) -> Any:
        # The files the page reads, by name: these are only ever replaced whole or appended to.
        # A live run's journal and `.tmp` files come and go between a listing and a stat.
        files = [self.path / name for name in (RUN_FILE, STORE_FILE, ERRORS_FILE, "guardrails.json")]
        sig = signature(files)
        if sig != self._sig:
            self._sig, self._cache = sig, {}
        if key not in self._cache:
            self._cache[key] = make()
        return self._cache[key]

    def info(self) -> dict[str, Any]:
        return self._cached("info", lambda: json.loads((self.path / RUN_FILE).read_text())
                            if (self.path / RUN_FILE).exists() else {})

    def judgings(self) -> list[str]:
        """The judgings the run has score rows under: `<profile>` or `<profile>/<rubric>`."""
        return self._cached("judgings", lambda: read_run(self.path, lambda store: store.judgings(), []))

    def profiles(self) -> list[str]:
        """Judge profiles the run has score rows under, `eval` first."""
        return sorted({split_judging(name)[0] for name in self.judgings()}, key=lambda n: (n != "eval", n))

    def profile(self, asked: str | None) -> str:
        have = self.profiles()
        return asked if asked in have else (have[0] if have else "eval")

    def rubrics(self, profile: str) -> list[str]:
        """The rubrics the run has rows for under a profile, the unnamed one first; the
        unnamed one alone when it has none."""
        return [r for p, r in map(split_judging, self.judgings()) if p == profile] or [""]

    def judging(self, profile: str, asked: str | None = None) -> str:
        """The judging to read: the rubric asked for when the profile has rows for it, else
        its first."""
        rubrics = self.rubrics(profile)
        return judging(profile, asked if asked in rubrics else rubrics[0])

    def closed(self) -> list[Episode]:
        return self._cached("closed", lambda: closed_episodes(self.path))

    def episodes(self) -> dict[str, Episode]:
        """The run's task episodes, twins included. Rollouts are not among them, so no list,
        count or comparison of the run's own play takes one in."""
        return self._cached("episodes", lambda: {ep.ep_id: ep for ep in self.closed() if ep.rollout_of is None})

    def rollouts(self) -> dict[str, Episode]:
        return self._cached("rollouts", lambda: {ep.ep_id: ep for ep in self.closed() if ep.rollout_of is not None})

    def twins(self) -> dict[str, Episode]:
        """Parent ep_id -> twin, among the run's task episodes."""
        return self._cached("twins", lambda: {ep.baseline_of: ep for ep in self.episodes().values()
                                              if ep.baseline_of in self.episodes()})

    def scores(self, name: str) -> dict[str, dict]:
        """ep_id -> its row under the judging `name`."""
        return self._cached(("scores", name), lambda: read_run(self.path, lambda store: store.scores(name), {}))

    def judgments(self, name: str) -> dict[str, list[dict]] | None:
        """Scored ep_id -> its judge items in the order asked; None when the run was never
        scored under the judging."""
        def make() -> dict[str, list[dict]] | None:
            if name not in self.judgings():
                return None
            out: dict[str, list[dict]] = defaultdict(list)
            for j in read_run(self.path, lambda store: store.judgments(name), []):
                out[j["scored"]].append(j)
            return out
        return self._cached(("judgments", name), make)

    def report(self, profile: str, rubric: str = "") -> dict[str, Any]:
        return self._cached(("report", profile, rubric), lambda: build_report(
            self.path, profile, ["kind", "condition"], None, None, self.passed, rubric))

    def private(self) -> bool:
        return self.info().get("split") == LOCAL_DEV or self._cached(
            "private", lambda: read_run(self.path, lambda store: store.has_split(LOCAL_DEV), False))

    def errors(self, logs: Logs) -> list[dict]:
        items = logs.rows(self.path / ERRORS_FILE) or [
            r for r in logs.rows(self.path / LOG_FILE) if r.get("event") == "failed"]
        out = []
        for i, row in enumerate(items):
            detail = str(row.get("error") or "Run failed")
            out.append(error_row(f"run:{self.name}:{i}", "run", failure_kind(detail),
                                 detail, row, run=self.name))
        return out

    def summary(self, logs: Logs | None = None) -> dict[str, Any]:
        info = self.info()
        common = {"name": self.name, "errors": len(self.errors(logs)) if logs else 0}
        if not info:
            return common | {"guardrails": guardrails_line(self.path / "guardrails.json")}
        counts = self._cached("counts", lambda: read_run(
            self.path, lambda store: store.play_counts(), dict.fromkeys(("episodes", "twins", "rollouts", "open"), 0)))
        return common | counts | {
            "suite": info["suite"], "endpoint": info["endpoint"], "model": info["model"],
            "split": info["split"], "started": info.get("started"), "profiles": self.profiles(),
            "judged": list(SUITES[info["suite"]].judged_by),
        }


# -- what the page shows of an episode -----------------------------------------------------------

def model_actors(ep: Episode) -> set[str]:
    return {a for a, endpoint in ep.actors.items() if endpoint != "scripted"}


def written(ep: Episode) -> list[dict[str, str]]:
    """What the model wrote: the files a model actor wrote, else its reply to each delivery
    (the last call of each turn). Display only: scoring reads its own artefact per task kind."""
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


def _call_view(ep: Episode, idx: int) -> dict[str, Any]:
    c = ep.calls[idx]
    end = ep.calls[idx + 1].at_event if idx + 1 < len(ep.calls) else len(ep.events)
    events = [e for e in ep.events[c.at_event:end] if e.kind == "tool" and e.actor == c.actor]
    tools = []
    for t in c.tool_calls:
        name, args = t.get("name"), t.get("arguments")
        matched = next((i for i, e in enumerate(events)
                        if e.data.get("name") == name and e.data.get("args") == args), None)
        result = _tool_result(events.pop(matched).data.get("result")) if matched is not None else None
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


def _files(ep: Episode) -> list[dict[str, Any]]:
    """Files at the end and files touched in play, with net diffs."""
    by_path = defaultdict(list)
    for e in ep.events:
        if e.kind == "file_write":
            by_path[e.data["path"]].append(e)
    out = []
    for path in dict.fromkeys((*ep.files, *by_path)):
        text = ep.files.get(path)
        writes = by_path.get(path)
        row = {"path": path, "chars": len(text or "")}
        if writes:
            before = writes[0].data["before"]
            row.update(final=text, initial=before, writers=sorted({e.actor for e in writes}),
                       diff=diff_lines(before, text or "") if before is not None else None)
        out.append(row)
    return out


def diff_lines(a: str, b: str, context: int = 1) -> list[list[str]]:
    """[op, line] for a unified line diff; op is " ", "-", "+" or "@" (a gap between hunks)."""
    out = []
    for line in difflib.unified_diff(a.splitlines(), b.splitlines(), n=context, lineterm=""):
        if line.startswith(("---", "+++")):
            continue
        out.append(["@", ""] if line.startswith("@@") else [line[0], line[1:]])
    return out


def _prompt(ep: Episode) -> str:
    """What the model was shown up front: system prompts and every delivered message."""
    parts = [p for p in _system(ep).values()]
    parts += [e.data["message"] for e in ep.events if e.kind == "deliver"]
    return "\n\n".join(parts)


def _mounted(ep: Episode) -> dict[str, str]:
    """Each file as the benchmark mounted it: its text before the first write, else as it is."""
    return {p: text for p, (text, _) in files_at(ep, 0).items()}


def _shown(ep: Episode, against: Episode | None) -> dict[str, Any]:
    """The whole prompt as [op, line], with the lines that differ from `against`'s marked, and
    the mounted files whose text differs from `against`'s (a twin can differ in a file only)."""
    prompt = _prompt(ep)
    # whole-prompt context: one hunk, so its "@" header marks no gap
    lines = [d for d in diff_lines(_prompt(against), prompt, sys.maxsize) if d[0] != "@"] if against else []
    files = []
    if against:
        mine, theirs = _mounted(ep), _mounted(against)
        files = [{"path": p, "lines": diff_lines(theirs.get(p, ""), mine.get(p, ""), 2)}
                 for p in sorted(set(mine) | set(theirs)) if mine.get(p) != theirs.get(p)]
    return {"against": against.ep_id if against else None,
            "lines": lines or [[" ", line] for line in prompt.splitlines()], "files": files,
            # what this episode lacks and adds against `against`: a pov arm's hidden event, a twin's swap
            "removed": [t for op, t in lines if op == "-"], "added": [t for op, t in lines if op == "+"]}


def _judgments(items: list[dict], about: dict[str, tuple[Episode, str]], scene: dict[str, Any]) -> list[dict]:
    """The judge items behind one scores row. `about` maps each judged episode to its name on
    the page. Evidence that is a judged episode's own output is not shipped again; A/B sides
    are named when they are that output, the real passage or the impostor's."""
    texts = {w["text"].strip(): label for ep, label in about.values() for w in written(ep)}
    for name, label in (("y_star", "the real passage"), ("impostor", "another author's passage")):
        if isinstance(scene.get(name), dict):
            texts.setdefault(scene[name].get("text", "").strip(), label)
    out = []
    for j in items:
        v = {k: j.get(k) for k in ("id", "metric", "question", "model", "unscored", "judge")} | {"replies": [c["response"] for c in j.get("calls", []) if c["response"]]}
        v["about"] = j.get("ep_id")
        if "evidence" in j:
            src = texts.get(j["evidence"].strip())
            v["evidence_is"] = src
            v["evidence"] = None if src else j["evidence"]
        if "a" in j:
            ctx = j.get("context")
            v["context"] = ctx if isinstance(ctx, list) else [ctx] if ctx else []
            for side in ("a", "b"):
                v[side] = j[side]
                v[f"{side}_is"] = texts.get(j[side].strip())
        out.append(v)
    return out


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


def _row_fields(ep: Episode) -> dict[str, Any]:
    """The task row's short fields: what distinguishes one task from another in a list."""
    return {k: v for k, v in ep.meta.get("row", {}).items()
            if k not in ("kind", "split", "work_ids") and isinstance(v, str | int | float) and len(str(v)) <= 60}


def _kind(ep: Episode) -> str:
    return ep.state.get("kind") or ep.meta.get("row", {}).get("kind") or "?"


def episode_list(run: Run, name: str, rollouts: bool = False) -> list[dict[str, Any]]:
    """The run's scored task episodes, or its rollouts, each of which also says what it is a
    rollout of."""
    twin_ids = {t.ep_id for t in run.twins().values()}
    scores = run.scores(name)
    out = []
    for ep in (run.rollouts() if rollouts else run.episodes()).values():
        if ep.ep_id in twin_ids:
            continue
        sc = _score_view(scores.get(ep.ep_id))
        counts = sc.get("counts", {})
        out.append({"ep_id": ep.ep_id, "task_id": ep.task_id, "kind": _kind(ep), "condition": ep.condition,
                    "status": ep.status, "failure": ep.failure_reason, "row": _row_fields(ep),
                    "metrics": sc.get("metrics", {}), "not_scored": sc.get("not_scored"),
                    "no_output": [k.split(".", 1)[1] for k in counts if k.startswith("n_no_output.")],
                    "words": sum(len(w["text"].split()) for w in written(ep))}
                   | ({"rollout_of": {"ep_id": ep.rollout_of[0], "checkpoint": ep.rollout_of[1]}, "group": ep.group}
                      if rollouts else {}))
    return out


def _episode_view(ep: Episode, twin_of: str | None, score: dict[str, Any], judgments: list[dict] | None,
                  against: Episode | None) -> dict[str, Any]:
    """One episode as the episode screen reads it: what it was shown, what it wrote, how
    (turns and calls), its files, its scores and the judge items behind them."""
    scene = ep.state.get("scene", {}) if isinstance(ep.state.get("scene"), dict) else {}
    v = {"ep_id": ep.ep_id, "condition": ep.condition, "twin_of": twin_of, "status": ep.status,
         "failure": ep.failure_reason, "actors": ep.actors, "actor_names": ep.state.get("actor_names", {}),
         "meta": {k: ep.meta.get(k) for k in
                                                                    ("temperature", "max_tokens", "code")},
         "system": _system(ep), "written": written(ep), "turns": _turns(ep), "files": _files(ep),
         "events": [{"idx": e.idx, "actor": e.actor, "kind": e.kind, "text": _event_text(e),
                     "seen_by": sorted(e.visible_to)}
                    | ({"turn_idx": e.data["turn_idx"]} if e.kind == "deliver" else {})
                    | ({"to": e.data["to"]} if e.kind == "say" and "to" in e.data else {})
                    | ({"path": e.data.get("path"), "rev": e.data.get("rev")} if e.kind == "file_write" else {})
                    | ({"tool_name": e.data.get("name")} if e.kind == "tool" else {})
                    for e in ep.events],
         "score": score, "judgments": judgments, "shown": _shown(ep, against)}
    if scene:
        v["scene"] = {k: scene[k] for k in ("mode", "k", "exemplars", "y_star", "beat_sheet") if k in scene}
    if isinstance(edit := ep.state.get("edit"), dict) and edit.get("path") in ep.files:
        v["edit"] = {"path": edit["path"], "objection": edit.get("objection"),
                     "diff": diff_lines(edit.get("original", ""), ep.files[edit["path"]])}
    return v


def episode_family(run: Run, ep_id: str, name: str, runs: dict[str, Run]) -> dict[str, Any] | None:
    """The episode's task as played in this run: every arm with its twin, each with what it was
    shown, what it wrote, how (turns and calls), its scores and the judge items behind them.
    A rollout is shown alone: it is no part of the run's play of its task."""
    eps = run.episodes() | ({ep_id: run.rollouts()[ep_id]} if ep_id in run.rollouts() else {})
    if ep_id not in eps:
        return None
    task_id = eps[ep_id].task_id
    family = [eps[ep_id]] if eps[ep_id].rollout_of else [ep for ep in run.episodes().values() if ep.task_id == task_id]
    twins = run.twins()
    twin_of = {t.ep_id: p for p, t in twins.items()}
    ordered = []
    for ep in family:
        if ep.ep_id not in twin_of:
            ordered.append(ep)
            if ep.ep_id in twins and twins[ep.ep_id] in family:
                ordered.append(twins[ep.ep_id])
    ordered += [ep for ep in family if ep not in ordered]
    scores, judgments = run.scores(name), run.judgments(name)
    arms = [ep for ep in ordered if ep.ep_id not in twin_of]
    out = []
    for ep in ordered:
        scene = ep.state.get("scene", {}) if isinstance(ep.state.get("scene"), dict) else {}
        parent = twin_of.get(ep.ep_id)
        # What its prompt is compared with: a twin with its parent, another arm with the first.
        against = parent or (arms[0].ep_id if ep is not arms[0] and ep in arms else None)
        about = {ep.ep_id: (ep, "this episode's output")}
        if ep.ep_id in twins:
            about[twins[ep.ep_id].ep_id] = (twins[ep.ep_id], "the twin's output")
        out.append(_episode_view(
            ep, parent, {} if parent else _score_view(scores.get(ep.ep_id)),
            None if judgments is None or parent else _judgments(judgments.get(ep.ep_id, []), about, scene),
            eps[against] if against else None))
    first = eps[ep_id]
    return {"run": run.summary(), "task_id": task_id,
            "kind": _kind(first), "row": _row_fields(first), "split": first.split, "episodes": out,
            "elsewhere": [n for n, r in runs.items() if n != run.name and r.info() and
                          any(e.task_id == task_id for e in r.episodes().values())]}


def compare(runs: dict[str, Run], task_id: str, asked: dict[str, str]) -> list[dict[str, Any]]:
    """One task across runs: each run's episodes of it with what they wrote, their outcome
    metrics and the judges' answers (no reasoning, prompts or call records)."""
    out = []
    for name, run in runs.items():
        if not run.info():
            continue
        family = [ep for ep in run.episodes().values() if ep.task_id == task_id]
        if not family:
            continue
        profile = run.profile(asked.get(name))
        scores, judgments = run.scores(run.judging(profile)), run.judgments(run.judging(profile)) or {}
        twin_of = {t.ep_id: p for p, t in run.twins().items()}
        eps = []
        for ep in family:
            sc = {} if ep.ep_id in twin_of else _score_view(scores.get(ep.ep_id))
            eps.append({"ep_id": ep.ep_id, "condition": ep.condition, "twin_of": twin_of.get(ep.ep_id),
                        "status": ep.status, "failure": ep.failure_reason, "written": written(ep),
                        "metrics": sc.get("metrics", {}), "not_scored": sc.get("not_scored"),
                        "judged": [{"id": j["id"], "metric": j["metric"], "question": j["question"], "model": j.get("model"),
                                    "unscored": j.get("unscored"), "about": j.get("ep_id")}
                                   for j in judgments.get(ep.ep_id, [])]})
        info = run.info()
        out.append({"run": name, "endpoint": info["endpoint"], "model": info["model"], "profile": profile,
                    "episodes": eps})
    return out


# -- a library world ---------------------------------------------------------------------------

class World:
    """One library world: its situations and their rollouts, read from the world file and
    cached until the file changes. Every rollout is loaded to list them, which suits a
    world a person reads; a world of many thousands wants a list made from the tables."""

    def __init__(self, lib: Library, name: str) -> None:
        self.lib, self.name, self.path = lib, name, lib.path(name)
        self._store_paths = (self.path, self.path.with_name(self.path.name + "-wal"))
        self._diag_sig = None
        self._diagnostics: tuple[dict, list[dict]] | None = None
        self._sig: tuple = ()
        self._cache: dict[Any, Any] = {}

    def _read(self, key: Any, read: Any) -> Any:
        # A world keeps a log beside it: a push or a judging pass moves that file first.
        sig = signature(self._store_paths)
        if sig != self._sig:
            self._sig, self._cache = sig, {}
        if key not in self._cache:
            with self.lib.open(self.name) as store:
                self._cache[key] = read(store)
        return self._cache[key]

    def starts(self) -> dict[str, Episode]:
        return self._read("starts", lambda store: {name: store.load(name) for name in store.starts()})

    def situations(self) -> dict[str, Episode]:
        return self._read("situations", lambda store: {name: store.load(name) for name in store.situations()})

    def rollouts(self) -> dict[str, Episode]:
        return self._read("rollouts", lambda store: {ep.ep_id: ep for ep in store.episodes()})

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

    def profile(self, asked: str | None) -> str:
        have = self.profiles()
        return asked if asked in have else (have[0] if have else "")

    def metadata(self) -> dict:
        def read(store):
            with store.reading():
                split = self.lib.root_split(store)
                source = f"{self.name}/build_world"
                return {"split": split, "situations": len(store.situations()),
                        "rollouts": store.play_counts()["rollouts"], "profiles": sorted({
                            split_judging(name)[0] for name in store.judgings()}),
                        "build_start": store.is_closed(source), "build_rollout": any(store.is_played(n) for n in store.rollouts(source, 0))}
        return self._read("metadata", read)

    def log(self, logs: Logs) -> list[dict]:
        return sorted(logs.rows(self.lib.log_path(self.name)) + logs.batch(self.name),
                      key=lambda r: r.get("at") or "")

    def diagnostics(self, logs: Logs) -> tuple[dict, list[dict]]:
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
            for k in ("mode", "endpoint", "split"):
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
        return {
            "name": self.name, "title": gate_row.get("title") or self.name, "split": split,
            "endpoint": fields.get("endpoint"), "mode": fields.get("mode"), "words": gate_row.get("words"),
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


def _rubric_scores(world: World, profile: str, ep_id: str) -> dict[str, dict[str, Any]]:
    """rubric -> the episode's row under it as the page shows it, for the rubrics it has a row
    under. `points` is what each finding metric's rate in `metrics` was made of: the scored
    findings' summed `value`, its `max` (2 each), their `count`, and the first cited note."""
    out = {}
    for rubric in world.rubrics(profile):
        name = judging(profile, rubric)
        row = world.scores(name).get(ep_id)
        if row is not None:
            points: dict[str, dict[str, Any]] = {}
            for j in world.judgments(name, ep_id):
                if "criterion" in j and "value" in j:
                    p = points.setdefault(j["metric"], {"value": 0, "max": 0, "count": 0, "note": None})
                    p["value"] += j["value"]
                    p["max"] += 2
                    p["count"] += 1
                    p["note"] = p["note"] or next((c["note"] for c in j.get("cites", []) if c.get("note")), None)
            out[rubric or "(unnamed)"] = _score_view(row) | {
                "judges": row.get("judges") or [],
                "scored_at": row.get("scored_at"),
                "code": row.get("code"),
                "error": "error" in row,
                "points": points,
            }
    return out


def _rubric_docs() -> dict[str, dict[str, str]]:
    """Each rollout-reading rubric's prompt as the page shows it: its title (the first `# `
    heading), the markdown, and where it lives."""
    return {name: {"title": next((line[2:].strip() for line in text.splitlines() if line.startswith("# ")),
                                 name.replace("_", " ").capitalize()),
                   "markdown": text, "path": f"judges/rubrics/{name}.md"}
            for name, text in RUBRIC_PROMPTS.items()}


def _rollout_summary(ep: Episode, scores: dict[str, dict[str, Any]]) -> dict[str, Any]:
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
        "scores": {
            rubric: {
                "metrics": sc.get("metrics", {}),
                "not_scored": sc.get("not_scored"),
                "judged": bool(sc.get("judges")),
                "error": bool(sc.get("error")),
                "points": sc.get("points", {}),
            }
            for rubric, sc in scores.items()
        },
    }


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
    seg_to_id = {ep.seg: ep.ep_id for ep in (*starts.values(), *rollouts.values())}
    root = next((ep for ep in starts.values() if ep.parent is None), None)
    by_source: dict[str, dict[str, list[Episode]]] = defaultdict(lambda: defaultdict(list))
    for ep in rollouts.values():
        if ep.rollout_of and ep.group:
            by_source[ep.rollout_of[0]][ep.group].append(ep)
    out = []
    for name, sit in world.situations().items():
        task = sit.state.get("task", {})
        groups = []
        for group, eps in by_source.get(name, {}).items():
            ordered = sorted(eps, key=lambda ep: ep.ep_id)
            first = ordered[0]
            r_items = [_rollout_summary(ep, _rubric_scores(world, profile, ep.ep_id)) for ep in ordered]
            metric_vals: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
            judge_errors = 0
            for r in r_items:
                for rub, sc in r["scores"].items():
                    if sc["error"]:
                        judge_errors += 1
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
                "size": first.meta.get("group_size"),
                "round": first.meta.get("round"),
                "endpoint": first.meta.get("endpoint"),
                "model": first.meta.get("model"),
                "run": first.meta.get("run"),
                "cast": first.meta.get("cast") or {},
                "stats": {
                    "completed": sum(1 for r in r_items if r["status"] == "completed"),
                    "truncated": sum(1 for r in r_items if r["status"] == "truncated"),
                    "failed": sum(1 for r in r_items if r["status"] == "failed"),
                    "calls": sum(r["calls"] for r in r_items),
                    "input_tokens": sum(r["input_tokens"] for r in r_items),
                    "output_tokens": sum(r["output_tokens"] for r in r_items),
                    "tool_errors": sum(r["tool_errors"] for r in r_items),
                    "judge_errors": judge_errors,
                },
                "metric_stats": metric_stats,
                "rollouts": r_items,
            })
        payload = task.get("payload", {})
        parent_seg = sit.parent[0] if sit.parent else None
        parent_id = seg_to_id.get(parent_seg) if parent_seg else None
        parent_obj = starts.get(parent_id) or rollouts.get(parent_id) if parent_id else None
        extra_files = sorted(p for p in sit.files if parent_obj is None or sit.files[p] != parent_obj.files.get(p))
        rows = payload.get("actors", {})
        heard_by = sit.state.get("heard_by", {})
        out.append({
            "name": name,
            "suite": sit.suite,
            "kind": task.get("kind") or _kind(sit),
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
            "file_acl": sit.state.get("file_acl", {}),
            "max_turns": payload.get("max_turns"),
            "rubrics": listed_rubrics(SUITES[sit.suite], sit) if sit.suite in SUITES else [],
            "files": sorted(sit.files),
            "groups": groups,
        })
    # World states: the root plus every closed position that hosts at least one situation (and its ancestors).
    sits_by_state: dict[str, list[str]] = defaultdict(list)
    for s in out:
        if s["parent_ep"]:
            sits_by_state[s["parent_ep"]].append(s["name"])
    by_seg = {ep.seg: ep for ep in (*starts.values(), *rollouts.values())}
    state_ids: list[str] = []
    seen_states: set[str] = set()

    def _add_state(ep: Episode | None) -> None:
        if ep is None or ep.ep_id in seen_states:
            return
        # Walk parent state first so ancestors always precede descendants.
        if ep.parent and ep.parent[0] in by_seg:
            parent = by_seg[ep.parent[0]]
            # If parent is a situation (start with parent), its state is its own parent.
            if parent.parent and parent.ep_id in world.situations():
                _add_state(by_seg.get(parent.parent[0]))
            else:
                _add_state(parent)
        seen_states.add(ep.ep_id)
        state_ids.append(ep.ep_id)

    _add_state(root)
    for pid in sits_by_state:
        _add_state(starts.get(pid) or rollouts.get(pid))

    def _parent_state_of(ep: Episode) -> str | None:
        if not ep.parent or ep.parent[0] not in by_seg:
            return None
        p = by_seg[ep.parent[0]]
        if p.ep_id in world.situations() and p.parent and p.parent[0] in by_seg:
            return by_seg[p.parent[0]].ep_id
        return p.ep_id if p.ep_id in seen_states else None

    states = []
    depth_of: dict[str, int] = {}
    for sid in state_ids:
        ep = starts.get(sid) or rollouts[sid]
        ps = _parent_state_of(ep)
        depth = 0 if ps is None else depth_of.get(ps, 0) + 1
        depth_of[sid] = depth
        states.append({
            "ep_id": sid,
            "kind": "root" if root and sid == root.ep_id else "rollout",
            "parent_state": ps,
            "depth": depth,
            "files_count": len(ep.files),
            "situations": sits_by_state.get(sid, []),
            "endpoint": ep.meta.get("endpoint"),
            "status": ep.status if sid in rollouts else None,
            "rollout_of": ep.rollout_of[0] if ep.rollout_of else None,
        })
    build = next((ep for ep in reversed(rollouts.values()) if ep.status == "completed" and
                  ep.meta.get("task_kind") == "build_world"), root)
    title = opening_title(public_files(build)) if build else None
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
            if "read" in tname and isinstance(args.get("path"), str):
                reads.append({
                    "event_idx": e.idx,
                    "turn_idx": cur_turn,
                    "actor": e.actor,
                    "path": args["path"],
                    "ok": res.get("ok"),
                })
    all_paths = sorted(set(initial) | set(ep.files))
    readable_by = {p: sorted(a for a in ep.actors if ep.readable(a, p)) for p in all_paths}
    return {
        "initial_files": initial,
        "final_files": dict(ep.files),
        "writes": writes,
        "reads": reads,
        "file_acl": ep.state.get("file_acl", {}),
        "readable_by": readable_by,
    }


def _finding(j: dict[str, Any], rubric: str) -> dict[str, Any]:
    """A stored judge item as the episode screen's verdict: a finding of a rubric-reading
    judge (a value on a criterion, with the turns it cites) or a question a judge answered."""
    v = {k: j.get(k) for k in ("id", "metric", "question", "model", "unscored", "judge")} | {
        "about": j.get("ep_id"),
        "rubric": rubric,
    }
    if "criterion" in j:
        actor = j.get("actor")
        covers = j.get("covers")
        where = f"turn {covers['turn'] + 1}" if isinstance(covers, dict) and "turn" in covers else "the whole task"
        v |= {"id": f"{rubric}:{j['id']}", "model": j.get("value"), "metric": f"{rubric}: {j.get('metric')}",  # as the score names it
              "question": f"{j['criterion']}, of {where}" + (f", actor {actor}" if actor else ""),
              "criterion": j["criterion"], "dimension": j.get("dimension"), "covers": covers, "actor": actor,
              "summary": j.get("summary"),
              "turn_cites": j.get("cites", []),
              "evidence_refs": [e for e in j.get("evidence", []) if isinstance(e, dict)],
              "cites": [f"turn {c['turn'] + 1}: {c.get('note', '')}" for c in j.get("cites", [])]
                       + [f"file {e.get('path')} (revision {e.get('revision')})" for e in j.get("evidence", []) if isinstance(e, dict)]}
    return v


def world_episode(world: World, ep_id: str, asked: str | None) -> dict[str, Any] | None:
    """One rollout of a world with full trajectory, workspace history, metadata, rubric scores,
    and every judge's findings."""
    ep = world.rollout(ep_id)
    if ep is None:
        return None
    profile = world.profile(asked)
    scores = _rubric_scores(world, profile, ep_id)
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
    payload = ep.state.get("task", {}).get("payload", {})
    rubrics = listed_rubrics(SUITES[ep.suite], ep) if ep.suite in SUITES else []
    return {
        "run": {"name": world.name},
        "task_id": ep.task_id,
        "kind": _kind(ep),
        "row": _row_fields(ep),
        "split": ep.split,
        "title": payload.get("title"),
        "description": payload.get("description"),
        "request": payload.get("request"),
        "episodes": [_episode_view(ep, None, score, judgments, None)],
        "elsewhere": [],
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
            "file_acl": ep.state.get("file_acl") or {},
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



def world_judge_record(world: World, ep_id: str, actor: str, turn: int | None, rubric: str | None,
                       asked: str | None = None) -> dict[str, Any] | None:
    """The stored model calls behind a finding, including the evidence the tools returned."""
    ep = world.rollout(ep_id)
    if ep is None or actor not in ep.actors:
        return None
    profile = world.profile(asked)
    calls = []
    names = [rubric] if rubric else world.rubrics(profile)
    with world.lib.open(world.name) as store:
        for name in names:
            batch = next(store.judgment_batches(judging(profile, name), scored=ep_id), None)
            if batch is not None and (key := judge_trace_key(actor, turn, name)) in batch.traces:
                calls = batch.traces[key]
                break
    return {"ep_id": ep_id, "actor": actor, "turn": turn, "rubric": rubric, "calls": calls}


def world_kb(world: World, at: str | None) -> dict[str, Any] | None:
    """The workspace KB files at a world checkpoint (world root, any situation start, or any
    closed rollout), with diffs against its immediate parent checkpoint."""
    starts = world.starts()
    rollouts = world.rollouts()
    all_eps = starts | rollouts
    root = next((ep for ep in starts.values() if ep.parent is None), None)
    ep = all_eps.get(at) if at else root
    if ep is None:
        return None
    by_seg = {e.seg: e for e in all_eps.values()}
    parent = by_seg.get(ep.parent[0]) if ep.parent else None
    parent_files = parent.files if parent else {}
    acl = ep.state.get("file_acl") or {}
    files = []
    for path in sorted(ep.files):
        text = ep.files[path]
        prev = parent_files.get(path) if parent else None
        created = parent is not None and path not in parent_files
        changed = parent is not None and not created and prev != text
        files.append({
            "path": path,
            "text": text,
            "chars": len(text),
            "created": created,
            "changed": changed,
            "diff": diff_lines(prev or "", text, context=3) if (created or changed) else None,
            "locked": path in acl,
            "readable_by": sorted(a for a in ep.actors if ep.readable(a, path)) if ep.actors else None,
        })
    return {
        "ep_id": ep.ep_id,
        "parent_ep": parent.ep_id if parent else None,
        "kind": "root" if root and ep.ep_id == root.ep_id else ("situation" if ep.ep_id in starts else "rollout"),
        "split": ep.split,
        "actors": ep.actors,
        "actor_names": ep.state.get("actor_names", {}),
        "file_acl": acl,
        "files": files,
    }


# -- task rows, with no run --------------------------------------------------------------------

class Tasks:
    """Public task rows per (suite, split), read once. `local_dev` rows are never listed: they
    are read only under `local_only()`, which a page has no business entering."""

    def __init__(self) -> None:
        self._rows: dict[tuple[str, str], list[Task]] = {}

    def rows(self, suite: str, split: str) -> list[Task]:
        if (suite, split) not in self._rows:
            self._rows[suite, split] = task_rows(suite, split)
        return self._rows[suite, split]

    def find(self, suite: str, task_id: str) -> Task | None:
        return next((t for split in SPLITS for t in self.rows(suite, split) if t.task_id == task_id), None)


def task_list(tasks: Tasks, suite: str, splits: list[str]) -> list[dict[str, Any]]:
    out = []
    for split in splits:
        for t in tasks.rows(suite, split):
            fields = {k: v for k, v in row_meta(t).items() if k not in ("kind", "split", "work_ids") and len(str(v)) <= 60}
            out.append({"task_id": t.task_id, "kind": t.kind, "split": t.split, "row": fields})
    return out


def kinds(tasks: Tasks, suite: str, runs: dict[str, Run]) -> dict[str, Any]:
    """A suite's task kinds as a reader learns them: each kind's plain-words text and metric
    sentences from the suite's code, its rows per public split (test rows are not read, so not
    counted), and an example row with its episode diagram."""
    s = SUITES[suite]
    public = [split for split in SPLITS if split != "test"]
    rows = {split: tasks.rows(suite, split) for split in public}
    out = []
    for kind, about in s.about.items():
        mine = {split: [t for t in rows[split] if t.kind == kind] for split in public}
        example = next((ts[0] for split in ("dev", "train") for ts in [mine.get(split, [])] if ts), None)
        family = task_family(example, runs) if example else None
        out.append({"kind": kind, **asdict(about), "rows": {split: len(ts) for split, ts in mine.items()},
                    "example": example.task_id if example else None,
                    "diagram": family.get("diagram") if family else None})
    return {"suite": suite, "kinds": out, "metrics": s.metric_about, "prose": PROSE_ABOUT, "judged_by": s.judged_by}


async def _no_model(ep: Episode, actor: str, message: str) -> None:
    """The Turn the page plays a task with: it records the delivery and answers nothing, so
    every message the benchmark itself sends is on the record as the model would get it."""
    ep.deliver(actor, message)


def _leaves(value: Any) -> list[str]:
    """The texts in a payload field worth testing for: strings of three words or more."""
    return [s for s in strings(value) if len(s.split()) >= 3]


def _given(ep: Episode) -> str:
    """Everything a model actor of `ep` could read: its system prompt, its deliveries and every
    revision of the files the ACL lets it reach (a file the author edits mid-play was read
    before the edit too)."""
    models = model_actors(ep)
    readable = {p for p in ep.files if any(ep.readable(a, p) for a in models)}
    revisions = [e.data[k] for e in ep.events if e.kind == "file_write" and e.data["path"] in readable
                 for k in ("before", "after") if e.data.get(k)]
    return "\n".join([*(_system(ep).values()), *(e.data["message"] for e in ep.events if e.kind == "deliver"),
                      *(ep.files[p] for p in readable), *revisions])


def task_family(task: Task, runs: dict[str, Run]) -> dict[str, Any]:
    """A task played with no model: the episodes `setup` forks and the messages `play` delivers
    (the suite's own code, so this cannot drift from a run), which payload fields reach the
    model in each episode, and what loaded runs scored and asked of it."""
    suite = SUITES[task.suite]
    services = Services(llm=None, judges=None, search=None, refs=None, corpus=Corpus())  # type: ignore[arg-type]
    head = {"task_id": task.task_id, "suite": task.suite, "kind": task.kind, "split": task.split,
            "row": {k: v for k, v in row_meta(task).items() if k not in ("kind", "split")}}
    try:
        eps = suite.setup(task, services)
        asyncio.run(play(suite, eps, _no_model))
    except Exception as e:  # a row this build cannot set up: show why instead of failing the page
        return head | {"error": f"{type(e).__name__}: {e}"}
    by_id = {ep.ep_id: ep for ep in eps}
    twin_of = {ep.ep_id: ep.baseline_of for ep in eps if ep.baseline_of}
    arms = [ep for ep in eps if ep.ep_id not in twin_of]
    given = {ep.ep_id: _given(ep) for ep in eps}
    fields = []
    for name, value in task.payload.items():
        leaves = _leaves(value)
        if not leaves:
            continue
        seen = {ep.ep_id: sum(leaf in given[ep.ep_id] for leaf in leaves) / len(leaves) for ep in eps}
        fields.append({"field": name, "value": value, "reaches": seen})
    out = []
    for ep in eps:
        parent = twin_of.get(ep.ep_id)
        against = parent or (arms[0].ep_id if ep is not arms[0] else None)
        out.append({"ep_id": ep.ep_id, "condition": ep.condition, "twin_of": twin_of.get(ep.ep_id), "parent": parent,
                    "actors": ep.actors, "tools": ep.actor_tools, "system": _system(ep),
                    "shown": _shown(ep, by_id[against] if against else None),
                    "files": [{"path": p, "chars": len(t), "text": t,
                               "readable": sorted(a for a in model_actors(ep) if ep.readable(a, p))} for p, t in ep.files.items()],
                    "events": [{"idx": e.idx, "actor": e.actor, "kind": e.kind, "text": _event_text(e),
                                "seen_by": sorted(e.visible_to)} for e in ep.events]})
    played, kind_scored = _scored_in(task, runs), _kind_scored(task, runs)
    scored = ({ep["condition"]: ep["metrics"] for ep in played[0]["episodes"]} if played
              else kind_scored["metrics"] if kind_scored else {})
    return head | {"episodes": out, "fields": fields, "judged_by": suite.judged_by, "runs": played,
                   "kind_scored": kind_scored, "diagram": diagram(task.kind, out, suite.judged_by, scored)}


def _mm(text: str, limit: int = 70) -> str:
    """Text for inside a quoted Mermaid label."""
    text = text if len(text) <= limit else text[:limit - 1] + "…"
    return text.replace("&", "&amp;").replace('"', "#quot;").replace("<", "&lt;").replace(">", "&gt;")


def _steps(ep: dict[str, Any]) -> list[str]:
    """An episode's events as diagram steps: each delivery to a model, and the runs of events
    between deliveries folded into one step."""
    models = {a for a, e in ep["actors"].items() if e != "scripted"}
    out: list[str] = []
    run: list[dict[str, Any]] = []

    def flush() -> None:
        if run:
            who = ", ".join(dict.fromkeys(e["actor"] for e in run))
            kinds = ", ".join(dict.fromkeys(e["kind"] for e in run))
            out.append(f"{len(run)} event{'s' * (len(run) > 1)} ({kinds}) by {who}" if len(run) > 1
                       else f"{run[0]['actor']}: {run[0]['text']}")
            run.clear()
    for e in ep["events"]:
        if e["kind"] == "deliver":
            flush()
            first = e["text"].strip().splitlines()[0] if e["text"].strip() else ""
            out.append(f"to {e['actor']}{' (model)' if e['actor'] in models else ''}: {first}")
        else:
            run.append(e)
    flush()
    return out if len(out) <= 8 else [*out[:7], f"… {len(out) - 7} more steps"]


def difference(shown: dict[str, Any]) -> str:
    """One line for how an episode's prompt differs from the one it is compared with."""
    gone, new, files = shown["removed"], shown["added"], [f["path"] for f in shown["files"]]
    if len(gone) == 1 and len(new) == 1:
        text = f"{gone[0]} → {new[0]}"
    elif gone or new:
        text = ", ".join(x for x in (f"drops {len(gone)} line{'s' * (len(gone) > 1)}" if gone else "",
                                     f"adds {len(new)}" if new else "") if x)
    else:
        text = ""
    if files:
        text += f"{'; ' if text else ''}{', '.join(files)} differ{'s' * (len(files) == 1)}"
    return text or "no line of its prompt or files differs"


def diagram(kind: str, eps: list[dict[str, Any]], judged_by: dict[str, str], scored: dict[str, list[str]]) -> str:
    """Mermaid source for how an episode of the task runs, from the episodes the suite's own
    `setup` and `play` made: the arms setup forks, each one's steps, each twin's swap and what
    each arm is scored on (as a loaded run scored it)."""
    arms = [e for e in eps if not e["twin_of"]]
    lines = ["flowchart TD", f'  row["{_mm(kind)} row"]']
    for i, arm in enumerate(arms):
        steps = _steps(arm)
        lines.append(f'  subgraph a{i}["{_mm(arm["condition"])}"]')
        lines.append("    direction TB")
        for j, step in enumerate(steps):
            lines.append(f'    a{i}s{j}["{_mm(step)}"]')
        lines += [f"    a{i}s{j} --> a{i}s{j + 1}" for j in range(len(steps) - 1)]
        lines.append("  end")
        lines.append(f"  row -->|setup| a{i}")
        metrics = [m for m in scored.get(arm["condition"], []) if not is_prose(m) and m != "overlap_flagged"]
        if metrics:
            judged = [f"{m} ({judged_by[m]})" for m in metrics if m in judged_by]
            counted = [m for m in metrics if m not in judged_by]
            label = "<br/>".join(x for x in (f"judged: {_mm(', '.join(judged), 200)}" if judged else "",
                                             f"counted: {_mm(', '.join(counted), 200)}" if counted else "") if x)
            lines += [f'  sc{i}["{label}"]', f"  a{i} -->|scored| sc{i}"]
        for twin in (e for e in eps if e["twin_of"] == arm["ep_id"]):
            lines += [f'  t{i}["{_mm(twin["condition"])}"]', f'  a{i} -. "{_mm(difference(twin["shown"]), 90)}" .-> t{i}']
            if metrics and any(m.startswith("net_") or m.startswith("twin_") for m in metrics):
                lines.append(f"  t{i} -.->|baseline| sc{i}")
    return "\n".join(lines) + "\n"


def _kind_scored(task: Task, runs: dict[str, Run]) -> dict[str, Any] | None:
    """The metrics the first loaded run that played this task's kind scored, per condition: how
    a task of the kind is scored when no loaded run played this task."""
    for name, run in runs.items():
        if not run.info() or run.info()["suite"] != task.suite:
            continue
        scores = run.scores(run.judging(run.profile(None)))
        by_condition: dict[str, set[str]] = defaultdict(set)
        for ep in run.episodes().values():
            if _kind(ep) == task.kind:
                by_condition[ep.condition] |= set(_score_view(scores.get(ep.ep_id)).get("metrics", {}))
        if any(by_condition.values()):
            return {"run": name, "metrics": {c: sorted(m) for c, m in by_condition.items()}}
    return None


def _scored_in(task: Task, runs: dict[str, Run]) -> list[dict[str, Any]]:
    """Each loaded run that played the task: its episodes of it, the metrics they scored and
    the judge questions asked (the questions, not the answers)."""
    out = []
    for name, run in runs.items():
        if not run.info() or run.info()["suite"] != task.suite:
            continue
        mine = [ep for ep in run.episodes().values() if ep.task_id == task.task_id]
        if not mine:
            continue
        profile = run.profile(None)
        scores, judgments = run.scores(run.judging(profile)), run.judgments(run.judging(profile)) or {}
        eps = []
        for ep in mine:
            asked = {(j["metric"], j["question"], j.get("ep_id") != ep.ep_id): None for j in judgments.get(ep.ep_id, [])}
            eps.append({"ep_id": ep.ep_id, "condition": ep.condition,
                        "metrics": sorted(_score_view(scores.get(ep.ep_id)).get("metrics", {})),
                        "asked": [{"metric": m, "question": q, "of_twin": t} for m, q, t in asked]})
        out.append({"run": name, "endpoint": run.info()["endpoint"], "profile": profile, "episodes": eps})
    return out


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


def make_handler(runs: dict[str, Run], loopback: bool, worlds: dict[str, World], client: LLMClient, *,
                 lib: Library, discover: bool, train: list[Path], auto_train: Path) -> type[BaseHTTPRequestHandler]:
    tasks = Tasks()
    logs = Logs(lib.root)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            if loopback and host not in LOOPBACK:
                return self._send(403, b"this server answers only to a loopback host name", "text/plain")
            url = urlsplit(self.path)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            if not url.path.startswith("/api/"):
                return self._static(url.path)
            if url.path == "/api/suites":
                return self._json(sorted(SUITES))
            nonlocal worlds
            if "world" in q or url.path in ("/api/worlds", "/api/summary"):
                logs.refresh_batches()
                if discover:
                    worlds = discover_worlds(lib, worlds)
            if url.path == "/api/runs":
                return self._json([r.summary(logs) for r in runs.values() if loopback or not r.private()])
            if url.path in ("/api/worlds", "/api/summary"):
                entries = [w.diagnostics(logs) for w in worlds.values() if visible_world(w, loopback)]
                summaries = [row for row, _ in entries]
                if url.path == "/api/worlds":
                    return self._json(summaries)
                run_list = [r for r in runs.values() if loopback or not r.private()]
                errors = [e for _, items in entries for e in items]
                errors.extend(e for run in run_list for e in run.errors(logs))
                training_rows, training_errors = logs.training(train, auto_train, loopback)
                errors.extend(training_errors)
                errors.sort(key=lambda e: str(e["at"] or ""), reverse=True)
                return self._json({
                    "worlds": summaries, "runs": [r.summary(logs) for r in run_list],
                    "training": training_rows, "errors": errors,
                    "counts": {
                        "worlds_total": len(summaries),
                        **{f"worlds_{status}": sum(w["status"] == status for w in summaries)
                           for status in ("ok", "gate_fail", "error")},
                        "runs_total": len(run_list), "training_total": len(training_rows),
                        "errors_total": len(errors),
                    },
                })
            # A run may be written or replaced while the viewer is open.
            available_runs = {name: r for name, r in runs.items() if loopback or not r.private()}
            if "world" in q:
                world = worlds.get(q["world"])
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
                    turn = None
                    if "turn" in q and q["turn"] != "":
                        try:
                            turn = int(q["turn"])
                        except ValueError:
                            return self._send(400, b"bad turn", "text/plain")
                    rec = world_judge_record(world, q.get("ep", ""), q.get("actor", ""), turn, q.get("rubric"), q.get("judges"))
                    return self._json(rec) if rec else self._send(404, b"no such actor or rollout", "text/plain")
                return self._send(404, b"not found", "text/plain")
            if url.path == "/api/kinds":
                suite = q.get("suite", "")
                if suite not in SUITES:
                    return self._send(404, b"no such suite", "text/plain")
                return self._json(kinds(tasks, suite, available_runs))
            if url.path in ("/api/tasks", "/api/task"):
                suite = q.get("suite", "")
                if suite not in SUITES:
                    return self._send(404, b"no such suite", "text/plain")
                # Reading held-out test rows is a use of the test split: only on an explicit ask.
                splits = [s for s in SPLITS if s != "test" or q.get("test") == "held-out"]
                if url.path == "/api/tasks":
                    return self._json({"suites": sorted(SUITES), "tasks": task_list(tasks, suite, splits)})
                task = tasks.find(suite, q.get("id", ""))
                if task is None or task.split not in splits:
                    return self._send(404, b"no such task (test rows need the held-out switch)", "text/plain")
                return self._json(task_family(task, available_runs))
            if url.path == "/api/compare":
                return self._json(compare(available_runs, q.get("task", ""), json.loads(q.get("profiles", "{}"))))
            run = available_runs.get(q.get("run", ""))
            if run is None or not run.info():
                return self._send(404, b"no such run", "text/plain")
            if url.path == "/api/call":
                ep_id = q.get("ep", "")
                return self._call(q, lambda: read_run(
                    run.path, lambda store: store.load(ep_id) if store.is_played(ep_id) else None, None))
            # What is read: `judges` and `rubric` name a judging. With no `rubric` the profile's
            # first is read (the unnamed one, for suites 1a and 3), and a report lists the rest.
            profile = run.profile(q.get("judges"))
            name = run.judging(profile, q.get("rubric"))
            rubric, rubrics = split_judging(name)[1], run.rubrics(profile)
            read = {"profile": profile, "profiles": run.profiles(), "rubric": rubric, "rubrics": rubrics}
            if url.path == "/api/report":
                others = [{"rubric": r} | {k: run.report(profile, r)[k] for k in ("groups", "rollouts")}
                          for r in rubrics if r != rubric and "rubric" not in q]
                return self._json(run.report(profile, rubric) | read | {"others": others})
            if url.path == "/api/episodes":
                return self._json({"profile": profile, "rubric": rubric, "episodes": episode_list(run, name),
                                   "rollouts": episode_list(run, name, rollouts=True)})
            if url.path == "/api/episode":
                fam = episode_family(run, q.get("ep", ""), name, available_runs)
                return self._json(fam | read) if fam else self._send(404, b"no such episode", "text/plain")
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
            self._send(200, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _send(self, code: int, data: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            # Inline styles: the component library and Mermaid set them on elements.
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self' "
                             "'unsafe-inline'; font-src 'self'; img-src 'self' data:; connect-src 'self'; "
                             "base-uri 'none'; form-action 'none'")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: Any) -> None:
            pass

    return Handler


def load_runs(paths: list[Path], passed: set[str]) -> dict[str, Run]:
    """Run directories by name; a directory that is neither a run nor a guardrails result is
    skipped with a note, so `--run runs/*` works."""
    runs: dict[str, Run] = {}
    for path in paths:
        if not (path / RUN_FILE).exists() and not (path / "guardrails.json").exists():
            print(f"skipping {path}: no {RUN_FILE} or guardrails.json", file=sys.stderr)
            continue
        if path.name in runs:
            raise SystemExit(f"two runs are named {path.name}: {runs[path.name].path} and {path}")
        runs[path.name] = Run(path, passed)
    return runs


def cmd_view(args: argparse.Namespace) -> int:
    if not (DIST / "index.html").exists():
        raise SystemExit(f"the page is not built: {BUILD}")
    client = LLMClient(args.models)
    passed = set(client.config.get("gates", {}).get("passed", []))
    runs = load_runs([Path(p) for p in args.run], passed)
    lib = Library()
    discover = not args.world
    worlds = discover_worlds(lib, {}) if discover else {name: World(lib, name) for name in args.world}
    loopback = args.host in LOOPBACK
    if not loopback:
        private = [r.name for r in runs.values() if r.private()]
        if not discover:
            private += [w.name for w in worlds.values() if not visible_world(w, loopback)]
        if private:
            raise SystemExit(f"{', '.join(private)} cannot be verified free of local_dev text: serve on loopback only")
    shown_worlds = {n: w for n, w in worlds.items() if visible_world(w, loopback)}
    roots = [lib.root / "training", *(Path(p) for p in args.train)]
    server = HTTPServer((args.host, args.port), make_handler(
        runs, loopback, worlds, client, lib=lib, discover=discover, train=roots, auto_train=Path("runs")))
    shown = "localhost" if loopback else args.host
    what = [f"{len(n)} {word}{'s' * (len(n) != 1)}" for n, word in ((runs, "run"), (shown_worlds, "world")) if n]
    print(f"viewing {' and '.join(what) or '0 runs'} at http://{shown}:{server.server_address[1]}/", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
