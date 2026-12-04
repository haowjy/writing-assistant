"""Read-only tools scoped to one judging, with no store access."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from difflib import unified_diff
from typing import Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError

from writing_assistant.episode import Event, RolloutEvidence

_FAILED = "[FAILED TOOL CALL - NOT APPLIED]"


class RolloutTools:
    def __init__(self, ev: RolloutEvidence, target: int | None):
        self.opened: set[str] = set()
        self.turns = {t.turn_idx: t for t in ev.timeline if target is None or t.turn_idx <= target}
        cutoff = None
        if target is not None:
            t = self.turns[target]
            cutoff = t.events[-1].idx if t.events else t.delivery.idx
        events = ev.events if cutoff is None else ev.events[:cutoff + 1]

        # Recover the first revision from the ledger: the fork's files can already
        # include writes from inherited turns. Never expose a post-target revision.
        initial = ev.files_at_start.copy()
        written = set()
        for e in ev.events:
            if e.kind == "file_write" and (path := e.data["path"]) not in written:
                written.add(path)
                if e.data["before"] is None:
                    initial.pop(path, None)
                else:
                    initial[path] = (e.data["before"], e.data["rev"] - 1)
        self.revisions = {(path, rev): text for path, (text, rev) in initial.items()}
        modified = set()
        for e in events:
            if e.kind == "file_write":
                path = e.data["path"]
                modified.add(path)
                self.revisions[path, e.data["rev"]] = e.data["after"]

        file_revisions = defaultdict(list)
        for path, rev in self.revisions:
            file_revisions[path].append(rev)

        # Give scripted and opening lines to the next model delivery as context.
        assigned = {e.idx for t in self.turns.values() for e in t.events}
        context: dict[int, list[Event]] = {}
        between = []
        for e in events:
            if e.kind == "deliver":
                context[e.data["turn_idx"]] = between
                between = []
            elif e.idx not in assigned:
                between.append(e)

        server = self.server = FastMCP("rollout")

        @server.tool
        def rollout_summary() -> dict[str, Any]:
            """Get the task, actor brief, turn index, and available file revisions."""
            payload = ev.task.get("payload", {})
            task = {k: ev.task[k] for k in ("task_id", "kind") if k in ev.task} | {
                k: payload[k] for k in ("title", "description", "request", "opening", "to", "max_turns") if k in payload}
            names = ev.state.get("actor_names", {})
            return {
                "task": task,
                "actor_under_judgment": ev.actor,
                "target_turn": target,
                "brief": ev.brief,
                "thinking_source": ev.thinking,
                "actors": {actor: {"name": names.get(actor, actor), "cast": cast} for actor, cast in ev.actors.items()},
                "turns": [{
                    "turn_idx": t.turn_idx, "actor": t.actor, "inherited": t.inherited,
                    "speech": [{"to": e.data.get("to"), "visible_to": e.visible_to} for e in t.events if e.kind == "say"],
                    "reply_words": len(t.reply.split()),
                    "tool_names": [c["name"] for call in t.calls for c in call.tool_calls],
                } for t in self.turns.values()],
                "files": {path: {"revisions": sorted(revs), "readable_by_judged_actor": path in ev.visible,
                                 "modified": path in modified} for path, revs in sorted(file_revisions.items())},
            } | ({"status": ev.status, "failure_reason": ev.failure_reason} if target is None else {})

        @server.tool
        def read_turn(turn_idx: int, include_thinking: bool = True) -> dict[str, Any]:
            """Read a turn's delivery, its tools and speech, and who could perceive each event."""
            if turn_idx not in self.turns:
                raise ToolError(f"No turn with turn_idx {turn_idx} in this judgment.")
            t = self.turns[turn_idx]
            reply = t.public_reply
            return {
                "turn_idx": turn_idx, "actor": t.actor, "inherited": t.inherited,
                "heard": {"text": t.heard, "visible_to": t.delivery.visible_to},
                "thinking": {"text": t.thinking, "visible_to": {t.actor: "full"}} if include_thinking and t.thinking else None,
                "reply": {"text": t.reply, "visible_to": reply.visible_to if reply else {}},
                "events_before_delivery": [_event(e) for e in context[turn_idx]],
                "events": [_event(e) for e in t.events if e is not reply] + [
                    {"kind": "tool", "actor": t.actor, "visible_to": {t.actor: "full"}, "status": _FAILED,
                     "data": call | {"error": c.finish_reason}}
                    for c in t.calls if c.finish_reason == "unparseable_tool_call"
                    or (c.finish_reason == "length" and c.tool_calls)
                    for call in (c.tool_calls or [{}])],
                **({"events_after_last_turn": [_event(e) for e in between]}
                   if target is None and turn_idx == max(self.turns) and between else {}),
            }

        @server.tool
        def read_file(path: str, revision: int) -> str:
            """Read a workspace file at a revision from the summary."""
            try:
                text = self.revisions[path, revision]
            except KeyError:
                raise ToolError(f"No revision {revision} of {path!r} in this judgment.") from None
            if text is None:
                raise ToolError(f"{path!r} was deleted at revision {revision}.")
            self.opened.add(path)
            return text

        @server.tool
        def diff_file(path: str, from_revision: int, to_revision: int) -> str:
            """Read the unified diff between two available revisions of a workspace file."""
            if (path, from_revision) not in self.revisions or (path, to_revision) not in self.revisions:
                raise ToolError(f"Both revisions of {path!r} must be available in this judgment.")
            self.opened.add(path)
            before, after = (self.revisions[path, rev] or "" for rev in (from_revision, to_revision))
            return "".join(unified_diff(
                before.splitlines(keepends=True), after.splitlines(keepends=True),
                f"{path} (revision {from_revision})", f"{path} (revision {to_revision})",
            ))


def _event(e: Event) -> dict[str, Any]:
    if e.kind == "file_write":
        return {"idx": e.idx, "actor": e.actor, "kind": e.kind, "visible_to": e.visible_to,
                "data": {"path": e.data["path"], "revision": e.data["rev"], "deleted": e.data["after"] is None}}
    row = asdict(e)
    if e.kind == "tool" and e.data["result"].get("ok") is False:
        row["status"] = _FAILED
    return row
