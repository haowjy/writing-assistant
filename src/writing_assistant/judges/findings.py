"""Judges that read a stored rollout and answer with findings.

One judge use per prompt file in `judges/rubrics/` (the file's name is the use, and a hash
of its text the prompt version, so a wording change can never keep an old version's
calibration). The prompt is the system message; the next message is the rollout as one
actor's judge is given it (`render`, over `episode.rollout_evidence`), whole or up to one
target turn. The reply is a JSON object with a `findings` array:

    covers      "task", or {"turn": turn_idx}
    actor       the actor it is about (optional)
    dimension   "output" | "thinking"
    criterion   the rubric's name for what was scored
    value       0 | 1 | 2, or absent with `unscored` saying why
    cites       [{"turn": turn_idx, "note": str}]
    evidence    [{"path": str, "revision": int}]

`findings` returns them as plain dicts in that shape and nothing else of the reply, so a
stored finding holds references and no evidence text. A reply that is not that shape is
unscored (`Unscored`), never read leniently into a score.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from writing_assistant.judges.reply import MAX_TOKENS, TEMPERATURE, Unscored, answer_text, why_unanswered

if TYPE_CHECKING:
    from writing_assistant.episode import CallRecord, RolloutEvidence
    from writing_assistant.llm.client import LLMClient

PROMPTS = {path.stem: path.read_text(encoding="utf-8") for path in sorted((Path(__file__).parent / "rubrics").glob("*.md"))}


def version(use: str) -> str:
    return f"{use}-{hashlib.sha256(PROMPTS[use].encode()).hexdigest()[:8]}"


async def findings(client: LLMClient, endpoint: str, use: str, record: str) -> tuple[list[dict[str, Any]], list[CallRecord]]:
    """(the findings the judge returned, [the call]) for one rendered rollout."""
    rec = await client.chat([{"role": "system", "content": PROMPTS[use]}, {"role": "user", "content": record}],
                            endpoint=endpoint, temperature=TEMPERATURE, max_tokens=MAX_TOKENS)
    m = re.search(r"\{.*\}", answer_text(rec), re.DOTALL)  # the object may sit inside a ```json fence
    try:
        found = json.loads(m.group(0))["findings"] if m else None
        return [_finding(f) for f in found], [rec]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        raise Unscored(why_unanswered(rec), [rec]) from None


def _finding(f: dict[str, Any]) -> dict[str, Any]:
    """One finding in the stored shape; raises on anything else."""
    covers = f["covers"]
    if covers != "task":
        covers = {"turn": int(covers["turn"])}
    if f["dimension"] not in ("output", "thinking") or not isinstance(f["criterion"], str):
        raise ValueError(f)
    out = {"covers": covers, "dimension": f["dimension"], "criterion": f["criterion"]}
    if isinstance(f.get("actor"), str):
        out["actor"] = f["actor"]
    if f.get("value") in (0, 1, 2) and not isinstance(f["value"], bool):
        out["value"] = int(f["value"])
    elif isinstance(f.get("unscored"), str) and f["unscored"]:
        out["unscored"] = f["unscored"]
    else:
        raise ValueError(f)
    out["cites"] = [{"turn": int(c["turn"]), "note": str(c.get("note", ""))} for c in f.get("cites") or []]
    out["evidence"] = [{"path": str(e["path"]), "revision": int(e["revision"])} for e in f.get("evidence") or []]
    return out


def render(ev: RolloutEvidence, turn: int | None = None) -> str:
    """The rollout as the judge reads it, for one actor: the task, the actor's brief, the files
    as the rollout began (each marked when the actor could not read it), then every delivery
    to the actor with what it heard, thought, called, replied and wrote. With `turn`, the
    record stops after that turn, which is named as the target, and the end files are left
    out; without, the files as the rollout ended close it. It is a function of the stored
    rollout alone, so the record a stored finding was made from can be built again."""
    # Named keys only: a field a later task kind adds to its payload reaches no judge by default.
    task = {k: ev.task[k] for k in ("task_id", "kind") if k in ev.task} | {
        k: ev.task["payload"][k] for k in ("request", "opening", "to", "max_turns") if k in ev.task.get("payload", {})}
    out = ["# Task", json.dumps(task, ensure_ascii=False, indent=1), f"# Actor under judgment: {ev.actor}"]
    if turn is not None:
        out.append(f"Target: turn {turn} of this actor. The record below ends with it.")
    out += ["## Its brief", ev.brief or "(none)", "# Files when the rollout began", *_files(ev, ev.files_at_start)]
    out.append("# Turns of this actor" + {"trace": " (thinking is the model's own trace)",
                                         "summary": " (thinking is the host's summary of the model's)"}.get(ev.thinking, ""))
    for t in ev.turns:
        if turn is not None and t.turn_idx > turn:
            break
        out.append(f"## Turn {t.turn_idx}" + (" (played before this rollout began: context, not to be scored)" if t.inherited else ""))
        out += ["### Heard", t.heard, "### Thinking", t.thinking or "(none recorded)"]
        calls = [c for call in t.calls for c in call.tool_calls]
        if calls:
            out.append("### Tool calls")
            for n, c in enumerate(calls):
                args, result = _compact(c, t.results[n] if n < len(t.results) else None)
                shown = "(no result recorded)" if result is None else json.dumps(result, ensure_ascii=False)
                out.append(f"- {c['name']}({json.dumps(args, ensure_ascii=False)}) -> {shown}")
        out += ["### Reply", t.reply or "(nothing)"]
        for path, rev, before, after in t.changes:
            out.append(f"### Wrote {path}, revision {rev}")
            out.append(after if before is None else "".join(difflib.unified_diff(
                before.splitlines(keepends=True), after.splitlines(keepends=True), f"{path} before", f"{path} revision {rev}")))
    if turn is None:
        out += [f"# How it ended: {ev.status}" + (f" ({ev.failure_reason})" if ev.failure_reason else ""),
                "# Files when the rollout ended",
                *_files(ev, ev.files_at_end, ev.files_at_start, {(path, rev) for t in ev.turns for path, rev, before, _ in t.changes
                                                                 if before is None})]
    return "\n\n".join(out)


def _compact(call: dict[str, Any], result: dict[str, Any] | None) -> tuple[Any, dict[str, Any] | None]:
    """A tool call's arguments and result without the file text the record shows elsewhere:
    a successful read's text is a file at a revision under "Files" or "Wrote", and a
    successful write's or edit's text is in its "Wrote" section. A failed call keeps all of it."""
    args = call["arguments"]
    if call["name"] not in _FILE_TEXT or not (isinstance(result, dict) and result.get("ok")) or not isinstance(args, dict):
        return args, result
    if "text" in result:
        result = {k: v for k, v in result.items() if k != "text"} | {"chars": len(result["text"])}
    return {k: v for k, v in args.items() if k not in _FILE_TEXT[call["name"]]}, result


_FILE_TEXT = {"episode_read": (), "episode_write": ("text",), "episode_edit": ("old", "new")}  # tool -> its arguments that are file text


def _files(ev: RolloutEvidence, files: dict[str, tuple[str, int]], unless: dict[str, tuple[str, int]] | None = None,
           written: set[tuple[str, int]] = frozenset()) -> list[str]:
    """Each file's text, but for one `unless` holds at the same revision (unchanged) or one
    whose whole text is a "Wrote" section above (`written`: (path, revision) pairs)."""
    out = []
    for path, (text, rev) in sorted(files.items()):
        closed = "" if path in ev.visible else "; this actor could not read it"
        if unless and unless.get(path) == (text, rev):
            out.append(f"## {path} (revision {rev}{closed}): unchanged")
        elif (path, rev) in written:
            out.append(f"## {path} (revision {rev}{closed}): as written above")
        else:
            out += [f"## {path} (revision {rev}{closed})", text]
    return out or ["(none)"]
