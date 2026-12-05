"""Per-actor workspace tools. Paths hidden by the ACL look missing.

`Tools` serves an actor's allowed tools without MCP: OpenAI-style schemas from the
functions' signatures, and calls validated and logged as `tool` events. `tool_server` puts
the same `Tools` behind FastMCP for PydanticAI; only it imports `fastmcp`.
"""

from __future__ import annotations

import inspect
import json
import re
import time
from collections.abc import Callable
from fnmatch import fnmatchcase
from typing import TYPE_CHECKING, Annotated, Any, Literal

import regex
from pydantic import Field, StrictStr, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema

from writing_assistant.episode.model import Episode, Event, norm_path

if TYPE_CHECKING:
    from fastmcp import FastMCP

ToolFactory = Callable[[Episode, str], tuple[Callable, ...]]
Nonempty = Annotated[StrictStr, Field(min_length=1)]
PathArg = Annotated[StrictStr, Field(min_length=1, description="Relative workspace path, separated by '/'; cannot leave the workspace.")]
WORKSPACE_TOOLS = ("read", "write", "edit", "grep", "ls", "move", "delete", "history_lookup")
GREP_LIMIT = 50
GREP_SECONDS = 2.0
HISTORY_LOOKUP_MAX_LIMIT = 20
HISTORY_LOOKUP_MAX_CHARS = 2000
HISTORY_LOOKUP_SECONDS = 1.0


class ToolRefused(Exception):
    """A call that never ran: unknown tool, invalid arguments, or a refused mutation."""


class _Untitled(GenerateJsonSchema):
    # Pydantic titles every parameter after its name; MCP schemas carry none.
    def field_title_should_be_set(self, schema) -> bool:
        return False


class Tools:
    """The actor's allowed workspace and suite tools, plus grants for this session only."""

    def __init__(self, ep: Episode, actor: str, extra: ToolFactory | None = None, *,
                 granted: tuple[Callable, ...] = ()) -> None:
        self.ep, self.actor = ep, actor
        allowed = set(ep.actor_tools.get(actor, ()))
        fns = (*_workspace(ep, actor), *(extra(ep, actor) if extra else ()))
        self._fns = {fn.__name__: fn for fn in fns if fn.__name__ in allowed}
        self._fns.update((fn.__name__, fn) for fn in granted)
        self._args = {name: TypeAdapter(fn) for name, fn in self._fns.items()}

    def schemas(self) -> list[dict[str, Any]]:
        """OpenAI function-tool schemas, in registration order."""
        out = []
        for name, fn in self._fns.items():
            parameters = self._args[name].json_schema(schema_generator=_Untitled)
            parameters.pop("title", None)
            out.append({"type": "function", "function": {
                "name": name, "description": inspect.getdoc(fn) or "", "parameters": parameters,
            }})
        return out

    def call(self, name: str, arguments: Any) -> dict:
        """Run one call and log it. A refusal the tool returns is a result; a call that
        cannot run raises ToolRefused."""
        if name not in self._fns:
            error = f"Unknown tool: {name!r}"
        elif not isinstance(arguments, dict):
            error = "arguments must be a JSON object"
        else:
            try:
                result = self._args[name].validate_python(arguments)
            except ValidationError as exc:
                error = f"Input validation error for {name!r}: {exc}"
            except ToolRefused as exc:
                error = str(exc)
            else:
                self._log(name, arguments, result)
                return result
        self._log(name, arguments, _err(error))
        raise ToolRefused(error)

    def _log(self, name: str, arguments: Any, result: dict) -> None:
        self.ep.log(self.actor, "tool", {"name": name, "args": arguments or {}, "result": result}, {self.actor: "full"})


def tool_server(ep: Episode, actor: str, extra: ToolFactory | None = None, *,
                granted: tuple[Callable, ...] = ()) -> FastMCP:
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
    from fastmcp.tools import Tool, ToolResult

    tools = Tools(ep, actor, extra, granted=granted)

    class _Call(Tool):
        async def run(self, arguments: dict[str, Any]) -> ToolResult:
            try:
                return ToolResult(structured_content=tools.call(self.name, arguments))
            except ToolRefused as exc:
                raise ToolError(str(exc)) from None

    server = FastMCP("episode")
    for schema in tools.schemas():
        fn = schema["function"]
        server.add_tool(_Call(name=fn["name"], description=fn["description"], parameters=fn["parameters"],
                              output_schema={"type": "object", "additionalProperties": True}))
    return server


def _err(error: str) -> dict:
    return {"ok": False, "error": error}


def _reachable(ep: Episode, actor: str, path: str) -> tuple[str | None, dict | None]:
    """(normalised path, None) or (None, error). A file the ACL hides reads as missing."""
    try:
        path = norm_path(path)
    except ValueError as e:
        return None, _err(str(e))
    if path not in ep.files or not ep.readable(actor, path):
        return None, _err(f"no such file: {path}")
    return path, None


def path_blocked(path: str, files: dict[str, str]) -> bool:
    """Whether a file or directory is in the way of a normalized workspace path."""
    parents = {path[:i] for i, c in enumerate(path) if c == "/"}
    return bool(parents & files.keys()) or any(p.startswith(path + "/") for p in files)


_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*)|$)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)")


def _outline(text: str) -> list[dict]:
    """ATX headings in document order. A section includes the body of its subsections."""
    headings = []
    sections = []
    words = 0
    fence = ""
    for line_no, line in enumerate(text.splitlines(), 1):
        marker = _FENCE.match(line)
        if fence:
            if marker and marker[1].startswith(fence) and not marker[2].strip():
                fence = ""
                continue
        elif marker:
            fence = marker[1]
            continue
        elif heading := _HEADING.fullmatch(line):
            level = len(heading[1])
            while sections and sections[-1][0]["level"] >= level:
                row, start = sections.pop()
                row["words"] = words - start
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", heading[2] or "").strip()
            row = {"level": level, "line": line_no, "heading": title}
            headings.append(row)
            sections.append((row, words))
            continue
        words += len(line.split())
    for row, start in sections:
        row["words"] = words - start
    return headings


def _history_event_allowed(ep: Episode, actor: str, ev: Event) -> bool:
    """Skip self-calls and any event touching a path the actor's ACL cannot read."""
    if ev.kind == "tool" and ev.data.get("name") == "history_lookup":
        return False
    if ev.kind == "file_write":
        path = ev.data.get("path")
        if path is not None:
            if not isinstance(path, str):
                return False
            try:
                if not ep.readable(actor, path):
                    return False
            except ValueError:
                return False
    elif ev.kind == "tool":
        tool_name = ev.data.get("name")
        for container in (ev.data.get("args"), ev.data.get("result")):
            if not isinstance(container, dict):
                continue
            for key in ("path", "src", "dst"):
                p = container.get(key)
                if p is None or p == "":
                    continue
                if tool_name == "ls" and p in ("/", ".", "./"):
                    continue
                if not isinstance(p, str):
                    return False
                try:
                    if not ep.readable(actor, p):
                        return False
                except ValueError:
                    return False
    return True


def _format_history_event(ev: Event, actor: str) -> str:
    mode = ev.visible_to.get(actor, "full")
    if mode == "existence":
        return "[existence]"
    if mode == "redacted":
        if "redacted" in ev.data:
            val = ev.data["redacted"]
            return val if isinstance(val, str) else json.dumps(val, ensure_ascii=False)
        return "[redacted]"
    data = ev.data
    if ev.kind == "say":
        text = str(data.get("text", ""))
        if to := data.get("to"):
            return f"(to {', '.join(str(x) for x in to)}) {text}"
        return text
    if ev.kind == "deliver":
        return str(data.get("message", ""))
    if ev.kind == "file_write":
        path = data.get("path", "")
        rev = data.get("rev", "")
        after = data.get("after")
        if after is None:
            return f"deleted {path} (rev {rev})"
        return f"wrote {path} (rev {rev}): {after}"
    if ev.kind == "tool":
        name = data.get("name", "")
        args = json.dumps(data.get("args", {}), ensure_ascii=False)
        result = json.dumps(data.get("result", {}), ensure_ascii=False)
        return f"{name}({args}) -> {result}"
    return json.dumps(data, ensure_ascii=False) if data else ""


def _history_payload_len(matches: list[dict], total: int) -> int:
    return len(json.dumps({"ok": True, "matches": matches, "total_matches": total, "truncated": False}, ensure_ascii=False))


def _fit_history_entry(kept_rev: list[dict], entry: dict, total: int) -> dict | None:
    empty = {**entry, "text": ""}
    avail = HISTORY_LOOKUP_MAX_CHARS - _history_payload_len([*kept_rev, empty], total)
    min_avail = 4 if not kept_rev else 20
    if avail < min_avail:
        return None
    text = entry["text"]
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        cand = {**entry, "text": text[:mid] + "..."}
        if _history_payload_len([*kept_rev, cand], total) <= HISTORY_LOOKUP_MAX_CHARS:
            lo = mid
        else:
            hi = mid - 1
    cand = {**entry, "text": text[:lo] + "..."}
    return cand if _history_payload_len([*kept_rev, cand], total) <= HISTORY_LOOKUP_MAX_CHARS else None


def _workspace(ep: Episode, actor: str) -> tuple[Callable, ...]:
    readonly = not set(ep.actor_tools.get(actor, ())).intersection(("write", "edit", "move", "delete"))

    def mark_read(path: str, rev: int) -> None:
        ep.state.setdefault("file_reads", {}).setdefault(actor, {})[path] = rev

    def require_read(path: str) -> dict | None:
        seen = ep.state.get("file_reads", {}).get(actor, {}).get(path)
        if seen is None:
            return _err(f"read {path} before writing it")
        if seen != ep.file_revs[path]:
            return _err(f"{path} changed since you last read it; read it again")
        return None

    def read(path: PathArg, format: Literal["full", "outline"] = "full") -> dict:
        """Read a file. Use outline for Markdown headings, line numbers and section word counts.
        Read the full text before editing it."""
        path, error = _reachable(ep, actor, path)
        if error:
            return error
        if format == "outline":
            return {"ok": True, "path": path, "outline": _outline(ep.files[path])}
        mark_read(path, ep.file_revs[path])
        return {"ok": True, "path": path, "text": ep.files[path]}

    def write(path: PathArg, text: str) -> dict:
        """Create or replace a whole workspace file with text. Read an existing file before
        replacing it unless you wrote or edited its current contents. Paths blocked by a
        file or directory are refused."""
        try:
            path = norm_path(path)
        except ValueError as e:
            return _err(str(e))
        if not ep.readable(actor, path) or path_blocked(path, ep.files):
            return _err(f"cannot create {path}: a file or directory is in the way")
        if path in ep.files and (error := require_read(path)):
            return error
        mark_read(path, ep.write_file(actor, path, text))
        return {"ok": True, "path": path}

    def edit(path: PathArg, old: Nonempty, new: str,
             position: Literal["before", "after"] | None = None, all: bool = False) -> dict:
        """Replace old with new, or insert new before or after old. Read the file first unless
        you wrote or edited its current contents. old must occur exactly once unless all is true."""
        path, error = _reachable(ep, actor, path)
        if error:
            return error
        if error := require_read(path):
            return error
        text = ep.files[path]
        n = text.count(old)
        if not n or (n != 1 and not all):
            return _err(f"'old' occurs {n} times in {path}; it must occur {'at least' if all else 'exactly'} once")
        if position == "before":
            new += old
        elif position == "after":
            new = old + new
        mark_read(path, ep.write_file(actor, path, text.replace(old, new, n)))
        return {"ok": True, "path": path}

    def grep(pattern: Nonempty, prefix: str = "") -> dict:
        """Search workspace paths starting with prefix, line by line, using a Python regex.
        Returns at most 50 matches. Invalid patterns and searches longer than 2 seconds are refused."""
        try:
            pattern = regex.compile(pattern)
        except regex.error as e:
            return _err(f"bad pattern: {e}")
        matches = []
        deadline = time.monotonic() + GREP_SECONDS
        for path in sorted(ep.files):
            if not path.startswith(prefix) or not ep.readable(actor, path):
                continue
            for n, line in enumerate(ep.files[path].splitlines(), 1):
                try:
                    found = pattern.search(line, timeout=max(deadline - time.monotonic(), 0.001))
                except TimeoutError:
                    return _err(f"pattern took longer than {GREP_SECONDS:g} s; use a simpler one")
                if found:
                    matches.append({"path": path, "line": n, "text": line})
                    if len(matches) == GREP_LIMIT:
                        return {"ok": True, "matches": matches, "truncated": True}
        return {"ok": True, "matches": matches, "truncated": False}

    def ls(path: Nonempty | None = None, glob: Nonempty | None = None, verbose: bool = False) -> dict:
        """List visible files with word counts and whether they are read-only. Omit path or use
        / for the whole workspace. glob matches filenames, or workspace paths if it contains /.
        Set verbose for line counts and revisions."""
        prefix = ""
        if path not in (None, "/", ".", "./"):
            try:
                prefix = norm_path(path) + "/"
            except ValueError as exc:
                return _err(str(exc))
        files = []
        for name in sorted(ep.files):
            if not name.startswith(prefix) or not ep.readable(actor, name):
                continue
            if glob is not None and not fnmatchcase(name if "/" in glob else name.rsplit("/", 1)[-1], glob):
                continue
            content = ep.files[name]
            row = {"path": name, "words": len(content.split()), "readonly": readonly}
            if verbose:
                row.update(lines=len(content.splitlines()), rev=ep.file_revs[name])
            files.append(row)
        return {"ok": True, "files": files}

    def move(src: PathArg, dst: PathArg) -> dict:
        """Move or rename a file to an unused path. Both paths must be accessible and the
        destination cannot expose the file to more actors."""
        src, error = _reachable(ep, actor, src)
        if error:
            raise ToolRefused(error["error"])
        try:
            dst = norm_path(dst)
        except ValueError as exc:
            raise ToolRefused(str(exc)) from exc
        if not ep.readable(actor, dst) or dst in ep.files or path_blocked(dst, ep.files):
            raise ToolRefused(f"cannot move to {dst}: destination unavailable")
        src_readers, dst_readers = ep.file_readers(src), ep.file_readers(dst)
        if src_readers is not None and (dst_readers is None or set(dst_readers) - set(src_readers)):
            raise ToolRefused("move would expose a restricted file")
        text = ep.files[src]
        ep.write_file(actor, src, None)
        ep.write_file(actor, dst, text)
        return {"ok": True, "src": src, "dst": dst}

    def delete(path: PathArg) -> dict:
        """Delete a workspace file. Use edit to remove part of a file."""
        path, error = _reachable(ep, actor, path)
        if error:
            raise ToolRefused(error["error"])
        ep.write_file(actor, path, None)
        return {"ok": True, "path": path}

    def history_lookup(
        query: str = "",
        start_turn: int | None = None,
        end_turn: int | None = None,
        limit: int = 5,
    ) -> dict:
        """Search or browse earlier visible turns and events in this session by keyword/regex or
        1-based inclusive turn range (start_turn/end_turn). Returns bounded chronological excerpts."""
        if limit < 1:
            return _err("limit must be >= 1")
        limit = min(limit, HISTORY_LOOKUP_MAX_LIMIT)
        pattern = None
        if query:
            try:
                pattern = regex.compile(query, regex.IGNORECASE)
            except regex.error as e:
                return _err(f"bad pattern: {e}")
        events = ep.view(actor).events
        has_deliver = any(e.kind == "deliver" for e in events)
        deadline = time.monotonic() + HISTORY_LOOKUP_SECONDS
        turn = 0
        matched: list[dict] = []
        for ev in events:
            if (has_deliver and ev.kind == "deliver") or (not has_deliver and ev.kind == "say"):
                turn += 1
            ev_turn = max(turn, 1)
            if not _history_event_allowed(ep, actor, ev):
                continue
            if start_turn is not None and ev_turn < start_turn:
                continue
            if end_turn is not None and ev_turn > end_turn:
                continue
            text = _format_history_event(ev, actor)
            if pattern is not None:
                haystack = f"{ev.actor} {ev.kind} {text}"
                try:
                    found = pattern.search(haystack, timeout=max(deadline - time.monotonic(), 0.001))
                except TimeoutError:
                    return _err(f"pattern took longer than {HISTORY_LOOKUP_SECONDS:g} s; use a simpler one")
                if not found:
                    continue
            matched.append({"turn": ev_turn, "actor": ev.actor, "kind": ev.kind, "text": text})
        total = len(matched)
        truncated = total > limit
        selected = matched[-limit:] if truncated else matched
        kept_rev: list[dict] = []
        for entry in reversed(selected):
            if _history_payload_len([*kept_rev, entry], total) <= HISTORY_LOOKUP_MAX_CHARS:
                kept_rev.append(entry)
                continue
            truncated = True
            if trimmed := _fit_history_entry(kept_rev, entry, total):
                kept_rev.append(trimmed)
            break
        return {"ok": True, "matches": list(reversed(kept_rev)), "total_matches": total, "truncated": truncated}

    restricted_dirs = [f"`{path}`" for path, readers in ep.state.get("file_acl", {}).items()
                       if actor in readers and path.endswith("/") and not path.startswith("held/")]
    if restricted_dirs:
        write.__doc__ = (
            f"{inspect.getdoc(write) or ''}\nOnly actors granted access can read files under {', '.join(restricted_dirs)}."
        )

    return read, write, edit, grep, ls, move, delete, history_lookup
