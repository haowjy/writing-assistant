"""Per-actor MCP workspace. Paths hidden by the ACL look missing."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Annotated

import regex
from fastmcp import FastMCP
from fastmcp.exceptions import NotFoundError, ToolError, ValidationError
from fastmcp.server.middleware import Middleware
from pydantic import Field, StrictStr

from writing_assistant.episode.model import Episode, norm_path

ToolFactory = Callable[[Episode, str], tuple[Callable, ...]]
Nonempty = Annotated[StrictStr, Field(min_length=1)]
PathArg = Annotated[StrictStr, Field(min_length=1, description="Relative workspace path, separated by '/'; cannot leave the workspace.")]
WORKSPACE_TOOLS = ("read", "write", "edit", "grep", "list_files")
GREP_LIMIT = 50
GREP_SECONDS = 2.0


class _ToolEvents(Middleware):
    def __init__(self, ep: Episode, actor: str) -> None:
        self.ep, self.actor = ep, actor

    async def on_call_tool(self, context, call_next):
        call = context.message
        try:
            result = await call_next(context)
        except (NotFoundError, ToolError, ValidationError) as exc:
            self._log(call, {"ok": False, "error": str(exc)})
            raise
        self._log(call, result.structured_content)
        return result

    def _log(self, call, result: dict) -> None:
        self.ep.log(self.actor, "tool", {
            "name": call.name, "args": call.arguments or {}, "result": result,
        }, {self.actor: "full"})


def tool_server(ep: Episode, actor: str, extra: ToolFactory | None = None) -> FastMCP:
    server = FastMCP("episode", middleware=[_ToolEvents(ep, actor)])
    allowed = set(ep.actor_tools.get(actor, ()))
    for fn in (*_workspace(ep, actor), *(extra(ep, actor) if extra else ())):
        if fn.__name__ in allowed:
            server.tool(fn)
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


def _workspace(ep: Episode, actor: str) -> tuple[Callable, ...]:
    def mark_read(path: str, rev: int) -> None:
        ep.state.setdefault("file_reads", {}).setdefault(actor, {})[path] = rev

    def require_read(path: str) -> dict | None:
        seen = ep.state.get("file_reads", {}).get(actor, {}).get(path)
        if seen is None:
            return _err(f"read {path} before writing it")
        if seen != ep.file_revs[path]:
            return _err(f"{path} changed since you last read it; read it again")
        return None

    def read(path: PathArg) -> dict:
        """Read a workspace file. Returns its text."""
        path, error = _reachable(ep, actor, path)
        if error:
            return error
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


    def edit(path: PathArg, old: Nonempty, new: str) -> dict:
        """Replace old with new in an existing file. Read the file first unless you wrote
        or edited its current contents. The old text must occur exactly once."""
        path, error = _reachable(ep, actor, path)
        if error:
            return error
        if error := require_read(path):
            return error
        text = ep.files[path]
        n = text.count(old)
        if n != 1:
            return _err(f"'old' occurs {n} times in {path}; it must occur exactly once")
        mark_read(path, ep.write_file(actor, path, text.replace(old, new, 1)))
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


    def list_files(prefix: str = "") -> dict:
        """List paths starting with prefix, with length in characters."""
        files = [
            {"path": p, "chars": len(ep.files[p])}
            for p in sorted(ep.files)
            if p.startswith(prefix) and ep.readable(actor, p)
        ]
        return {"ok": True, "files": files}

    return read, write, edit, grep, list_files
