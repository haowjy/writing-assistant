"""Per-actor workspace tools. Paths hidden by the ACL look missing.

`Tools` serves an actor's allowed tools without MCP: OpenAI-style schemas from the
functions' signatures, and calls validated and logged as `tool` events. `tool_server` puts
the same `Tools` behind FastMCP for PydanticAI; only it imports `fastmcp`.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Annotated, Any

import regex
from pydantic import Field, StrictStr, TypeAdapter, ValidationError
from pydantic.json_schema import GenerateJsonSchema

from writing_assistant.episode.model import Episode, norm_path

if TYPE_CHECKING:
    from fastmcp import FastMCP

ToolFactory = Callable[[Episode, str], tuple[Callable, ...]]
Nonempty = Annotated[StrictStr, Field(min_length=1)]
PathArg = Annotated[StrictStr, Field(min_length=1, description="Relative workspace path, separated by '/'; cannot leave the workspace.")]
WORKSPACE_TOOLS = ("read", "write", "edit", "grep", "list_files")
GREP_LIMIT = 50
GREP_SECONDS = 2.0


class ToolRefused(Exception):
    """A call that never ran: unknown tool or invalid arguments. Already logged."""


class _Untitled(GenerateJsonSchema):
    # Pydantic titles every parameter after its name; MCP schemas carry none.
    def field_title_should_be_set(self, schema) -> bool:
        return False


class Tools:
    """The tools `actor` is allowed: workspace tools plus a suite's `extra`."""

    def __init__(self, ep: Episode, actor: str, extra: ToolFactory | None = None) -> None:
        self.ep, self.actor = ep, actor
        allowed = set(ep.actor_tools.get(actor, ()))
        fns = (*_workspace(ep, actor), *(extra(ep, actor) if extra else ()))
        self._fns = {fn.__name__: fn for fn in fns if fn.__name__ in allowed}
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
            else:
                self._log(name, arguments, result)
                return result
        self._log(name, arguments, _err(error))
        raise ToolRefused(error)

    def _log(self, name: str, arguments: Any, result: dict) -> None:
        self.ep.log(self.actor, "tool", {"name": name, "args": arguments or {}, "result": result}, {self.actor: "full"})


def tool_server(ep: Episode, actor: str, extra: ToolFactory | None = None) -> FastMCP:
    from fastmcp import FastMCP
    from fastmcp.exceptions import ToolError
    from fastmcp.tools import Tool, ToolResult

    tools = Tools(ep, actor, extra)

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
