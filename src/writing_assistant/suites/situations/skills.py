"""Pi-style progressive-disclosure discovery for project-local `.agents/skills/*/SKILL.md`."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping

_SKILL_PATH = re.compile(r"^\.agents/skills/([^/\n\r]+)/SKILL\.md\Z")
_KEY_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)\s*:[ \t]*(.*)$")
_BLOCK_SCALAR = {">", ">-", ">+", "|", "|-", "|+"}
_MAX_NAME = 64
_MAX_DESC = 160
_NEUTRAL_DESC = "Project-local skill."


def _clean_scalar(raw: str) -> str:
    value = raw.strip()
    if not value:
        return ""
    if value[0] == '"' and len(value) >= 2:
        try:
            decoded = json.loads(value)
            if isinstance(decoded, str):
                return decoded.strip()
        except json.JSONDecodeError:
            if value.endswith('"'):
                return value[1:-1].strip()
    if value[0] == "'" and len(value) >= 2 and value.endswith("'"):
        return value[1:-1].replace("''", "'").strip()
    # Unquoted scalar: strip inline YAML comment preceded by whitespace.
    return re.sub(r"\s+#.*$", "", value).strip()


def _parse_frontmatter(raw: str) -> dict[str, str]:
    lines = raw.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return {}

    fields: dict[str, str] = {}
    i = 1
    while i < end_idx:
        match = _KEY_LINE.match(lines[i])
        if not match:
            i += 1
            continue
        key, rest = match.group(1), match.group(2).strip()
        if rest in _BLOCK_SCALAR:
            block: list[str] = []
            i += 1
            while i < end_idx and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                if text := lines[i].strip():
                    block.append(text)
                i += 1
            val = " ".join(block)
        else:
            val = _clean_scalar(rest)
            i += 1
        if key in {"name", "description"} and val:
            fields[key] = val
    return fields


def _one_line(text: str, limit: int) -> str:
    return " ".join(text.split())[:limit].strip()


def discover_workspace_skills(files: Mapping[str, str]) -> list[tuple[str, str, str]]:
    """Return sorted `(name, path, description)` tuples for non-empty `.agents/skills/*/SKILL.md` files."""
    found: list[tuple[str, str, str]] = []
    for path in sorted(files):
        match = _SKILL_PATH.match(path)
        if not match:
            continue
        raw = files[path] or ""
        if not raw.strip():
            continue
        folder = match.group(1)
        fields = _parse_frontmatter(raw)
        name = _one_line(fields.get("name") or folder, _MAX_NAME) or folder[:_MAX_NAME]
        desc = _one_line(fields.get("description") or _NEUTRAL_DESC, _MAX_DESC) or _NEUTRAL_DESC
        found.append((name, path, desc))
    return found


def workspace_skills_prompt(files: Mapping[str, str]) -> str:
    """Format the tiny pi-style skill index for a subject's system prompt, or '' when none exist."""
    skills = discover_workspace_skills(files)
    if not skills:
        return ""
    lines = [
        "Available workspace skills (use `read` on a skill's `SKILL.md` when it applies to the task):",
        *(f"- {name} ({path}): {desc}" for name, path, desc in skills),
    ]
    return "\n".join(lines)
