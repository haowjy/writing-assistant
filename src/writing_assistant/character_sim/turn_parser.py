"""Common turn parser for Base completion and Instruct chat outputs (stdlib only).

Uses explicit newline-delimited turn delimiters (`<<<TURN: {actor_name}>>>` /
`<<<END_TURN>>>`) so bare character names inside dialogue never cause false stops
or truncation. Enforces single-actor ownership and never masks invalid/truncated/bleed
turns as valid empty dialogue.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

ActionKind = Literal["move", "open", "close", "whisper", "reveal", "use"]
TurnStatus = Literal["ok", "empty", "truncated", "multi_speaker_bleed", "invalid_action"]

TURN_END_MARKER = "<<<END_TURN>>>"

_OPEN_TURN_RE = re.compile(r"^\s*<<<TURN:\s*([^>\n]+?)\s*>>>\s*\n?")
_ANY_TURN_RE = re.compile(r"<<<TURN:\s*([^>\n]*?)(?:>>>|$)")
_ACTION_TAG_RE = re.compile(r"\[ACTION:\s*([^\]]*)\]")
_UNCLOSED_ACTION_RE = re.compile(r"\[ACTION:[^\]]*$")

_SIMPLE_ACTION_VERBS = frozenset({"move", "open", "close", "reveal", "use"})


@dataclass(frozen=True)
class ParsedAction:
    kind: ActionKind
    target: str
    text: str | None = None
    raw_tag: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "text": self.text,
            "raw_tag": self.raw_tag,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedAction:
        return cls(
            kind=data["kind"],
            target=str(data["target"]),
            text=None if data.get("text") is None else str(data["text"]),
            raw_tag=str(data.get("raw_tag", "")),
        )


@dataclass(frozen=True)
class ParsedTurn:
    actor_id: str
    speech: str
    actions: list[ParsedAction] = field(default_factory=list)
    status: TurnStatus = "ok"
    raw_text: str = ""
    finish_reason: str | None = None
    reasoning: str | None = None
    error_detail: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "actor_id": self.actor_id,
            "speech": self.speech,
            "actions": [a.to_dict() for a in self.actions],
            "status": self.status,
            "raw_text": self.raw_text,
            "finish_reason": self.finish_reason,
            "reasoning": self.reasoning,
            "error_detail": self.error_detail,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedTurn:
        return cls(
            actor_id=str(data["actor_id"]),
            speech=str(data.get("speech", "")),
            actions=[ParsedAction.from_dict(a) for a in data.get("actions", [])],
            status=data["status"],
            raw_text=str(data.get("raw_text", "")),
            finish_reason=None if data.get("finish_reason") is None else str(data["finish_reason"]),
            reasoning=None if data.get("reasoning") is None else str(data["reasoning"]),
            error_detail=None if data.get("error_detail") is None else str(data["error_detail"]),
        )


def _parse_action_body(body: str, raw_tag: str) -> ParsedAction | None:
    stripped = body.strip()
    if not stripped:
        return None
    parts = stripped.split(None, 1)
    if len(parts) < 2:
        return None
    verb = parts[0].lower()
    rest = parts[1].strip()
    if not rest:
        return None

    if verb == "whisper":
        if ":" not in rest:
            return None
        target, text = rest.split(":", 1)
        target = target.strip()
        text = text.strip()
        if not target or not text:
            return None
        return ParsedAction(kind="whisper", target=target, text=text, raw_tag=raw_tag)

    if verb in _SIMPLE_ACTION_VERBS:
        if any(ch.isspace() for ch in rest):
            # Target IDs for move/open/close/reveal/use are single tokens (e.g., study, brass_key).
            return None
        return ParsedAction(kind=verb, target=rest, text=None, raw_tag=raw_tag)  # type: ignore[arg-type]

    return None


def parse_turn(
    raw_text: str,
    *,
    actor_id: str,
    actor_name: str,
    other_actor_names: Sequence[str] = (),
    finish_reason: str | None = None,
    reasoning: str | None = None,
) -> ParsedTurn:
    """Parse a single character turn from raw Base or Instruct model output."""
    if not raw_text or not raw_text.strip():
        return ParsedTurn(
            actor_id=actor_id,
            speech="",
            actions=[],
            status="empty",
            raw_text=raw_text or "",
            finish_reason=finish_reason,
            reasoning=reasoning,
            error_detail="Model produced empty output",
        )

    text = raw_text

    # 1. Check optional leading <<<TURN: Name>>> delimiter.
    allowed_names = {actor_name.strip().lower(), actor_id.strip().lower()}
    open_match = _OPEN_TURN_RE.match(text)
    if open_match:
        declared = open_match.group(1).strip().lower()
        if declared not in allowed_names:
            return ParsedTurn(
                actor_id=actor_id,
                speech="",
                actions=[],
                status="multi_speaker_bleed",
                raw_text=raw_text,
                finish_reason=finish_reason,
                reasoning=reasoning,
                error_detail=f"Turn opened with wrong speaker {open_match.group(1)!r} (expected {actor_name!r})",
            )
        text = text[open_match.end() :]

    # 2. Check truncation (hit max_tokens without emitting <<<END_TURN>>>).
    has_end_marker = TURN_END_MARKER in text
    if finish_reason == "length" and not has_end_marker:
        return ParsedTurn(
            actor_id=actor_id,
            speech="",
            actions=[],
            status="truncated",
            raw_text=raw_text,
            finish_reason=finish_reason,
            reasoning=reasoning,
            error_detail="Output hit length limit without <<<END_TURN>>>",
        )

    # Slice before <<<END_TURN>>> if present.
    body = text.split(TURN_END_MARKER, 1)[0] if has_end_marker else text

    # 3. Detect second-speaker bleed inside the turn body.
    nested_turn = _ANY_TURN_RE.search(body)
    if nested_turn:
        return ParsedTurn(
            actor_id=actor_id,
            speech="",
            actions=[],
            status="multi_speaker_bleed",
            raw_text=raw_text,
            finish_reason=finish_reason,
            reasoning=reasoning,
            error_detail=f"Nested turn delimiter detected: {nested_turn.group(0)!r}",
        )

    other_names_clean = [n.strip() for n in other_actor_names if n and n.strip() and n.strip().lower() not in allowed_names]
    if other_names_clean:
        escaped = "|".join(re.escape(n) for n in sorted(other_names_clean, key=len, reverse=True))
        bleed_re = re.compile(rf"(?im)^\s*(?:{escaped})\s*:")
        bleed_match = bleed_re.search(body)
        if bleed_match:
            return ParsedTurn(
                actor_id=actor_id,
                speech="",
                actions=[],
                status="multi_speaker_bleed",
                raw_text=raw_text,
                finish_reason=finish_reason,
                reasoning=reasoning,
                error_detail=f"Attempted second-speaker line prefix: {bleed_match.group(0).strip()!r}",
            )

    # 4. Parse [ACTION: ...] tags and reject malformed or unknown action tags.
    if _UNCLOSED_ACTION_RE.search(body):
        return ParsedTurn(
            actor_id=actor_id,
            speech="",
            actions=[],
            status="invalid_action",
            raw_text=raw_text,
            finish_reason=finish_reason,
            reasoning=reasoning,
            error_detail="Unclosed [ACTION: ...] tag",
        )

    actions: list[ParsedAction] = []
    for match in _ACTION_TAG_RE.finditer(body):
        parsed = _parse_action_body(match.group(1), match.group(0))
        if parsed is None:
            return ParsedTurn(
                actor_id=actor_id,
                speech="",
                actions=[],
                status="invalid_action",
                raw_text=raw_text,
                finish_reason=finish_reason,
                reasoning=reasoning,
                error_detail=f"Invalid action tag: {match.group(0)!r}",
            )
        actions.append(parsed)

    # Remove valid action tags while preserving multiline dialogue structure.
    speech_raw = _ACTION_TAG_RE.sub("", body)
    speech_lines = [line.rstrip() for line in speech_raw.splitlines()]
    # Trim leading/trailing blank lines, keep internal paragraph breaks.
    while speech_lines and not speech_lines[0].strip():
        speech_lines.pop(0)
    while speech_lines and not speech_lines[-1].strip():
        speech_lines.pop()
    speech = "\n".join(speech_lines)

    if not speech and not actions:
        return ParsedTurn(
            actor_id=actor_id,
            speech="",
            actions=[],
            status="empty",
            raw_text=raw_text,
            finish_reason=finish_reason,
            reasoning=reasoning,
            error_detail="Turn contained neither dialogue nor actions",
        )

    return ParsedTurn(
        actor_id=actor_id,
        speech=speech,
        actions=actions,
        status="ok",
        raw_text=raw_text,
        finish_reason=finish_reason,
        reasoning=reasoning,
    )
