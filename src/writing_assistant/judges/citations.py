"""Verify quoted evidence against the cited turn, not the judge's paraphrase."""

from __future__ import annotations

import re
from typing import Any

from writing_assistant.episode.model import Turn

_QUOTES = re.compile(r'''"([^"]+)"|“([^”]+)”|(?:^|(?<=[\s(:,]))['‘](.+?)['’](?=[\s.,;:!?)]|$)''')
_BREAKS = re.compile(r"(?<=[.!?])\s+|\.\.\.|…")
_QUOTES_TO_ASCII = str.maketrans("‘’“”", "''\"\"")


def _squash(value: str) -> str:
    return re.sub(r"\s+", " ", value.lower().translate(_QUOTES_TO_ASCII))


def check_cite(turn: Turn | None, quote: str, note: str, *, thinking: bool) -> dict[str, Any]:
    """The viewer's quote rule: match long quotes sentence by sentence."""
    output = []
    if turn is not None:
        for e in turn.events:
            if e.kind == "say":
                output.append(e.data["text"])
            elif e.kind == "tool" and e.data["name"] == "read" and "text" in e.data["result"]:
                output.append(e.data["result"]["text"])
            elif e.kind == "file_write":
                output.extend(text for text in (e.data["before"], e.data["after"]) if text is not None)
    written = _squash("\n".join(output))
    thought = _squash(turn.thinking or "") if turn else ""
    unbacked = []
    quoted = [quote.strip(), *(next(group for group in m.groups() if group is not None).strip()
                              for m in _QUOTES.finditer(note))]
    for quote in dict.fromkeys(quoted):
        if len(quote.split()) < 4:
            continue
        pieces = [p.strip().rstrip(".,;:!?") for p in _BREAKS.split(_squash(quote))]
        pieces = [p for p in pieces if len(p.split()) >= 3]
        in_thinking = all(p in thought for p in pieces)
        if turn is None or (not all(p in written for p in pieces) and not (thinking and in_thinking)):
            unbacked.append({"quote": quote, "in_thinking": turn is not None and in_thinking})
    return {"turn_exists": turn is not None, "unbacked": unbacked}
