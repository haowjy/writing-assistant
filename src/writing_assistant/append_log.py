import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def _incomplete(exc: UnicodeDecodeError | json.JSONDecodeError) -> bool:
    if isinstance(exc, UnicodeDecodeError):
        if exc.reason != "unexpected end of data":
            return False
        # A split multibyte character is only possible inside a JSON string.
        try:
            json.loads(exc.object.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as syntax:
            return syntax.msg.startswith("Unterminated string")
        return False

    # The decoder points at the start, not the end, of an unfinished token.
    suffix = exc.doc[exc.pos:]
    if not suffix or exc.msg.startswith("Unterminated string"):
        return True
    if exc.msg == "Expecting value":
        return any(token.startswith(suffix) for token in ("true", "false", "null", "-"))
    if exc.msg.startswith("Invalid \\u"):
        return bool(re.fullmatch(r"u[0-9a-fA-F]{0,4}", suffix))
    return (
        exc.msg == "Expecting ',' delimiter"
        and exc.doc[exc.pos - 1].isdigit()
        and bool(re.fullmatch(r"\.|[eE][+-]?", suffix))
    )


def read_records(path: Path, *, repair: bool = True) -> Iterator[tuple[int, Any]]:
    """Consume before appending. Only an unfinished, LF-less last line is recoverable."""
    if not path.exists():
        return
    with path.open("rb") as fh:
        for number, raw in enumerate(fh, 1):
            terminated = raw.endswith(b"\n")
            if not raw.strip(b" \t\r\n"):
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if terminated or not _incomplete(exc):
                    raise ValueError(f"Corrupt JSONL line {number} in {path}: {exc}") from exc
                if repair:
                    with path.open("r+b") as out:
                        out.truncate(fh.tell() - len(raw))
                        os.fsync(out.fileno())
                return
            yield number, row
            if repair and not terminated:
                with path.open("ab") as out:
                    out.write(b"\n")
                return


def append_jsonl_record(path: Path, record: dict[str, Any], *, sync: bool = False) -> None:
    """Append to a new log or one prepared by read_records."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if sync:
            fh.flush()
            os.fsync(fh.fileno())
