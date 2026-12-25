import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

Record = dict[str, Any]


def _decode(line: bytes) -> Record:
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError as exc:
        if exc.reason != "unexpected end of data":
            raise
        # A torn multibyte character can only occur inside an open string.
        text = line[:exc.start].decode("utf-8") + "�"
    row = json.loads(text)
    if not isinstance(row, dict):
        raise json.JSONDecodeError("expected a JSON object", text, 0)
    return row


def read_jsonl(path: Path) -> Iterator[Record]:
    with path.open("rb") as f:
        for line in f:
            yield _decode(line)


def _incomplete(error: json.JSONDecodeError) -> bool:
    rest = error.doc[error.pos :]
    if error.msg.startswith("Unterminated string") or error.pos == len(error.doc):
        return True
    if error.msg == "Expecting value":
        return any(token.startswith(rest) for token in ("true", "false", "null", "-"))
    if error.msg.startswith("Invalid \\u"):
        return len(rest) <= 5 and all(c in "0123456789abcdefABCDEF" for c in rest[1:])
    return rest in (".", "e", "E", "e+", "e-", "E+", "E-") and error.doc[error.pos - 1].isdigit()


@contextmanager
def open_jsonl(path: Path) -> Iterator[tuple[list[Record], Callable[[Record], None]]]:
    """Single writer: validate all prior records before allowing any append."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        records = []
        while line := f.readline():
            try:
                records.append(_decode(line))
            except json.JSONDecodeError as exc:
                if line.endswith(b"\n") or not _incomplete(exc):
                    raise
                f.truncate(f.tell() - len(line))
                break
            if not line.endswith(b"\n"):
                f.write(b"\n")
                f.flush()

        def append(row: Record) -> None:
            data = json.dumps(row, ensure_ascii=False, allow_nan=False)
            f.write(data.encode("utf-8") + b"\n")
            f.flush()

        yield records, append
