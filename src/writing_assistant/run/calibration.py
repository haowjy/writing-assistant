"""Recoverable model calls and label files for offline calibration."""

import hashlib
import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from writing_assistant.episode import CallRecord
from writing_assistant.episode.store import read_jsonl
from writing_assistant.judges.reply import MAX_TOKENS, TEMPERATURE, Unscored, answer_text, why_unanswered
from writing_assistant.llm.client import LLMClient

log = logging.getLogger(__name__)


def save_json(path: Path, value: object) -> None:
    _write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def save_labels(path: Path, rows: list[dict]) -> None:
    old = {row["id"]: row for row in read_jsonl(path)} if path.exists() else {}
    for row in rows:
        prior = old.get(row["id"], {})
        if "label" in prior:
            if any(prior.get(k) != row.get(k) for k in ("question", "evidence", "a", "b", "context")):
                raise ValueError(f"{path}: changed evidence for labelled item {row['id']!r}; use a new output directory")
            row.update(label=prior["label"], seq=prior["seq"])
    ids = {r["id"] for r in rows}
    if any(row.get("label") is not None and key not in ids for key, row in old.items()):
        raise ValueError(f"{path}: cannot remove labelled items; use a new output directory")
    _write(path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))


class CalibrationClient(LLMClient):
    """One atomic file per call, keyed by endpoint config and request. Use one runner per output."""

    def __init__(self, models_toml: Path, out: Path) -> None:
        super().__init__(models_toml)
        self.calls = out / "calls"

    async def chat(
        self, messages: list[dict[str, Any]], *, endpoint: str, temperature: float, max_tokens: int,
    ) -> CallRecord:
        config = self._guard(endpoint)
        key = json.dumps([endpoint, config, temperature, max_tokens, messages], sort_keys=True)
        path = self.calls / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        if path.exists():
            return CallRecord(**json.loads(path.read_text(encoding="utf-8"))["record"])
        log.info("%s: call %s", endpoint, path.stem[:12])
        rec = await super().chat(messages, endpoint=endpoint, temperature=temperature, max_tokens=max_tokens)
        save_json(path, {"messages": messages, "record": asdict(rec)})
        return rec


async def ask_json[T](
    client: LLMClient, endpoint: str, schema: TypeAdapter[T], instruction: str, evidence: object,
    *, max_tokens: int = MAX_TOKENS,
) -> T:
    rec = await client.chat(
        [{"role": "system", "content": instruction + "\nReply only with JSON matching this schema:\n"
          + json.dumps(schema.json_schema(), ensure_ascii=False)},
         {"role": "user", "content": evidence if isinstance(evidence, str) else json.dumps(evidence, ensure_ascii=False)}],
        endpoint=endpoint, temperature=TEMPERATURE, max_tokens=max_tokens,
    )
    if rec.finish_reason in ("refusal", "length"):
        raise Unscored(why_unanswered(rec), [rec])
    reply = answer_text(rec).removeprefix("```json\n").removeprefix("```\n").removesuffix("```").strip()
    try:
        return schema.validate_json(reply)
    except ValidationError as exc:
        raise Unscored(why_unanswered(rec), [rec]) from exc


def selection_split(split: str) -> None:
    if split == "test":
        raise ValueError("calibration cannot use the held-out test split")
