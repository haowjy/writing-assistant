"""Atomic per-story checkpoints scoped to one annotation request."""

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from evals.longform_structural.llm_client import AnnotatorClient


def checkpoint_path(
    root: str | Path | None,
    suite: str,
    client: AnnotatorClient,
    story_id: str,
    text: str,
    mode: str = "",
) -> Path | None:
    if root is None:
        return None
    identity = [
        story_id, text, mode, client.model, getattr(client, "base_url", None),
        getattr(client, "temperature", None), getattr(client, "max_tokens", None), getattr(client, "inject_constory_error", None),
    ]
    digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()[:24]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", story_id)[:80]
    return Path(root) / suite / f"{label}-{digest}.json"


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
