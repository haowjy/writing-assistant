"""Atomic per-story checkpoints scoped to one annotation request."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from writing_assistant.evals.cpu_diagnostics.io import atomic_write_json
from writing_assistant.evals.longform_structural.llm_client import AnnotatorClient

__all__ = ["atomic_write_json", "checkpoint_path"]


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
    identity = {
        "story_id": story_id,
        "text": text,
        "mode": mode,
        "client": client.fingerprint(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:24]
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", story_id)[:80]
    return Path(root) / suite / f"{label}-{digest}.json"
