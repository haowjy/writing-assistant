"""The model history reconstructed from an actor's call deltas."""

from collections.abc import Sequence
from typing import Any

from writing_assistant.episode.model import CallRecord


def replay(calls: Sequence[CallRecord], actor: str, *, at_call: int | None = None) -> list[dict[str, Any]]:
    """The actor's next history, or the request context of a specific recorded call."""
    if at_call is None:
        end, suffix = len(calls), []
    else:
        call = calls[at_call]
        if call.history is not None or call.ext.get("purpose") == "compaction":
            return [*(call.history or []), *call.request]
        end, suffix = at_call, [call.request]
    for i in range(end - 1, -1, -1):
        call = calls[i]
        if call.actor != actor or call.ext.get("purpose") == "compaction":
            continue
        if response := call.model_response:
            parts = [part for part in response["parts"] if part["part_kind"] != "thinking"]
            suffix.append([response | {"parts": parts}])
        suffix.append(call.request)
        if call.history is not None:
            suffix.append(call.history)
            break
    return [message for batch in reversed(suffix) for message in batch]
