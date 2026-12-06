"""The model history reconstructed from an actor's call deltas."""

from collections.abc import Sequence
from typing import Any

from writing_assistant.episode.model import CallRecord


def _without_thinking(message: dict[str, Any]) -> dict[str, Any]:
    if message["kind"] != "response":
        return message
    return message | {"parts": [part for part in message["parts"] if part["part_kind"] != "thinking"]}


def replay(calls: Sequence[CallRecord], actor: str, *, at_call: int | None = None) -> list[dict[str, Any]]:
    """The actor's next history, or the request context of a specific recorded call."""
    if at_call is None:
        end, suffix, turn = len(calls), [], None
    else:
        call = calls[at_call]
        if call.history is not None or call.ext.get("purpose") == "compaction":
            return [*(call.history or []), *call.request]
        end, suffix, turn = at_call, [call.request], call.turn_idx
    for i in range(end - 1, -1, -1):
        call = calls[i]
        if call.actor != actor or call.ext.get("purpose") == "compaction":
            continue
        # A failed request's diagnostic record repeats the request its retry saved again.
        if call.model_response is None and "error" in call.ext:
            continue
        same_turn = at_call is not None and call.turn_idx == turn
        # A cutoff response can end in an incomplete tool call that never ran. Keep
        # the request delta (it may hold earlier tool results), not the broken response.
        if (response := call.model_response) and "error" not in call.ext:
            suffix.append([response if same_turn else _without_thinking(response)])
        suffix.append(call.request)
        if call.history is not None:
            suffix.append(call.history if same_turn else [_without_thinking(m) for m in call.history])
            break
    return [message for batch in reversed(suffix) for message in batch]
