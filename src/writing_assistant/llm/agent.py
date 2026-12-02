"""Compaction and call capture shared by agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace

from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelContextWindowExceededError, ModelHTTPError
from pydantic_ai.messages import ModelMessagesTypeAdapter, ThinkingPart
from pydantic_ai.models import Model
from pydantic_ai_harness.compaction import (
    DEFAULT_CONTEXT_WINDOW,
    ClearToolResults,
    SummarizingCompaction,
    TieredCompaction,
)

from writing_assistant.episode import CallRecord
from writing_assistant.llm.client import LLMClient

DEFAULT_MAX_TOKENS = 32768


class DeliveryCutoff(RuntimeError):
    """A model could not finish its answer; do not run partial tool calls."""


def without_thinking(response):
    if response.thinking is not None:
        return replace(response, parts=[part for part in response.parts if not isinstance(part, ThinkingPart)])
    return response


@dataclass(kw_only=True)
class _TracedCompaction(TieredCompaction):
    endpoint: str
    save: Callable[[CallRecord], None]
    max_tokens: int
    _rewrote: bool = False

    async def before_model_request(self, ctx, request_context):
        compacted = await super().before_model_request(ctx, request_context)
        self._rewrote = compacted is not request_context and compacted.messages != request_context.messages
        return compacted

    def _fields(self, request_context):
        return {
            "endpoint": self.endpoint,
            "tools_advertised": [tool.name for tool in request_context.model_request_parameters.function_tools],
        }

    async def after_model_request(self, ctx, *, request_context, response):
        # The provider adds framing to the outbound request. Persist the agent's messages
        # so restoring history does not add a second copy of that framing.
        messages = ctx.messages
        self.save(CallRecord.from_response(
            response, request=messages[-1:], history=messages[:-1] if self._rewrote else None,
            **self._fields(request_context),
        ))
        if response.finish_reason == "length":
            raise DeliveryCutoff(f"was cut off at max_tokens={self.max_tokens}")
        return without_thinking(response)

    async def on_model_request_error(self, ctx, *, request_context, error):
        if isinstance(error, ModelContextWindowExceededError) or (
            isinstance(error, ModelHTTPError) and "exceeds the available context size" in str(error.body)
        ):
            finish, reason = "context_overflow", "exceeded the server context window"
        elif isinstance(error, ModelHTTPError) and error.status_code == 500 and (
            "Failed to parse tool call arguments" in str(error.body)
        ):
            finish, reason = "unparseable_tool_call", "made a tool call whose arguments were not valid JSON"
        else:
            raise error
        messages = ctx.messages
        self.save(CallRecord(
            request=ModelMessagesTypeAdapter.dump_python(messages[-1:], mode="json"),
            history=ModelMessagesTypeAdapter.dump_python(messages[:-1], mode="json") if self._rewrote else None,
            finish_reason=finish, ext={"error": reason}, **self._fields(request_context),
        ))
        raise DeliveryCutoff(reason) from error


def traced_compaction(
    client: LLMClient, endpoint: str, model: Model, max_tokens: int, save: Callable[[CallRecord], None],
    *, summary_instructions: str, keep_messages: int = 12,
) -> TieredCompaction:
    budget = client.endpoints[endpoint].get("budget_tokens", 400000)
    compact_at = min(budget, model.context_window or DEFAULT_CONTEXT_WINDOW) - min(max_tokens, 65536)
    def save_summary(ctx, *, request_context, response):
        record = CallRecord.from_response(response, request=request_context.messages, endpoint=endpoint)
        record.ext["purpose"] = "compaction"
        save(record)
        return without_thinking(response)

    return _TracedCompaction(
        tiers=[
            ClearToolResults(keep_turns=2),
            SummarizingCompaction(
                model=model, keep_messages=keep_messages, instructions=summary_instructions,
                summarization_capabilities=[Hooks(after_model_request=save_summary)],
            ),
        ],
        target_tokens=compact_at, endpoint=endpoint, save=save, max_tokens=max_tokens,
    )
