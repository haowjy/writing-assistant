"""Compaction and call capture shared by agents."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from sys import maxsize
from typing import Any

from pydantic_ai._output import are_tool_call_args_cut_off, incomplete_tool_call_message
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelContextWindowExceededError,
    ModelHTTPError,
    ModelQuotaExceededError,
    ModelRequestTimeout,
    ModelTimeoutError,
)
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter, ModelResponse, ToolCallPart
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
# PydanticAI requires an integer retry budget and serializes it in tool errors.
UNBOUNDED_TOOL_RETRIES = maxsize


def _call_record(
    response: ModelResponse, *, request: list[ModelMessage], history: list[ModelMessage] | None = None, **fields: Any,
) -> CallRecord:
    """Capture the PydanticAI exchange and its reader fields."""
    usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
    if response.usage.cache_read_tokens:
        usage["cache_read_tokens"] = response.usage.cache_read_tokens
    if response.usage.cache_write_tokens:
        usage["cache_write_tokens"] = response.usage.cache_write_tokens
    if (cost := (response.provider_details or {}).get("cost_usd")) is not None:
        usage["cost_usd"] = cost
    ext = {}
    if response.model_name:
        ext["served"] = response.model_name
    if host := (response.provider_details or {}).get("host"):
        ext["host"] = host
    return CallRecord(
        **fields,
        request=ModelMessagesTypeAdapter.dump_python(request, mode="json"),
        model_response=ModelMessagesTypeAdapter.dump_python([response], mode="json")[0],
        history=None if history is None else ModelMessagesTypeAdapter.dump_python(history, mode="json"),
        response=(response.text or "").strip(),
        reasoning=response.thinking or "",
        tool_calls=[
            {"id": part.tool_call_id, "name": part.tool_name, "arguments": part.typed_args if part.typed_args is not None else part.args}
            for part in response.tool_calls
        ],
        usage=usage,
        finish_reason="refusal" if response.finish_reason == "content_filter" else response.finish_reason or "",
        ext=ext,
    )


class DeliveryCutoff(RuntimeError):
    """A provider error or an incomplete tool call stopped this delivery."""


# A refused key or account fails every later call; any other API error or timeout may pass on retry.
FATAL_MODEL_ERRORS = (ModelAuthenticationError, ModelQuotaExceededError)
MODEL_ERRORS = (ModelAPIError, TimeoutError)


def transient_model_error(error: BaseException) -> bool:
    return isinstance(error, MODEL_ERRORS) and not isinstance(error, FATAL_MODEL_ERRORS)


def model_timeout(error: BaseException) -> bool:
    return isinstance(error, (ModelTimeoutError, ModelRequestTimeout, TimeoutError))


def error_line(label: str, error: BaseException) -> str:
    """`label: <the error on one line>`, or the label alone when the error has no text."""
    problem = " ".join(str(error.__cause__ or error).split())[:240]
    return f"{label}: {problem}" if problem else label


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
        record = _call_record(
            response, request=messages[-1:], history=messages[:-1] if self._rewrote else None,
            **self._fields(request_context),
        )
        # PydanticAI's own cutoff check runs when retries are exhausted. Tool retries
        # are effectively unbounded here, so detect incomplete calls before any run.
        if (
            response.finish_reason == "length"
            and response.parts
            and isinstance(last := response.parts[-1], ToolCallPart)
            and are_tool_call_args_cut_off(last)
        ):
            record.ext["error"] = incomplete_tool_call_message(self.max_tokens)
        self.save(record)
        if "error" in record.ext:
            raise DeliveryCutoff(record.ext["error"])
        return response

    async def on_model_request_error(self, ctx, *, request_context, error):
        if isinstance(error, ModelContextWindowExceededError) or (
            isinstance(error, ModelHTTPError) and "exceeds the available context size" in str(error.body)
        ):
            finish, reason, cutoff = "context_overflow", "exceeded the server context window", True
        elif isinstance(error, ModelHTTPError) and error.status_code == 500 and (
            "Failed to parse tool call arguments" in str(error.body)
        ):
            finish, reason, cutoff = "unparseable_tool_call", "made a tool call whose arguments were not valid JSON", True
        elif transient_model_error(error):
            finish = "timeout" if model_timeout(error) else "error"
            reason, cutoff = error_line(type(error).__name__, error), False
        else:
            raise error
        messages = ctx.messages
        self.save(CallRecord(
            request=ModelMessagesTypeAdapter.dump_python(messages[-1:], mode="json"),
            history=ModelMessagesTypeAdapter.dump_python(messages[:-1], mode="json") if self._rewrote else None,
            finish_reason=finish, ext={"error": reason}, **self._fields(request_context),
        ))
        if cutoff:
            raise DeliveryCutoff(reason) from error
        raise error


def traced_compaction(
    client: LLMClient, endpoint: str, model: Model, max_tokens: int, save: Callable[[CallRecord], None],
    *, summary_instructions: str, keep_messages: int = 12,
) -> TieredCompaction:
    budget = client.endpoints[endpoint].get("budget_tokens", 400000)
    compact_at = min(budget, model.context_window or DEFAULT_CONTEXT_WINDOW) - min(max_tokens, 65536)
    def save_summary(ctx, *, request_context, response):
        record = _call_record(response, request=request_context.messages, endpoint=endpoint)
        record.ext["purpose"] = "compaction"
        save(record)
        return response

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
