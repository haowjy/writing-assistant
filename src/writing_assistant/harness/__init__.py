"""One PydanticAI session per episode and model actor, with history rebuilt before each delivery."""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

import httpx
import httpx2
from anthropic import APIConnectionError as AnthropicConnectionError
from openai import APIConnectionError as OpenAIConnectionError
from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import ModelConnectionError
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelRequest, ModelResponse, ThinkingPart, repair_messages
from pydantic_ai.usage import UsageLimits
from tenacity import AsyncRetrying, AttemptManager, retry_if_exception_type, stop_after_attempt, wait_exponential

from writing_assistant.episode import CallRecord, Episode
from writing_assistant.episode.replay import replay
from writing_assistant.episode.tools import ToolFactory, tool_server
from writing_assistant.llm.agent import DEFAULT_MAX_TOKENS, UNBOUNDED_TOOL_RETRIES, DeliveryCutoff, traced_compaction
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model

_SCENE_SUMMARY = (
    "Summarize the scene state, who is present, unresolved secrets and promises, and useful KB file paths. "
    "Canon stays in files."
)
log = logging.getLogger(__name__)


def _stream_retries(session: Session) -> AsyncRetrying:
    def warn(state):
        log.warning("%s/%s: %s; retry %d in %.0fs", session.ep.ep_id, session.actor,
                    type(state.outcome.exception()).__name__, state.attempt_number, state.next_action.sleep)

    return AsyncRetrying(
        retry=retry_if_exception_type((
            ModelConnectionError, httpx.TransportError, httpx2.TransportError,
            OpenAIConnectionError, AnthropicConnectionError,
        )),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=2),
        before_sleep=warn,
        reraise=True,
    )


async def _stream_completed(node, ctx, attempt: AttemptManager) -> bool:
    # Retry model I/O only; the graph runs tools outside this boundary.
    with attempt:
        async with node.stream(ctx) as request_stream:
            async for _ in request_stream:
                pass
        return True
    return False


class _SilentReply(Exception):
    """A scene actor may finish without a public line after using message."""


FollowUp = Callable[[str], Awaitable[str]]


@dataclass
class Session:
    ep: Episode
    actor: str
    agent: Agent
    granted_tools: tuple[str, ...]
    _make_compaction: Callable[[Callable[[CallRecord], None]], object] | None = None

    def follow_up(
        self, *, compact: bool = False, on_call: Callable[[CallRecord], None] | None = None,
    ) -> FollowUp:
        """Continue this conversation without changing its episode or running its tools.

        Pass ``compact=True`` for long-running sessions (such as a cross-phase GM) to keep
        ``traced_compaction`` active without mutating ``self.ep.calls``.
        """
        history = ModelMessagesTypeAdapter.validate_python(replay(self.ep.calls, self.actor))
        caps: list[object] = []
        if compact and self._make_compaction is not None:
            caps = [self._make_compaction(on_call or (lambda _: None))]

        async def ask(message: str) -> str:
            nonlocal history
            # Keep the tool schemas for caching, but stop before the agent executes
            # any tools or model-requested retries. None of this history belongs to the rollout.
            with self.agent.override(capabilities=caps):
                async for attempt in _stream_retries(self):
                    async with self.agent.iter(message, message_history=history) as run:
                        async for node in run:
                            if Agent.is_model_request_node(node) and not await _stream_completed(node, run.ctx, attempt):
                                break
                            if Agent.is_call_tools_node(node):
                                history = repair_messages([
                                    replace(m, parts=[p for p in m.parts if not isinstance(p, ThinkingPart)])
                                    if isinstance(m, ModelResponse) else m for m in run.all_messages()
                                ])
                                return node.model_response.text or ""
                        else:
                            break
            raise RuntimeError("follow-up made no model request")

        return ask


class Harness:
    def __init__(self, client: LLMClient, tools: ToolFactory | None, *, max_tokens: int = DEFAULT_MAX_TOKENS) -> None:
        self.client, self.tools, self.max_tokens = client, tools, max_tokens

    def open(self, ep: Episode, actor: str, endpoint: str, *, granted: tuple[Callable, ...] = ()) -> Session:
        seed = int.from_bytes(hashlib.sha256(f"{ep.ep_id}\0{actor}".encode()).digest()[:4], "big") >> 1
        model = build_model(self.client, endpoint, seed=seed)

        def refused(name, args, error):
            ep.log(actor, "tool", {"name": name, "args": args, "result": {"ok": False, "error": error}}, {actor: "full"})

        def invalid_arguments(ctx, *, call, tool_def, args, error):
            refused(call.tool_name, call.typed_args if call.typed_args is not None else call.args, str(error))
            raise error

        def save(record: CallRecord) -> None:
            ep.calls.append(replace(record, actor=actor, turn_idx=ep.current_turn(actor), at_event=len(ep.events)))
            if record.model_response is None or record.ext.get("purpose") == "compaction":
                return
            if not record.tool_calls and not record.response:
                raise _SilentReply
            for call in record.tool_calls:
                if call["name"] not in record.tools_advertised:
                    refused(call["name"], call["arguments"], f"tool '{call['name']}' is not available to you")

        settings = agent_settings(
            self.client, endpoint, max_tokens=self.max_tokens, temperature=ep.meta.get("temperature", 0.7),
            session_id=f"{ep.ep_id}:{actor}",
        )
        def make_compaction(sink: Callable[[CallRecord], None]):
            return traced_compaction(self.client, endpoint, model, self.max_tokens, sink, summary_instructions=_SCENE_SUMMARY)

        agent = Agent(
            model,
            system_prompt=ep.state.get("system_prompts", {}).get(actor, ""),
            model_settings=settings,
            retries={"tools": UNBOUNDED_TOOL_RETRIES},
            toolsets=[MCPToolset(tool_server(ep, actor, self.tools, granted=granted))],
            capabilities=[
                make_compaction(save),
                Hooks(tool_validate_error=invalid_arguments),
            ],
        )
        return Session(ep, actor, agent, tuple(fn.__name__ for fn in granted), _make_compaction=make_compaction)

    async def turn(self, session: Session, message: str) -> None:
        calls = session.ep.calls
        first_call = len(calls)
        pending: ModelRequest | None = None
        try:
            with session.agent.parallel_tool_call_execution_mode("sequential"):
                async for attempt in _stream_retries(session):
                    last = next((
                        i for i in range(len(calls) - 1, first_call - 1, -1)
                        if calls[i].actor == session.actor and calls[i].ext.get("purpose") != "compaction"
                    ), None)
                    if last is None:
                        prompt = message
                        history = ModelMessagesTypeAdapter.validate_python(replay(calls, session.actor))
                    else:
                        prompt = None
                        # A call record saves the request and response, not the results of tools it
                        # requested. The failed node already has those results in its next request.
                        history = ModelMessagesTypeAdapter.validate_python([
                            *replay(calls, session.actor, at_call=last), calls[last].model_response,
                        ])
                        assert pending is not None
                        history.append(pending)
                    async with session.agent.iter(
                        prompt, message_history=history, usage_limits=UsageLimits(request_limit=None),
                    ) as run:
                        async for node in run:
                            if Agent.is_model_request_node(node) and not await _stream_completed(node, run.ctx, attempt):
                                pending = node.request
                                break
                        else:
                            return
        except _SilentReply:
            pass
        except DeliveryCutoff as exc:
            _truncate(session, str(exc))


def _truncate(session: Session, reason: str) -> None:
    if session.ep.status == "running":
        session.ep.status = "truncated"
        session.ep.failure_reason = f"{session.actor} {reason}"
