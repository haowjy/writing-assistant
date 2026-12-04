"""One PydanticAI session per episode and model actor, with history rebuilt before each delivery."""

from __future__ import annotations

import hashlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from pydantic_ai import Agent
from pydantic_ai.capabilities import Hooks
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessagesTypeAdapter, ModelResponse, ThinkingPart, repair_messages
from pydantic_ai.usage import UsageLimits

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


class _SilentReply(Exception):
    """A scene actor may finish without a public line after using message."""


FollowUp = Callable[[str], Awaitable[str]]


@dataclass
class Session:
    ep: Episode
    actor: str
    agent: Agent
    granted_tools: tuple[str, ...]

    def follow_up(self) -> FollowUp:
        """Continue this conversation without changing its episode or running its tools."""
        history = ModelMessagesTypeAdapter.validate_python(replay(self.ep.calls, self.actor))

        async def ask(message: str) -> str:
            nonlocal history
            # Keep the tool schemas for caching, but stop before the agent executes
            # any tools or retries. None of this history belongs to the rollout.
            with self.agent.override(capabilities=[]):
                async with self.agent.iter(message, message_history=history) as run:
                    async for node in run:
                        if Agent.is_call_tools_node(node):
                            history = repair_messages([
                                replace(m, parts=[p for p in m.parts if not isinstance(p, ThinkingPart)])
                                if isinstance(m, ModelResponse) else m for m in run.all_messages()
                            ])
                            return node.model_response.text or ""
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
        )
        agent = Agent(
            model,
            system_prompt=ep.state.get("system_prompts", {}).get(actor, ""),
            model_settings=settings,
            retries={"tools": UNBOUNDED_TOOL_RETRIES},
            toolsets=[MCPToolset(tool_server(ep, actor, self.tools, granted=granted))],
            capabilities=[
                traced_compaction(self.client, endpoint, model, self.max_tokens, save, summary_instructions=_SCENE_SUMMARY),
                Hooks(tool_validate_error=invalid_arguments),
            ],
        )
        return Session(ep, actor, agent, tuple(fn.__name__ for fn in granted))

    async def turn(self, session: Session, message: str) -> None:
        try:
            history = ModelMessagesTypeAdapter.validate_python(replay(session.ep.calls, session.actor))
            with session.agent.parallel_tool_call_execution_mode("sequential"):
                await session.agent.run(message, message_history=history, usage_limits=UsageLimits(request_limit=None))
        except _SilentReply:
            pass
        except DeliveryCutoff as exc:
            _truncate(session, str(exc))


def _truncate(session: Session, reason: str) -> None:
    if session.ep.status == "running":
        session.ep.status = "truncated"
        session.ep.failure_reason = f"{session.actor} {reason}"
