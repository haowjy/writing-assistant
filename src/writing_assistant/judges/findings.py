"""Read a rollout through tools and return typed findings.

Each finding names its scope, actor (optional), dimension and criterion; it has a
value of 0, 1 or 2 or a reason it went unscored. Cites and evidence point to turns
and file revisions. The judgment stores the model calls that contain their text.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_ai import Agent, ModelRetry, UsageLimits
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset

from writing_assistant.judges.reply import TEMPERATURE, Unscored, why_unanswered
from writing_assistant.judges.rollout_tools import RolloutTools
from writing_assistant.llm.agent import DeliveryCutoff, traced_compaction
from writing_assistant.llm.models import build_model

if TYPE_CHECKING:
    from writing_assistant.episode import CallRecord, RolloutEvidence
    from writing_assistant.llm.client import LLMClient

MAX_TOKENS = 8192
PROMPTS = {path.stem: path.read_text(encoding="utf-8") for path in sorted((Path(__file__).parent / "rubrics").glob("*.md"))}
_SUMMARIZE = "Retain which turns and file revisions were inspected, the evidence they supplied, and draft findings with citations. Do not reread inspected material unless needed."


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TurnScope(_Output):
    turn: int


class TurnCitation(TurnScope):
    note: str


class FileReference(_Output):
    path: str
    revision: int


class _Finding[Scope](_Output):
    covers: Scope
    actor: str | None = None
    dimension: Literal["output", "thinking"]
    criterion: str
    cites: list[TurnCitation] = Field(default_factory=list)
    evidence: list[FileReference] = Field(default_factory=list)


class ScoredFinding[Scope](_Finding[Scope]):
    value: Annotated[int, Field(strict=True, ge=0, le=2)]


class UnscoredFinding[Scope](_Finding[Scope]):
    unscored: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Findings[Scope](_Output):
    """Each finding has a score or an unscored reason, never both."""

    findings: list[ScoredFinding[Scope] | UnscoredFinding[Scope]] = Field(min_length=1)


def version(use: str) -> str:
    return f"{use}-{hashlib.sha256(PROMPTS[use].encode()).hexdigest()[:8]}"


async def findings(
    client: LLMClient, endpoint: str, use: str, ev: RolloutEvidence, turn: int | None = None,
) -> tuple[list[dict[str, Any]], list[CallRecord]]:
    model = build_model(client, endpoint)
    tools = RolloutTools(ev, turn)
    records: list[CallRecord] = []
    agent = Agent(
        model, system_prompt=PROMPTS[use], toolsets=[MCPToolset(tools.server)],
        capabilities=[traced_compaction(client, endpoint, model, MAX_TOKENS, records.append, summary_instructions=_SUMMARIZE, keep_messages=4)],
        output_type=Findings[Literal["task"]] if turn is None else Findings[TurnScope], retries=2, model_settings={"temperature": TEMPERATURE, "max_tokens": MAX_TOKENS},
    )
    scope = "task" if turn is None else TurnScope(turn=turn)

    @agent.output_validator
    def validate(output: Findings) -> Findings:
        for finding in output.findings:
            if finding.covers != scope or finding.actor not in (None, ev.actor):
                raise ModelRetry("Score only the requested actor and scope.")
            if any(c.turn not in tools.turns for c in finding.cites):
                raise ModelRetry("Cite only a turn_idx from this judgment's rollout.")
            if any((e.path, e.revision) not in tools.revisions for e in finding.evidence):
                raise ModelRetry("Cite only a file revision available in this judgment's rollout.")
        return output

    try:
        result = await agent.run(
            f"Judge {ev.actor!r} on " + ("the whole task." if turn is None else f"turn {turn} (turn_idx)."),
            usage_limits=UsageLimits(request_limit=16),
        )
    except DeliveryCutoff:
        reason = "unparseable" if records[-1].finish_reason == "unparseable_tool_call" else "truncated"
        raise Unscored(reason, records) from None
    except UsageLimitExceeded:
        raise Unscored("truncated", records) from None
    except UnexpectedModelBehavior:
        raise Unscored(why_unanswered(records[-1]) if records else "unparseable", records) from None
    return [f.model_dump(mode="json", exclude_none=True) for f in result.output.findings], records
