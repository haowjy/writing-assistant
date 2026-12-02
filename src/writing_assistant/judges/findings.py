"""Read a rollout through tools and return typed findings.

Each finding names its scope, actor (optional), dimension and criterion; it has a
value of 0, 1 or 2 or a reason it went unscored. Cites and evidence point to turns
and file revisions. The judgment stores the model calls that contain their text.
"""

from __future__ import annotations

import hashlib
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, StringConstraints
from pydantic_ai import Agent, ModelRetry, RunContext, UsageLimits
from pydantic_ai.capabilities import Hooks
from pydantic_ai.exceptions import UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.mcp import MCPToolset

from writing_assistant.judges.citations import check_cite
from writing_assistant.judges.reply import TEMPERATURE, Unscored, why_unanswered
from writing_assistant.judges.rollout_tools import RolloutTools
from writing_assistant.llm.agent import DEFAULT_MAX_TOKENS, DeliveryCutoff, traced_compaction
from writing_assistant.llm.models import agent_settings, build_model

if TYPE_CHECKING:
    from writing_assistant.episode import CallRecord, RolloutEvidence
    from writing_assistant.llm.client import LLMClient

_CREDIT = "Only credit file changes confirmed by diff_file/read_file and lines actually delivered; never credit failed or unapplied tool calls."
PROMPTS = {path.stem: path.read_text(encoding="utf-8") for path in sorted((Path(__file__).parent / "rubrics").glob("*.md"))}
_SUMMARIZE = "Retain which turns and file revisions were inspected, the evidence they supplied, and draft findings with citations. Do not reread inspected material unless needed."


class FindingsLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    max_tokens: PositiveInt = DEFAULT_MAX_TOKENS
    request_limit: PositiveInt = 16
    max_references: NonNegativeInt | None = None


class _Output(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TurnScope(_Output):
    turn: int


class TurnCitation(TurnScope):
    quote: str = Field(min_length=1, description="A 5–25 word verbatim excerpt from the turn’s reply, thinking, or tool call.")
    note: str = Field(description="Explain how the quote supports the finding.")


class FileReference(_Output):
    path: str
    revision: int


class _Finding[Scope, Cites, Evidence](_Output):
    covers: Scope
    actor: str | None = None
    dimension: Literal["output", "thinking"]
    criterion: str
    summary: str = Field(description="One sentence stating the score decision and its decisive reason.")
    cites: Cites = Field(default_factory=list)
    evidence: Evidence = Field(default_factory=list)


class ScoredFinding[Scope, Cites, Evidence](_Finding[Scope, Cites, Evidence]):
    value: Annotated[int, Field(strict=True, ge=0, le=2)]


class UnscoredFinding[Scope, Cites, Evidence](_Finding[Scope, Cites, Evidence]):
    unscored: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Findings[Scope, Cites, Evidence](_Output):
    """Each finding has a score or an unscored reason, never both."""

    findings: list[ScoredFinding[Scope, Cites, Evidence] | UnscoredFinding[Scope, Cites, Evidence]] = Field(min_length=1)


@cache
def _output_type(for_turn: bool, max_references: int | None) -> type[Findings]:
    limit = Field(max_length=max_references)
    return Findings[
        TurnScope if for_turn else Literal["task"],
        Annotated[list[TurnCitation], limit],
        Annotated[list[FileReference], limit],
    ]


def _system_prompt(use: str) -> str:
    return PROMPTS[use] + "\n" + _CREDIT


def version(use: str, limits: FindingsLimits = FindingsLimits()) -> str:
    fingerprint = _system_prompt(use) + "\n" + limits.model_dump_json()
    return f"{use}-{hashlib.sha256(fingerprint.encode()).hexdigest()[:8]}"


async def findings(
    client: LLMClient, endpoint: str, use: str, ev: RolloutEvidence, turn: int | None = None, *, limits: FindingsLimits,
) -> tuple[list[dict[str, Any]], list[CallRecord]]:
    model = build_model(client, endpoint)
    tools = RolloutTools(ev, turn)
    records: list[CallRecord] = []
    requests = 0

    def count_judge_request(ctx, request_context):
        # The summarizer runs its own agent. Keep its usage and trace, but count only
        # steps of this agent toward the judgment limit.
        nonlocal requests
        if requests >= limits.request_limit:
            raise UsageLimitExceeded(f"Judge exceeded {limits.request_limit} model requests.")
        requests += 1
        return request_context

    def fail_tool(ctx, name, error):
        if ctx.last_attempt:
            records[-1].ext["tool_failure"] = {"name": name, "error": str(error)}
            raise Unscored("tool_failure", records) from error
        raise error

    def invalid_arguments(ctx, *, call, tool_def, args, error):
        fail_tool(ctx, call.tool_name, error)

    async def call_tool(ctx, call, name, args):
        try:
            return await call(name, args)
        except ModelRetry as error:
            fail_tool(ctx, name, error)

    agent = Agent(
        model, system_prompt=_system_prompt(use),
        toolsets=[MCPToolset(tools.server, process_tool_call=call_tool)],
        capabilities=[
            Hooks(before_model_request=count_judge_request, tool_validate_error=invalid_arguments),
            traced_compaction(client, endpoint, model, limits.max_tokens, records.append, summary_instructions=_SUMMARIZE, keep_messages=4),
        ],
        output_type=_output_type(turn is not None, limits.max_references), retries=2,
        model_settings=agent_settings(client, endpoint, max_tokens=limits.max_tokens, temperature=TEMPERATURE),
    )
    scope = "task" if turn is None else TurnScope(turn=turn)

    def checked(output: Findings) -> tuple[list[dict[str, Any]], list[str]]:
        rows, problems = [], []
        for finding in output.findings:
            row = finding.model_dump(mode="json", exclude_none=True)
            issues = []
            for cite in row["cites"]:
                turn_idx = cite["turn"]
                cited_turn = tools.turns.get(turn_idx)
                cite.update(check_cite(cited_turn, cite["quote"], cite["note"],
                                       thinking=finding.dimension == "thinking"
                                       or (cited_turn is not None and cited_turn.actor != ev.actor)))
                if not cite["turn_exists"]:
                    issues.append(f"Turn {turn_idx} does not exist in this judgment. Replace or remove that citation.")
                issues.extend(
                    f"Quote {q['quote']!r} in turn {turn_idx} "
                    + ("appears only in private thinking. Cite delivered lines or file text." if q["in_thinking"]
                       else "does not match that turn. Replace it with an exact excerpt.")
                    for q in cite["unbacked"]
                )
            for ref in finding.evidence:
                if ref.path not in tools.opened:
                    issues.append(f"You cited {ref.path!r} without opening it. Call read_file or diff_file on it, or remove the citation.")
                elif (ref.path, ref.revision) not in tools.revisions:
                    issues.append(f"Revision {ref.revision} of {ref.path!r} is unavailable. Cite an available revision or remove the citation.")
            if issues:
                row.pop("value", None)
                row["unscored"] = "unverified_citation"
                problems.extend(issues)
            rows.append(row)
        return rows, problems

    rows: list[dict[str, Any]] = []

    @agent.output_validator
    def validate(ctx: RunContext[None], output: Findings) -> Findings:
        if any(f.covers != scope or f.actor not in (None, ev.actor) for f in output.findings):
            expected = scope if turn is None else {"turn": turn}
            raise ModelRetry(f"Every finding must set covers={expected!r} and actor={ev.actor!r} (or omit actor). "
                             "Do not score other actors or emit individual turn findings for a task.")
        nonlocal rows
        rows, problems = checked(output)
        if problems and not ctx.last_attempt:
            raise ModelRetry(" ".join(problems))
        return output

    try:
        await agent.run(
            f"Judge {ev.actor!r} on " + ("the whole task." if turn is None else f"turn {turn} (turn_idx)."),
            usage_limits=UsageLimits(request_limit=None),
        )
    except DeliveryCutoff:
        reason = "unparseable" if records[-1].finish_reason == "unparseable_tool_call" else "truncated"
        raise Unscored(reason, records) from None
    except UsageLimitExceeded:
        raise Unscored("truncated", records) from None
    except UnexpectedModelBehavior:
        raise Unscored(why_unanswered(records[-1]) if records else "unparseable", records) from None
    return rows, records
