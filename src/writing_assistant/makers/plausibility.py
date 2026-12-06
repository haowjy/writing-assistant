"""Find concrete story blockers, not reasons to prefer one premise over another."""

import json
import re
from typing import Literal

from pydantic import BaseModel, field_validator, model_validator
from pydantic_ai import Agent, PromptedOutput

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model


class _Check(BaseModel):
    issue: Literal["none", "canon", "state", "setup", "duplicate"]
    reason: str = ""

    @field_validator("issue", mode="before")
    @classmethod
    def _clean_issue(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return re.sub(r"[\u200b-\u200f\ufeff]", "", value).strip().strip(".,;:'\"").casefold()

    @model_validator(mode="after")
    def _check_reason(self) -> "_Check":
        self.reason = " ".join(self.reason.split())[:300]
        if self.issue != "none" and not self.reason:
            raise ValueError("reason is required when issue is not 'none'")
        return self


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w{3,}", text.casefold()))


def inspectable(at: Episode, path: str) -> bool:
    """The Task Maker can inspect cast-restricted files, but not files closed to all actors."""
    return at.file_readers(path) != []


async def assess(client: LLMClient, endpoint: str, at: Episode, row: Task, context: str,
                 existing: dict[str, dict], batch: dict[str, dict], *, seed: int) -> tuple[str, str]:
    """Return `(issue, reason)` from the plausibility check (`issue == 'none'` when accepted)."""
    request = row.payload["request"]
    words = _words(f"{row.payload['title']} {request}")
    nearby = []
    for name, prior in existing.items():
        previous = prior.get("request")
        if not isinstance(previous, str):
            continue
        overlap = len(words & _words(f"{prior.get('title', '')} {previous}"))
        if overlap:
            nearby.append((overlap, name, {k: prior.get(k) for k in ("kind", "title", "request")}))
    related = {name: prior for _, name, prior in sorted(nearby, reverse=True)[:12]} | batch
    # The inspection notes guide the check; show the actual recent lines and referenced
    # files too, so a draft need not be rejected on the strength of a summary alone.
    paths = list(dict.fromkeys(row.payload.get("requires", [])))[:4]
    files = {path: text for path, text in at.files.items() if inspectable(at, path)}
    evidence = {"files": sorted(files),
                "excerpts": {path: files[path][:2000] for path in paths if path in files},
                "recent_lines": [e.data["text"][:350] for e in at.events if e.kind == "say"][-4:]}
    model = build_model(client, endpoint, seed=seed)
    agent = Agent(model, output_type=PromptedOutput(_Check), retries=2,
                  model_settings=agent_settings(client, endpoint, max_tokens=6144, temperature=0.2))
    result = await agent.run(
        "Check whether this task can happen at the checkpoint. Reject only on a concrete blocker: "
        "a false fact or unintroduced reference (canon), an already settled or contradicted state (state), "
        "actors who cannot plausibly meet or a repair with no thread to fix (setup), or the same dramatic task "
        "as an existing proposal (duplicate). Cite the conflicting fact or name the duplicate in one line. "
        "Call it a duplicate only if it sets up the same choice or asks for the same deliverable at an equivalent moment. "
        "Different assignments about the same thread are not duplicates. New developments and intentional introductions "
        "are allowed. Never reject for darkness, strangeness, genre or taste. Return issue=none when uncertain.\n\n"
        f"Checkpoint notes:\n{context}\n\nCheckpoint evidence:\n{json.dumps(evidence, ensure_ascii=False)}"
        f"\n\nCandidate ({row.kind}):\n{json.dumps(row.payload, ensure_ascii=False)}"
        f"\n\nOther situations (ID, kind, title, request):\n{json.dumps(related, ensure_ascii=False)}"
    )
    check = result.output
    return check.issue, " ".join(check.reason.split())


async def rejection(client: LLMClient, endpoint: str, at: Episode, row: Task, context: str,
                    existing: dict[str, dict], batch: dict[str, dict], *, seed: int) -> str | None:
    issue, reason = await assess(client, endpoint, at, row, context, existing, batch, seed=seed)
    return reason if issue != "none" else None
