"""Generate playable situations at a closed position, without changing its files."""

from __future__ import annotations

import difflib
import random
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from itertools import islice
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from pydantic_ai import Agent, ModelRetry, PromptedOutput
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.mcp import MCPToolset

from writing_assistant.episode import Episode, norm_path
from writing_assistant.episode.library import Library
from writing_assistant.episode.model import files_at
from writing_assistant.episode.store import Task
from writing_assistant.episode.tools import WORKSPACE_TOOLS, path_blocked, tool_server
from writing_assistant.gm.plausibility import inspectable, rejection
from writing_assistant.gm.taxonomy import draws
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.run import Log, situate
from writing_assistant.run.directory import Refused
from writing_assistant.suites import Services
from writing_assistant.suites.converse import SCENE_TOOLS
from writing_assistant.suites.situations import READS, Situations

KINDS = ("roleplay", "advance_scene", "repair_story")
RUBRICS = ("counts", *READS)
MAX_TOKENS = 8192
ATTEMPTS = 3
READ_TOOLS = ("list_files", "read", "grep")
_WRITES = {"write", "edit"}
_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_ActorId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class _DraftModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Actor(_DraftModel):
    id: _ActorId
    cast: Literal["scripted", "subject"]
    name: _Text | None = None
    brief: _Text | None = None
    reads: list[str] = Field(default_factory=list, description="Restricted paths this actor may read.")
    tools: list[str] | None = None


class _Line(_DraftModel):
    say: _Text
    to: list[_ActorId] | None = None


class _Draft(_DraftModel):
    title: _Text
    tags: list[_Text] = Field(min_length=1, max_length=5)
    request: _Text = Field(description="The opening line spoken to the other actors.")
    actors: list[_Actor] = Field(min_length=2, description="Actors in speaking order; include a subject.")
    script: list[_Line] = Field(default_factory=list, description="Scripted follow-up lines; do not repeat the request.")
    requires: list[str] = Field(default_factory=list, description="Existing paths the assignment relies on.")
    save_to: str | None = Field(default=None, description="Workspace path for a saved deliverable, if the task has one.")
    max_turns: int = Field(ge=4, le=12, description="All lines, including the opening and scripted lines.")
    rubrics: list[str] = Field(min_length=1)


def checkpoint(lib: Library, world: str, at: str, services: Services, *endpoints: str) -> Episode:
    with lib.open(world) as store, store.reading():
        if not store.is_closed(at):
            raise Refused(f"{world}: no closed episode named {at!r}")
        ep = store.load(at)
    # Growth chooses from these histories. The held-out split must never be used for that;
    # personal text must not be written to generated datasets or a story-reason log.
    if ep.split in {"test", "local_dev"}:
        raise Refused(f"{world}: the GM does not use {ep.split} worlds")
    for endpoint in endpoints:
        if endpoint not in services.llm.endpoints:
            raise Refused(f"unknown endpoint {endpoint!r}; models.toml has {sorted(services.llm.endpoints)}")
    return ep


def changed_files(before: dict[str, str], after: dict[str, str]) -> list[str]:
    return sorted(p for p in before.keys() | after.keys() if before.get(p) != after.get(p))


def diffs(before: dict[str, str], after: dict[str, str]) -> dict[str, str]:
    return {p: "\n".join(difflib.unified_diff(before[p].split("\n") if p in before else [],
                                               after[p].split("\n") if p in after else [],
                                               "before", "after", lineterm=""))
            for p in changed_files(before, after)}


def transcript(ep: Episode, *, last: int | None = None) -> list[dict]:
    names = ep.state.get("actor_names", {})
    lines = [{"speaker": names.get(e.actor, e.actor), **e.data} for e in ep.events if e.kind == "say"]
    return lines[-last:] if last is not None else lines


async def _inspect(at: Episode, client: LLMClient, endpoint: str, seed: int) -> str:
    view = at.begin(at.ep_id, at.task_id, at.suite)
    # The GM is the author, not one of the scene's actors. Change only its throwaway view.
    view.state.pop("file_acl", None)
    view.files = {p: text for p, text in view.files.items() if inspectable(at, p)}
    view.file_revs = {p: at.file_revs.get(p, 0) for p in view.files}
    view.actor_tools = {"gm": [*READ_TOOLS, "checkpoint_summary"]}

    def checkpoint_summary() -> dict:
        """List files, restricted paths, and the last scene's turns and file changes."""
        return {"files": sorted(view.files),
                "restricted_paths": sorted(p for p in view.files if at.file_readers(p) is not None),
                "recent_turns": transcript(at, last=8),
                "diffs": diffs({p: v[0] for p, v in files_at(at, 0).items() if inspectable(at, p)}, view.files)}

    agent = Agent(build_model(client, endpoint, seed=seed), retries=2,
                  toolsets=[MCPToolset(tool_server(view, "gm", lambda *_: (checkpoint_summary,)))],
                  model_settings=agent_settings(client, endpoint, max_tokens=MAX_TOKENS, temperature=0.4))

    @agent.output_validator
    def grounded(output: str) -> str:
        if view.files and not view.state.get("file_reads"):
            raise ModelRetry("Use read on a checkpoint file before summarizing.")
        return output

    result = await agent.run(
        f"Use checkpoint_summary and read the relevant files at {at.ep_id}. "
        f"Files: {', '.join(sorted(view.files)) or 'none'}. "
        "Summarize committed and settled events, open tensions, cast knowledge, and relevant file paths. Read the outline if there is one."
    )
    return result.output


def _task(world: str, kind: str, at: Episode, draft: _Draft, name: str, continuation: bool, tags: list[str]) -> Task:
    actors = {spec.id: spec for spec in draft.actors}
    if len(actors) != len(draft.actors):
        raise ValueError("actor IDs must be distinct")
    subjects = {a for a, spec in actors.items() if spec.cast == "subject"}
    if not subjects:
        raise ValueError("at least one actor must have cast subject")
    scripted = [a for a in actors if a not in subjects]
    opening = scripted[0] if scripted else next(iter(actors))
    if len(subjects) == 1 and len(draft.script) < 1:
        raise ValueError("a single subject needs a scripted follow-up")
    for i, entry in enumerate(draft.script):
        if entry.to is None:
            continue
        if not entry.to or set(entry.to) - actors.keys():
            raise ValueError(f"scripted lines must address actor IDs from {', '.join(actors)} or omit to")
        # The opening already spoke for the first scripted actor.
        if scripted and (speaker := scripted[(i + 1) % len(scripted)]) in entry.to:
            raise ValueError(f"script line {i + 1}: {speaker} cannot address itself")
    if set(draft.rubrics) - set(RUBRICS):
        raise ValueError(f"rubrics must come from {', '.join(RUBRICS)}")
    if len({(a.name or k).casefold() for k, a in actors.items()}) != len(actors):
        raise ValueError("actor names must be distinct")
    files = {p for p in at.files if inspectable(at, p)}
    for name_id, spec in actors.items():
        if spec.cast == "subject" and not spec.brief:
            raise ValueError(f"{name_id}: subject needs a brief")
        if missing := set(spec.reads) - files:
            raise ValueError(f"{name_id}: reads names missing files: {', '.join(sorted(missing))}")
        if bad := set(spec.tools or []) - set((*WORKSPACE_TOOLS, *SCENE_TOOLS)):
            raise ValueError(f"{name_id}: unknown tools: {', '.join(sorted(bad))}")
    if missing := set(draft.requires) - files:
        raise ValueError(f"requires names missing files: {', '.join(sorted(missing))}")
    if continuation and (not draft.save_to or (files and not draft.requires)):
        raise ValueError("a continuation must specify save_to and name the existing files it uses in requires")
    if draft.save_to:
        path = norm_path(draft.save_to)
        if not inspectable(at, path):
            raise ValueError("save_to must not name a held or closed path")
        if path_blocked(path, at.files):
            raise ValueError(f"save_to {path!r}: a file or directory is in the way")
        restricted = at.file_readers(path) is not None
        offered = (set(spec.tools if spec.tools is not None else WORKSPACE_TOOLS)
                   for a, spec in actors.items() if a in subjects and (not restricted or path in spec.reads))
        if path in at.files:
            if not any("read" in tools and _WRITES & tools for tools in offered):
                raise ValueError("an existing save_to file needs a subject with access, read, and write or edit")
        elif not any("write" in tools for tools in offered):
            raise ValueError("a new save_to file needs a subject with write")
    payload = draft.model_dump(exclude_none=True, exclude={"actors", "save_to"}) | {
        "actors": {k: spec.model_dump(exclude_none=True, exclude={"id"}) for k, spec in actors.items()},
        "opening": opening,
        "source_group": world,
        "tags": list(dict.fromkeys([*tags, *(t for t in draft.tags if t not in {"seeded", "grown"})])),
    }
    if draft.save_to:
        payload["request"] += f" Save the result in `{path}` before replying."
    row = Task(name, "situations", kind, at.split, list(at.state.get("work_ids", [])), payload)
    Situations().setup(row, None, at)
    return row


def _name(world: str, title: str, used: set[str]) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:64].rstrip("-") or "situation"
    base = name = f"{world}/{slug}"
    suffix = 2
    while name in used:
        name = f"{base}-{suffix}"
        suffix += 1
    return name


async def propose(lib: Library, world: str, at: str, services: Services, endpoint: str, count: int, *,
                  kinds: Sequence[str] = KINDS, seed: int = 0, save: bool = False,
                  slots: Sequence[str] | None = None, continuation: bool = False, grown: bool = False) -> list[Task]:
    """Return typed rows. With saved slots, reuse each already situated row on restart."""
    kinds = list(dict.fromkeys(kinds))
    if count < 1 or not kinds or set(kinds) - set(KINDS):
        raise ValueError(f"need a positive count and kinds from {', '.join(KINDS)}")
    if slots is not None and len(slots) != count:
        raise ValueError(f"expected {count} slots, got {len(slots)}")
    random.Random(seed).shuffle(kinds)
    ep = checkpoint(lib, world, at, services, endpoint)
    with lib.open(world) as store, store.reading():
        existing = store.situation_rows()
        root = ep if at == world else store.load(world)
        saved = {s: Task(**store.load(s).state["task"]) for s in (slots or ()) if s in existing}
    tags = list(root.meta.get("tags", []))
    if grown or "grown" in ep.state.get("task", {}).get("payload", {}).get("tags", []):
        tags.append("grown")
    used = set(existing)
    batch = {name: _summary(row) for name, row in saved.items()}
    log = Log(lib.path(world).with_suffix(".proposals.jsonl"))
    rng = random.Random(seed)
    prompts = draws(kinds, count, seed, attempts=ATTEMPTS)
    rows = []
    context = None
    for i in range(count):
        kind = kinds[i % len(kinds)]
        slot = slots[i] if slots else None
        hints = list(islice(prompts, ATTEMPTS))
        if slot in saved:
            rows.append(saved[slot])
            continue
        if context is None:
            context = await _inspect(ep, services.llm, endpoint, rng.randrange(2**31))
        for j, (_, hint) in enumerate(hints):
            attempt = i * ATTEMPTS + j
            try:
                row = await _generate(services.llm, endpoint, ep, world, kind, hint, context,
                                      seed, attempt, used, slot, continuation, tags)
            except UnexpectedModelBehavior as exc:
                problem = " ".join(str(exc.__cause__ or exc).split())[:240]
                _dropped(log, at, kind, "Draft", f"Schema retries exhausted: {problem}")
                continue
            check_seed = random.Random(f"{seed}:{attempt}:plausibility").randrange(2**31)
            try:
                reason = await rejection(services.llm, endpoint, ep, row, context, existing, batch, seed=check_seed)
            except UnexpectedModelBehavior as problem:
                _dropped(log, at, kind, row.payload["title"], f"Plausibility check retries exhausted: {problem}", row)
                continue
            if reason is not None:
                _dropped(log, at, kind, row.payload["title"], reason, row)
                continue
            if save:
                with lib.writing(world) as store:
                    stored, = situate(store, services, row.suite, row.kind, row.payload, at, name=row.task_id)
                row = Task(**stored.state["task"])
            used.add(row.task_id)
            batch[row.task_id] = _summary(row)
            rows.append(row)
            break
    if len(rows) < count:
        print(f"{at}: accepted {len(rows)} of {count} after up to {ATTEMPTS} drafts per situation", file=sys.stderr)
    return rows


def _summary(row: Task) -> dict:
    return {"kind": row.kind, "title": row.payload["title"], "request": row.payload["request"]}


def _dropped(log: Log, at: str, kind: str, title: str, reason: str, row: Task | None = None) -> None:
    title = " ".join(title.split())
    log("dropped", position=at, kind=kind, title=title, reason=reason, proposal=asdict(row) if row else None)
    print(f"Dropped {kind} — {title}: {reason}", file=sys.stderr, flush=True)


async def _generate(client: LLMClient, endpoint: str, ep: Episode, world: str, kind: str, hint: str,
                    context: str, seed: int, i: int, used: set[str], slot: str | None,
                    continuation: bool, tags: list[str]) -> Task:
    agent = Agent(build_model(client, endpoint, seed=random.Random(f"{seed}:{i}").randrange(2**31)),
                  output_type=PromptedOutput(_Draft), retries=3,
                  model_settings=agent_settings(client, endpoint, max_tokens=MAX_TOKENS, temperature=0.4))

    row: Task

    @agent.output_validator
    def playable(output: _Draft) -> _Draft:
        nonlocal row
        try:
            row = _task(world, kind, ep, output, slot or _name(world, output.title, used), continuation, tags)
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    mode = ("Have an author ask a writer to save a concrete story consequence on the first turn. "
            "Set save_to and list the files the writer needs in requires."
            if continuation else "Make a playable multi-turn assignment.")
    assignment = {
        "roleplay": "Put the characters together in a scene with an immediate choice.",
        "advance_scene": "Ask a writer to continue existing prose from a specific beat, not to play a character.",
        "repair_story": "Ask a writer to fix a specific outline or continuity problem while keeping established facts.",
    }[kind]
    await agent.run(
        f"At {ep.ep_id}, the story stands here:\n{context}\n\n"
        f"Create one {kind} situation in {world}. {assignment} "
        f"Keep the established characters and facts. Adapt only hints that fit: {hint}. {mode}\n"
        "The first scripted actor speaks the request. With one subject, add a scripted follow-up. "
        "Use actor IDs in script addresses. Use reads only for restricted files that actor should know. "
        f"Rubrics: {', '.join(RUBRICS)}."
    )
    return row
