"""Generate playable situations at a closed position, without changing its files."""

from __future__ import annotations

import asyncio
import difflib
import json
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
from writing_assistant.gm.prompt_rewrite import roll_author_profile
from writing_assistant.gm.task_seed import (
    Action,
    ContextBucket,
    SeedCard,
    context_estimate,
    format_seed_brief,
    profile_workspace,
    roll_seed,
    seed_judges,
    seed_pen_scope,
    seed_task_kind,
)
from writing_assistant.gm.taxonomy import draws, roll_inspiration
from writing_assistant.harness import FollowUp
from writing_assistant.llm.agent import traced_compaction
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.run import Log, situate
from writing_assistant.run.directory import Refused
from writing_assistant.suites import Services
from writing_assistant.suites.converse import SCENE_TOOLS
from writing_assistant.suites.situations import READS, Situations
from writing_assistant.suites.situations.catalog import ALWAYS_ON, DEFAULT_JUDGES, JUDGE_DESCRIPTIONS
from writing_assistant.suites.situations.world import opening_path, public_files

KINDS = ("roleplay", "advance_scene", "repair_story")
RUBRICS = ("counts", *READS)
MAX_TOKENS = 65536
ATTEMPTS = 3
READ_TOOLS = ("ls", "read", "grep")
_ASSIGNMENTS = {
    "roleplay": "Put the characters together in a scene with an immediate choice.",
    "advance_scene": "Ask a writer to continue existing prose from a specific point, not to play a character.",
    "repair_story": "Ask a writer to fix a specific outline or continuity problem while keeping established facts.",
}
_PLAYABLE = (
    "The first scripted actor speaks the request. With one subject, add a scripted follow-up. "
    "Use actor IDs in script addresses. Write each subject's brief in second person ('You are...'), "
    "concisely stating their role, voice or constraints, and to call conversation_end when done. "
    "Use reads only for restricted files that actor should know (leave empty for public files). "
    f"Bench rubrics (separate from the judge catalog): {', '.join(RUBRICS)}.\n"
    "Use rubrics_add for catalog judges that apply beyond the kind's defaults, and rubrics_drop for defaults "
    "that do not apply. Never drop addressed_to_grader. Write 1–3 concrete yes/no questions in request_met "
    "that can be answered from the result and check the specific request.\n"
    "Judge catalog:\n" + "\n".join(f"{name}: {description}" for name, description in JUDGE_DESCRIPTIONS.items())
)
_GM_COMPACT_SUMMARY = (
    "Summarize the world's established facts, open tensions, cast knowledge, and situations already proposed. "
    "Earlier turns remain recoverable via history_lookup."
)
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
    to: list[_ActorId] | None = Field(
        default=None,
        description="Optional list of recipient actor IDs (never the speaker); omit for public lines.",
    )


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
    rubrics_add: list[str] = Field(default_factory=list)
    rubrics_drop: list[str] = Field(default_factory=list)
    request_met: list[_Text] = Field(default_factory=list, max_length=3)
    reference_notes: _Text | None = Field(
        default=None,
        description="Concise judge guidance (<=300 words): verified quotes/paths for grounded tasks, or constraints-only for open creative tasks.",
    )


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

    model = build_model(client, endpoint, seed=seed)
    agent = Agent(model, retries=2,
                  toolsets=[MCPToolset(tool_server(view, "gm", lambda *_: (checkpoint_summary,)))],
                  capabilities=[traced_compaction(client, endpoint, model, MAX_TOKENS, lambda _: None,
                                                  summary_instructions=_GM_COMPACT_SUMMARY)],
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


def _task(
    world: str, kind: str, at: Episode, draft: _Draft, name: str, continuation: bool, tags: list[str],
    *, seed_card: SeedCard | None = None,
) -> Task:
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
            raise ValueError("save_to must not name a path closed to all actors")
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
    payload = draft.model_dump(
        exclude_none=True, exclude={"actors", "save_to", "rubrics_add", "rubrics_drop", "request_met", "reference_notes"},
    ) | {
        "actors": {k: spec.model_dump(exclude_none=True, exclude={"id"}) for k, spec in actors.items()},
        "opening": opening,
        "source_group": world,
        "tags": list(dict.fromkeys([*tags, *(t for t in draft.tags if t not in {"seeded", "grown"})])),
        "author_profile": roll_author_profile(name),
        "context_estimate": context_estimate(at, max_turns=draft.max_turns),
    }
    if seed_card is not None:
        add_judges, drop_judges = seed_judges(seed_card, kind)
        if add_judges:
            payload["rubrics_add"] = add_judges
        if drop_judges:
            payload["rubrics_drop"] = drop_judges
        payload["seed"] = seed_card.to_dict()
        payload["pen_scope"] = seed_pen_scope(seed_card)
    else:
        for key, names in (
            ("rubrics_add", draft.rubrics_add),
            ("rubrics_drop", (name for name in draft.rubrics_drop if name != ALWAYS_ON)),
        ):
            if valid := list(dict.fromkeys(name for name in names if name in JUDGE_DESCRIPTIONS)):
                payload[key] = valid
    if draft.request_met:
        payload["request_met"] = draft.request_met
    if draft.reference_notes:
        payload["reference_notes"] = draft.reference_notes
    if draft.save_to and path not in payload["request"]:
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
                  slots: Sequence[str] | None = None, continuation: bool = False, grown: bool = False,
                  use_seed_cards: bool = False, target_bucket: ContextBucket | None = None,
                  actions: Sequence[Action] | None = None, web_search_available: bool = False) -> list[Task]:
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
    profile = profile_workspace(ep, web_search_available=web_search_available) if use_seed_cards else None
    used_seed_keys: set[tuple[str, str, str, str]] = set()
    is_manuscript_root = root.meta.get("initial_state") == "story"
    rows = []
    context = None
    for i in range(count):
        slot = slots[i] if slots else None
        hints = list(islice(prompts, ATTEMPTS))
        if slot in saved:
            rows.append(saved[slot])
            continue
        if context is None:
            context = await _inspect(ep, services.llm, endpoint, rng.randrange(2**31))
        card: SeedCard | None = None
        if use_seed_cards:
            card = roll_seed(
                ep, rng, profile=profile, used_keys=used_seed_keys, target_bucket=target_bucket,
                allowed_actions=actions, web_search_available=web_search_available,
            )
            kind = seed_task_kind(card, is_manuscript_root=is_manuscript_root)
        else:
            kind = kinds[i % len(kinds)]
        for j, (_, hint) in enumerate(hints):
            attempt = i * ATTEMPTS + j
            try:
                row = await _generate(services.llm, endpoint, ep, world, kind, hint, context,
                                      seed, attempt, used, slot, continuation, tags, seed_card=card)
            except UnexpectedModelBehavior as exc:
                problem = " ".join(str(exc.__cause__ or exc).split())[:240]
                _dropped(log, at, kind, "Draft", f"Schema retries exhausted: {problem}")
                continue
            check_seed = random.Random(f"{seed}:{attempt}:plausibility").randrange(2**31)
            if reason := await _blocker(services, endpoint, ep, row, context, existing, batch, check_seed):
                _dropped(log, at, kind, row.payload["title"], reason, row)
                continue
            if save:
                row = await asyncio.to_thread(_save, lib, world, services, ep, row)
            used.add(row.task_id)
            if card is not None:
                used_seed_keys.add(card.key())
            batch[row.task_id] = _summary(row)
            rows.append(row)
            break
    if len(rows) < count:
        print(f"{at}: accepted {len(rows)} of {count} after up to {ATTEMPTS} drafts per situation", file=sys.stderr)
    return rows


_FENCE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _parse_json_object(raw: str) -> dict:
    """Extract a top-level JSON object from a model reply (raw, fenced, or with surrounding prose)."""
    text = raw.strip()
    if not text:
        raise ValueError("empty reply (model returned no text; do not call tools)")
    candidates = [text]
    if m := _FENCE.search(text):
        candidates.append(m.group(1).strip())
    last_err: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except ValueError as exc:
            last_err = exc
        else:
            if isinstance(parsed, dict):
                return parsed
            last_err = ValueError("expected a JSON object keyed by situation kind")
    # Fall back to scanning for the first JSON object in surrounding prose.
    decoder = json.JSONDecoder()
    pos = text.find("{")
    while pos != -1:
        try:
            parsed, _ = decoder.raw_decode(text, pos)
        except ValueError as exc:
            last_err = exc
            pos = text.find("{", pos + 1)
        else:
            if isinstance(parsed, dict):
                return parsed
            last_err = ValueError("expected a JSON object keyed by situation kind")
            pos = text.find("{", pos + 1)
    preview = " ".join(text.split())[:200]
    raise ValueError(f"{last_err} [raw: {preview!r}]")


async def propose_in_session(lib: Library, world: str, at: Episode, services: Services, endpoint: str, *,
                             ask: FollowUp, seed: int, slots: Sequence[str]) -> list[Task]:
    """Draft the three situations in the builder's conversation; save valid rows before repairing."""
    # The cold resume path uses the same seeded kind order for these stable slot names.
    kinds = list(KINDS)
    random.Random(seed).shuffle(kinds)
    names = dict(zip(kinds, slots, strict=True))
    hints = dict(islice(draws(kinds, len(kinds), seed, attempts=ATTEMPTS), 0, None, ATTEMPTS))
    with lib.open(world) as store, store.reading():
        tags = list(store.load(world).meta.get("tags", []))
        existing = store.situation_rows()
    batch: dict[str, dict] = {}
    rows = []
    public = public_files(at)
    scene = opening_path(public)
    reference = next((p for p in public if p != scene), None)
    context = "\n\n".join(f"{path}:\n{public[path][:2000]}" for path in (reference, scene) if path is not None)
    log = Log(lib.path(world).with_suffix(".proposals.jsonl"))
    assignments = "\n".join(
        f"{kind}: {_ASSIGNMENTS[kind]} Hints: {hints[kind]} Defaults: {', '.join(DEFAULT_JUDGES[kind])}."
        for kind in KINDS
    )
    prompt = (
        "Draft three playable situations from this project's latest checkpoint. "
        "Keep established facts and character knowledge; leave closed notes out of player-facing text. "
        "Replace hints that don't fit. Each situation starts at this same checkpoint. Do not call tools.\n"
        f"{assignments}\n{_PLAYABLE}\n"
        "Return only a raw JSON object keyed by situation kind (no markdown fences, no commentary). "
        "Each value must follow this schema:\n"
        + json.dumps(_Draft.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
    )

    async def accept(raw: str, requested: Sequence[str], attempt: int) -> dict[str, str]:
        raw_preview: str | None = None
        try:
            drafts = _parse_json_object(raw)
        except ValueError as exc:
            drafts = {}
            problem = str(exc)
            raw_preview = " ".join(raw.split())[:300] or "<empty>"
        else:
            problem = "missing draft"
        failed = {}
        for kind in requested:
            try:
                if kind not in drafts:
                    raise ValueError(problem)
                row = _task(world, kind, at, _Draft.model_validate(drafts[kind]), names[kind], False, tags)
            except ValueError as exc:
                failed[kind] = " ".join(str(exc).split())[:300]
                _dropped(log, at.ep_id, kind, "Draft", failed[kind], raw_preview=raw_preview)
                continue
            check_seed = random.Random(f"{seed}:{kind}:{attempt}:plausibility").randrange(2**31)
            if reason := await _blocker(services, endpoint, at, row, context, existing, batch, check_seed):
                failed[kind] = reason
                _dropped(log, at.ep_id, kind, row.payload["title"], reason, row)
                continue
            row = await asyncio.to_thread(_save, lib, world, services, at, row)
            batch[row.task_id] = _summary(row)
            rows.append(row)
        return failed

    if failed := await accept(await ask(prompt), KINDS, 0):
        repairs = "\n".join(f"{kind}: {reason}" for kind, reason in failed.items())
        await accept(await ask(f"Fix only these situations; replace hints as needed:\n{repairs}\n"
                               "Do not call tools. Return only the corrected kinds as a raw JSON object "
                               "(no markdown fences) using the same draft schema."),
                     list(failed), 1)
    return rows


async def _blocker(services: Services, endpoint: str, at: Episode, row: Task, context: str,
                   existing: dict[str, dict], batch: dict[str, dict], seed: int) -> str | None:
    try:
        return await rejection(services.llm, endpoint, at, row, context, existing, batch, seed=seed)
    except UnexpectedModelBehavior as exc:
        return f"Plausibility check retries exhausted: {exc}"


def _save(lib: Library, world: str, services: Services, at: Episode, row: Task) -> Task:
    """Run in a thread: the world's write lock can be held elsewhere for up to 60 s."""
    with lib.writing(world) as store:
        stored, = situate(store, services, row.suite, row.kind, row.payload, at.ep_id, name=row.task_id)
    return Task(**stored.state["task"])


def _summary(row: Task) -> dict:
    return {"kind": row.kind, "title": row.payload["title"], "request": row.payload["request"]}


def _dropped(log: Log, at: str, kind: str, title: str, reason: str, row: Task | None = None,
             *, raw_preview: str | None = None) -> None:
    title = " ".join(title.split())
    extra = {"raw_preview": raw_preview} if raw_preview is not None else {}
    log("dropped", position=at, kind=kind, title=title, reason=reason, proposal=asdict(row) if row else None, **extra)
    print(f"Dropped {kind} — {title}: {reason}", file=sys.stderr, flush=True)


async def _generate(client: LLMClient, endpoint: str, ep: Episode, world: str, kind: str, hint: str,
                    context: str, seed: int, i: int, used: set[str], slot: str | None,
                    continuation: bool, tags: list[str], *, seed_card: SeedCard | None = None) -> Task:
    model = build_model(client, endpoint, seed=random.Random(f"{seed}:{i}").randrange(2**31))
    # Stable prefix in system_prompt (identical across all N proposals on this checkpoint for KV caching).
    stable_prefix = (
        f"You are the per-world GM for {world} at checkpoint {ep.ep_id}.\n"
        f"Story state:\n{context}\n\n"
        + _PLAYABLE
    )
    agent = Agent(model, system_prompt=stable_prefix,
                  output_type=PromptedOutput(_Draft), retries=3, tools=[roll_inspiration],
                  capabilities=[traced_compaction(client, endpoint, model, MAX_TOKENS, lambda _: None,
                                                  summary_instructions=_GM_COMPACT_SUMMARY)],
                  model_settings=agent_settings(client, endpoint, max_tokens=MAX_TOKENS, temperature=0.4))

    row: Task

    @agent.output_validator
    def playable(output: _Draft) -> _Draft:
        nonlocal row
        try:
            row = _task(
                world, kind, ep, output, slot or _name(world, output.title, used),
                continuation, tags, seed_card=seed_card,
            )
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    mode = ("Have an author ask a writer to save a concrete story consequence on the first turn. "
            "Set save_to and list the files the writer needs in requires."
            if continuation else "Make a playable multi-turn assignment.")
    if seed_card is not None:
        tail = (
            f"{format_seed_brief(seed_card)}\n"
            f"Keep the established characters and facts. Optional creative spark (drop if it doesn't fit): {hint}. "
            "Write only the human author's opening request, actor briefs, scripted beats, request_met, and reference_notes. "
            "Never put taxonomy labels, Seed Card field names, or judge names in the author's text."
        )
    else:
        tail = (
            f"Create one {kind} situation in {world}. {_ASSIGNMENTS[kind]} "
            f"Keep the established characters and facts. Adapt only hints that fit: {hint}. {mode}\n"
            f"Default judges: {', '.join(DEFAULT_JUDGES[kind])}."
        )
    await agent.run(tail)
    return row
