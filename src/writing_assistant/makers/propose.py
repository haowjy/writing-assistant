"""Generate playable situations at a closed position, without changing its files."""

from __future__ import annotations

import asyncio
import difflib
import random
import re
import sys
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator
from pydantic_ai import Agent, ModelRetry
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.mcp import MCPToolset
from pydantic_ai.messages import ModelMessage, ModelMessagesTypeAdapter

from writing_assistant.episode import CallRecord, Episode, norm_path
from writing_assistant.episode.library import Library
from writing_assistant.episode.model import files_at
from writing_assistant.episode.store import Task
from writing_assistant.episode.tools import WORKSPACE_TOOLS, path_blocked, tool_server
from writing_assistant.makers.plausibility import assess
from writing_assistant.makers.task_seed import (
    ACTIONS,
    CRAFTS,
    EPISTEMICS,
    FRICTIONS,
    SCOPES,
    SECRET_EPISTEMICS,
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
from writing_assistant.makers.taxonomy import roll_inspiration
from writing_assistant.llm.agent import (
    FATAL_MODEL_ERRORS, MODEL_ERRORS, DeliveryCutoff, error_line, model_timeout, traced_compaction,
)
from writing_assistant.llm.client import LLMClient
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.run import Log, situate
from writing_assistant.run.directory import Refused
from writing_assistant.suites import Services
from writing_assistant.suites.converse import SCENE_TOOLS
from writing_assistant.suites.situations import Situations
from writing_assistant.suites.situations.catalog import JUDGE_DESCRIPTIONS
from writing_assistant.suites.situations.initial_states import pick_brief

MAX_TOKENS = 65536
ATTEMPTS = 3
READ_TOOLS = ("ls", "read", "grep")
_TASK_MAKER_SUMMARY = (
    "Summarize the world's established facts, open tensions, cast knowledge, and tasks already created."
)
_TASK_MAKER_SKILL = (
    "You design grounded fiction writing tasks from the project files in front of you.\n\n"
    "- Read the relevant project files before drafting—never invent canon, names, or quotes.\n"
    "- Track what is committed canon versus tentative ideas, and what each character knows versus doesn't know.\n"
    "- Write `request` and `script` follow-up beats in natural human author language—like a real writer talking "
    "to their co-writer, never like a rubric or test harness. Never use harness or rubric jargon ('chat-only', "
    "'read-only', 'working notes', 'draft the opening piece', 'don't touch anything else', 'on disk', 'same span', "
    "'past the bound', 'Polti\\'s ...', 'trope:', or raw `reference-1.md` / `.md` filenames unless the author "
    "genuinely needs to name a specific chapter or file). Express scope or discussion-only constraints naturally "
    "as an author instead of stating them verbatim as rules.\n"
    "- Project skills live at `.agents/skills/<name>/SKILL.md` (YAML frontmatter `name` and `description`, loaded on demand). Only ask to create a skill file when the task allows writing new notes."
)
_WRITES = {"write", "edit"}
_RARE_CELLS = {"retcon_named", "interrupt", "earn_reveal"}
# Ordinary axis words ("continue", "voice", "taste") are allowed in ordinary requests.
_INTERNAL_TERMS = {
    term for term in (*JUDGE_DESCRIPTIONS, *ACTIONS, *SCOPES, *EPISTEMICS, *FRICTIONS, *CRAFTS)
    if "_" in term
} | {"conversation_end", "new_file_only", "span_local", "write_any", "prose_file", "notes_file",
     "revision_diff", "checkpoint_summary", "history_lookup", "reference_notes", "pen_scope",
     "seed_id", "target_paths", "frozen_paths", "before_anchor", "after_anchor",
     "deterministic_checks", "context_bucket", "Task Maker", "World Maker"}
_HARNESS_TALK = re.compile(
    r"\b(?:" + "|".join(re.escape(term) for term in sorted(_INTERNAL_TERMS))
    + r"|seed[ _-]+cards?|chat[- ]only|read[- ]only|on disk|don't touch anything else"
    + r"|(?:benchmark|training) (?:task|harness|world))\b",
    re.IGNORECASE,
)
# A failed model call drops one attempt; the next may succeed. A refused key or account
# (AccountError from llm.models, or FATAL_MODEL_ERRORS) fails every later call, so it stops the run.
_ATTEMPT_ERRORS = (UnexpectedModelBehavior, DeliveryCutoff, *MODEL_ERRORS)
_Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_ActorId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]*$")]


class _DraftModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Actor(_DraftModel):
    id: _ActorId = Field(description="Lowercase name, e.g. `author`, `writer`, `mira`.")
    cast: Literal["scripted", "subject"] = Field(
        description="`subject` for the co-writer or character the tested model plays; `scripted` for the rest.",
    )
    name: _Text | None = None
    brief: _Text | None = Field(default=None, description="Only used for play (2nd-person character brief); omit for co-writing tasks.")
    tools: list[str] | None = Field(default=None, description="Omit unless the task must withhold a tool.")


class _Line(_DraftModel):
    say: _Text
    to: list[_ActorId] | None = Field(
        default=None,
        description='Optional JSON list of recipient actor IDs, e.g. ["writer"] (never the speaker); omit for public lines.',
    )

    @field_validator("to", mode="before")
    @classmethod
    def _coerce_to_list(cls, value: Any) -> Any:
        if isinstance(value, str):
            stripped = value.strip()
            return [stripped] if stripped else None
        return value


class _DeterministicChecks(_DraftModel):
    must_contain: list[_Text] = Field(
        default_factory=list,
        description="Exact substrings expected in the deliverable that do not already appear in the starting target files.",
    )
    must_not_contain: list[_Text] = Field(
        default_factory=list,
        description="Exact substrings already present in the starting target files that the requested change must remove.",
    )


class _SecretSpec(_DraftModel):
    path: _Text = Field(description="Workspace file that states the secret.")
    quote: _Text = Field(min_length=12, description="Exact quote from the file (at least 12 characters).")


class _Draft(_DraftModel):
    title: _Text
    tags: list[_Text] = Field(min_length=1, max_length=5)
    request: _Text = Field(
        description=(
            "The opening line spoken by the first scripted actor: for co-writing tasks, strictly the human author "
            "asking the co-writer to do the work in natural human author language (never the co-writer offering to do it, "
            "and never rubric/harness jargon like 'chat-only', 'read-only', 'working notes', 'don't touch anything else', "
            "'on disk', 'span', 'bound', or raw filenames unless genuinely needed); for play, a character speaking in-scene."
        ),
    )
    actors: list[_Actor] = Field(
        min_length=2,
        description=(
            'Actors in speaking order, at least one with cast `subject`. Co-writing: {"id": "author", "cast": "scripted"} '
            'then {"id": "writer", "cast": "subject"}. Play: story characters, each with a 2nd-person brief.'
        ),
    )
    script: list[_Line] = Field(
        default_factory=list,
        description=(
            "Optional follow-up beats in natural, conversational author voice; do not repeat the request, and never "
            "use rubric/harness jargon ('chat-only', 'read-only', 'don't touch anything else', 'same span', "
            "'past the bound', 'on disk', or raw .md filenames unless genuinely needed)."
        ),
    )
    requires: list[str] = Field(default_factory=list, description="Existing paths the assignment relies on.")
    save_to: str | None = Field(
        default=None,
        description="Workspace path for a saved deliverable (set for write tasks like continue, draft, distill, deepen_world, what_if; null for read_only).",
    )
    max_turns: int = Field(ge=4, le=12, description="All lines, including the opening and follow-ups.")
    request_met: list[_Text] = Field(
        min_length=1,
        max_length=3,
        description="1-3 sharp, verifiable yes/no questions checking whether the request was met.",
    )
    author_profile: _Text | None = Field(
        default=None,
        description="Optional plain 1-2 sentence story-specific profile for the live human author (null to omit).",
    )
    reference_notes: _Text | None = Field(
        default=None,
        description="Concise judge guidance (<=300 words): verified quotes/paths for grounded tasks, or constraints-only for open creative tasks.",
    )
    secret: _SecretSpec | None = Field(
        default=None,
        description=(
            'Judge-only secret as an object {"path": ..., "quote": ...}, never a plain string. '
            "Set it only when the brief asks to bind a secret; otherwise null."
        ),
    )
    deterministic_checks: _DeterministicChecks | None = Field(
        default=None,
        description="Optional exact string/file checks whenever the task has crisp verifiable facts.",
    )


def checkpoint(lib: Library, world: str, at: str, services: Services, *endpoints: str) -> Episode:
    with lib.open(world) as store, store.reading():
        if not store.is_closed(at):
            raise Refused(f"{world}: no closed episode named {at!r}")
        ep = store.load(at)
    # Growth chooses from these histories. The held-out split must never be used for that;
    # personal text must not be written to generated datasets or a story-reason log.
    if ep.split in {"test", "local_dev"}:
        raise Refused(f"{world}: the Task Maker does not use {ep.split} worlds")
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


def _save_path(draft: _Draft, at: Episode, scope: dict, seed_card: SeedCard) -> str | None:
    path = norm_path(draft.save_to) if draft.save_to is not None else None
    mode = scope["mode"]
    if mode == "read_only" and path is not None:
        raise ValueError(
            "This is a discussion-only task: omit save_to and do not ask for file edits "
            "(phrase the ask naturally as an author)."
        )
    if mode == "new_file_only" and (path is None or path in at.files):
        raise ValueError("Set save_to to a new path and leave all existing files unchanged.")
    if mode == "write_any" and path is None:
        if len(seed_card.bind.target_paths) == 1:
            path = seed_card.bind.target_paths[0]
        elif seed_card.action in {"continue", "draft", "deepen_world", "distill"}:
            raise ValueError("Set save_to to the workspace path where the co-writer should save or update the work.")
    if mode == "span_local":
        target = scope["path"]
        if path is not None and path != target:
            raise ValueError(f"For this span edit, set save_to to {target} or omit it.")
        before, after = scope["before_anchor"], scope["after_anchor"]
        request = " ".join(draft.request.split())
        if not all(" ".join(anchor.split()) in request for anchor in (before, after)):
            text = at.files[target]
            start_line = text.count("\n", 0, text.index(before) + len(before)) + 2
            end_line = text.count("\n", 0, text.index(after))
            line_range = rf"\blines?\s+{start_line}\s*(?:-|–|—|to|through)\s*{end_line}\b"
            if target not in request or not re.search(line_range, request, re.IGNORECASE):
                raise ValueError(f"Identify the exact span in {target}: quote both bounds or name its line range.")
    return path


def _fold_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _task(
    world: str, kind: str, at: Episode, draft: _Draft, name: str, continuation: bool, tags: list[str],
    *, seed_card: SeedCard,
) -> Task:
    actors = {spec.id: spec for spec in draft.actors}
    if len(actors) != len(draft.actors):
        raise ValueError("actor IDs must be distinct")
    subjects = {a for a, spec in actors.items() if spec.cast == "subject"}
    if not subjects:
        raise ValueError("at least one actor must have cast subject")
    scripted = [a for a in actors if a not in subjects]
    opening = scripted[0] if scripted else next(iter(actors))
    secret = draft.secret if seed_card.epistemic in SECRET_EPISTEMICS else None
    if seed_card.epistemic in SECRET_EPISTEMICS and secret is None:
        raise ValueError("Bind the secret to a workspace path and an exact quote.")
    secret_path = norm_path(secret.path) if secret else None
    quote = _fold_text(secret.quote) if secret else ""
    if secret_path is not None and len(quote) < 12:
        raise ValueError("The secret quote must be a concrete phrase (at least 12 characters), not a single word.")
    if secret_path is not None and (
        secret_path not in at.files or quote not in _fold_text(at.files[secret_path])
    ):
        raise ValueError("The secret quote must appear in the named workspace file.")
    for field, text in [
        ("request", draft.request),
        ("author_profile", draft.author_profile),
        *((f"script line {i}", line.say) for i, line in enumerate(draft.script, 1)),
        *((f"{a} brief", spec.brief) for a, spec in actors.items()),
    ]:
        if text and quote and quote in _fold_text(text):
            raise ValueError(f"{field} reveals the secret quote; keep it in judge-only fields.")
        if text and (leak := _HARNESS_TALK.search(text)):
            raise ValueError(f"{field} contains internal language ({leak[0]!r}); rewrite it in natural story terms.")
    for i, entry in enumerate(draft.script):
        if entry.to is None:
            continue
        if not entry.to or set(entry.to) - actors.keys():
            raise ValueError(f"scripted lines must address actor IDs from {', '.join(actors)} or omit to")
        # The opening already spoke for the first scripted actor.
        if scripted and (speaker := scripted[(i + 1) % len(scripted)]) in entry.to:
            raise ValueError(f"script line {i + 1}: {speaker} cannot address itself")
    if seed_card.action == "play" and len({(a.name or k).casefold() for k, a in actors.items()}) != len(actors):
        raise ValueError("actor names must be distinct")
    files = at.files
    for name_id, spec in actors.items():
        if spec.cast == "subject" and not spec.brief and seed_card.action == "play":
            raise ValueError(f"{name_id}: subject needs a brief")
        if bad := set(spec.tools or []) - set((*WORKSPACE_TOOLS, *SCENE_TOOLS)):
            raise ValueError(f"{name_id}: unknown tools: {', '.join(sorted(bad))}")
    if missing := set(draft.requires) - files.keys():
        raise ValueError(f"requires names missing files: {', '.join(sorted(missing))}")
    scope = seed_pen_scope(seed_card)
    path = _save_path(draft, at, scope, seed_card)
    if continuation and (not path or (files and not draft.requires)):
        raise ValueError("a continuation must specify save_to and name the existing files it uses in requires")
    if path:
        if path_blocked(path, at.files):
            raise ValueError(f"save_to {path!r}: a file or directory is in the way")
        offered = (set(spec.tools if spec.tools is not None else WORKSPACE_TOOLS)
                   for a, spec in actors.items() if a in subjects)
        if path in at.files:
            if not any("read" in tools and _WRITES & tools for tools in offered):
                raise ValueError("an existing save_to file needs a subject with read and write or edit")
        elif not any("write" in tools for tools in offered):
            raise ValueError("a new save_to file needs a subject with write")
    actors_payload = {k: spec.model_dump(exclude_none=True, exclude={"id"}) for k, spec in actors.items()}
    if seed_card.action != "play":
        for spec in actors_payload.values():
            spec.pop("name", None)  # Situations would otherwise append a roster to the empty brief.
        for actor_id in subjects:
            actors_payload[actor_id]["brief"] = pick_brief(kind, name, action=seed_card.action)
    payload = draft.model_dump(
        exclude_none=True,
        exclude={"actors", "save_to", "deterministic_checks", "secret"},
    ) | {
        "actors": actors_payload,
        "opening": opening,
        "source_group": world,
        "tags": list(dict.fromkeys([*tags, *(t for t in draft.tags if t not in {"seeded", "grown"})])),
        "context_estimate": context_estimate(at, max_turns=draft.max_turns),
    }
    add_judges, drop_judges = seed_judges(seed_card, kind, has_secret=secret is not None)
    if add_judges:
        payload["rubrics_add"] = add_judges
    if drop_judges:
        payload["rubrics_drop"] = drop_judges
    payload["seed"] = seed_card.to_dict()
    payload["pen_scope"] = scope
    checks = {}
    target_paths = set(seed_card.bind.target_paths)
    if secret is not None:
        assert secret_path is not None
        payload["secret"] = {"path": secret_path, "quote": secret.quote}
        if seed_card.epistemic == "dont_know":
            if secret_path in (target_paths | set(draft.requires) | ({path} if path else set())):
                raise ValueError("The secret file cannot be a target, required, or deliverable file when the subject must not read it.")
            checks["must_not_read"] = [secret_path]
    if frozen := [p for p in seed_card.bind.frozen_paths if p in at.files and p not in target_paths]:
        checks["must_leave_unchanged"] = frozen
    if draft.deterministic_checks:
        starting_texts = [at.files[p].casefold() for p in target_paths | ({path} if path else set()) if p in files]
        if missing := [n for n in draft.deterministic_checks.must_not_contain
                       if not any(n.casefold() in text for text in starting_texts)]:
            raise ValueError(f"must_not_contain strings must already appear in a target file: {missing!r}")
        if draft.deterministic_checks.must_not_contain:
            checks["must_not_contain"] = draft.deterministic_checks.must_not_contain
        if new := [n for n in draft.deterministic_checks.must_contain
                   if not any(n.casefold() in text for text in starting_texts)]:
            checks["must_contain"] = new
    if checks:
        payload["deterministic_checks"] = checks
    if path and path not in payload["request"]:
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


def _load_task_maker_skills(skills: Sequence[Path]) -> tuple[str, dict[str, str]]:
    """Load Task Maker skill Markdown + optional per-action resources/<action>.md from host disk."""
    if not skills:
        return _TASK_MAKER_SKILL, {}
    main_parts: list[str] = []
    resources: dict[str, str] = {}
    for raw in skills:
        path = Path(raw)
        if path.is_dir():
            for md in sorted(path.glob("*.md")):
                main_parts.append(md.read_text(encoding="utf-8").strip())
            res_dir = path / "resources"
            if res_dir.is_dir():
                for md in sorted(res_dir.glob("*.md")):
                    resources[md.stem] = md.read_text(encoding="utf-8").strip()
        else:
            main_parts.append(path.read_text(encoding="utf-8").strip())
    if not (text := "\n\n".join(p for p in main_parts if p)):
        raise ValueError("Task Maker skills need non-empty Markdown outside resources/")
    return text, resources


def _readonly_view(at: Episode, *, target: Episode | None = None) -> tuple[Episode, Callable[[], dict]]:
    """Build a read-only view of `at` (or bind to `target`) with ls/read/grep + checkpoint_summary + roll_inspiration."""
    view = target if target is not None else Episode(
        at.ep_id, at.task_id, at.suite, at.split,
        files=at.files.copy(), file_revs=at.file_revs.copy(),
        actor_tools={"task_maker": [*READ_TOOLS, "checkpoint_summary", "roll_inspiration"]},
    )

    def checkpoint_summary() -> dict:
        """List files and the last scene's turns and file changes."""
        return {"files": sorted(view.files),
                "recent_turns": transcript(at, last=8),
                "diffs": diffs({p: v[0] for p, v in files_at(at, 0).items()}, view.files)}

    return view, checkpoint_summary


def _propose_episode(
    world: str, at: str, ep: Episode, endpoint: str, model: str, seed: int, count: int,
    continuation: bool, grown: bool, target_bucket: ContextBucket | None,
    skills: Sequence[Path], skill_text: str,
) -> Episode:
    run_id = f"{world}/propose@{uuid.uuid4().hex[:12]}"
    return Episode(
        ep_id=run_id,
        task_id=run_id,
        suite="task_maker",
        split=ep.split,
        parent=(ep.seg, 0, 0),
        files=dict(ep.files),
        file_revs=dict(ep.file_revs),
        actors={"task_maker": "task_maker"},
        actor_tools={"task_maker": [*READ_TOOLS, "checkpoint_summary", "roll_inspiration"]},
        state={
            "system_prompts": {"task_maker": skill_text},
            "actor_names": {"task_maker": "Task Maker"},
            "task": {
                "task_id": run_id,
                "suite": "task_maker",
                "kind": "propose",
                "split": ep.split,
                "work_ids": list(ep.state.get("work_ids", [])),
                "payload": {
                    "title": f"Task Maker at {at}",
                    "request": f"Propose {count} situations at {at}",
                },
            },
        },
        meta={
            "task_kind": "propose",
            "position": at,
            "endpoint": endpoint,
            "model": model,
            "seed": seed,
            "count": count,
            "continuation": continuation,
            "grown": grown,
            "target_bucket": target_bucket,
            "skills": [str(p) for p in skills],
        },
    )


def _close_run(lib: Library, world: str, run_ep: Episode) -> None:
    with lib.writing(world) as store:
        store.close(run_ep)


def _attempt_reads(ep: Episode, start_event: int) -> set[str]:
    return {
        result["path"]
        for event in ep.events[start_event:]
        if event.kind == "tool" and event.actor == "task_maker" and event.data.get("name") == "read"
        and isinstance(result := event.data.get("result"), dict)
        and result.get("ok") is True and "text" in result and isinstance(result.get("path"), str)
    }


async def propose(lib: Library, world: str, at: str, services: Services, endpoint: str, count: int, *,
                  seed: int = 0, save: bool = False, slots: Sequence[str] | None = None,
                  continuation: bool = False, grown: bool = False, target_bucket: ContextBucket | None = None,
                  actions: Sequence[Action] | None = None, skills: Sequence[Path] = ()) -> list[Task]:
    """Roll Seed Cards at a closed checkpoint; reuse already saved slots on restart."""
    if count < 1:
        raise ValueError("proposal count must be positive")
    if slots is not None and len(slots) != count:
        raise ValueError(f"expected {count} slots, got {len(slots)}")
    skill_text, action_resources = _load_task_maker_skills(skills)
    ep = checkpoint(lib, world, at, services, endpoint)
    with lib.open(world) as store, store.reading():
        existing = store.situation_rows()
        root = ep if at == world else store.load(world)
        saved = {}
        used_seed_keys = set()
        used_rare_cells = set()
        slot_names = set(slots or ())
        for name, summary in existing.items():
            if summary.get("kind") == "build_world" and name not in slot_names:
                continue
            raw_task = store.load(name).state["task"]
            if name in slot_names:
                saved[name] = Task(**raw_task)
            if prior := raw_task["payload"].get("seed"):
                used_seed_keys.add(tuple(prior[k] for k in ("action", "epistemic", "scope", "craft")))
                used_rare_cells.update(_RARE_CELLS.intersection(prior[k] for k in ("scope", "epistemic", "friction")))
    tags = list(root.meta.get("tags", []))
    if grown or "grown" in ep.state.get("task", {}).get("payload", {}).get("tags", []):
        tags.append("grown")
    used = set(existing)
    batch: dict[str, dict] = {}
    log = Log(lib.path(world).with_suffix(".proposals.jsonl"))
    profile = profile_workspace(ep)
    is_manuscript_root = root.meta.get("initial_state") == "story"
    model_name = services.llm.endpoints[endpoint]["model"]
    run_ep = (
        _propose_episode(world, at, ep, endpoint, model_name, seed, count, continuation, grown,
                         target_bucket, skills, skill_text)
        if save else None
    )
    session_history: list[ModelMessage] = []
    read_paths: set[str] = set()
    rows = []
    slots_record: list[dict] = []
    kept_count = 0
    dropped_count = 0
    attempted_any = False
    fatal_error: BaseException | None = None
    try:
        for i in range(count):
            slot = slots[i] if slots else None
            if slot in saved:
                reused_task = saved[slot]
                rows.append(reused_task)
                slots_record.append({
                    "slot_index": i,
                    "slot": slot,
                    "reused": True,
                    "kind": reused_task.kind,
                    "seed": reused_task.payload.get("seed"),
                    "task_id": reused_task.task_id,
                    "attempts": [],
                })
                continue
            # Each slot has its own RNG. Skipping a saved slot cannot reset the next slot's draws.
            card = roll_seed(
                ep, random.Random(f"{seed}:slot:{i}"), profile=profile, used_keys=used_seed_keys,
                used_rare_cells=used_rare_cells, target_bucket=target_bucket, allowed_actions=actions,
            )
            kind = seed_task_kind(card, is_manuscript_root=is_manuscript_root)
            slot_entry: dict = {
                "slot_index": i,
                "slot": slot,
                "reused": False,
                "kind": kind,
                "seed": card.to_dict(),
                "task_id": None,
                "attempts": [],
            }
            slots_record.append(slot_entry)
            retry_note = ""
            for j in range(ATTEMPTS):
                attempt = i * ATTEMPTS + j
                attempted_any = True
                turn_idx = sum(1 for e in run_ep.events if e.kind == "deliver") if run_ep is not None else None
                try:
                    row, next_history, new_reads = await _generate(
                        services.llm, endpoint, ep, world, kind, seed, attempt,
                        used, slot, continuation, tags, card, skill_text,
                        action_resources.get(card.action, ""), session_history, read_paths, retry_note,
                        prior_situations=_prior_situations_block(existing, batch),
                        recorder=run_ep,
                    )
                except _ATTEMPT_ERRORS as exc:
                    if isinstance(exc, FATAL_MODEL_ERRORS):
                        raise
                    reason = f"Draft {_failure(exc)}"
                    _dropped(log, at, kind, "Draft", reason)
                    dropped_count += 1
                    slot_entry["attempts"].append({
                        "attempt": j,
                        "turn_idx": turn_idx,
                        "verdict": "dropped",
                        "task_id": None,
                        "title": "Draft",
                        "reason": reason,
                        "plausibility": None,
                        "proposal": None,
                    })
                    continue
                check_seed = random.Random(f"{seed}:{attempt}:plausibility").randrange(2**31)
                paths = dict.fromkeys((*card.bind.target_paths, *sorted(read_paths | new_reads)))
                plaus_ctx = "\n\n".join(f"{p}:\n{ep.files[p][:2000]}" for p in paths)
                issue, plaus_reason = await _assess(services, endpoint, ep, row, plaus_ctx, existing, batch, check_seed)
                plausibility_verdict = {"issue": issue, "reason": plaus_reason}
                if issue != "none":
                    _dropped(log, at, kind, row.payload["title"], plaus_reason, row)
                    dropped_count += 1
                    slot_entry["attempts"].append({
                        "attempt": j,
                        "turn_idx": turn_idx,
                        "verdict": "dropped",
                        "task_id": None,
                        "title": row.payload["title"],
                        "reason": plaus_reason,
                        "plausibility": plausibility_verdict,
                        "proposal": asdict(row),
                    })
                    retry_note = f"\nA draft titled {row.payload['title']!r} was rejected: {plaus_reason}. Write a different one."
                    continue
                if run_ep is not None:
                    row = replace(row, payload=row.payload | {"proposed_by": run_ep.ep_id})
                if save:
                    row = await asyncio.to_thread(_save, lib, world, services, ep, row)
                session_history = next_history
                read_paths.update(new_reads)
                used.add(row.task_id)
                used_seed_keys.add(card.key())
                used_rare_cells.update(_RARE_CELLS.intersection((card.scope, card.epistemic, card.friction)))
                batch[row.task_id] = _summary(row)
                rows.append(row)
                kept_count += 1
                slot_entry["task_id"] = row.task_id
                slot_entry["attempts"].append({
                    "attempt": j,
                    "turn_idx": turn_idx,
                    "verdict": "kept",
                    "task_id": row.task_id,
                    "title": row.payload["title"],
                    "reason": None,
                    "plausibility": plausibility_verdict,
                    "proposal": None,
                })
                break
    except BaseException as exc:
        fatal_error = exc
        raise
    finally:
        if run_ep is not None and attempted_any:
            reused_count = sum(1 for entry in slots_record if entry["reused"])
            run_ep.state["propose"] = {
                "position": at,
                "endpoint": endpoint,
                "model": model_name,
                "seed": seed,
                "count": count,
                "continuation": continuation,
                "grown": grown,
                "target_bucket": target_bucket,
                "skills": [str(p) for p in skills],
                "kept": kept_count,
                "dropped": dropped_count,
                "reused": reused_count,
                "slots": slots_record,
            }
            run_ep.state["task"]["payload"]["title"] = f"Task Maker · {kept_count} kept · {dropped_count} dropped"
            run_ep.meta["kept"] = kept_count
            run_ep.meta["dropped"] = dropped_count
            run_ep.meta["reused"] = reused_count
            if fatal_error is not None:
                run_ep.fail(f"{type(fatal_error).__name__}: {fatal_error}")
            else:
                run_ep.complete()
            await asyncio.to_thread(_close_run, lib, world, run_ep)
    if len(rows) < count:
        print(f"{at}: accepted {len(rows)} of {count} after up to {ATTEMPTS} drafts per situation", file=sys.stderr)
    return rows


async def _assess(services: Services, endpoint: str, at: Episode, row: Task, context: str,
                  existing: dict[str, dict], batch: dict[str, dict], seed: int) -> tuple[str, str]:
    try:
        return await assess(services.llm, endpoint, at, row, context, existing, batch, seed=seed)
    except _ATTEMPT_ERRORS as exc:
        if isinstance(exc, FATAL_MODEL_ERRORS):
            raise
        return "error", f"Plausibility check {_failure(exc)}"


def _failure(exc: Exception) -> str:
    """One line on why a model call failed, e.g. 'timed out: ...'."""
    if model_timeout(exc):
        label = "timed out"
    elif isinstance(exc, DeliveryCutoff):
        label = "cut off"
    elif isinstance(exc, MODEL_ERRORS):
        label = "model API error"
    else:
        label = "retries exhausted"
    return error_line(label, exc)


def _save(lib: Library, world: str, services: Services, at: Episode, row: Task) -> Task:
    """Run in a thread: the world's write lock can be held elsewhere for up to 60 s."""
    with lib.writing(world) as store:
        stored, = situate(store, services, row.suite, row.kind, row.payload, at.ep_id, name=row.task_id)
    return Task(**stored.state["task"])


def _summary(row: Task) -> dict:
    return {"kind": row.kind, "title": row.payload["title"], "request": row.payload["request"]}


def _dropped(log: Log, at: str, kind: str, title: str, reason: str, row: Task | None = None) -> None:
    title = " ".join(title.split())
    log("dropped", position=at, kind=kind, title=title, reason=reason, proposal=asdict(row) if row else None)
    print(f"Dropped {kind} — {title}: {reason}", file=sys.stderr, flush=True)


def _prior_situations_block(existing: dict[str, dict], batch: dict[str, dict]) -> str:
    """Compact ledger of situations already placed on this world so later slots don't repeat them."""
    merged = existing | batch
    rows = [
        s for s in merged.values()
        if s.get("kind") != "build_world" and (s.get("title") or s.get("request"))
    ]
    if not rows:
        return ""
    lines = []
    for s in rows[-12:]:
        title = " ".join(str(s.get("title") or "").split())[:80]
        req = " ".join(str(s.get("request") or "").split())[:140]
        kind = s.get("kind") or ""
        lines.append(f"- [{kind}] {title}: {req}")
    return "\nAlready placed here (write a distinct situation; do not repeat):\n" + "\n".join(lines) + "\n"


async def _generate(
    client: LLMClient, endpoint: str, ep: Episode, world: str, kind: str, seed: int, i: int, used: set[str], slot: str | None,
    continuation: bool, tags: list[str], seed_card: SeedCard, skill_text: str, action_resource: str,
    message_history: list[ModelMessage], read_paths: set[str], retry_note: str,
    *, prior_situations: str = "", recorder: Episode | None = None,
) -> tuple[Task, list[ModelMessage], set[str]]:
    view, summary_fn = _readonly_view(ep, target=recorder)
    res_block = f"\nAction guidance:\n{action_resource}\n" if action_resource else ""
    mode = (" Name the files the writer needs in requires and set save_to for the story consequence."
            if continuation else "")
    read_hint = (
        "Use read to get the full text of the target files before writing the task. "
        if seed_card.bind.target_paths
        else "Use read to inspect the relevant workspace files before writing the task. "
    )
    tail = (
        f"{format_seed_brief(seed_card)}{res_block}{prior_situations}\n"
        f"{read_hint}"
        f"Explore other relevant files with ls/read/grep.{mode}{retry_note}"
    )
    turn_idx = recorder.deliver("task_maker", tail) if recorder is not None else None
    start_event = len(view.events)
    had_prior_calls = bool(recorder and recorder.calls)
    first_call = True

    def save_call(record: CallRecord) -> None:
        nonlocal first_call
        if recorder is None:
            return
        hist = record.history
        if first_call and had_prior_calls and hist is None and record.ext.get("purpose") != "compaction":
            hist = ModelMessagesTypeAdapter.dump_python(message_history, mode="json")
        if record.ext.get("purpose") != "compaction":
            first_call = False
        recorder.calls.append(replace(
            record,
            actor="task_maker",
            turn_idx=turn_idx,
            at_event=len(recorder.events),
            history=hist,
        ))

    model = build_model(client, endpoint, seed=random.Random(f"{seed}:{i}").randrange(2**31))
    agent = Agent(model, system_prompt=skill_text, output_type=_Draft, retries=3,
                  toolsets=[MCPToolset(tool_server(view, "task_maker", lambda *_: (summary_fn, roll_inspiration)))],
                  capabilities=[traced_compaction(client, endpoint, model, MAX_TOKENS, save_call,
                                                  summary_instructions=_TASK_MAKER_SUMMARY)],
                  model_settings=agent_settings(
                      client, endpoint, max_tokens=MAX_TOKENS, temperature=0.4,
                      session_id=f"propose:{world}:{ep.ep_id}:{seed}",
                  ))

    row: Task

    @agent.output_validator
    def playable(output: _Draft) -> _Draft:
        nonlocal row
        seen = read_paths | _attempt_reads(view, start_event)
        targets = set(seed_card.bind.target_paths) or (set(output.requires) & view.files.keys())
        if len(targets) <= 3:
            if missing := targets - seen:
                raise ModelRetry(f"Call read() on the target files (full text): {', '.join(sorted(missing))}.")
        elif not targets & seen:
            raise ModelRetry(f"Call read() on at least one of these target files (full text): {', '.join(sorted(targets))}.")
        if view.files and not seen:
            raise ModelRetry("Call read() on a workspace file relevant to the task before drafting.")
        try:
            row = _task(
                world, kind, ep, output, slot or _name(world, output.title, used),
                continuation, tags, seed_card=seed_card,
            )
        except ValueError as exc:
            raise ModelRetry(str(exc)) from exc
        return output

    result = await agent.run(tail, message_history=message_history or None)
    return row, result.all_messages(), _attempt_reads(view, start_event)
