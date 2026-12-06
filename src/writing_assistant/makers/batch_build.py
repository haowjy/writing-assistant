"""Play batches of idea starts into the library using the normal rollout controller."""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import re
import subprocess
import time
from collections import Counter
from collections.abc import Awaitable, Callable, Iterable, Sequence
from itertools import count as count_from
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, TypedDict

from pydantic_ai.messages import ModelMessagesTypeAdapter, RetryPromptPart, ToolReturnPart, UserPromptPart

from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import append_jsonl
from writing_assistant.episode.tools import path_blocked
from writing_assistant.llm.client import AccountError
from writing_assistant.makers.initial_states import idea_start
from writing_assistant.makers.prompt_rewrite import (
    MeldScorer, embed_prompt, fallback_request, gate_fixes, prompt_is_diverse, review_and_nudge, rewrite_author_prompt,
)
from writing_assistant.makers.propose import _load_task_maker_skills, propose
from writing_assistant.makers.taxonomy import MODES, WORLD_POOLS, roll_inspiration
from writing_assistant.makers.taxonomy import Work as ReferenceWork
from writing_assistant.makers.user_styles import USER_STYLES, pick_user_style
from writing_assistant.run import LOG_FILE, Binding, Log, situate
from writing_assistant.run.control import Settings, Work, play_groups
from writing_assistant.run.directory import Refused
from writing_assistant.search.gateway import SearchCache
from writing_assistant.suites import Services
from writing_assistant.suites.situations import build_world_gate, suite
from writing_assistant.suites.situations.initial_states import pick_brief
from writing_assistant.suites.situations.world import DEPTHS, WorldGate, has_authored_files, opening_title, public_files

if TYPE_CHECKING:
    from numpy import ndarray

_ROUND = "build-worlds-"
_AUTHOR_HINT = re.compile(r"<!--\s*author-hint:\s*(.+?)\s*-->\n?")
RESEARCH_LEVELS = ("none", "light", "deep")
# `mixed` research: 50% deep, 30% light, 20% none, ordered so the cells' offsets
# (`_mixed_schedule`) meet all three levels in a batch of four.
_RESEARCH_MIX = ("light", "deep", "deep", "deep", "light", "none", "deep", "none", "light", "deep")
# Pre-fetched reference pages per research level, each cut to _RESEARCH_CHARS.
_RESEARCH_PAGES = {"none": 0, "light": 2, "deep": 3}
_RESEARCH_CHARS = 2500
_MAX_TOKENS = 65536
_SAVE_NOTE = ("Save all workspace additions and revisions to project files before replying — do not leave new "
              "story material only in chat.")
_SEARCH_NOTE = ("When real-world craft, history, places, or procedures matter, call search_web and fetch_page "
                "rather than inventing reference notes from memory.")
# Model families approved for this dataset, independent of the serving provider.
_OPEN_MODELS = ("gemma-4-", "qwen3", "inkling-2-mini", "deepseek-v4-", "deepseek-v4.",
                "glm-5.3", "glm-5.4", "kimi-k3.1-pro", "hy4")


class _Provenance(TypedDict):
    generator_endpoint: str
    generator_model: str
    skills: list[str]
    open_weight: bool


async def build_worlds(
    lib: Library, services: Services, endpoints: Sequence[str], *, count: int, split: str,
    prefix: str, seed: int = 0, concurrency: int = 4, models: Path = Path("models.toml"),
    skills: Sequence[Path] = (), mode: str = "original", inspirations: Sequence[ReferenceWork] = (),
    web_search: bool = True, propose_situations: bool = False, propose_endpoint: str | None = None,
    propose_count: int = 4, propose_skills: Sequence[Path] = (), export_jsonl: Path | None = None,
    depth: str = "mixed", research_level: str = "mixed", rewrite_endpoints: Sequence[str] = (), embed_endpoint: str | None = None,
    export_sft: Path | None = None, meld_best_of: int = 1, meld_scorer: MeldScorer | None = None,
    nudge_endpoint: str | None = None, max_nudges: int = 3, skills_pool: Sequence[Path] = (),
    notify_chat: str | None = None,
) -> int:
    """Build `count` worlds, resuming their saved starts and rollouts. Return the number with failed work."""
    if count < 1 or concurrency < 1 or not endpoints:
        raise Refused("build-worlds needs a positive count and concurrency and at least one endpoint")
    if split not in {"train", "dev"}:
        raise Refused("build-worlds only generates train or dev worlds")
    if mode not in (*MODES, "mixed"):
        raise Refused(f"unknown build mode {mode!r}")
    if depth not in (*DEPTHS, "mixed"):
        raise Refused(f"unknown build depth {depth!r}")
    if research_level not in (*RESEARCH_LEVELS, "mixed"):
        raise Refused(f"unknown research level {research_level!r}")
    if not web_search and research_level not in {"none", "mixed"}:
        raise Refused("--research-level light or deep needs web search")
    if meld_best_of < 1:
        raise Refused("--meld-best-of must be positive")
    if meld_best_of > 1 and not (rewrite_endpoints or nudge_endpoint):
        raise Refused("--meld-best-of needs --rewrite-endpoints or --nudge-endpoint")
    if max_nudges < 0:
        raise Refused("--max-nudges must not be negative")
    nudge_endpoints = [nudge_endpoint] if nudge_endpoint else list(rewrite_endpoints)
    propose_situations = propose_situations or propose_endpoint is not None
    if propose_situations:
        if propose_count < 1:
            raise Refused("--propose-count must be positive")
        _load_task_maker_skills(propose_skills)
    configured = services.llm.endpoints
    # Builds in flight per endpoint, up to its `concurrency`: a build is one long conversation,
    # and more of them than the server has slots would take turns evicting each other's prompt
    # cache. Every request, a build's or not, is capped per endpoint by the shared client.
    build_slots = {}
    chat_endpoints = {*endpoints, *rewrite_endpoints, *nudge_endpoints}
    if propose_endpoint is not None:
        chat_endpoints.add(propose_endpoint)
    for endpoint in sorted(chat_endpoints):
        if endpoint not in configured or configured[endpoint]["kind"] not in {"openai", "anthropic"}:
            raise Refused(f"{endpoint!r}: no chat endpoint with that name in {models}")
        build_slots[endpoint] = asyncio.Semaphore(configured[endpoint].get("concurrency", 16))
    if embed_endpoint and configured.get(embed_endpoint, {}).get("kind") != "openai-embeddings":
        raise Refused(f"{embed_endpoint!r}: no embedding endpoint with that name in {models}")
    lib.path(f"{prefix}-000")  # validate the prefix before using it as a directory name
    base_skills = [(name, text) for name, text, _ in _load_skills(skills)]
    skill_names = [name for name, _ in base_skills]
    pool = _load_pool(skills_pool)
    if skills_pool and not pool:
        raise Refused("--skills-pool: no Markdown files found")
    skill_texts: dict[str, str] = {}
    skill_paths: dict[str, tuple[Path, bool]] = {}
    for name, text, file in _load_skills(skills):
        if skill_texts.setdefault(name, text) != text:
            raise Refused(f"two different skill files are both named {name!r}")
        skill_paths[name] = (file, False)
    for pack in pool:
        for name, text, file in pack.skills:
            if skill_texts.setdefault(name, text) != text:
                raise Refused(f"two different skill files are both named {name!r}")
            skill_paths[name] = (file, True)
    batch_dir = lib.root / "build-worlds" / prefix
    batch_dir.mkdir(parents=True, exist_ok=True)
    log = Log(batch_dir / LOG_FILE)
    completed: dict[str, str] = {}
    worlds = [f"{prefix}-{i:03d}" for i in range(count)]
    slots = asyncio.Semaphore(concurrency)

    def record(world: str, ep: Episode, began: float, *, skipped: bool = False) -> None:
        gate = build_world_gate(ep)
        log("world_gate", world=world, ep_id=ep.ep_id, status=ep.status, skipped=skipped,
            endpoint=ep.meta["generator_endpoint"], model=ep.meta["generator_model"],
            skills=ep.meta["skills"], mode=(ep.meta.get("prime") or {}).get("mode"),
            depth=ep.meta.get("init_depth", "rich"), research_level=ep.meta.get("research_level"),
            nudged=ep.state.get("nudged", False), nudges=len(ep.state.get("nudges", ())),
            title=opening_title(public_files(ep)), seconds=round(time.monotonic() - began, 3), **gate)
        if ep.status == "completed":
            completed[world] = ep.ep_id
        if not skipped and not gate["passed"]:
            failed = [k for k, ok in gate["checks"].items() if not ok]
            _notify(notify_chat, f"build-worlds {prefix}: {world} failed world_gate ({', '.join(failed)}) "
                                 f"[{ep.meta['generator_endpoint']}, log: {batch_dir / LOG_FILE}]")

    search = SearchCache(library=lib.root)

    def _current_skill(name: str) -> str:
        entry = skill_paths.get(name)
        if entry is None:
            return skill_texts.get(name, "")
        file, strip_hint = entry
        try:
            text = file.read_text(encoding="utf-8").strip()
            return _AUTHOR_HINT.sub("", text).strip() if strip_hint else text
        except OSError:
            return skill_texts.get(name, "")

    def builder_tools(ep: Episode, actor: str) -> tuple[Callable, ...]:
        if ep.meta.get("task_kind") != "build_world" or actor != "writer":
            return ()
        # This hook opens a session for the offline rollout, not the library start; `finish`
        # restores the bare brief before the rollout is saved.
        notes = (_SAVE_NOTE, _SEARCH_NOTE) if web_search else (_SAVE_NOTE,)
        ep.state["system_prompts"]["writer"] = "\n\n".join(
            [*(text for name in ep.meta["skills"] if (text := _current_skill(name))), " ".join(notes)])
        return (roll_inspiration, search.search_web, search.fetch_page) if web_search else (roll_inspiration,)

    async def review(ep: Episode, gate: WorldGate, nudge_round: int) -> str | None:
        """The author's next message from the judge, or None when the build is done."""
        prime, payload = ep.meta["prime"], ep.state["task"]["payload"]
        depth = ep.meta.get("init_depth", "rich")
        style = next((s for s in USER_STYLES if s.name == payload.get("author_style")), None) \
            or pick_user_style(prime["seed"], depth=depth)
        endpoint = nudge_endpoints[(prime["seed"] + nudge_round - 1) % len(nudge_endpoints)]
        steer_file = batch_dir / "steer.txt"
        extra_note = steer_file.read_text(encoding="utf-8").strip() if steer_file.is_file() else ""
        try:
            verdict = await review_and_nudge(
                services.llm, endpoint, ep, gate, depth=depth, research_level=ep.meta.get("research_level", "none"),
                style=style, nudge_round=nudge_round, max_nudges=max_nudges, meld_best_of=meld_best_of,
                meld_scorer=meld_scorer, seed=prime["seed"] * 101 + nudge_round, extra_note=extra_note,
            )
        except AccountError:
            raise
        except Exception as exc:  # a transient judge failure must not cost a finished build
            message = None if gate["passed"] else _canned_nudge(ep, gate)
            ep.state.setdefault("nudges", []).append(
                {"round": nudge_round, "gate_passed": gate["passed"], "done": message is None,
                 "reason": f"review failed: {type(exc).__name__}: {exc}", "meld_score": None, "message": message or ""})
            return message
        ep.state.setdefault("nudges", []).append({"round": nudge_round, "gate_passed": gate["passed"], **verdict})
        if verdict["done"]:
            ep.log("author", "end", {"reason": verdict["reason"] or "done"}, {a: "full" for a in ep.actors})
            ep.state["converse"]["ended"] = "author"
        return None if verdict["done"] else verdict["message"]

    async def finish(ep: Episode, binding: Binding) -> None:
        await _finish_build(ep, binding, review if nudge_endpoints else None, max_nudges)
        ep.state["system_prompts"]["writer"] = ep.state["task"]["payload"]["actors"]["writer"]["brief"]

    pending = []
    failures = 0
    with (batch_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"{batch_dir}: another build-worlds batch is running") from None
        log("started", cmd="build-worlds", count=count, split=split, endpoints=list(endpoints), seed=seed,
            mode=mode, depth=depth, research_level=research_level, skills=skill_names,
            skills_pool=[[name for name, _, _ in pack.skills] for pack in pool], web_search=web_search,
            rewrite_endpoints=list(rewrite_endpoints), embed_endpoint=embed_endpoint, meld_best_of=meld_best_of,
            nudge_endpoints=nudge_endpoints, max_nudges=max_nudges,
            propose=propose_situations, propose_endpoint=propose_endpoint, propose_count=propose_count,
            propose_skills=[str(path) for path in propose_skills])

        saved_requests = []
        check_saved_requests = embed_endpoint and any(not lib.path(world).exists() for world in worlds)
        for i, world in enumerate(worlds):
            began = time.monotonic()
            source = f"{world}/build_world"
            try:
                attempt, ep = _progress(lib, world, source, split)
                if check_saved_requests and (request := _saved_request(lib, world)):
                    saved_requests.append(request)
                if ep is not None:
                    record(world, ep, began, skipped=True)
                if ep is None or propose_situations:
                    pending.append((i, world, source, attempt))
            except Exception as exc:  # a damaged or conflicting world must not stop its neighbors
                log("failed", world=world, phase="resume", error=f"{type(exc).__name__}: {exc}")
                failures += 1

        schedule = _mixed_schedule(count, len(endpoints), len(MODES) if mode == "mixed" else 1, len(pool) or 1)
        vectors: list[ndarray] = []
        if embed_endpoint and saved_requests:
            vectors.extend(await services.llm.embed(saved_requests, endpoint=embed_endpoint))

        async def rewrite(i: int, prime: dict, world_depth: str, files: dict[str, str], original_request: str) -> tuple[str, dict]:
            request = original_request
            if not rewrite_endpoints and not embed_endpoint:
                return request, {}
            for attempt in range(3 if rewrite_endpoints else 1):
                stamp = {}
                if rewrite_endpoints:
                    writer = rewrite_endpoints[(i + attempt) % len(rewrite_endpoints)]
                    request, stamp = await rewrite_author_prompt(
                        services.llm, writer, prime, depth=world_depth, seed=seed + i + attempt * count,
                        research_files=tuple(files), request=original_request, meld_best_of=meld_best_of, meld_scorer=meld_scorer,
                    )
                if not embed_endpoint:
                    return request, stamp
                vector = await embed_prompt(services.llm, embed_endpoint, request)
                # No await between the compare and the append: no other start slips in between.
                if prompt_is_diverse(vector, vectors):
                    vectors.append(vector)
                    return request, stamp
            raise Refused("author request is too similar to another start in this batch")

        async def one(i: int, world: str, source: str, attempt: int) -> bool:
            endpoint = endpoints[i % len(endpoints)]
            model = configured[endpoint]["model"]
            world_seed = seed + i
            world_mode = MODES[(i // len(endpoints)) % len(MODES)] if mode == "mixed" else mode
            world_depth = schedule[i][0] if depth == "mixed" else depth
            if not web_search:
                world_research = "none"
            elif research_level != "mixed":
                world_research = research_level
            else:
                world_research = "deep" if world_depth == "research" else schedule[i][1]
            pack = pool[i % len(pool)] if pool else _Pack([], None)
            world_skills = list(dict.fromkeys([*skill_names, *(name for name, _, _ in pack.skills)]))
            provenance = _Provenance(generator_endpoint=endpoint, generator_model=model, skills=world_skills,
                                     open_weight=configured[endpoint].get("open_weight", _open_model(model)))
            async with slots:
                began = time.monotonic()
                phase = "build"
                task_endpoint = propose_endpoint or endpoint
                try:
                    if world not in completed:
                        legacy_mode = MODES[world_seed % len(MODES)] if mode == "mixed" else None
                        actual_mode, actual_depth, actual_research = await _start(
                            lib, services, world, source, split, world_seed, world_mode, world_depth, world_research,
                            inspirations, provenance, legacy_mode=legacy_mode, search=search, habit=pack.hint,
                            rewrite=lambda prime, depth, files, request: rewrite(i, prime, depth, files, request),
                        )
                        log("opened", world=world, endpoint=endpoint, model=model, attempt=attempt,
                            mode=actual_mode, depth=actual_depth, research_level=actual_research, skills=world_skills)
                        work = Work(world, source, 1, f"{_ROUND}{attempt}")
                        settings = Settings(endpoint, None, max_tokens=_MAX_TOKENS, concurrency=1,
                                            models=models, runs=batch_dir / "runs")
                        async with build_slots[endpoint]:
                            groups = await play_groups(lib, [work], settings, grant_tools=builder_tools,
                                                       before_close=finish, client=services.llm)
                        with lib.open(world) as store, store.reading():
                            name, = store.rollouts(source, 0, groups[work])
                            ep = store.load(name)
                        record(world, ep, began)
                        if ep.status != "completed":
                            raise ValueError(ep.failure_reason or ep.status)
                    if propose_situations:
                        phase = "propose"
                        rows = await propose(lib, world, completed[world], services, task_endpoint, propose_count,
                                             seed=world_seed, save=True, slots=_proposal_slots(world, propose_count),
                                             skills=propose_skills)
                        if not rows:
                            raise ValueError(f"saved no situations at {completed[world]}")
                        if len(rows) < propose_count:
                            log("propose_partial", world=world, ep_id=completed[world], endpoint=task_endpoint,
                                saved=len(rows), expected=propose_count)
                            _notify(notify_chat, f"build-worlds {prefix}: {world} propose saved {len(rows)}/{propose_count} "
                                                 f"[{task_endpoint}, log: {batch_dir / LOG_FILE}]")
                    return True
                except Exception as exc:  # retain progress; cancellation still stops the batch
                    err = f"{type(exc).__name__}: {exc}"
                    log("failed", world=world, phase=phase, endpoint=task_endpoint if phase == "propose" else endpoint,
                        seconds=round(time.monotonic() - began, 3), error=err)
                    _notify(notify_chat, f"build-worlds {prefix}: {world} failed in {phase} "
                                         f"[{task_endpoint if phase == 'propose' else endpoint}]: {err[:240]}")
                    return False

        failures += (await asyncio.gather(*(one(*work) for work in pending))).count(False)
        if export_jsonl is not None:
            _export(lib, worlds, completed, export_jsonl, propose_count)
        if export_sft is not None:
            log("exported_sft", rows=export_sft_jsonl(lib, worlds, export_sft), path=str(export_sft))
        log.finished(completed=len(completed), failed=failures)
        _notify(notify_chat, f"build-worlds {prefix} finished: {len(completed)}/{count} completed, "
                             f"{failures} failed ({batch_dir / LOG_FILE})")
    print(f"{len(completed)}/{count} worlds completed; {failures} with failed work ({batch_dir / LOG_FILE})")
    return failures


def _mixed_schedule(count: int, endpoints: int, modes: int, packs: int) -> list[tuple[str, str]]:
    """Each world's depth and research level under `mixed`, independent of its endpoint
    (`i % endpoints`), mode (`i // endpoints % modes`) and pack (`i % packs`), which keep their
    schedules so saved batches resume.

    Depth is the parity of the endpoint and mode digits and the endpoint × mode block, so any
    two endpoints or modes split the depths within a block or two (a half-fraction design), and
    it flips once each time those cycles and the pack's line up, so every pack meets both depths.
    Each endpoint × mode × depth cell walks `_RESEARCH_MIX` from its own offset, so each depth
    and endpoint gets the mix."""
    cells = endpoints * modes
    flip = math.lcm(2 * cells, packs)
    walked: Counter[int] = Counter()
    schedule = []
    for i in range(count):
        depth = (i % endpoints + i // endpoints % modes + i // cells + i // flip) % 2
        cell = i % cells + cells * depth
        offset = cell * len(_RESEARCH_MIX) // (2 * cells)
        schedule.append((("rich", "minimal")[depth], _RESEARCH_MIX[(walked[cell] + offset) % len(_RESEARCH_MIX)]))
        walked[cell] += 1
    return schedule


def _progress(lib: Library, world: str, source: str, split: str) -> tuple[int, Episode | None]:
    """Find the completed build, or the first round without a closed attempt."""
    if not lib.path(world).exists():
        return 0, None
    with lib.open(world) as store, store.reading():
        root = store.load(world)
        if root.split != split or root.meta.get("initial_state") != "idea" or "generator_endpoint" not in root.meta:
            raise Refused(f"{world}: existing world is not a generated {split} idea start from build-worlds")
        attempts = 0
        for name in store.rollouts(source, 0):
            ep = store.load(name)
            if not ep.meta.get("round", "").startswith(_ROUND):
                continue
            if ep.status == "completed":
                return 0, ep
            if store.is_closed(name):
                attempts += 1
        return attempts, None


def _notify(chat_id: str | None, text: str) -> None:
    """Best-effort Meridian notification for a supervising session; never blocks or fails the batch."""
    if not chat_id:
        return
    try:
        subprocess.Popen(["meridian", "message", chat_id, text],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except OSError:
        pass


class _Pack(NamedTuple):
    skills: list[tuple[str, str, Path]]  # (name, text, file)
    hint: str | None


def _load_skills(paths: Sequence[Path]) -> list[tuple[str, str, Path]]:
    """Each Markdown file, a directory's sorted by relative path, named by that path."""
    skills = []
    for path in paths:
        files = [(file.relative_to(path).as_posix(), file) for file in sorted(path.rglob("*.md")) if file.is_file()] \
            if path.is_dir() else [(path.name, path)]
        skills += [(name, file.read_text(encoding="utf-8").strip(), file) for name, file in files]
    return skills


def _load_pool(paths: Sequence[Path]) -> list[_Pack]:
    """One pack per file, or per subdirectory of a pool directory, named under the pool's name.
    A pack's `<!-- author-hint: ... -->` line goes to the author's request, not the brief."""
    packs = []
    for path in paths:
        members = sorted(p for p in path.iterdir() if p.is_dir() or p.suffix == ".md") if path.is_dir() else [path]
        for member in members:
            prefix = f"{path.name}/{member.name}/" if member.is_dir() else f"{path.name}/" if path.is_dir() else ""
            skills = [(prefix + name, text, file) for name, text, file in _load_skills([member])]
            if not skills:
                continue
            hint = next((m[1] for _, text, _ in skills if (m := _AUTHOR_HINT.search(text))), None)
            packs.append(_Pack([(name, _AUTHOR_HINT.sub("", text).strip(), file) for name, text, file in skills], hint))
    return packs


def _open_model(model: str) -> bool:
    return model.casefold().rsplit("/", 1)[-1].startswith(_OPEN_MODELS)


def _saved_request(lib: Library, world: str) -> str | None:
    if lib.path(world).exists():
        with lib.open(world) as store, store.reading():
            if store.is_closed(f"{world}/build_world"):
                return store.load(f"{world}/build_world").state["converse"]["opening"]["text"]
            return store.load(world).meta.get("build_request")
    return None


def _research_notes(search: SearchCache, prime: dict, level: str) -> dict[str, str]:
    term = next((item["term"] for item in prime["facets"] if item["facet"] in WORLD_POOLS), "")
    if not term or not _RESEARCH_PAGES[level]:
        return {}
    files = {}
    for hit in search.search_web(f"{term} history and culture", num_results=_RESEARCH_PAGES[level])["results"]:
        page = search.fetch_page(hit["url"], max_chars=_RESEARCH_CHARS)
        if page["ok"]:
            path = f"research/reference-{len(files) + 1}.md"
            files[path] = f"# {hit['title']}\n\nSource: {page['url']}\n\n{page['text'].strip()}\n"
    return files


async def _start(lib: Library, services: Services, world: str, source: str, split: str, seed: int, mode: str,
                 depth: str, research_level: str, inspirations: Sequence[ReferenceWork], provenance: _Provenance, *,
                 legacy_mode: str | None, search: SearchCache, habit: str | None,
                 rewrite: Callable[[dict, str, dict[str, str], str], Awaitable[tuple[str, dict]]]) -> tuple[str, str, str]:
    saved = None
    if lib.path(world).exists():
        with lib.open(world) as store:
            saved = store.load(world)
            closed = store.is_closed(source)
        prime = saved.meta["prime"]
        # A pre-fix mixed batch minted starts under seed parity.
        if legacy_mode and not saved.meta.get("batch_schedule") and prime["mode"] == legacy_mode:
            mode = legacy_mode
        if (any(saved.meta.get(key) != provenance[key] for key in ("generator_endpoint", "generator_model", "skills"))
                or (prime["seed"], prime["mode"]) != (seed, mode)):
            raise Refused(f"{world}: resume with its original endpoint, model, skills, seed and mode")
        depth = saved.meta.get("init_depth", "rich")
        # Worlds from before research levels: only research starts mounted references.
        research_level = saved.meta.get("research_level", "deep" if depth == "research" else "none")
        if closed:
            return mode, depth, research_level

    root, task = idea_start(world, seed=seed, split=split, mode=mode, inspirations=inspirations, depth=depth)
    if saved is None:
        prime = root.meta["prime"]
        # With nothing pre-fetched the World Maker still has its own search tools; only a research
        # start, which asks about mounted notes, becomes rich.
        root.files = await asyncio.to_thread(_research_notes, search, prime, research_level)
        root.file_revs = dict.fromkeys(root.files, 1)
        if depth == "research" and not root.files:
            depth = "rich"
            root.meta["init_depth"] = depth
        request = fallback_request(prime, depth, hinted=bool(habit))
        if root.files:
            request += " I've saved a few research notes in the project already."
        if habit:  # how the author works, for the rewrite to keep as source material
            request += f" {habit}"
        request, rewrite_stamp = await rewrite(prime, depth, root.files, request)
        root.meta.update(provenance, batch_schedule="endpoint_pass", build_request=request,
                         research_level=research_level)
        if rewrite_stamp:
            root.meta["prompt_rewrite"] = rewrite_stamp
        lib.create(root)
    else:
        root = saved

    if style := root.meta.get("prompt_rewrite", {}).get("style"):
        task.payload["author_style"] = style
    task.payload.update(provenance, init_depth=depth, research_level=research_level, prime=root.meta["prime"],
                        request=root.meta.get("build_request", task.payload["request"]))

    def save() -> None:
        with lib.writing(world) as store:
            situate(store, services, task.suite, task.kind, task.payload, world, name=source)

    await asyncio.to_thread(save)  # the world's write lock can be held elsewhere for up to 60 s
    return mode, depth, research_level


def _save_chat_draft(ep: Episode) -> None:
    """Save the writer's public draft before sealing a chat-only build."""
    if ep.status != "completed" or has_authored_files(ep):
        return
    replies = [event.data["text"].strip() for event in ep.events
               if event.kind == "say" and event.actor == "writer" and "to" not in event.data
               and len(event.data["text"].split()) >= 20]
    if not replies:
        return
    for i in count_from(1):
        path = "brainstorm.md" if i == 1 else f"brainstorm-{i}.md"
        if path not in ep.files and not path_blocked(path, ep.files):
            ep.write_file("world_maker", path, "\n\n".join(replies) + "\n")
            return


async def _finish_build(ep: Episode, binding: Binding,
                        review: Callable[[Episode, WorldGate, int], Awaitable[str | None]] | None,
                        max_nudges: int) -> None:
    """Ask for more until the build is done: up to `max_nudges` follow-ups a judge writes, or,
    with no judge, one canned follow-up naming what the gate found missing."""
    for nudge_round in range(1, (max_nudges if review else min(max_nudges, 1)) + 1):
        ep.complete()
        if ep.status in {"failed", "truncated"}:
            return
        gate = build_world_gate(ep)
        message = await review(ep, gate, nudge_round) if review else _canned_nudge(ep, gate)
        if message is None:
            break
        await _follow_up(ep, binding, message)
    ep.complete()
    _save_chat_draft(ep)


def _canned_nudge(ep: Episode, gate: WorldGate) -> str | None:
    if ep.status == "completed" and gate["passed"]:
        return None
    fixes = gate_fixes(ep, gate)
    if not fixes:
        return None
    return f"One more pass, please. {'. '.join(f[0].upper() + f[1:] for f in fixes)}."


async def _follow_up(ep: Episode, binding: Binding, message: str) -> None:
    ep.state["nudged"] = True
    ep.status, ep.failure_reason = "running", None
    conv = ep.state["converse"]
    conv["ended"], conv["max_turns"] = None, conv["turns"] + 2
    ep.log("author", "say", {"text": message}, {"author": "full", "writer": "full"})
    conv["turns"] += 1
    await binding(ep, "writer", f"author: {message}")
    await suite.next_delivery(ep, ep.last_reply())


def _proposal_slots(world: str, count: int) -> list[str]:
    return [f"{world}/proposed-{i + 1}" for i in range(count)]


def _export(lib: Library, worlds: list[str], completed: dict[str, str], path: Path, propose_count: int) -> None:
    """Rebuild the export from the library so a rerun never duplicates a row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w"):
        pass
    for world in worlds:
        if world not in completed:
            continue
        with lib.open(world) as store, store.reading():
            append_jsonl(tmp, (store.load(name).state["task"] for name in
                               [f"{world}/build_world", *_proposal_slots(world, propose_count)] if store.is_closed(name)))
    tmp.replace(path)


def _chat_trace(ep: Episode, bare_system_prompt: str) -> list[dict]:
    messages = [{"role": "system", "content": bare_system_prompt}]
    for call in ep.calls:
        if (call.actor != "writer" or call.ext.get("purpose") == "compaction"
                or call.model_response is None or "error" in call.ext):
            continue
        for request in ModelMessagesTypeAdapter.validate_python(call.request):
            for part in request.parts:
                if isinstance(part, UserPromptPart):
                    messages.append({"role": "user", "content": part.content.removeprefix("author: ")})
                elif isinstance(part, ToolReturnPart):
                    messages.append({"role": "tool", "tool_call_id": part.tool_call_id, "name": part.tool_name,
                                     "content": part.model_response_str()})
                elif isinstance(part, RetryPromptPart) and part.tool_name:
                    messages.append({"role": "tool", "tool_call_id": part.tool_call_id, "name": part.tool_name,
                                     "content": part.model_response()})
        reply = {"role": "assistant", "content": call.response}
        if call.reasoning:
            reply["reasoning_content"] = call.reasoning
        if call.tool_calls:
            reply["tool_calls"] = [
                {"id": tool["id"], "type": "function",
                 "function": {"name": tool["name"], "arguments": (
                     tool["arguments"] if isinstance(tool["arguments"], str) else
                     json.dumps(tool["arguments"], ensure_ascii=False)
                 )}}
                for tool in call.tool_calls
            ]
        messages.append(reply)
    return messages


def export_sft_jsonl(lib: Library, world_names: Iterable[str], out_path: Path, *,
                     bare_system_prompt: str | None = None) -> int:
    """Replace the export with passed, completed open-weight build_world traces."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".tmp")
    rows = 0

    def traces():
        for world in dict.fromkeys(world_names):
            if not lib.path(world).exists():
                continue
            with lib.open(world) as store, store.reading():
                if store.load(world).split not in {"train", "dev"}:
                    continue
                for name in store.rollouts(f"{world}/build_world", 0):
                    if not store.is_closed(name):
                        continue
                    ep = store.load(name)
                    if (ep.meta.get("task_kind") != "build_world" or ep.status != "completed"
                            or not ep.meta.get("round", "").startswith(_ROUND)
                            or not ep.meta.get("open_weight", _open_model(ep.meta.get("generator_model", "")))
                            or not build_world_gate(ep)["passed"]):
                        continue
                    system = pick_brief("build_world", world) if bare_system_prompt is None else bare_system_prompt
                    messages = _chat_trace(ep, system)
                    yield {"messages": messages}

    with tmp.open("w", encoding="utf-8") as out:
        for row in traces():
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            rows += 1
    tmp.replace(out_path)
    return rows
