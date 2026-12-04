"""Play batches of idea starts into the library using the normal rollout controller."""

from __future__ import annotations

import asyncio
import fcntl
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypedDict

from writing_assistant.episode import Episode
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import append_jsonl
from writing_assistant.gm.initial_states import idea_start
from writing_assistant.gm.propose import KINDS, propose, propose_in_session
from writing_assistant.gm.taxonomy import MODES, Work as ReferenceWork
from writing_assistant.run import LOG_FILE, Binding, Log, situate
from writing_assistant.run.control import Settings, Work, play_groups
from writing_assistant.run.directory import Refused
from writing_assistant.search.gateway import SearchCache
from writing_assistant.suites import Services
from writing_assistant.suites.situations import build_world_gate
from writing_assistant.suites.situations.world import opening_title, public_files

_ROUND = "build-worlds-"
_MAX_TOKENS = 65536


class _Provenance(TypedDict):
    generator_endpoint: str
    generator_model: str
    skills: list[str]


async def build_worlds(
    lib: Library, services: Services, endpoints: Sequence[str], *, count: int, split: str,
    prefix: str, seed: int = 0, concurrency: int = 4, models: Path = Path("models.toml"),
    skills: Sequence[Path] = (), mode: str = "original", inspirations: Sequence[ReferenceWork] = (),
    web_search: bool = True, propose_situations: bool = False, export_jsonl: Path | None = None,
) -> int:
    """Build `count` worlds, resuming their saved starts and rollouts. Return the number with failed work."""
    if count < 1 or concurrency < 1 or not endpoints:
        raise Refused("build-worlds needs a positive count and concurrency and at least one endpoint")
    if split not in {"train", "dev"}:
        raise Refused("build-worlds only generates train or dev worlds")
    if mode not in (*MODES, "mixed"):
        raise Refused(f"unknown build mode {mode!r}")
    configured = services.llm.endpoints
    endpoint_slots = {}
    for endpoint in endpoints:
        if endpoint not in configured or configured[endpoint]["kind"] not in {"openai", "anthropic"}:
            raise Refused(f"{endpoint!r}: no chat endpoint with that name in {models}")
        endpoint_slots[endpoint] = asyncio.Semaphore(configured[endpoint].get("concurrency", 16))
    lib.path(f"{prefix}-000")  # validate the prefix before using it as a directory name
    skill_names, skill_text = _load_skills(skills)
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
            title=opening_title(public_files(ep)), seconds=round(time.monotonic() - began, 3), **gate)
        if ep.status == "completed":
            completed[world] = ep.ep_id

    search = SearchCache(library=lib.root)

    def research(ep: Episode, actor: str) -> tuple[Callable, ...]:
        return (search.search_web, search.fetch_page) if ep.meta.get("task_kind") == "build_world" and actor == "writer" else ()

    pending = []
    failures = 0
    with (batch_dir / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"{batch_dir}: another build-worlds batch is running") from None
        log("started", cmd="build-worlds", count=count, split=split, endpoints=list(endpoints), seed=seed,
            mode=mode, skills=skill_names, web_search=web_search)

        for i, world in enumerate(worlds):
            began = time.monotonic()
            source = f"{world}/build_world"
            try:
                attempt, ep = _progress(lib, world, source, split)
                if ep is not None:
                    record(world, ep, began, skipped=True)
                if ep is None or propose_situations:
                    pending.append((i, world, source, attempt))
            except Exception as exc:  # a damaged or conflicting world must not stop its neighbors
                log("failed", world=world, phase="resume", error=f"{type(exc).__name__}: {exc}")
                failures += 1

        async def one(i: int, world: str, source: str, attempt: int) -> bool:
            endpoint = endpoints[i % len(endpoints)]
            model = configured[endpoint]["model"]
            world_seed = seed + i
            world_mode = MODES[(i // len(endpoints)) % len(MODES)] if mode == "mixed" else mode
            provenance = _Provenance(generator_endpoint=endpoint, generator_model=model, skills=skill_names)
            async with endpoint_slots[endpoint], slots:
                began = time.monotonic()
                phase = "build"
                situation_count = None

                async def after_push(ep: Episode, binding: Binding) -> None:
                    nonlocal situation_count, phase
                    if ep.status != "completed":
                        return
                    record(world, ep, began)
                    # A resumed rollout can close without making another delivery.
                    if session := binding.sessions.get((ep.ep_id, "writer")):
                        phase = "propose"
                        rows = await propose_in_session(lib, world, ep, services, endpoint, ask=session.follow_up(),
                                                        seed=world_seed, slots=_proposal_slots(world))
                        situation_count = len(rows)

                try:
                    if world not in completed:
                        legacy_mode = MODES[world_seed % len(MODES)] if mode == "mixed" else None
                        actual_mode = _start(lib, services, world, source, split, world_seed, world_mode, inspirations,
                                             provenance, skill_text, legacy_mode=legacy_mode)
                        log("opened", world=world, endpoint=endpoint, model=model, attempt=attempt,
                            mode=actual_mode, skills=skill_names)
                        work = Work(world, source, 1, f"{_ROUND}{attempt}")
                        settings = Settings(endpoint, None, max_tokens=_MAX_TOKENS, concurrency=1,
                                            models=models, runs=batch_dir / "runs")
                        groups = await play_groups(lib, [work], settings, grant_tools=research if web_search else None,
                                                   after_push=after_push if propose_situations else None)
                        if world not in completed:
                            with lib.open(world) as store:
                                name, = store.rollouts(source, 0, groups[work])
                                ep = store.load(name)
                            record(world, ep, began)
                            if ep.status != "completed":
                                raise ValueError(ep.failure_reason or ep.status)
                    if propose_situations:
                        phase = "propose"
                        if situation_count is None:
                            rows = await propose(lib, world, completed[world], services, endpoint, len(KINDS),
                                                 seed=world_seed, save=True, slots=_proposal_slots(world))
                            situation_count = len(rows)
                        if situation_count != len(KINDS):
                            raise ValueError(f"saved {situation_count} of {len(KINDS)} situations")
                    return True
                except Exception as exc:  # retain progress; cancellation still stops the batch
                    log("failed", world=world, phase=phase, endpoint=endpoint, seconds=round(time.monotonic() - began, 3),
                        error=f"{type(exc).__name__}: {exc}")
                    return False

        failures += (await asyncio.gather(*(one(*work) for work in pending))).count(False)
        if export_jsonl is not None:
            _export(lib, worlds, completed, export_jsonl)
        log.finished(completed=len(completed), failed=failures)
    print(f"{len(completed)}/{count} worlds completed; {failures} with failed work ({batch_dir / LOG_FILE})")
    return failures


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


def _load_skills(paths: Sequence[Path]) -> tuple[list[str], str]:
    names, texts = [], []
    for path in paths:
        if path.is_dir():
            for file in sorted(path.rglob("*.md")):
                if file.is_file():
                    names.append(file.relative_to(path).as_posix())
                    texts.append(file.read_text(encoding="utf-8").strip())
        else:
            names.append(path.name)
            texts.append(path.read_text(encoding="utf-8").strip())
    return names, "\n\n".join(text for text in texts if text)


def _start(lib: Library, services: Services, world: str, source: str, split: str, seed: int, mode: str,
           inspirations: Sequence[ReferenceWork], provenance: _Provenance, skill_text: str, *,
           legacy_mode: str | None) -> str:
    saved = None
    closed = False
    if lib.path(world).exists():
        with lib.open(world) as store:
            saved = store.load(world)
            closed = store.is_closed(source)
        # A pre-fix mixed batch already minted this world's start under seed parity.
        if legacy_mode and not saved.meta.get("batch_schedule") and saved.meta["prime"]["mode"] == legacy_mode:
            mode = legacy_mode

    root, task = idea_start(world, seed=seed, split=split, mode=mode, inspirations=inspirations)
    prime = root.meta["prime"]
    if saved is not None:
        if (any(saved.meta.get(key) != val for key, val in provenance.items())
                or any(saved.meta["prime"][key] != prime[key] for key in ("seed", "mode", "inspirations"))):
            raise Refused(f"{world}: resume with its original endpoint, model, skills, seed, mode and inspirations")
        if closed:
            return mode
    else:
        root.meta.update(provenance, batch_schedule="endpoint_pass")
        lib.create(root)
    task.payload.update(provenance, prime=prime)
    if skill_text:
        task.payload["actors"]["writer"]["brief"] += "\n\n" + skill_text
    with lib.writing(world) as store:
        situate(store, services, task.suite, task.kind, task.payload, world, name=source)
    return mode


def _proposal_slots(world: str) -> list[str]:
    return [f"{world}/proposed-{i + 1}" for i in range(len(KINDS))]


def _export(lib: Library, worlds: list[str], completed: dict[str, str], path: Path) -> None:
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
                               [f"{world}/build_world", *_proposal_slots(world)] if store.is_closed(name)))
    tmp.replace(path)
