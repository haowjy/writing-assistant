"""Play candidate continuations, keep the one the story can build on, and repeat."""

from __future__ import annotations

import fcntl
import json
import random
import uuid

from pydantic import BaseModel, Field
from pydantic_ai import Agent, ModelRetry, PromptedOutput

from writing_assistant.episode.library import Library
from writing_assistant.episode.store import read_jsonl
from writing_assistant.llm.models import agent_settings, build_model
from writing_assistant.master.propose import KINDS, MAX_TOKENS, changed_files, checkpoint, diffs, propose, transcript
from writing_assistant.run import Log
from writing_assistant.run.control import Settings, Work, play_groups
from writing_assistant.run.directory import Refused
from writing_assistant.suites import Services


class _Choice(BaseModel):
    winner: str
    reason: str = Field(min_length=1, max_length=300, description="One sentence on why this story should continue.")


async def grow(lib: Library, world: str, at: str, services: Services, settings: Settings, *,
               master_endpoint: str | None = None, generations: int, candidates: int = 2,
               situations_per_gen: int = 0, seed: int = 0) -> str:
    """Return the last winning checkpoint. Reuse the same directory and flags to resume."""
    if generations < 1 or candidates < 1 or situations_per_gen < 0:
        raise ValueError("generations and candidates must be positive; situations-per-gen cannot be negative")
    if settings.cast is not None:
        raise ValueError("growth plays all model actors on the subject endpoint")
    endpoint = master_endpoint or settings.endpoint
    position = checkpoint(lib, world, at, services, endpoint, settings.endpoint)
    settings.runs.mkdir(parents=True, exist_ok=True)
    path = settings.runs / "growth.jsonl"
    log = Log(path)
    identity = {"library": str(lib.root.resolve()), "world": world, "position": at, "seed": seed,
                "endpoint": settings.endpoint, "master_endpoint": endpoint, "generations": generations,
                "candidates": candidates, "situations_per_gen": situations_per_gen, "max_tokens": settings.max_tokens,
                "models": {e: services.llm.endpoints[e]["model"] for e in (endpoint, settings.endpoint)}}
    with (settings.runs / "growth.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise Refused(f"{settings.runs}: another grow is alive here") from None
        events = read_jsonl(path)
        if events:
            if events[0]["identity"] != identity:
                raise Refused(f"{path}: this directory holds a different growth run")
            run = events[0]["run"]
        else:
            run = uuid.uuid4().hex[:12]
            log("growth", run=run, identity=identity, source_group=world, split=position.split, tags=["grown"])
        selected = {e["generation"]: e for e in events if e["event"] == "selected"}
        prepared = {e["generation"] for e in events if e["event"] == "situated"}
        rng = random.Random(seed)
        kinds = list(KINDS)
        rng.shuffle(kinds)
        try:
            for gen in range(1, generations + 1):
                proposal_seed, choice_seed, situation_seed = (rng.randrange(2**31) for _ in range(3))
                if gen in selected:
                    pick = selected[gen]
                else:
                    print(f"Generation {gen} at {position.ep_id}: proposing {candidates} continuations", flush=True)
                    prefix = f"{world}/grow-{run}-{gen}"
                    rows = await propose(lib, world, position.ep_id, services, endpoint, candidates,
                                         kinds=("advance_scene", "repair_story"), seed=proposal_seed, save=True,
                                         slots=[f"{prefix}-candidate-{i+1}" for i in range(candidates)], continuation=True, grown=True)
                    if not rows:
                        raise Refused(f"generation {gen}: no plausible continuations at {position.ep_id}")
                    work = [Work(world, row.task_id, 1) for row in rows]
                    for row in rows:
                        print(f"  {row.task_id} ({row.kind}: {row.payload['title']})", flush=True)
                    log("candidates", generation=gen, position=position.ep_id, sources=[w.source for w in work])
                    groups = await play_groups(lib, work, settings)
                    with lib.open(world) as store, store.reading():
                        episodes = [store.load(e) for w in work for e in store.rollouts(w.source, 0, groups[w])]
                    outcomes = {ep.ep_id: {"status": ep.status, "changed": changed_files(position.files, ep.files)}
                                for ep in episodes}
                    log("outcomes", generation=gen, candidates=outcomes)
                    evidence = {ep.ep_id: {"diffs": diffs(position.files, ep.files), "transcript": transcript(ep)}
                                for ep in episodes if ep.status == "completed" and outcomes[ep.ep_id]["changed"]}
                    if not evidence:
                        raise Refused(f"generation {gen}: no candidate completed with changed files; see {path}. "
                                      "Start a new growth run with a different seed or endpoint.")
                    winner = await _select(services, endpoint, choice_seed, evidence)
                    pick = {"generation": gen, "position": position.ep_id, "winner": winner.winner,
                            "reason": winner.reason, "candidates": outcomes}
                    log("selected", **pick)

                position = checkpoint(lib, world, pick["winner"], services, endpoint)
                print(f"Generation {gen}: {position.ep_id} — {pick['reason']} "
                      f"({', '.join(pick['candidates'][position.ep_id]['changed'])})", flush=True)
                if situations_per_gen and gen not in prepared:
                    i = ((gen - 1) * situations_per_gen) % len(kinds)
                    batch_kinds = (kinds[i:] + kinds[:i])[:situations_per_gen]
                    rows = await propose(lib, world, position.ep_id, services, endpoint, situations_per_gen,
                                         kinds=batch_kinds, seed=situation_seed, save=True, grown=True, slots=[
                                             f"{world}/grow-{run}-{gen}-situation-{j+1}" for j in range(situations_per_gen)])
                    log("situated", generation=gen, position=position.ep_id, situations=[r.task_id for r in rows])
                    for r in rows:
                        print(f"  {r.task_id} ({r.kind}: {r.payload['title']})", flush=True)
        except Exception as exc:
            log("failed", error=type(exc).__name__)
            raise
        log.finished(frontier=position.ep_id)
    return position.ep_id


async def _select(services: Services, endpoint: str, seed: int, evidence: dict) -> _Choice:
    client = services.llm
    agent = Agent(build_model(client, endpoint, seed=seed), output_type=PromptedOutput(_Choice), retries=3,
                  model_settings=agent_settings(client, endpoint, max_tokens=MAX_TOKENS, temperature=0.4))

    @agent.output_validator
    def candidate(choice: _Choice) -> _Choice:
        if choice.winner not in evidence:
            raise ModelRetry(f"winner must be one of: {', '.join(evidence)}")
        if not (reason := " ".join(choice.reason.split())):
            raise ModelRetry("give one story reason for the choice")
        return choice.model_copy(update={"reason": reason})

    result = await agent.run(
        "Choose the episode to continue. Read the file changes and final dialogue. "
        "Look for consequences that fit the characters and give the next scene somewhere to go. "
        "Give the exact episode ID and one story reason.\n" + json.dumps(evidence, ensure_ascii=False)
    )
    return result.output
