"""Roleplay, writing and project tasks played at a stored position.

Actors talk in turn about a request, on whatever files the position holds, until the
turn budget, an actor or the script ends it. A row holds no book text, so
the suite declares no `text_fields`.

Rubrics. `counts` scores what needs no judge and is the kind's default. The others are
scored by a judge that reads the stored rollout (`READS`; the judge use of the same name,
`judges/findings.py`) and run only on a row that lists them (`payload["rubrics"]`). Each
is asked once per actor the subject held, about the whole task or about each of that actor's
turns, on that actor's view of the rollout (`episode.rollout_evidence`); its row's metrics
are `<dimension>.<criterion>` on 0 to 1, per actor (`.<actor>`) when the subject held several.

    payload = {
        "request": str,                 # the opening line
        "opening": actor,               # who says it (default: the first actor)
        "to": [actor, ...],             # the actors it is addressed to (default: everyone who hears the speaker)
        "max_turns": int,               # lines spoken by all actors together, the request included
        "actors": {actor: {             # in speaking order
            "cast": "scripted" | "subject" | another cast name,
            "name": str,                # optional character name shown in the conversation and used by message
            "brief": str,               # a model actor's system prompt
            "heard_by": [actor, ...],   # who hears this actor's lines (default: everyone)
            "reads": [path, ...],       # restricted files of the position this actor may read
            "tools": [name, ...],       # default: workspace and conversation tools
        }},
        "script": [{"say": str, "to": [actor, ...]?}, ...],  # the scripted actors' lines, in the order they come to speak
    }

Set up at a position (`wa-bench situate`), actors work on that episode's files. Seed
Cards use an open workspace. For hand-authored rows, restricted files stay closed
unless an actor's `reads` grants access. A row played in place starts with no files.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass

from writing_assistant.episode import Episode, rollout_evidence
from writing_assistant.episode.model import files_at
from writing_assistant.episode.store import Task, task_rows
from writing_assistant.episode.tools import WORKSPACE_TOOLS
from writing_assistant.suites import SUBJECT, KindAbout, Services, Tally, converse, script
from writing_assistant.suites.situations.catalog import DEFAULT_JUDGES, listed_judges
from writing_assistant.suites.situations.skills import workspace_skills_prompt
from writing_assistant.suites.situations.world import WorldGate, world_gate

__all__ = ["ABOUT", "DEFAULT_JUDGES", "Situations", "listed_judges", "rebuild_kb_delivered", "suite"]

ABOUT = {
    kind: KindAbout(
        title=title, tests=tests,
        given="Each actor receives a brief and the lines it hears since it last spoke.",
        kept=None, arms={"base": "Every actor as the row describes it."},
    )
    for kind, title, tests in (
        ("roleplay", "Multi-actor roleplay", "Distinguish character voices and keep private information from other actors."),
        ("advance_scene", "Advance scene", "Continue a scene while preserving established facts and viewpoint."),
        ("repair_story", "Repair sprawling story", "Refocus a story without losing continuity across its files."),
    )
}
ABOUT |= {
    "build_world": KindAbout(
        title="Build a world", tests="Create a project with world and cast notes, a working outline, and an opening scene.",
        given="Ideas, a situation, or a reference", kept=None, arms={"base": "Build a project from the start."},
    ),
    "rebuild_kb": KindAbout(
        title="Rebuild the knowledge base", tests="Write notes grounded in a manuscript without changing it.",
        given="Manuscript without a knowledge base", kept=None, arms={"base": "Rebuild notes from the story."},
    ),
}
METRIC_ABOUT = {
    "turns": "Turns taken by all actors together, the opening request included.",
    "subject_lines": "Lines the model under test spoke, to everyone or to named actors, over all the actors it held.",
    "subject_words": "Words in those lines.",
    "rebuild_kb_delivered": "The writer ended the task after writing substantial KB notes without changing other files.",
    "ended_by_": "1 when the conversation ended that way: an actor called conversation_end, the turn budget ran out, "
                 "the script ran out, or nobody had anything left to answer.",
}


@dataclass(frozen=True)
class Reads:
    """A rubric a judge scores by reading the rollout: what each call covers ("task", or
    "turn": one call per turn of the actor) and the (dimension, criterion) pairs it answers."""

    covers: str
    criteria: tuple[tuple[str, str], ...]
    # Delivered turns an actor needs for there to be anything to judge: with fewer, every criterion
    # is `unavailable` and no judge is called (a judge asked anyway scored an actor that never spoke).
    min_turns: int = 1


READS = {
    "world_coherence": Reads("task", (("output", "continuity"), ("output", "visibility"))),
    "character_voice_consistency": Reads("task", (("output", "voice_consistency"),), min_turns=2),
    "thinking_about_prose": Reads("turn", (("thinking", "writing_decision"),)),
}
METRIC_ABOUT |= {
    "output.continuity": "World coherence: the work carries the established facts and the requested changes through (0 to 1).",
    "output.visibility": "World coherence: the actor acted only on what it could know (0 to 1).",
    "output.voice_consistency": "The actor's character stays recognizable across its turns (0 to 1).",
    "thinking.writing_decision": "Per turn: the recorded thinking makes a writing decision the prose carries through (0 to 1).",
}


class Situations:
    tools = staticmethod(converse.tools)
    judged_by = {f"{dimension}.{criterion}": rubric for rubric, reads in READS.items() for dimension, criterion in reads.criteria}
    about = ABOUT
    metric_about = METRIC_ABOUT
    text_fields: dict[str, list[str]] = {}
    rubrics: dict[str, tuple[str, ...]] = {"counts": tuple(ABOUT), "world_gate": ("build_world",)} | dict.fromkeys(READS, ())
    needs = {rubric: (rubric,) for rubric in READS}  # each is its judge's findings and nothing else

    def tasks(self, split: str, where: str | None = None) -> Iterable[Task]:
        return task_rows("situations", split, where)

    def setup(self, task: Task, services, at: Episode | None = None) -> list[Episode]:
        if task.kind not in ABOUT:
            raise ValueError(f"unknown situation kind {task.kind!r}; choose {', '.join(ABOUT)}")
        p = task.payload
        ep = at.begin(task.task_id, task.task_id, task.suite) if at else Episode(task.task_id, task.task_id, task.suite, task.split)
        ep.state["work_ids"] = list(task.work_ids)
        ep.meta["task_kind"] = task.kind
        for key in ("initial_state", "origin"):
            if key in p:
                ep.meta[key] = p[key]
            elif at and key in at.meta:
                ep.meta[key] = at.meta[key]
        if task.kind == "rebuild_kb" and (
            ep.meta.get("initial_state") != "story"
            or not any(path.startswith("manuscript/") and text.strip() for path, text in ep.files.items())
        ):
            raise ValueError("rebuild_kb needs a story start with a manuscript")
        actors = p["actors"]
        ep.actors = {actor: s["cast"] for actor, s in actors.items()}
        models = {actor: s for actor, s in actors.items() if s["cast"] != "scripted"}
        scene_tools = converse.SCENE_TOOLS if len(models) > 1 else (() if task.kind == "build_world" else ("conversation_end",))
        ep.actor_tools = {actor: s.get("tools", [*WORKSPACE_TOOLS, *scene_tools]) for actor, s in models.items()}
        names = {}
        if any(s.get("name") for s in actors.values()):
            names = {actor: " ".join((s.get("name") or actor).split()) or actor for actor, s in actors.items()}
        ep.state["actor_names"] = names
        roster = f"\nPeople here: {', '.join(names.values())}." if names else ""
        ep.state["heard_by"] = {actor: s["heard_by"] for actor, s in actors.items() if "heard_by" in s}
        if "seed" in p:
            ep.state.pop("file_acl", None)
        elif restricted := ep.state.get("file_acl"):
            for actor, spec in actors.items():
                for path in restricted.keys() & set(spec.get("reads", [])):
                    restricted[path].append(actor)
        must_not_read = set((p.get("deterministic_checks") or {}).get("must_not_read") or ())
        system_prompts: dict[str, str] = {}
        for actor, s in models.items():
            base = s["brief"] + roster
            if s["cast"] == SUBJECT:
                readable = {
                    path: text for path, text in ep.files.items()
                    if path not in must_not_read and ep.readable(actor, path)
                }
                if skill_index := workspace_skills_prompt(readable):
                    base = f"{base}\n\n{skill_index}" if base else skill_index
            system_prompts[actor] = base
        ep.state["system_prompts"] = system_prompts
        if task.kind == "build_world":
            if at and "init_depth" in at.meta:
                ep.meta["init_depth"] = at.meta["init_depth"]
            for key in ("generator_endpoint", "generator_model", "skills", "prime", "init_depth", "research_level",
                        "open_weight"):
                if key in p:
                    ep.meta[key] = p[key]
        ep.state["script"] = script.script(p.get("script", []))
        opening = {"actor": p.get("opening", next(iter(actors))), "text": p["request"]} | ({"to": p["to"]} if "to" in p else {})
        ep.state["converse"] = converse.conversation(list(actors), opening, p["max_turns"])
        return [ep]

    async def next_delivery(self, ep: Episode, last_reply: str) -> tuple[str, str] | None:
        return await converse.converse(ep, last_reply, hears=_hears)

    async def score(self, ep: Episode, services, tallies, twin: Episode | None = None) -> dict[str, dict[str, float]]:
        read = [rubric for rubric in tallies if rubric in READS]
        await asyncio.gather(*(_read(ep, services, rubric, tallies[rubric]) for rubric in read))
        return {rubric: tallies[rubric].rates() if rubric in READS else COUNTED[rubric](ep) for rubric in tallies}


async def _read(ep: Episode, services: Services, rubric: str, tally: Tally) -> None:
    """Ask the rubric's judge about each actor the subject held and record its findings, one
    per criterion and call, in an order that depends on the rollout alone. A criterion about
    thinking is not asked where none was recorded (`no_thinking`), nothing is asked of an
    actor with fewer delivered turns than the rubric needs (`unavailable`), and a call with nothing
    left to ask is not made. Whatever the judge returns, a finding is about the actor and the
    scope it was asked about; a criterion it left out is `unparseable`."""
    reads, judge = READS[rubric], services.judges.findings[rubric]
    actors = [actor for actor, cast in ep.actors.items() if cast == SUBJECT]

    async def read_actor(actor: str):
        ev = rollout_evidence(ep, actor)
        cutoff = ev.timeline[-1] if ev.timeline and ep.status == "truncated" else None
        own = [t for t in ev.turns if not t.inherited and t is not cutoff and any(
            e.kind == "file_write" or (e.kind == "say" and e.data["text"].strip()) for e in t.events)]

        async def read_scope(turn: int | None):
            about = {"covers": "task" if turn is None else {"turn": turn}, "actor": actor}
            empty = about | {"cites": [], "evidence": []}
            if len(own) < reads.min_turns:
                return [], [empty | {"dimension": d, "criterion": c, "unscored": "unavailable"}
                            for d, c in reads.criteria], None
            thought = any(t.thinking for t in own if turn in (None, t.turn_idx))
            ask = [(d, c) for d, c in reads.criteria if d == "output" or thought]
            answer = await judge.judge(ev, turn) if ask else None
            got = {(f["dimension"], f["criterion"]): f for f in answer.value
                   if f.get("actor", actor) == actor} if answer and not answer.unscored else {}
            found = [got[d, c] | about if (d, c) in got else
                     empty | {"dimension": d, "criterion": c, "unscored": answer.unscored or "unparseable"}
                     for d, c in ask]
            unasked = [empty | {"dimension": d, "criterion": c, "unscored": "no_thinking"}
                       for d, c in reads.criteria if (d, c) not in ask]
            return found, unasked, answer

        scopes = [None] if reads.covers == "task" or len(own) < reads.min_turns else [t.turn_idx for t in own]
        answers = await asyncio.gather(*(read_scope(turn) for turn in scopes))
        if tally.actor_finished:
            tally.actor_finished(actor, [f for found, unasked, _ in answers for f in (*found, *unasked)])
        return answers

    # Report on completion, but store findings in actor and turn order.
    for answers in await asyncio.gather(*(read_actor(actor) for actor in actors)):
        for found, unasked, answer in answers:
            if answer:
                tally.found(found, judge, answer.calls, by_actor=len(actors) > 1)
            tally.found(unasked, by_actor=len(actors) > 1)


def _counts(ep: Episode) -> dict[str, float]:
    conv = ep.state["converse"]
    mine = [e.data["text"] for e in ep.events if e.kind == "say" and ep.actors[e.actor] == SUBJECT]
    ended = "actor" if conv["ended"] in conv["actors"] else conv["ended"]
    counts = {"turns": float(conv["turns"]), "subject_lines": float(len(mine)),
              "subject_words": float(sum(len(text.split()) for text in mine))} | {
        f"ended_by_{how}": float(ended == how) for how in ("actor", "turn_budget", "script", "silence")}
    if ep.meta.get("task_kind") == "rebuild_kb":
        counts["rebuild_kb_delivered"] = float(rebuild_kb_delivered(ep))
    return counts


def build_world_gate(ep: Episode) -> WorldGate:
    """Check a built world against the author request and visible starting files."""
    depth = ep.meta.get("init_depth", "rich")
    initial = {path: text for path, (text, _) in files_at(ep, 0).items()
               if any(ep.readable(actor, path) for actor, cast in ep.actors.items() if cast == SUBJECT)}
    conv = ep.state["converse"]
    # The author/nudger ends a build_world session; a clean turn completion is finished too.
    finished = ep.status not in {"failed", "truncated"} and (
        conv["ended"] in {"author", "turn_budget", "script"} or ep.actors.get(conv["ended"]) == SUBJECT)
    return world_gate(ep, start_texts=(conv["opening"]["text"],), finished=finished, depth=depth, initial_files=initial)


def _world_gate(ep: Episode) -> dict[str, float]:
    gate = build_world_gate(ep)
    return {"passed": float(gate["passed"]), **{check: float(ok) for check, ok in gate["checks"].items()}}


def _finished(ep: Episode) -> bool:
    return ep.status not in {"failed", "truncated"} and ep.actors.get(ep.state["converse"]["ended"]) == SUBJECT


def rebuild_kb_delivered(ep: Episode) -> bool:
    """An explicit end with new KB material and no net edits outside the KB."""
    if not _finished(ep):
        return False
    before = files_at(ep, 0)
    changed = {p for p in before.keys() | ep.files.keys()
               if (before[p][0] if p in before else None) != ep.files.get(p)}
    return (not any(p.startswith("manuscript/") for p in changed)
            and any(len(ep.files.get(p, "").split()) >= 25 for p in changed))


COUNTED = {"counts": _counts, "world_gate": _world_gate}


def _hears(ep: Episode, speaker: str) -> list[str]:
    return ep.state["heard_by"].get(speaker, ep.state["converse"]["actors"])


suite = Situations()
