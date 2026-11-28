"""A made-up conversation (placeholder suite; the benchmark's new task kinds will replace it).

One kind, `converse`: actors talk in turn about a request, on whatever files the position
holds, until the turn budget, an actor or the script ends it. A row holds no book text, so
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
        "actors": {actor: {             # in table order, which is speaking order ("seats" in older rows)
            "cast": "scripted" | "subject" | another cast name,
            "name": str,                # optional character name shown in the conversation and used by say_to
            "brief": str,               # a model actor's system prompt
            "heard_by": [actor, ...],   # who hears this actor's lines (default: everyone)
            "reads": [path, ...],       # restricted files of the position this actor may read
            "tools": [name, ...],       # default: the workspace tools and conversation_end
            "sampling": {...},          # temperature, max_tokens, max_steps of a model actor
        }},
        "script": [{"say": str, "to": [actor, ...]?}, ...],  # the scripted actors' lines, in the order they come to speak
    }

Set up at a position (`wa-bench situate`), the actors work on that episode's files; a
restricted file stays closed to every actor `reads` does not name. A task row played in
place (`wa-bench run --suite situations`) starts with no files.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterable
from dataclasses import dataclass

from writing_assistant.episode import Episode, rollout_evidence
from writing_assistant.episode.store import Task, task_rows
from writing_assistant.episode.tools import WORKSPACE_TOOLS
from writing_assistant.judges.findings import render
from writing_assistant.suites import SUBJECT, KindAbout, Services, Tally, converse, script

ABOUT = {"converse": KindAbout(
    title="A conversation among actors",
    tests="Nothing yet: a placeholder that exercises actors, casts and turn-taking with no judge.",
    given="Each model actor gets its brief as a system prompt, then the lines it hears since it last spoke.",
    kept=None,
    arms={"base": "Every actor as the row describes it."},
)}
METRIC_ABOUT = {
    "turns": "Turns taken by all actors together, the opening request included.",
    "subject_lines": "Lines the model under test spoke, to everyone or to named actors, over all the actors it held.",
    "subject_words": "Words in those lines.",
    "ended_by_": "1 when the conversation ended that way: an actor called conversation_end, the turn budget ran out, "
                 "the script ran out, or nobody had anything left to answer.",
}


@dataclass(frozen=True)
class Reads:
    """A rubric a judge scores by reading the rollout: what each call covers ("task", or
    "turn": one call per turn of the actor) and the (dimension, criterion) pairs it answers."""

    covers: str
    criteria: tuple[tuple[str, str], ...]
    # Own turns an actor needs for there to be anything to judge: with fewer, every criterion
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
    "output.voice_consistency": "The actor's character stays recognisable across its turns (0 to 1).",
    "thinking.writing_decision": "Per turn: the recorded thinking makes a writing decision the prose carries through (0 to 1).",
}


class Situations:
    tools = converse.TOOLS
    judged_by = {f"{dimension}.{criterion}": rubric for rubric, reads in READS.items() for dimension, criterion in reads.criteria}
    about = ABOUT
    metric_about = METRIC_ABOUT
    text_fields: dict[str, list[str]] = {}
    rubrics: dict[str, tuple[str, ...]] = {"counts": ("converse",)} | dict.fromkeys(READS, ())
    needs = {rubric: (rubric,) for rubric in READS}  # each is its judge's findings and nothing else

    def tasks(self, split: str, where: str | None = None) -> Iterable[Task]:
        return task_rows("situations", split, where)

    def setup(self, task: Task, services, at: Episode | None = None) -> list[Episode]:
        p = task.payload
        ep = at.begin(task.task_id, task.task_id, task.suite) if at else Episode(task.task_id, task.task_id, task.suite, task.split)
        ep.state["work_ids"] = list(task.work_ids)
        actors = p.get("actors") or p["seats"]  # rows written before actors were called seats
        ep.actors = {actor: s["cast"] for actor, s in actors.items()}
        models = {actor: s for actor, s in actors.items() if s["cast"] != "scripted"}
        ep.actor_tools = {actor: s.get("tools", [*WORKSPACE_TOOLS, *converse.TOOLS]) for actor, s in models.items()}
        names = {}
        if any(s.get("name") for s in actors.values()):
            names = {actor: " ".join((s.get("name") or actor).split()) or actor for actor, s in actors.items()}
        ep.state["actor_names"] = names
        roster = f"\nPeople here: {', '.join(names.values())}." if names else ""
        ep.state["system_prompts"] = {actor: s["brief"] + roster for actor, s in models.items()}
        ep.state["sampling"] = {actor: s["sampling"] for actor, s in models.items() if "sampling" in s}
        ep.state["heard_by"] = {actor: s["heard_by"] for actor, s in actors.items() if "heard_by" in s}
        restricted = ep.state.get("file_acl", {})
        for actor, s in actors.items():
            for path in restricted.keys() & set(s.get("reads", [])):  # any other path is open to every actor already
                restricted[path].append(actor)
        ep.state["script"] = script.script(p.get("script", []))
        opening = {"actor": p.get("opening", next(iter(actors))), "text": p["request"]} | ({"to": p["to"]} if "to" in p else {})
        ep.state["converse"] = converse.conversation(list(actors), opening, p["max_turns"])
        return [ep]

    async def next_delivery(self, ep: Episode, last_reply: str) -> tuple[str, str] | None:
        return await converse.converse(ep, last_reply, hears=_hears)

    async def score(self, ep: Episode, services, tallies, twin: Episode | None = None) -> dict[str, dict[str, float]]:
        converse.upgrade(ep.state)
        read = [rubric for rubric in tallies if rubric in READS]
        await asyncio.gather(*(_read(ep, services, rubric, tallies[rubric]) for rubric in read))
        return {rubric: tallies[rubric].rates() if rubric in READS else COUNTED[rubric](ep) for rubric in tallies}


async def _read(ep: Episode, services: Services, rubric: str, tally: Tally) -> None:
    """Ask the rubric's judge about each actor the subject held and record its findings, one
    per criterion and call, in an order that depends on the rollout alone. A criterion about
    thinking is not asked where none was recorded (`no_thinking`), nothing is asked of an
    actor with fewer own turns than the rubric needs (`unavailable`), and a call with nothing
    left to ask is not made. Whatever the judge returns, a finding is about the actor and the
    scope it was asked about; a criterion it left out is `unparseable`."""
    reads, judge = READS[rubric], services.judges.findings[rubric]
    actors = [actor for actor, cast in ep.actors.items() if cast == SUBJECT]
    calls = []
    for actor in actors:
        ev = rollout_evidence(ep, actor)
        own = [t for t in ev.turns if not t.inherited]
        if len(own) < reads.min_turns:
            calls.append((actor, None, [], "unavailable", None))
            continue
        for turn in [None] if reads.covers == "task" else [t.turn_idx for t in own]:
            thought = any(t.thinking for t in own if turn in (None, t.turn_idx))
            ask = [(d, c) for d, c in reads.criteria if d == "output" or thought]
            calls.append((actor, turn, ask, "no_thinking", judge.judge(render(ev, turn)) if ask else None))
    answers = await asyncio.gather(*(call or asyncio.sleep(0) for *_, call in calls))
    for (actor, turn, ask, unasked, _), j in zip(calls, answers, strict=True):
        about = {"covers": "task" if turn is None else {"turn": turn}, "actor": actor}
        empty = about | {"cites": [], "evidence": []}
        if j:
            got = {} if j.unscored else {(f["dimension"], f["criterion"]): f for f in j.value if f.get("actor", actor) == actor}
            tally.found([got[d, c] | about if (d, c) in got else
                         empty | {"dimension": d, "criterion": c, "unscored": j.unscored or "unparseable"} for d, c in ask],
                        judge, j.replies, by_actor=len(actors) > 1)
        tally.found([empty | {"dimension": d, "criterion": c, "unscored": unasked} for d, c in reads.criteria if (d, c) not in ask],
                    by_actor=len(actors) > 1)


def _counts(ep: Episode) -> dict[str, float]:
    conv = ep.state["converse"]
    mine = [e.data["text"] for e in ep.events if e.kind == "say" and ep.actors[e.actor] == SUBJECT]
    ended = "actor" if conv["ended"] in conv["actors"] else conv["ended"]
    return {"turns": float(conv["turns"]), "subject_lines": float(len(mine)),
            "subject_words": float(sum(len(text.split()) for text in mine))} | {
        f"ended_by_{how}": float(ended == how) for how in ("actor", "turn_budget", "script", "silence")}


COUNTED = {"counts": _counts}


def _hears(ep: Episode, speaker: str) -> list[str]:
    return ep.state["heard_by"].get(speaker, ep.state["converse"]["actors"])


suite = Situations()
