"""A conversation among any number of actors: the step a task kind's `next_delivery` calls.

    state["converse"] = {
        "actors":  [actor, ...],                 # everyone who speaks, in table order
        "order":   "round_robin",                # the only order built
        "opening": {"actor": actor, "text": str, "to": [actor, ...]?},  # the first line, said by an actor
        "max_turns": int,                        # turns taken, all actors together, the opening included
        "turns": 0, "ended": None,               # the step's own place
    }

Every line is a `say` event by the actor that spoke. A public line is visible to the actors
that hear its speaker (`hears(ep, speaker)`; everyone when the kind gives none) and to the
speaker. An addressed line names its listeners in `data["to"]` and is visible to them and
its speaker only, whatever `hears` says: a model actor makes one by calling `say_to` during
its turn, a scripted line or the opening by a `to` on its entry. A kind built on this step
logs no other `say` event. One call of `converse` is one step:

1. At the first step the opening is logged as its actor's line. After that, the reply the
   step is given is the public line of the actor the latest delivery went to; an empty
   reply logs no line.
2. Play is over when an actor has ended it (`conversation_end`), `turns` has reached
   `max_turns`, a scripted actor is to speak and the script has run out, nobody left has
   anything to answer, or the episode is no longer running.
3. The next speaker is the next actor in table order after the last one.
4. A scripted actor (`ep.actors[actor] == "scripted"`) speaks inside the step, from
   `state["script"]` (`suites/script.py`), and the step goes round again. A model actor is
   delivered the lines `Episode.view(actor)` shows it since its last delivery, others' only,
   each as `<speaker>: <text>`, or `<speaker> (to <names>): <text>` for an addressed one; an
   actor that has heard nothing is passed over.

`turns` counts the opening, each scripted line and each delivery answered, whatever was or
was not said in it, so actors that only speak to each other with `say_to` still reach
`max_turns`.

`ended` says who or what ended it: an actor's name, `turn_budget`, `script`, or `silence`
(every actor was passed over, which a `hears` that leaves actors deaf can cause). It stays
None when the episode stopped running instead.

The step keeps its place in `state` and reads the rest from the log, so an episode saved
when a delivery returns, or forked there, goes on exactly as the original would have.

A delivery that leaves the episode truncated ends play (a model call cut off at
`max_tokens`, an actor past `max_steps`). When the actor was not the subject's, the step
fails the episode with `<actor>: <reason>`: a failed episode is never scored, so the subject
is not marked down for what another actor did.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from writing_assistant.episode import Episode
from writing_assistant.episode.tools import ToolTable, schema
from writing_assistant.suites import SUBJECT, script

Hears = Callable[[Episode, str], list[str]]  # (episode, speaker) -> the actors that hear its public lines


def conversation(actors: list[str], opening: dict[str, Any], max_turns: int) -> dict[str, Any]:
    """`state["converse"]` at the start: nothing said yet."""
    return {"actors": actors, "order": "round_robin", "opening": opening, "max_turns": max_turns, "turns": 0, "ended": None}


def upgrade(state: dict[str, Any]) -> dict[str, Any]:
    """`state` with the names an episode stored before actors were called seats renamed in
    place (`converse.seats`, `opening.seat`, `seat_names`): a fork of such an episode plays on
    here, and readers of a closed one find the names they expect. Returns `state`."""
    if "seat_names" in state:
        state["actor_names"] = state.pop("seat_names")
    if conv := state.get("converse"):
        if "seats" in conv:
            conv["actors"] = conv.pop("seats")
        if "seat" in conv["opening"]:
            conv["opening"]["actor"] = conv["opening"].pop("seat")
    return state


async def converse(ep: Episode, last_reply: str, *, hears: Hears | None = None) -> tuple[str, str] | None:
    conv = upgrade(ep.state)["converse"]
    actors = conv["actors"]
    answering = next((e.actor for e in reversed(ep.events) if e.kind == "deliver"), None)  # whose reply `last_reply` is
    if ep.status != "running":
        if answering and ep.actors[answering] != SUBJECT:
            ep.fail(f"{answering}: {ep.failure_reason}")
        return None

    def turn(actor: str, text: str, to: list[str] | None = None) -> str:
        """`actor` takes a turn, saying `text` (nothing, when it is empty) to everyone who hears it or to `to`."""
        if to is not None:
            if refused := _refused(actors, actor, to):
                raise ValueError(f"{ep.ep_id}: {actor}'s line: {refused}")
            _say(ep, actor, text, to)
        elif text:
            heard = hears(ep, actor) if hears else actors
            ep.log(actor, "say", {"text": text}, {s: "full" for s in actors if s == actor or s in heard})
        conv["turns"] += 1
        return actor

    last = turn(**conv["opening"]) if conv["turns"] == 0 else turn(answering, last_reply)
    while conv["ended"] is None:
        if conv["turns"] >= conv["max_turns"]:
            conv["ended"] = "turn_budget"
            break
        at = actors.index(last) + 1
        for actor in actors[at:] + actors[:at]:
            if ep.actors[actor] == "scripted":
                if not script.remaining(ep.state):
                    conv["ended"] = "script"
                else:
                    entry = script.next_entry(ep.state, last_reply if last == answering else "")
                    last = turn(actor, entry["say"], entry.get("to"))
                break
            if message := _heard(ep, actor):
                return actor, message
        else:
            conv["ended"] = "silence"
    return None


def _refused(actors: list[str], speaker: str, to: list[str]) -> str | None:
    """Why `speaker` cannot address a line to `to`; None when it can."""
    if not to:
        return "it is addressed to nobody"
    if unknown := [s for s in to if s not in actors]:
        return f"no actor named {', '.join(unknown)}; the actors are {', '.join(actors)}"
    if speaker in to:
        return "an actor cannot address itself"
    return None


def _say(ep: Episode, speaker: str, text: str, to: list[str]) -> None:
    ep.log(speaker, "say", {"text": text, "to": to}, {s: "full" for s in (speaker, *to)})


def _heard(ep: Episode, actor: str) -> str:
    """What `actor` is delivered: the lines of others it was shown since its last delivery."""
    events = ep.view(actor).events
    since = max((e.idx for e in events if e.kind == "deliver" and e.actor == actor), default=-1)
    names = ep.state.get("actor_names", {})
    lines = []
    for e in events[since + 1:]:
        if e.kind != "say" or e.actor == actor:
            continue
        speaker = names.get(e.actor, e.actor)
        addressed = ", ".join(names.get(to, to) for to in e.data.get("to", []))
        lines.append(f"{speaker}{f' (to {addressed})' if addressed else ''}: {e.data['text']}")
    return "\n\n".join(lines)


def _end(ep: Episode, actor: str, args: dict[str, Any]) -> dict[str, Any]:
    conv = ep.state["converse"]
    if conv["ended"] is None:
        conv["ended"] = actor
    return {"ok": True}


def _say_to(ep: Episode, actor: str, args: dict[str, Any]) -> dict[str, Any]:
    recipients = args["actors"]
    if names := ep.state.get("actor_names"):
        recipients = []
        for requested in args["actors"]:
            name = " ".join(requested.split()).casefold()
            matches = [named for named, full in names.items() if name in (full.casefold(), full.split()[0].casefold())]
            if len(matches) != 1:
                problem = f"Which {requested}? Use the full name" if matches else f"No character named {requested}"
                choices = ", ".join(names[named] for named in matches) if matches else ", ".join(names.values())
                return {"ok": False, "error": f"{problem}. Names: {choices}."}
            recipients.append(matches[0])
    to = list(dict.fromkeys(recipients))
    if refused := _refused(ep.state["converse"]["actors"], actor, to):
        return {"ok": False, "error": refused}
    _say(ep, actor, args["text"], to)
    return {"ok": True}


TOOLS: ToolTable = {
    # An actor that holds this tool ends the conversation by calling it; the reason is on the tool event.
    "conversation_end": (
        schema("conversation_end",
               "End the conversation for everyone. Your reply after calling it is the last line spoken; "
               "nobody answers it.",
               {"reason": {"type": "string", "minLength": 1, "description": "Why the conversation is over, in a sentence."}},
               ["reason"]),
        _end,
    ),
    "say_to": (
        schema("say_to",
               "Say something privately to one or more characters by name. Your final reply is public. "
               "Leave it empty if the private line is all you want to say.",
               {"actors": {"type": "array", "items": {"type": "string"}, "description": "Names of the characters who should hear the line."},
                "text": {"type": "string", "minLength": 1, "description": "The line."}},
               ["actors", "text"]),
        _say_to,
    ),
}
