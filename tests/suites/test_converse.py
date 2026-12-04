"""The conversation step (`suites/converse.py`) through the placeholder suite that uses it:
who speaks, what each actor is delivered, how a conversation ends, and that one saved at any
delivery goes on as the original did."""

import shutil
from itertools import count
from types import SimpleNamespace

import pytest

from writing_assistant.cli.view import _turns
from writing_assistant.episode import Episode, rollout_evidence
from writing_assistant.episode.segments import Store
from writing_assistant.episode.store import Task
from writing_assistant.judges import Judge
from writing_assistant.run import situate
from writing_assistant.run.scoring import score_episode
from writing_assistant.suites import SUBJECT, converse, play
from writing_assistant.suites.situations import suite

CAST = {"counterpart": "other-endpoint"}


def talk(actors: dict[str, dict], max_turns: int, lines: int = 0, **payload) -> Task:
    """A `converse` row: `actors` maps actor -> its cast name, or a dict with more of its fields."""
    actors = {name: {"brief": f"You are {name}."} | (s if isinstance(s, dict) else {"cast": s}) for name, s in actors.items()}
    return Task("talk", "situations", "roleplay", "dev", [], {
        "request": "Plan the crossing.", "max_turns": max_turns, "actors": actors,
        "script": [{"say": f"scripted line {n}"} for n in range(lines)]} | payload)


def message(actors: list[str], text: str) -> dict:
    return {"name": "message", "arguments": {"actors": actors, "text": text}}


def numbered():
    """A model that never says the same thing twice: `<endpoint> <n>`."""
    n = count()
    return lambda messages, tools, endpoint: f"{endpoint} {next(n)}"


def lines(ep) -> list[tuple[str, str]]:
    return [(e.actor, e.data["text"]) for e in ep.events if e.kind == "say"]


def deliveries(ep) -> list[tuple[str, str]]:
    return [(e.actor, e.data["message"]) for e in ep.events if e.kind == "deliver"]


async def played(task, turn):
    [ep] = suite.setup(task, None)
    await play(suite, [ep], turn)
    ep.complete()
    return ep


TWO = {"author": "scripted", "writer": SUBJECT}
EIGHT = {"gm": "scripted", "ana": SUBJECT, "bo": "counterpart", "crow": "scripted", "dee": SUBJECT, "eli": "counterpart",
         "fen": SUBJECT, "guide": "scripted"}
# Whispers: ana is heard only by the gm and bo, the crow only by dee, and nobody hears eli.
WHISPERS = EIGHT | {"ana": {"cast": SUBJECT, "heard_by": ["gm", "bo"]}, "crow": {"cast": "scripted", "heard_by": ["dee"]},
                    "eli": {"cast": "counterpart", "heard_by": []}}


@pytest.mark.parametrize("actors, budget", [(TWO, 7), (EIGHT, 30), (WHISPERS, 30)], ids=["two", "eight", "eight-whispering"])
async def test_actors_speak_in_turn_to_the_budget_and_each_is_delivered_exactly_the_lines_it_heard(fake_turn, actors, budget):
    turn = fake_turn({"subject-endpoint": [numbered()] * 40, "other-endpoint": [numbered()] * 40}, converse.tools, CAST)
    ep = await played(talk(actors, budget, lines=40), turn)
    conv, names = ep.state["converse"], list(actors)
    assert (ep.status, conv["ended"], conv["turns"], len(lines(ep))) == ("completed", "turn_budget", budget, budget)
    assert lines(ep)[0] == (names[0], "Plan the crossing.")
    if actors is not WHISPERS:  # everyone hears everyone, so nobody is passed over
        assert [actor for actor, _ in lines(ep)] == [names[n % len(names)] for n in range(budget)]
    hearers = {name: s.get("heard_by", names) if isinstance(s, dict) else names for name, s in actors.items()}
    last_sent: dict[str, int] = {}
    for sent in (e for e in ep.events if e.kind == "deliver"):
        heard = [f"{e.actor}: {e.data['text']}" for e in ep.events[last_sent.get(sent.actor, 0):sent.idx]
                 if e.kind == "say" and e.actor != sent.actor and sent.actor in hearers[e.actor]]
        assert heard and sent.data["message"] == "\n\n".join(heard)
        last_sent[sent.actor] = sent.idx
    assert all(ep.actors[actor] != "scripted" for actor in last_sent)
    assert {c.actor: c.endpoint for c in ep.calls} == {
        actor: "subject-endpoint" if ep.actors[actor] == SUBJECT else "other-endpoint" for actor in last_sent}
    replies = {(c.actor, c.response) for c in ep.calls}
    assert {line for line in lines(ep) if ep.actors[line[0]] != "scripted"} == replies


async def test_an_actor_that_has_heard_nothing_is_passed_over(fake_turn):
    """The gm speaks to ana alone and ana answers the gm alone, so bo is never called. And
    when nobody hears anybody the conversation ends instead of going round for ever."""
    actors = {"gm": {"cast": "scripted", "heard_by": ["ana"]}, "ana": {"cast": SUBJECT, "heard_by": ["gm"]}, "bo": "counterpart"}
    ep = await played(talk(actors, 6, lines=10), fake_turn({"subject-endpoint": [numbered()] * 10}, converse.tools, CAST))
    assert [actor for actor, _ in lines(ep)] == ["gm", "ana", "gm", "ana", "gm", "ana"]
    assert {actor for actor, _ in deliveries(ep)} == {"ana"} and ep.state["converse"]["ended"] == "turn_budget"
    deaf = {"ana": {"cast": SUBJECT, "heard_by": []}, "bo": {"cast": "counterpart", "heard_by": []}}
    ep = await played(talk(deaf, 6), fake_turn([], converse.tools, CAST))
    assert (deliveries(ep), ep.state["converse"]["ended"], ep.status) == ([], "silence", "completed")


async def test_an_addressed_line_reaches_its_listeners_and_its_speaker_and_nobody_else(fake_turn):
    """The opening, a model actor's `message` and a script entry, each addressed. bo hears nobody's
    public lines here (`heard_by`), and is still told what ana says to it."""
    actors = {"gm": "scripted", "ana": {"cast": SUBJECT, "heard_by": ["gm", "cy"]}, "bo": "counterpart", "cy": "counterpart"}
    task = talk(actors, 6, to=["ana"], script=[{"say": "A word, cy.", "to": ["cy", "ana"]}])
    refused = [message(["zed"], "x"), message(["ana"], "x"), message([], "x")]
    turn = fake_turn({"subject-endpoint": [{"tool_calls": [*refused, message(["bo", "bo"], "Hold the rope.")]}, "We cross at dawn.", "Agreed."],
                      "other-endpoint": ["bo answers", "cy answers"]}, converse.tools, CAST)
    ep = await played(task, turn)
    said = [(e.actor, e.data["text"], e.data.get("to"), sorted(e.visible_to)) for e in ep.events if e.kind == "say"]
    assert said == [("gm", "Plan the crossing.", ["ana"], ["ana", "gm"]),
                    ("ana", "Hold the rope.", ["bo"], ["ana", "bo"]),
                    ("ana", "We cross at dawn.", None, ["ana", "cy", "gm"]),
                    ("bo", "bo answers", None, ["ana", "bo", "cy", "gm"]),
                    ("cy", "cy answers", None, ["ana", "bo", "cy", "gm"]),
                    ("gm", "A word, cy.", ["cy", "ana"], ["ana", "cy", "gm"]),
                    ("ana", "Agreed.", None, ["ana", "cy", "gm"])]
    assert deliveries(ep) == [("ana", "gm (to ana): Plan the crossing."),
                              ("bo", "ana (to bo): Hold the rope."),
                              ("cy", "ana: We cross at dawn.\n\nbo: bo answers"),
                              ("ana", "bo: bo answers\n\ncy: cy answers\n\ngm (to cy, ana): A word, cy.")]
    errors = [e.data["result"].get("error") for e in ep.events if e.kind == "tool"]
    assert errors == ["no actor named zed; the actors are gm, ana, bo, cy", "an actor cannot address itself", "it is addressed to nobody", None]
    assert (ep.state["converse"]["turns"], ep.state["converse"]["ended"]) == (6, "turn_budget")


async def test_named_private_replies_route_to_the_right_character_and_show_their_outcomes(fake_turn):
    actors = {
        "gm": {"cast": "scripted", "name": "Eda Bell"},
        "clerk": {"cast": SUBJECT, "name": "Mara Sen"},
        "dockhand": {"cast": "counterpart", "name": "Tom Rook"},
        "runner": {"cast": "counterpart", "name": "Tom"},
    }
    replies = [
        {"tool_calls": [message(["Tom"], "Wrong Tom.")]},
        {"tool_calls": [message([" TOM  ROOK ", "Tom Rook"], "Hold the rope."), message(["Eda"], "Watch the gate.")]},
        "We cross at dawn.",
    ]
    turn = fake_turn({"subject-endpoint": replies, "other-endpoint": ["Agreed.", "I'll wait."]}, converse.tools, CAST)
    ep = await played(talk(actors, 4), turn)
    heard = dict(deliveries(ep))
    assert heard["clerk"] == "Eda Bell: Plan the crossing."
    assert "Mara Sen (to Tom Rook): Hold the rope." in heard["dockhand"]
    assert "Hold the rope." not in heard["runner"]
    assert "Wrong Tom." not in {e.data["text"] for e in ep.events if e.kind == "say"}
    calls = _turns(ep)[0]
    assert "message" in calls["available_tools"]
    results = [tool["result"] for call in calls["calls"] for tool in call["tool_calls"]]
    assert [result["ok"] for result in results] == [False, True, True]
    assert "Which Tom?" in results[0]["error"]


async def test_two_actors_that_only_whisper_to_each_other_stop_at_the_turn_budget(fake_turn):
    """Each replies "" after its `message`, so no public line is ever logged after the opening;
    turns are still counted."""
    def whisper(messages, tools, endpoint):
        mine = "ana" if endpoint == "subject-endpoint" else "bo"
        return "" if messages[-1]["role"] == "tool" else {"tool_calls": [message(["bo" if mine == "ana" else "ana"], f"from {mine}")]}

    turn = fake_turn({"subject-endpoint": [whisper] * 20, "other-endpoint": [whisper] * 20}, converse.tools, CAST)
    ep = await played(talk({"ana": SUBJECT, "bo": "counterpart"}, 7), turn)
    assert lines(ep) == [("ana", "Plan the crossing."), *[(("bo", "from bo"), ("ana", "from ana"))[n % 2] for n in range(6)]]
    assert deliveries(ep)[1:3] == [("ana", "bo (to ana): from bo"), ("bo", "ana (to bo): from ana")]
    assert (ep.state["converse"]["turns"], ep.state["converse"]["ended"], ep.status) == (7, "turn_budget", "completed")


async def test_one_endpoint_playing_three_actors_keeps_three_conversations(fake_turn):
    """Each call's prompt is its own actor's brief, the deliveries to that actor and that actor's
    replies: nothing another actor was sent or said outside what it was delivered."""
    turn = fake_turn([numbered()] * 20, converse.tools)
    ep = await played(talk({"ana": SUBJECT, "bo": SUBJECT, "cy": SUBJECT}, 10), turn)
    assert {c.endpoint for c in ep.calls} == {"subject-endpoint"} and {c.actor for c in ep.calls} == {"bo", "cy", "ana"}
    sent: dict[str, list[dict]] = {actor: [{"role": "system", "content": f"You are {actor}."}] for actor in ep.actors}
    for call, request in zip(ep.calls, turn.llm.requests, strict=True):
        delivered = next(e.data["message"] for e in ep.events if e.kind == "deliver" and e.data["turn_idx"] == call.turn_idx)
        sent[call.actor].append({"role": "user", "content": delivered})
        assert [(m["role"], m["content"]) for m in request["messages"]] == [(m["role"], m["content"]) for m in sent[call.actor]]
        sent[call.actor].append({"role": "assistant", "content": call.response})


async def test_a_conversation_of_scripted_actors_ends_when_the_script_does(fake_turn):
    ep = await played(talk({"gm": "scripted", "crow": "scripted"}, 50, lines=3), fake_turn([]))
    assert lines(ep) == [("gm", "Plan the crossing."), ("crow", "scripted line 0"), ("gm", "scripted line 1"), ("crow", "scripted line 2")]
    assert (ep.state["converse"]["ended"], ep.status, ep.calls) == ("script", "completed", [])


async def test_an_actor_ends_the_conversation_by_calling_conversation_end(fake_turn):
    replies = ["Let us wait for the tide.", {"tool_calls": [{"name": "conversation_end", "arguments": {"reason": "The plan is made."}}]},
               "Then we are agreed."]
    ep = await played(talk(TWO, 50, lines=10), fake_turn(replies, converse.tools))
    assert lines(ep) == [("author", "Plan the crossing."), ("writer", "Let us wait for the tide."), ("author", "scripted line 0"),
                         ("writer", "Then we are agreed.")]
    assert (ep.state["converse"]["ended"], ep.status) == ("writer", "completed")


async def test_another_actor_cut_off_fails_the_episode_so_the_subject_is_not_scored_on_it(fake_turn):
    actors = {"author": "scripted", "writer": SUBJECT, "critic": "counterpart"}
    turn = fake_turn({"subject-endpoint": ["A first draft."], "other-endpoint": [{"tool_calls": [{"name": "message", "arguments": '{"to":'}], "finish": "length"}]},
                     converse.tools, CAST, max_tokens=64)
    ep = await played(talk(actors, 50, lines=10), turn)
    assert ep.status == "failed" and ep.failure_reason.startswith("critic: critic ") and "64" in ep.failure_reason
    [(row, _)] = (await score_episode(suite, ep, None, None, ["counts"])).values()
    assert row["skipped"] == ep.failure_reason and row["rubric"] == "counts" and "metrics" not in row


async def test_a_model_cut_off_in_the_middle_of_a_tool_call_ends_the_turn_without_running_it(fake_turn):
    """Practice Run 1: the call was run and its broken arguments sent back, and the server answered HTTP 500."""
    turn = fake_turn([{"tool_calls": [{"name": "message", "arguments": '{"to":'}], "finish": "length"}], converse.tools, max_tokens=64)
    ep = await played(talk(TWO, 50, lines=10), turn)
    assert ep.status == "truncated" and "64" in ep.calls[-1].ext["error"]
    assert [e for e in ep.events if e.kind == "tool"] == [] and len(turn.llm.requests) == 1


async def test_an_actor_with_fewer_turns_than_a_rubric_needs_is_unavailable_and_no_judge_reads_it(fake_turn):
    """Practice Run 1: a judge asked about a courier who never spoke scored its voice 2 of 2."""
    asked = []

    async def judge(record, turn):
        asked.append(record.actor)
        return [{"covers": "task", "dimension": "output", "criterion": c, "value": 2, "cites": [], "evidence": []}
                for c in ("continuity", "visibility", "voice_consistency")], []

    findings = {use: Judge(judge, {"use": use}) for use in ("world_coherence", "character_voice_consistency")}
    services = SimpleNamespace(judges=SimpleNamespace(findings=findings))
    # The budget ends the talk after a's one turn: b never speaks.
    ep = await played(talk({"author": "scripted", "a": SUBJECT, "b": SUBJECT}, 2), fake_turn(["We sail at dawn."], converse.tools))
    scored = await score_episode(suite, ep, None, services, list(findings))
    unscored = {rubric: sorted((j["actor"], j["criterion"]) for j in found.items if j.get("unscored") == "unavailable")
                for rubric, (_, found) in scored.items()}
    assert asked == ["a"]
    assert unscored == {"world_coherence": [("b", "continuity"), ("b", "visibility")],
                        "character_voice_consistency": [("a", "voice_consistency"), ("b", "voice_consistency")]}


async def test_a_conversation_of_eight_saved_at_any_delivery_goes_on_as_the_original_did(fake_turn, tmp_path):
    """Killed after any delivery returned and continued from the store, the conversation asks
    the models the same things and ends as the same episode: the step's place is in the
    episode, and the scripted lines it spoke between two deliveries were saved with it. Every
    third turn says a line to the gm with `message` before it replies, which puts a line on the
    log in the middle of the turn."""
    replies = [r for n in range(40) for r in ([{"tool_calls": [message(["gm"], f"aside {n}")]}] if n % 3 == 0 else []) + [f"reply {n}"]]
    killed = []

    async def finish(store, ep, turn, copies=False):
        async def saved(ep, actor, message):
            await turn(ep, actor, message)
            store.append(ep)
            if copies:
                killed.append((shutil.copy(store.path, tmp_path / f"killed-{len(killed) + 1}.db"), len(turn.llm.requests)))

        await play(suite, [ep], saved)
        ep.complete()
        store.close(ep)

    [ep] = suite.setup(talk(WHISPERS, 30, lines=40), None)
    turn = fake_turn(replies, converse.tools, CAST)
    with Store(tmp_path / "store.db") as store:
        store.append(ep)
        await finish(store, ep, turn, copies=True)
    assert len(killed) == len(deliveries(ep)) > 10
    for copy_path, answered in killed:
        with Store(copy_path) as store:
            [reopened] = store.episodes(closed=False)
            resumed = fake_turn(replies[answered:], converse.tools, CAST)
            await finish(store, reopened, resumed)
            assert [r["messages"] for r in resumed.llm.requests] == [r["messages"] for r in turn.llm.requests[answered:]]
            assert reopened.events == ep.events and reopened.state == ep.state
            assert store.load(ep.ep_id) == reopened


async def test_a_stored_rollouts_evidence_is_one_actors_turns_with_the_whole_record_beside_them(fake_turn, tmp_path):
    """`rollout_evidence` over rollouts reloaded read-only: a situation set up where an earlier
    session ended, played by eight actors, then forked after its third delivery. ana writes
    a file, thinks twice and replies in every turn; the other endpoint returns no thinking."""
    def subject(messages, tools, endpoint):
        actor, n = messages[0]["content"].split()[2].rstrip("."), sum(m["role"] == "user" for m in messages)
        if actor != "ana":
            return f"{actor} speaks"
        if messages[-1]["role"] == "user":
            return {"text": f"<think>ana thinks {n}</think>", "tool_calls": [
                {"name": "write", "arguments": {"path": f"ana-{n}.md", "text": f"note {n}"}}]}
        return f"<think>ana decides {n}</think>ana says {n}"

    async def play_out(store, ep):
        turn = fake_turn({"subject-endpoint": [subject] * 80, "other-endpoint": ["the other speaks"] * 40}, converse.tools, CAST)

        async def saved(ep, actor, message):
            await turn(ep, actor, message)
            store.append(ep)

        store.append(ep)
        await play(suite, [ep], saved)
        ep.complete()
        store.close(ep)

    actors = EIGHT | {"ana": {"cast": SUBJECT, "reads": ["secret.md"]}}
    task = talk(actors, 20, lines=40)
    with Store(tmp_path / "store.db") as store:
        root = Episode(ep_id="sel", task_id="sel", suite="situations", split="dev", files={"kb.md": "Sel.", "secret.md": "Orin."},
                       file_revs={"kb.md": 1, "secret.md": 1}, state={"file_acl": {"secret.md": ["gm"]}})
        store.add_starts(root)
        earlier = store.load("sel", at=0).rollout(0, 0, "old")  # the position: a session that said and wrote things
        earlier.log("old-actor", "say", {"text": "an earlier session"}, {"*": "full"})
        earlier.write_file("old-actor", "draft.md", "From before.")
        store.close(earlier)
        [situation] = situate(store, None, "situations", "roleplay", task.payload, earlier.ep_id, name="sel/table")
        whole = store.load("sel/table", at=0).rollout(0, 0, "g")
        await play_out(store, whole)
        forked = store.load(whole.ep_id, at=3).rollout(3, 0, "h")
        await play_out(store, forked)
    with Store(tmp_path / "store.db", readonly=True) as store:
        whole, forked, at_fork = store.load(whole.ep_id), store.load(forked.ep_id), store.load(whole.ep_id, at=3)
        situation = store.load("sel/table")
    ana, bo = rollout_evidence(whole, "ana"), rollout_evidence(whole, "bo")
    assert (ana.brief, ana.task["task_id"], ana.task["payload"], ana.status) == ("You are ana.", "sel/table", task.payload, "completed")
    to_ana = [(e.data["turn_idx"], e.data["message"]) for e in whole.events if e.kind == "deliver" and e.actor == "ana"]
    assert [(t.turn_idx, t.heard) for t in ana.turns] == to_ana and len(to_ana) == len(set(to_ana)) == 3
    for n, t in enumerate(ana.turns, 1):
        assert [c.finish_reason for c in t.calls] == ["tool_call", "stop"] and not t.inherited
        assert (t.thinking, t.reply) == (f"ana thinks {n}\n\nana decides {n}", f"ana says {n}")
        assert [e.data["result"] for e in t.events if e.kind == "tool"] == [{"ok": True, "path": f"ana-{n}.md"}]
        assert [e.data for e in t.events if e.kind == "file_write"] == [
            {"path": f"ana-{n}.md", "rev": 1, "before": None, "after": f"note {n}"}]
    assert [(t.thinking, len(t.calls), t.reply) for t in bo.turns] == [(None, 1, "the other speaks")] * len(bo.turns)
    assert all(e.kind != "file_write" for t in bo.turns for e in t.events)
    start = {"kb.md": ("Sel.", 1), "secret.md": ("Orin.", 1), "draft.md": ("From before.", 1)}
    assert ana.files_at_start == start == {p: (t, situation.file_revs[p]) for p, t in situation.files.items()}
    assert "secret.md" in ana.visible and "secret.md" not in bo.visible and "kb.md" in bo.visible
    assert ana.events == whole.events and not any(e.actor == "old-actor" for e in ana.events)  # nothing of the position's earlier play
    # Forked after the third delivery (to ana, bo and dee): each one's first turn is inherited, no later one.
    for actor in ("ana", "bo", "dee", "eli"):
        ev = rollout_evidence(forked, actor)
        assert [t.inherited for t in ev.turns] == [actor != "eli"] + [False] * (len(ev.turns) - 1) and len(ev.turns) > 1
        assert ev.files_at_start == {p: (t, at_fork.file_revs[p]) for p, t in at_fork.files.items()} == start | {"ana-1.md": ("note 1", 1)}
