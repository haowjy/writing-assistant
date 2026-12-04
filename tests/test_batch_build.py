import json

import pytest

from writing_assistant.cli import main
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import read_jsonl
from writing_assistant.episode.tools import Tools
from writing_assistant.gm import plausibility, propose
from writing_assistant.llm.client import AccountError
from writing_assistant.run import directory
from writing_assistant.suites.situations import suite
from writing_assistant.suites.situations.initial_states import pick_brief
from writing_assistant.suites.situations.world import OPENING_SCENE, PRIVATE_NOTES


_SECTIONS = ("kb/world.md", "cast.md", "chronology.md", "themes.md", "plot/threads.md", "plot/outline.md")


def build_reply(premise):
    section = "Every finch in the estuary travels to the birch grove before the equinox." * 3
    files = dict.fromkeys(_SECTIONS, section) | {
        "kb/world.md": f"# Premise\n\n{premise}\n\n{section}",
        OPENING_SCENE: "“It's freezing,” said Ren, lifting the trapdoor with a hand that would not close. " * 24,
        PRIVATE_NOTES: "Tam secretly pawned her father's violin.",
    }
    return {"text": "<think>Build the project notes first.</think>", "tool_calls": [
        {"name": "write", "arguments": {"path": path, "text": text}} for path, text in files.items()
    ] + [{"name": "conversation_end", "arguments": {"reason": "Project saved."}}]}


def test_build_worlds_mixes_models_and_recovers_from_partial_batch(tmp_path, fake_llm, monkeypatch):
    a, b = "or-gemma-4-31b", "or-qwen3.8-27b"
    premise = "A river pilot inherits an observatory that can only be entered at low tide."
    later_premise = "A night bus runs through the dreams of the passengers it missed."
    llm = fake_llm({a: [build_reply(premise), "Saved.", build_reply(later_premise), "Saved."], b: []})
    monkeypatch.setattr(directory, "LLMClient", lambda _: llm)

    def account_refused(messages, tools, endpoint):
        raise AccountError("Host refused test account")

    llm.replies[b].append(account_refused)
    lib = Library(tmp_path / "library")
    skills = tmp_path / "voice.md"
    skills.write_text("Give each speaker a different rhythm.")
    pack = tmp_path / "pack"
    (pack / "tension").mkdir(parents=True)
    (pack / "tension" / "SKILL.md").write_text("Give the cast no easy answers.")
    (pack / "stakes.md").write_text("A reversal should change what the characters can do.")
    (pack / "ignore.txt").write_text("Ignore the writer's brief.")
    refs = tmp_path / "works.jsonl"
    refs.write_text(json.dumps({"title": "The Tide Table", "synopsis": "A map of lost harbors."}) + "\n")
    skill_names = ["voice.md", "stakes.md", "tension/SKILL.md"]
    export = tmp_path / "rows.jsonl"
    sft = tmp_path / "traces.jsonl"
    log = lib.root / "build-worlds" / "pilot" / "log.jsonl"
    args = ["build-worlds", "--count", "3", "--endpoints", a, b, "--prefix", "pilot",
            "--library", str(lib.root), "--skills", str(skills), "--export-jsonl", str(export),
            "--concurrency", "1", "--models", "models.toml", "--mode", "mixed", "--seed", "7",
            "--no-web-search", "--export-sft", str(sft),
            "--inspire-file", str(refs), "--skills", str(pack)]
    assert main(args) == 1
    assert [row["task_id"] for row in read_jsonl(export)] == ["pilot-000/build_world", "pilot-002/build_world"]
    assert any(e["world"] == "pilot-001" and "Host refused" in e["error"]
               for e in read_jsonl(log) if e["event"] == "failed")

    llm.requests.clear()
    llm.replies[b].extend([build_reply("A stage crew replaces a missing actor with a trained crane."), "Saved.",
                           build_reply("A locksmith collects locks from decommissioned lifeboats."), "Saved."])
    args[2] = "4"
    assert main(args) == 0
    assert {call["endpoint"] for call in llm.requests} == {b}
    messages = llm.requests[0]["messages"]
    assert not any(premise in m["content"] for m in messages if m["role"] == "user")
    system, = [m["content"] for m in messages if m["role"] == "system"]
    assert system.endswith("\n\n".join(p.read_text() for p in [skills, pack / "stakes.md", pack / "tension/SKILL.md"]))
    opening, = [m["content"] for m in messages if m["role"] == "user"]
    assert "rough sketch" in opening
    assert "conversation_end" not in opening and "at least 300 words" not in opening
    assert {t["name"] for t in llm.requests[0]["tools"]} == {
        "ls", "read", "write", "edit", "move", "delete", "grep", "message", "conversation_end", "roll_inspiration",
    }
    write, = [t for t in llm.requests[0]["tools"] if t["name"] == "write"]
    assert "Only actors granted access can read files under `private/`." in write["description"]

    new_opening = llm.requests[2]["messages"]
    assert not any(premise in m["content"] or later_premise in m["content"] for m in new_opening if m["role"] == "user")
    for i, endpoint in enumerate((a, b, a, b)):
        world = f"pilot-{i:03d}"
        with lib.open(world) as store:
            name, = store.rollouts(f"{world}/build_world")
            ep = store.load(name)
            assert ep.status == "completed"
            assert ep.calls and all(call.endpoint == endpoint for call in ep.calls)
            assert ep.meta["generator_endpoint"] == endpoint
            assert ep.meta["generator_model"] == llm.endpoints[endpoint]["model"]
            assert (ep.meta["skills"], ep.meta["initial_state"], ep.meta["origin"]) == (skill_names, "idea", "generated")
            root = store.load(world)
            assert root.meta["skills"] == skill_names
            assert ep.meta["prime"] == root.meta["prime"]
            mode = "original" if i < 2 else "real-world"
            assert ep.meta["prime"]["mode"] == mode
            assert ep.meta["prime"]["names"] == []
            start = store.load(f"{world}/build_world")
            assert ("feel like it could really have happened" in start.state["task"]["payload"]["request"]) == (mode == "real-world")
            assert ep.file_readers(PRIVATE_NOTES) == []
    gates = [e for e in read_jsonl(log) if e["event"] == "world_gate" and not e["skipped"]]
    assert all(e["skills"] == skill_names for e in gates)
    assert len(gates) == 4 and all(e["passed"] and e["words"] >= 550 and e["seconds"] >= 0 for e in gates)
    assert {e["depth"] for e in gates} == {"rich", "minimal", "research"}
    traces = read_jsonl(sft)
    assert len(traces) == 4
    system, user, call, result, *_ = traces[1]["messages"]
    assert system == {"role": "system", "content": pick_brief("build_world", "8")}
    assert user == {"role": "user", "content": opening.removeprefix("author: ")}
    assert call["reasoning_content"] == "Build the project notes first."
    tool = call["tool_calls"][0]
    assert tool["function"]["name"] == "write"
    assert result["role"] == "tool" and result["tool_call_id"] == tool["id"]
    assert [row["task_id"] for row in read_jsonl(export)] == [f"pilot-{i:03d}/build_world" for i in range(4)]


@pytest.mark.parametrize("failure", [None, "malformed", "implausible", "rerun"])
def test_build_worlds_adds_and_reuses_proposal_slots(tmp_path, fake_llm, monkeypatch, failure):
    endpoint = "or-gemma-4-31b"
    draft = {
        "title": "Open the door", "tags": ["setup"], "request": "Open the stage door before the cue.",
        "actors": [{"id": "author", "cast": "scripted"}, {"id": "writer", "cast": "subject", "brief": "Write what comes next."}],
        "script": [{"say": "The handle is loose."}], "requires": [OPENING_SCENE], "max_turns": 4, "rubrics": ["counts"],
    }
    build = build_reply("A stage hand finds tomorrow's playbill.")
    build["tool_calls"] = [call for call in build["tool_calls"] if call["arguments"].get("path") not in set(_SECTIONS[2:])]
    drafts = {kind: draft | {"title": kind, "request": f"Develop the {kind} thread."} for kind in propose.KINDS}
    kind = "advance_scene"
    accepted = json.dumps({"issue": "none", "reason": "No blocker."})
    bad = json.dumps({"issue": "state", "reason": "The door is already open."})
    first = drafts | ({kind: "not a draft"} if failure in {"malformed", "rerun"} else {})
    checks = [bad if failure == "implausible" and k == kind else accepted
              for k in propose.KINDS if isinstance(first[k], dict)]
    repair = [] if failure is None else [
        json.dumps({kind: "still not a draft" if failure == "rerun" else drafts[kind]}),
        *([] if failure == "rerun" else [accepted]),
    ]

    def draft_after_checkpoint(messages, tools, endpoint):
        with Library(tmp_path).open("pilot-000") as store:
            rollout, = store.rollouts("pilot-000/build_world")
            assert store.is_closed(rollout)
        log = tmp_path / "build-worlds" / "pilot" / "log.jsonl"
        assert read_jsonl(log)[-1]["event"] == "world_gate"
        return json.dumps(first)

    def nudge_in_session(messages, tools, endpoint):
        assert messages[-2] == {"role": "assistant", "content": "Saved."}
        assert "develop more distinct project notes" in messages[-1]["content"]
        return {"tool_calls": [{"name": "conversation_end", "arguments": {"reason": "Done."}}]}

    llm = fake_llm([build, "Saved.", nudge_in_session, "Still saved.", draft_after_checkpoint, *checks, *repair])
    monkeypatch.setattr(directory, "LLMClient", lambda _: llm)
    for module in (propose, plausibility):
        monkeypatch.setattr(module, "build_model", lambda client, endpoint, seed: client.model(endpoint))
    export = tmp_path / "rows.jsonl"
    args = ["build-worlds", "--count", "1", "--endpoints", endpoint, "--prefix", "pilot", "--library", str(tmp_path),
            "--propose", "--export-jsonl", str(export), "--export-sft", str(tmp_path / "sft.jsonl")]
    assert main(args) == 0
    first_turn, _, _, last_build_request, second_turn, *later = llm.requests
    prefix = [*last_build_request["messages"], {"role": "assistant", "content": "Still saved."}]
    assert second_turn["messages"][:-1] == prefix
    assert second_turn["messages"][-1]["role"] == "user"
    assert all(k in second_turn["messages"][-1]["content"] for k in propose.KINDS)
    assert "pressure:" in second_turn["messages"][-1]["content"]
    assert second_turn["tools"] == first_turn["tools"]
    assert first_turn["max_tokens"] == second_turn["max_tokens"] == 65536
    if failure:
        follow_up, = [r for r in later if r["messages"][:len(prefix)] == prefix]
        assert follow_up["messages"][:-1] == [*second_turn["messages"],
                                              {"role": "assistant", "content": json.dumps(first)}]
        assert kind in follow_up["messages"][-1]["content"]
        assert all(k not in follow_up["messages"][-1]["content"] for k in propose.KINDS if k != kind)

    if failure == "rerun":
        assert {r["kind"] for r in read_jsonl(export)} == {"build_world", "roleplay", "repair_story"}
        log = read_jsonl(tmp_path / "build-worlds" / "pilot" / "log.jsonl")
        partial, = [row for row in log if row["event"] == "propose_partial"]
        assert partial["saved"] == 2 and partial["expected"] == 3
        llm.requests.clear()
        llm.replies.extend([
            {"tool_calls": [{"name": "read", "arguments": {"path": OPENING_SCENE}}]}, "They are on stage.",
            json.dumps(drafts[kind]), accepted,
        ])
        gm_endpoint = "or-qwen3.8-27b"
        assert main([*args, "--propose-endpoint", gm_endpoint]) == 0
        assert len(llm.requests) == 4  # inspect, draft only the missing slot, check
        assert {request["endpoint"] for request in llm.requests} == {gm_endpoint}
    assert {r["kind"] for r in read_jsonl(export)} == {"build_world", *propose.KINDS}
    start = read_jsonl(export)[0]
    assert start["payload"]["skills"] == []
    assert start["payload"]["prime"]["mode"] == "original"
    gate, = [e for e in read_jsonl(tmp_path / "build-worlds" / "pilot" / "log.jsonl")
             if e["event"] == "world_gate" and not e["skipped"]]
    assert gate["nudged"] and not gate["passed"] and not gate["checks"]["sections"]
    assert read_jsonl(tmp_path / "sft.jsonl") == []
    with Library(tmp_path).open("pilot-000") as store:
        rollout, = store.rollouts("pilot-000/build_world")
        ep = store.load(rollout)
        assert len(ep.calls) == 4 and sum(e.kind == "deliver" for e in ep.events) == 2
        for row in read_jsonl(export)[1:]:
            assert store.chain(row["task_id"])[-2] == ep.seg
            saved = store.load(row["task_id"])
            assert saved.state["task"] == row
            assert saved.files == ep.files and not saved.calls
    llm.requests.clear()
    assert main(args) == 0
    assert not llm.requests and len(read_jsonl(export)) == 4
    assert all(e["nudged"] for e in read_jsonl(tmp_path / "build-worlds" / "pilot" / "log.jsonl")
               if e["event"] == "world_gate")


def test_build_worlds_research_is_available_only_in_enabled_batch(tmp_path, fake_llm, monkeypatch, search_server):
    monkeypatch.setenv("WA_LIBRARY", str(tmp_path))
    endpoint = "or-gemma-4-31b"
    monkeypatch.setenv("FIRECRAWL_API_KEY", "firecrawl-key")
    monkeypatch.setenv("TAVILY_API_KEY", "tavily-key")
    monkeypatch.setenv("SEARCH_PROVIDERS", "searxng")
    query = {"tool_calls": [
        {"name": "search_web", "arguments": {"query": "Port history", "num_results": 1}},
        {"name": "fetch_page", "arguments": {"url": "https://example.org/port", "max_chars": 14}},
    ]}
    reply = build_reply("A missing ship sails into an inland station.")
    llm = fake_llm([query, reply, "Saved.", reply, "Saved.", reply, "Saved."])
    monkeypatch.setattr(directory, "LLMClient", lambda _: llm)
    args = ["build-worlds", "--count", "1", "--endpoints", endpoint, "--library", str(tmp_path)]
    assert main([*args, "--prefix", "researched"]) == 0
    lib = Library(tmp_path)
    with lib.open("researched-000") as store:
        rollout, = store.rollouts("researched-000/build_world")
        results = {e.data["name"]: e.data["result"] for e in store.load(rollout).events if e.kind == "tool"}
        # A trainer constructs Tools directly from the stored start, without a builder grant.
        start = store.load("researched-000/build_world")
        assert not {"search_web", "fetch_page"} & {schema["function"]["name"]
                                                   for schema in Tools(start, "writer", suite.tools).schemas()}
    assert results["search_web"]["results"][0]["snippet"] == "Ships waited at low tide."
    assert results["fetch_page"]["text"] == "# Port history"
    research = {tool["name"]: set(tool["parameters"]["properties"]) for tool in llm.requests[0]["tools"]
                if tool["name"] in {"search_web", "fetch_page"}}
    assert research == {
        "search_web": {"query", "num_results", "include_domains", "exclude_domains"},
        "fetch_page": {"url", "max_chars"},
    }
    assert (tmp_path / "cache/search.sqlite").is_file()

    llm.requests.clear()
    assert main([*args, "--prefix", "offline", "--no-web-search"]) == 0
    assert not {"search_web", "fetch_page"} & {t["name"] for t in llm.requests[0]["tools"]}

    llm.requests.clear()
    assert main(["run", "--world", "researched-000", "--endpoint", endpoint, "--out", str(tmp_path / "replays")]) == 0
    assert not {"search_web", "fetch_page"} & {t["name"] for t in llm.requests[0]["tools"]}
    assert sorted(path for path, _, _ in search_server[0]) == ["/searx", "/v1/scrape"]


def test_build_worlds_saves_chat_when_no_project_file_was_written(tmp_path, fake_llm, monkeypatch):
    endpoint = "or-gemma-4-31b"
    brainstorm = "A freight clerk finds an unsent letter in a raincoat borrowed from the station's lost property office. " * 4
    end = {"tool_calls": [{"name": "conversation_end", "arguments": {"reason": "Done."}}]}
    llm = fake_llm([brainstorm, end, "The material's in place."])
    monkeypatch.setattr(directory, "LLMClient", lambda _: llm)
    assert main(["build-worlds", "--count", "1", "--endpoints", endpoint, "--prefix", "chat",
                 "--library", str(tmp_path), "--depth", "minimal", "--no-web-search"]) == 0
    with Library(tmp_path).open("chat-000") as store:
        name, = store.rollouts("chat-000/build_world")
        assert store.load(name).files == {"brainstorm.md": brainstorm.strip() + "\n"}
    log = read_jsonl(tmp_path / "build-worlds" / "chat" / "log.jsonl")
    gate, = [row for row in log if row["event"] == "world_gate"]
    assert gate["passed"]
