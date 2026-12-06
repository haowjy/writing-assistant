import json
import re

import pytest

from writing_assistant.cli import main
from writing_assistant.episode.library import Library
from writing_assistant.episode.store import read_jsonl
from writing_assistant.episode.tools import Tools
from writing_assistant.makers import plausibility, propose
from writing_assistant.llm.client import AccountError
from writing_assistant.run import directory
from writing_assistant.suites.situations import suite
from writing_assistant.suites.situations.initial_states import pick_brief
from writing_assistant.suites.situations.world import OPENING_SCENE, PRIVATE_NOTES


_SECTIONS = ("kb/world.md", "cast.md", "chronology.md", "themes.md", "plot/threads.md", "plot/outline.md")


def build_reply(premise):
    section = "Every finch in the estuary travels to the birch grove before the equinox." * 12
    files = dict.fromkeys(_SECTIONS, section) | {
        "kb/world.md": f"# Premise\n\n{premise}\n\n{section}",
        OPENING_SCENE: "“It's freezing,” said Ren, lifting the trapdoor with a hand that would not close. " * 80,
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
        "ls", "read", "write", "edit", "move", "delete", "grep", "history_lookup",
        "conversation_end", "roll_inspiration",
    }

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
            assert start.state["task"]["payload"]["actors"]["writer"]["brief"] == pick_brief("build_world", world)
            assert start.state["system_prompts"]["writer"] == ep.state["system_prompts"]["writer"] == pick_brief("build_world", world)
            assert ep.file_readers(PRIVATE_NOTES) is None
    gates = [e for e in read_jsonl(log) if e["event"] == "world_gate" and not e["skipped"]]
    assert all(e["skills"] == skill_names for e in gates)
    assert len(gates) == 4 and all(e["passed"] and e["words"] >= 2000 and e["seconds"] >= 0 for e in gates)
    # Mixed depth alternates rich and minimal.
    assert {e["depth"] for e in gates} == {"rich", "minimal"}
    traces = read_jsonl(sft)
    assert len(traces) == 4
    system, user, call, result, *_ = traces[1]["messages"]
    assert system == {"role": "system", "content": pick_brief("build_world", "pilot-001")}
    assert user == {"role": "user", "content": opening.removeprefix("author: ")}
    assert call["reasoning_content"] == "Build the project notes first."
    tool = call["tool_calls"][0]
    assert tool["function"]["name"] == "write"
    assert result["role"] == "tool" and result["tool_call_id"] == tool["id"]
    assert [row["task_id"] for row in read_jsonl(export)] == [f"pilot-{i:03d}/build_world" for i in range(4)]


@pytest.mark.parametrize("failure", [None, "malformed", "implausible", "rerun"])
def test_build_worlds_adds_and_reuses_proposal_slots(tmp_path, fake_llm, monkeypatch, failure):
    endpoint = "or-gemma-4-31b"
    task_endpoint = "or-qwen3.8-27b"
    library = Library(tmp_path)
    build = build_reply("A stage hand finds tomorrow's playbill.")
    build["tool_calls"] = [call for call in build["tool_calls"] if call["arguments"].get("path") not in set(_SECTIONS[2:])]
    log_path = tmp_path / "build-worlds" / "pilot" / "log.jsonl"
    checked = []
    task_calls = []
    read_paths = set()
    rerunning = False

    def nudge_in_session(messages, tools, endpoint):
        assert messages[-2] == {"role": "assistant", "content": "Saved."}
        assert "Break out more distinct project notes" in messages[-1]["content"]
        return {"tool_calls": [{"name": "conversation_end", "arguments": {"reason": "Done."}}]}

    def task_maker(messages, tools, endpoint):
        with library.open("pilot-000") as store:
            rollout, = store.rollouts("pilot-000/build_world")
            assert store.is_closed(rollout)
        prompt = messages[-1]["content"]
        if prompt.startswith("Check whether this task"):
            assert OPENING_SCENE in prompt and "said Ren" in prompt
            issue = "state" if failure == "implausible" and not checked else "none"
            checked.append(issue)
            return json.dumps({"issue": issue, "reason": "Check the state of the stage door."})
        task_calls.append(messages)
        assert {t["name"] for t in tools} == {
            "ls", "read", "grep", "checkpoint_summary", "roll_inspiration",
        }
        assert read_jsonl(log_path)[-1]["event"] in {"world_gate", "dropped"}
        assert not any("Still saved." in m["content"] for m in messages)
        if checked:
            assert all("Rejected landmark" not in m["content"] for m in messages if m["role"] == "assistant")
        assert messages[0] == {"role": "system", "content": "Read the current playbill."}
        tail = next(m["content"] for m in reversed(messages)
                    if m["role"] == "user" and m["content"].startswith("Task goal:"))
        is_brainstorm = "Explore genuinely distinct story directions" in tail
        is_what_if = "Set save_to to a new path." in tail
        needs_secret = "Bind secret to an existing path" in tail
        if failure == "rerun" and is_brainstorm and not rerunning:
            return "Not JSON."
        if failure == "malformed" and len(task_calls) == 1:
            return "Not JSON."
        # Deliberately draft before reading: the validator needs the bound file, not any file.
        if "Call read()" in prompt:
            paths = re.search(r"Target path\(s\): (.+)\.", tail)
            needed = paths[1].split(", ") if paths else [OPENING_SCENE]
            read_paths.update(needed)
            return {"tool_calls": [{"name": "read", "arguments": {"path": path}} for path in needed]}
        title = "Rejected landmark" if failure == "implausible" and not checked else f"Stage door {len(checked) + 1}"
        request = "Could you set up the moment Ren calls for help?"
        return json.dumps({
            "title": title, "tags": ["setup"], "request": request,
            "save_to": "stage-door.md" if is_what_if else None,
            "secret": {"path": PRIVATE_NOTES, "quote": "Tam secretly pawned her father's violin."}
            if needs_secret else None,
            "actors": [{"id": "author", "cast": "scripted", "name": "Author"},
                       {"id": "writer", "cast": "subject", "name": "Writer"}],
            "max_turns": 4,
            "request_met": ["Does the draft set up the moment Ren calls for help?"],
        })

    llm = fake_llm([build, "Saved.", nudge_in_session, "Still saved.", *([task_maker] * 35)])
    monkeypatch.setattr(directory, "LLMClient", lambda _: llm)
    for module in (propose, plausibility):
        monkeypatch.setattr(module, "build_model", lambda client, endpoint, seed: client.model(endpoint))
    export = tmp_path / "rows.jsonl"
    sft = tmp_path / "sft.jsonl"
    skills = tmp_path / "task-skill.md"
    skills.write_text("Read the current playbill.")
    args = ["build-worlds", "--count", "1", "--endpoints", endpoint, "--prefix", "pilot", "--library", str(tmp_path),
            "--propose", "--propose-skills", str(skills), "--export-jsonl", str(export), "--export-sft", str(sft),
            "--no-web-search", "--seed", "3"]
    assert main(args) == 0
    assert checked.count("state") == (failure == "implausible")
    assert {OPENING_SCENE, "kb/world.md"} <= read_paths
    if failure == "rerun":
        partial, = [row for row in read_jsonl(log_path) if row["event"] == "propose_partial"]
        assert partial["saved"] == 3 and partial["expected"] == 4
        llm.requests.clear()
        rerunning = True
        assert main([*args, "--propose-endpoint", task_endpoint]) == 0
        assert len(llm.requests) == 4  # target read retry, tool call, redraft, plausibility check
        assert {request["endpoint"] for request in llm.requests} == {task_endpoint}
    rows = read_jsonl(export)
    assert [row["task_id"] for row in rows] == [
        "pilot-000/build_world", *(f"pilot-000/proposed-{i}" for i in range(1, 5))
    ]
    assert rows[0]["payload"]["skills"] == []
    assert rows[0]["payload"]["prime"]["mode"] == "original"
    gate, = [e for e in read_jsonl(log_path) if e["event"] == "world_gate" and not e["skipped"]]
    assert gate["nudged"] and not gate["passed"] and not gate["checks"]["sections"]
    assert read_jsonl(sft) == []
    with library.open("pilot-000") as store:
        rollout, = store.rollouts("pilot-000/build_world")
        ep = store.load(rollout)
        assert len(ep.calls) == 4 and sum(e.kind == "deliver" for e in ep.events) == 2
        for row in rows[1:]:
            assert store.chain(row["task_id"])[-2] == ep.seg
            saved = store.load(row["task_id"])
            assert saved.state["task"] == row and saved.files == ep.files and not saved.calls
            assert row["payload"]["seed"]
            assert not saved.state["actor_names"]
    llm.requests.clear()
    assert main(args) == 0
    assert not llm.requests and read_jsonl(export) == rows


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
    # The first world's mixed research level is deep: one search and its fetches before the build.
    assert sorted(path for path, _, _ in search_server[0]) == ["/searx", "/searx", "/v2/scrape", "/v2/scrape"]


def test_build_worlds_saves_chat_when_no_project_file_was_written(tmp_path, fake_llm, monkeypatch):
    endpoint = "or-gemma-4-31b"
    brainstorm = "A freight clerk finds an unsent letter in a raincoat borrowed from the station's lost property office. " * 32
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
