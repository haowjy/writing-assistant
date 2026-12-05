import json

from writing_assistant.episode import Episode
from writing_assistant.gm import plausibility, propose
from writing_assistant.gm.task_seed import SeedBind, SeedCard


async def test_task_maker_and_plausibility_never_receive_held_files(fake_llm, monkeypatch):
    files = {"public.md": "The tide turned.", "cast.md": "Tomas wants to leave."}
    ep = Episode("port", "port", "root", "dev", files=files, file_revs=dict.fromkeys(files, 1))
    ep.meta["held_files"] = {"key.md": "SCORER'S ANSWER"}
    llm = fake_llm([
        {"tool_calls": [{"name": "checkpoint_summary"}, {"name": "ls"},
                        {"name": "read", "arguments": {"path": "public.md"}}]},
        json.dumps({"title": "Turn", "tags": ["plot"], "request": "Which ship would Tomas choose?",
                    "max_turns": 4, "requires": ["public.md"],
                    "actors": [{"id": "author", "cast": "scripted"}, {"id": "writer", "cast": "subject"}]}),
        json.dumps({"issue": "none", "reason": "No blocker."}),
    ])
    for module in (propose, plausibility):
        monkeypatch.setattr(module, "build_model", lambda client, endpoint, seed: client.model(endpoint))
    endpoint = "gemma-4-26b"
    seed_card = SeedCard("query_kb", "read_only", "none", "steady", "none", "report",
                         SeedBind(target_paths=("public.md",)))
    row, _, read_paths = await propose._generate(
        llm, endpoint, ep, "port", "repair_story", 7, 0, set(), None,
        False, [], seed_card, "Explore the workspace.", "", [], set(), "",
    )
    context = "\n".join(ep.files[path] for path in read_paths)
    assert await plausibility.rejection(llm, endpoint, ep, row, context, {}, {}, seed=7) is None

    seen = json.dumps(llm.requests)
    for hidden in ("key.md", "SCORER'S ANSWER"):
        assert hidden not in seen
    assert "cast.md" in seen and files["public.md"] in seen
