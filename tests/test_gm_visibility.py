import json

from writing_assistant.episode import Episode
from writing_assistant.gm import plausibility, propose
from writing_assistant.gm.task_seed import SeedBind, SeedCard


async def test_task_maker_and_plausibility_never_receive_held_files(fake_llm, monkeypatch):
    files = {
        "public.md": "The tide turned.",
        "cast.md": "Tomas wants to leave.",
        "closed/notes.md": "PRIVATE ANSWER",
    }
    ep = Episode("port", "port", "root", "dev", files=files.copy(), file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"closed/": [], "cast.md": ["tomas"]}})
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
    view, summary = propose._readonly_view(ep)
    read_paths = set()
    seed_card = SeedCard("query_kb", "read_only", "none", "steady", "none", "report",
                         SeedBind(target_paths=("public.md",)))
    row, _ = await propose._generate(
        llm, endpoint, view, summary, ep, "port", "repair_story", 7, 0, set(), None,
        False, [], seed_card, "Explore the workspace.", "", [], read_paths, "",
    )
    context = "\n".join(view.files[path] for path in read_paths)
    assert await plausibility.rejection(llm, endpoint, ep, row, context, {}, {}, seed=7) is None

    seen = json.dumps(llm.requests)
    for hidden in ("key.md", "closed/notes.md", "SCORER'S ANSWER", "PRIVATE ANSWER"):
        assert hidden not in seen
    assert "cast.md" in seen and files["public.md"] in seen
