import json

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.gm import plausibility, propose


async def test_gm_inspection_and_plausibility_never_receive_held_files(fake_llm, monkeypatch):
    files = {
        "public.md": "The tide turned.",
        "cast.md": "Tomas wants to leave.",
        "held/key.md": "SCORER'S ANSWER",
        "closed/notes.md": "PRIVATE ANSWER",
    }
    ep = Episode("port", "port", "root", "dev", files=files.copy(), file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"closed/": [], "cast.md": ["tomas"]}})
    ep.write_file("tomas", "held/key.md", "CHANGED ANSWER")
    llm = fake_llm([
        {"tool_calls": [{"name": "checkpoint_summary"}, {"name": "list_files"},
                        {"name": "read", "arguments": {"path": "public.md"}}]},
        "The tide turned.",
        json.dumps({"issue": "none", "reason": "No blocker."}),
    ])
    for module in (propose, plausibility):
        monkeypatch.setattr(module, "build_model", lambda client, endpoint, seed: client.model(endpoint))
    endpoint = "gemma-4-26b"
    context = await propose._inspect(ep, llm, endpoint, seed=7)
    row = Task("port/test", "situations", "roleplay", "dev",
               payload={"title": "Turn", "request": "Choose a ship.", "requires": ["public.md"]})
    assert await plausibility.rejection(llm, endpoint, ep, row, context, {}, {}, seed=7) is None

    seen = json.dumps(llm.requests)
    for hidden in ("held/key.md", "closed/notes.md", "SCORER'S ANSWER", "CHANGED ANSWER", "PRIVATE ANSWER"):
        assert hidden not in seen
    assert "cast.md" in seen and files["public.md"] in seen
