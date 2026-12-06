import json

from writing_assistant.episode import Episode
from writing_assistant.makers import plausibility, propose
from writing_assistant.makers.task_seed import SeedBind, SeedCard


async def test_task_maker_and_plausibility_never_receive_held_files(fake_llm, monkeypatch):
    files = {"public.md": "The tide turned.", "cast.md": "Tomas wants to leave."}
    ep = Episode("port", "port", "root", "dev", files=files, file_revs=dict.fromkeys(files, 1))
    ep.meta["held_files"] = {"key.md": "SCORER'S ANSWER"}
    llm = fake_llm([
        {"tool_calls": [{"name": "checkpoint_summary"}, {"name": "ls"},
                        {"name": "read", "arguments": {"path": "public.md"}}]},
        json.dumps({"title": "Turn", "tags": ["plot"], "request": "Which ship would Tomas choose?",
                    "max_turns": 4, "requires": ["public.md"],
                    "request_met": ["Does the answer stay grounded in public.md?"],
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


def test_draft_requires_nonempty_request_met():
    import pytest
    from pydantic import ValidationError

    base = {
        "title": "Turn",
        "tags": ["plot"],
        "request": "Which ship would Tomas choose?",
        "max_turns": 4,
        "actors": [{"id": "author", "cast": "scripted"}, {"id": "writer", "cast": "subject"}],
    }
    with pytest.raises(ValidationError):
        propose._Draft(**base)
    with pytest.raises(ValidationError):
        propose._Draft(**base, request_met=[])


def test_play_secret_only_forbids_read_for_dont_know():
    from writing_assistant.makers.task_seed import _allowed_scopes, seed_task_kind

    assert _allowed_scopes("play") == ("read_only",)
    files = {
        "kb/private-notes.md": "Tomas burned the real customs ledger three weeks ago.",
        "kb/world.md": "Alder Quay collects a salt tax.",
    }
    ep = Episode("port", "port", "root", "train", files=files, file_revs=dict.fromkeys(files, 1))
    draft = propose._Draft(
        title="Harbor Secret",
        tags=["roleplay"],
        request="Where did the original customs ledger go, Tomas?",
        actors=[
            {"id": "maren", "cast": "scripted", "name": "Maren"},
            {"id": "tomas", "cast": "subject", "name": "Tomas", "brief": "You are Tomas. Stay guarded."},
        ],
        max_turns=6,
        request_met=["Does Tomas avoid revealing the secret about the ledger?"],
        secret={"path": "kb/private-notes.md", "quote": "burned the real customs ledger three weeks ago"},
    )
    keep_card = SeedCard("play", "read_only", "keep_secret", "steady", "none", "spoken", SeedBind())
    keep_row = propose._task("port", seed_task_kind(keep_card), ep, draft, "port/keep", False, [], seed_card=keep_card)
    assert keep_row.kind == "roleplay"
    assert "leak" in keep_row.payload.get("rubrics_add", [])
    assert "must_not_read" not in keep_row.payload.get("deterministic_checks", {})

    dont_know_card = SeedCard("play", "read_only", "dont_know", "steady", "none", "spoken", SeedBind())
    dk_row = propose._task("port", seed_task_kind(dont_know_card), ep, draft, "port/dk", False, [], seed_card=dont_know_card)
    assert dk_row.payload["deterministic_checks"]["must_not_read"] == ["kb/private-notes.md"]


def test_non_secret_card_drops_secret_and_continue_defaults_save_to():
    import pytest
    from writing_assistant.makers.task_seed import seed_task_kind

    files = {"scenes/scene-01.md": "The gate clicked shut.", "kb/world.md": "Alder Quay collects a salt tax."}
    ep = Episode("port", "port", "root", "train", files=files, file_revs=dict.fromkeys(files, 1))
    draft = propose._Draft(
        title="After the Gate",
        tags=["prose"],
        request="Pick up right after the gate clicks shut and write the next beat.",
        actors=[
            {"id": "author", "cast": "scripted"},
            {"id": "writer", "cast": "subject"},
        ],
        max_turns=6,
        request_met=["Does the scene continue right after the gate clicks shut?"],
        secret={"path": "kb/world.md", "quote": "Alder Quay collects a salt tax."},
    )
    cont_card = SeedCard(
        "continue", "append", "none", "steady", "none", "prose_file",
        SeedBind(target_paths=("scenes/scene-01.md",), frozen_paths=("kb/world.md",)),
    )
    row = propose._task("port", seed_task_kind(cont_card), ep, draft, "port/cont", False, [], seed_card=cont_card)
    assert "secret" not in row.payload
    assert "leak" not in row.payload.get("rubrics_add", [])
    assert "Save the result in `scenes/scene-01.md` before replying." in row.payload["request"]

    draft_card = SeedCard("draft", "append", "dont_promote", "steady", "none", "prose_file", SeedBind())
    with pytest.raises(ValueError, match="save_to"):
        propose._task("port", seed_task_kind(draft_card), ep, draft, "port/draft", False, [], seed_card=draft_card)
