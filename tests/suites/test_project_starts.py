from dataclasses import replace
from types import SimpleNamespace

import pytest

from writing_assistant.corpus import Work
from writing_assistant.corpus.overlap import shingles
from writing_assistant.episode import Episode
from writing_assistant.episode.tools import Tools
from writing_assistant.gm.initial_states import idea_start
from writing_assistant.suites import listed_rubrics, play
from writing_assistant.suites.situations import Situations, build_world_gate, listed_judges, rebuild_kb_delivered
from writing_assistant.suites.situations.initial_states import story_start
from writing_assistant.suites.situations.opening_pack import opening_pack, opening_pack_prompt, paired_openings
from writing_assistant.suites.situations.world import PRIVATE_DIR, world_gate

_SECTION = "In the old harbour the fishers keep their boats at the south pier after the noon bell. " * 4
_SCENE = '“It is too late,” said Lena as the tide dropped below the stairs. ' * 30
_SECRET = "The mayor paid the ferryman to abandon the red boats."
OPENING_SCENE = "chapter-one.md"
PRIVATE_NOTES = f"{PRIVATE_DIR}the-mayor.md"
_SECTIONS = ("people.md", "maps/harbour.md", "plans/next.md")
_FILES = dict.fromkeys(_SECTIONS, _SECTION) | {PRIVATE_NOTES: _SECRET, OPENING_SCENE: _SCENE}


def _write(path, text):
    return {"name": "write", "arguments": {"path": path, "text": text}}


def _end():
    return {"name": "conversation_end", "arguments": {"reason": "Saved the files."}}


def test_catalog_and_bench_rubric_edits():
    payload = {"rubrics": ["world_coherence"], "rubrics_add": ["counts", "rules_break", "contradiction"],
               "rubrics_drop": ["world_coherence", "contradiction"]}
    ep = Episode("test", "test", "situations", "dev", state={"task": {"kind": "roleplay", "payload": payload}})
    assert listed_rubrics(Situations(), ep) == ["counts"]
    judges = listed_judges("roleplay", payload)
    assert {"voice_slip", "leak", "rules_break"} <= set(judges)
    assert {"contradiction", "world_coherence"}.isdisjoint(judges)
    payload.pop("rubrics_add")
    payload.pop("rubrics_drop")
    assert listed_rubrics(Situations(), ep) == ["world_coherence"]


async def test_build_world_plays_from_idea_and_seals_private_notes(fake_turn):
    root, task = idea_start("port", seed=37)
    assert root.files == {} and root.meta["initial_state"] == "idea" and root.meta["origin"] == "generated"
    assert root.meta["prime"]["seed"] == 37 and task.payload["initial_state"] == "idea"
    suite = Situations()
    ep, = suite.setup(task, None, root)
    assert ep.readable("writer", PRIVATE_NOTES) and not ep.readable("author", PRIVATE_NOTES)
    write, = [s["function"] for s in Tools(ep, "writer", suite.tools).schemas() if s["function"]["name"] == "write"]
    assert "Only actors granted access can read files under `private/`." in write["description"]
    turn = fake_turn([{"tool_calls": [_write(p, text) for p, text in _FILES.items()] + [_end()]}, "Done."],
                     suite.tools)
    await play(suite, [ep], turn)
    ep.complete()
    assert ep.files == _FILES
    assert not ep.readable("writer", PRIVATE_NOTES)
    scored = await suite.score(ep, None, {"world_gate": None})
    assert scored["world_gate"]["passed"] == 1


def test_build_world_gate_checks_author_and_reference_copy_but_not_skills():
    request = "Can the flooded railway be the center of the whole novel? " * 5
    reference = "The last train leaves the harbor station at five every afternoon. " * 5
    skill = "Let every character want something before they enter a room. " * 5
    root, task = idea_start("port", prompt_override=request, initial_files={"refs/train.md": reference})
    task.payload["skills"] = ["dialogue.md"]
    task.payload["actors"]["writer"]["brief"] += "\n\n" + skill
    ep, = Situations().setup(task, None, root)
    tools = Tools(ep, "writer")
    for text, expected in ((skill, True), (request, False), (reference, False)):
        assert tools.call("write", {"path": "notes.md", "text": text})["ok"]
        assert build_world_gate(ep)["checks"]["context_copy"] == expected


async def test_rebuild_kb_plays_from_licensed_story_with_scorer_only_next_chapter(fake_turn):
    work = Work("test:book", "test", "author", "Book", "public-domain", "", "", "train")
    corpus = SimpleNamespace(works={work.work_id: work}, chapters=lambda _: ["The book opens here.", "Held next page."])
    root, task = story_start(corpus, work.work_id, "book")
    assert (root.meta["initial_state"], root.meta["origin"], task.split, task.work_ids) == (
        "story", "public-domain", "train", [work.work_id],
    )
    assert root.files == {"manuscript/chapter-001.md": "The book opens here."}
    assert root.meta["held_files"] == {"next.md": "Held next page."}
    assert "file_acl" not in root.state
    suite = Situations()
    ep, = suite.setup(task, None, root)
    tools = Tools(ep, "writer", suite.tools)
    assert not tools.call("read", {"path": "held/next.md"})["ok"]
    turn = fake_turn([{"tool_calls": [_write("notes.md", _SECTION), _end()]}, "Done."], suite.tools)
    await play(suite, [ep], turn)
    assert rebuild_kb_delivered(ep)
    assert ep.files == root.files | {"notes.md": _SECTION}
    assert tools.call("move", {"src": "manuscript/chapter-001.md", "dst": "kb/chapter.md"})["ok"]
    assert not rebuild_kb_delivered(ep)

    with pytest.raises(ValueError, match="needs a story start"):
        suite.setup(task, None)
    for barred in (replace(work, licence="copyrighted"), replace(work, split="local_dev")):
        corpus.works[work.work_id] = barred
        with pytest.raises(ValueError, match="redistributable public-domain work"):
            story_start(corpus, work.work_id, "book")


def test_world_gate_rejects_damaged_worlds_and_reference_copies():
    ep = Episode("port", "port", "situations", "dev", files=dict(_FILES),
                 state={"file_acl": {PRIVATE_NOTES: []}})
    assert world_gate(ep, start_texts=[], finished=True)["passed"]
    assert not world_gate(ep, start_texts=[], finished=False)["checks"]["finished"]
    cases = [
        ("sections", {_SECTIONS[0]: "# World"}),
        ("opening_scene", {OPENING_SCENE: "- a list item with “dialogue”\n" * 50}),
        ("opening_scene", {OPENING_SCENE: _SCENE[:100]}),
        ("word_budget", {k: "brief" for k in _FILES}),
        ("private_notes", {PRIVATE_NOTES: ""}),
        ("no_private_overlap", {"public.md": _SECRET}),
    ]
    for check, change in cases:
        damaged = replace(ep, files=ep.files | change)
        result = world_gate(damaged, start_texts=[], finished=True, require_private=True)
        assert not result["passed"] and not result["checks"][check]
    leaked = replace(ep, state={"file_acl": {PRIVATE_NOTES: ["Lena"]}})
    assert not world_gate(leaked, start_texts=[], finished=True, require_private=True)["checks"]["private_notes"]
    rich = world_gate(leaked, start_texts=[], finished=True)
    assert rich["passed"] and "private_notes" not in rich["checks"]
    sketch = replace(ep, files={"sketch.md": _SECTION})
    assert world_gate(sketch, start_texts=[], finished=True, depth="minimal")["passed"]
    assert not world_gate(sketch, start_texts=[_SECTION], finished=True, depth="minimal")["checks"]["context_copy"]
    seeds = {"research/reference.md": "Ships waited at low tide. " * 60}
    novel = {"notes.md": _SECTION * 2, "cast.md": "A clerk forges the harbor papers while the city sleeps. " * 11}
    research = replace(ep, files=seeds | novel)
    gate = world_gate(research, start_texts=[], finished=True, depth="research", initial_files=seeds)
    assert gate["passed"] and gate["words"] == sum(len(text.split()) for text in novel.values())
    assert not world_gate(replace(research, files=seeds), start_texts=[], finished=True,
                          depth="research", initial_files=seeds)["passed"]
    result = world_gate(ep, start_texts=[_SCENE], finished=True, source_names=["Lena"])
    assert not result["checks"]["context_copy"] and not result["checks"]["source_names"]
    result = world_gate(ep, start_texts=[], finished=True, source_shingles=shingles(_SCENE))
    assert not result["checks"]["memorization"]
    assert world_gate(ep, start_texts=[], finished=True, source_names=["Len"])["passed"]


def test_opening_packs_hide_private_files_and_match_scene_lengths():
    ep = Episode("port", "port", "situations", "dev", files=_FILES, meta={"held_files": {"key.md": "HIDDEN KEY"}},
                 state={"file_acl": {PRIVATE_NOTES: []}})
    prompt = opening_pack_prompt(ep)
    assert _SECRET not in prompt and "HIDDEN KEY" not in prompt and "Lena" in prompt
    a = opening_pack(ep, "pitch", ("A: One.", "B: Two.", "C: Three."))
    b = replace(a, scene="Shorter opening.")
    first, second = paired_openings(a, b)
    assert first.endswith("“It is") and second.endswith(b.scene)
