import numpy as np
import pytest

from writing_assistant.makers.initial_states import idea_start
from writing_assistant.makers.prompt_rewrite import embed_prompt, prompt_is_diverse, rewrite_author_prompt
from writing_assistant.makers.taxonomy import STORY_POOLS, WORLD_POOLS, Work, world_prime
from writing_assistant.makers.user_styles import pick_user_style


async def test_rewrite_uses_author_style_and_shared_research(fake_llm):
    seed = 37
    files = {"ferry interviews.md": "Research notes on a night ferry."}
    message = "Can you read ferry interviews.md and help me figure out whose story this is?"
    client = fake_llm([message])
    prime = world_prime(seed, draw_names=False)
    revised, meta = await rewrite_author_prompt(client, "rewrite", prime, depth="research", research_files=list(files))

    request = client.requests[0]
    assert request["endpoint"] == "rewrite"
    notes = request["messages"][-1]["content"]
    assert "ferry interviews.md" in notes and "look through the research" in notes
    style = pick_user_style(seed)
    assert style.voice in notes
    assert meta["style"] == style.name and meta["length"] == style.length and meta["endpoint"] == "rewrite"
    assert [m["role"] for m in meta["transcript"]] == ["system", "user", "assistant"]
    assert meta["transcript"][-1]["content"] == message

    root, task = idea_start("ferry", seed=seed, depth="research", prompt_override=revised, initial_files=files)
    assert task.payload["request"] == message
    assert root.files == files and root.meta["init_depth"] == "research"
    assert root.meta["prime"] == prime


async def test_rewrite_rejects_harness_instructions(fake_llm):
    client = fake_llm(["Write at least 300 words. Call conversation_end."])
    with pytest.raises(ValueError, match="usable author prompt"):
        await rewrite_author_prompt(client, "rewrite", world_prime(43, draw_names=False))


async def test_rewrite_meld_records_full_transcript_and_attempts(fake_llm):
    client = fake_llm([
        "A rich tapestry of intrigue awaits in this setting.",
        "Thinking of a small town where everyone hides what they owe.",
    ])
    scores = iter([
        {"score": 3.2, "flagged": True, "flagged_phrases": ["rich tapestry"]},
        {"score": -0.8, "flagged": False, "flagged_phrases": []},
    ])
    revised, meta = await rewrite_author_prompt(
        client, "rewrite", world_prime(44, draw_names=False),
        meld_best_of=2, meld_scorer=lambda _: next(scores),
    )
    assert "small town" in revised
    assert meta["meld_candidates"] == 2 and meta["meld_score"] == -0.8
    assert [m["role"] for m in meta["transcript"]] == ["system", "user", "assistant", "user", "assistant"]
    assert "rich tapestry" in meta["transcript"][3]["content"]
    assert len(meta["meld_attempts"]) == 2
    assert meta["meld_attempts"][0]["flagged"] is True and meta["meld_attempts"][0]["flagged_phrases"] == ["rich tapestry"]
    assert meta["meld_attempts"][1]["flagged"] is False


async def test_embedding_diversity_uses_cosine_and_returns_unit_vector(fake_llm):
    client = fake_llm([], vectors={"first": [3.0, 4.0], "same direction": [6.0, 8.0], "another": [-4.0, 3.0]})
    first = await embed_prompt(client, "local-embedding", "first")
    assert prompt_is_diverse(first, [])
    np.testing.assert_allclose(first, [0.6, 0.8])
    duplicate = await embed_prompt(client, "local-embedding", "same direction")
    assert not prompt_is_diverse(duplicate, [first * 5])
    np.testing.assert_allclose(duplicate, first)
    assert prompt_is_diverse(await embed_prompt(client, "local-embedding", "another"), [first])


def test_idea_primes_always_seed_at_least_one_facet_and_mixed_inspirations():
    primes = [world_prime(seed, inspirations=[Work(title="Middlemarch")], draw_names=False) for seed in range(300)]
    assert {bool(p["inspirations"]) for p in primes} == {False, True}
    draws = [p["facets"] for p in primes]
    assert min(map(len, draws)) == 1 and max(map(len, draws)) == 6
    assert all(p["culture"] is None for p in primes)
    assert all(len({f["term"].casefold() for f in draw}) == len(draw) for draw in draws)
    assert any(len({f["facet"] for f in draw}) < len(draw) for draw in draws)
    assert any({"culture", "myth or folklore", "fictional tradition"} <= {f["facet"] for f in draw} for draw in draws)
    assert {"motif", "polti"} <= STORY_POOLS.keys() - WORLD_POOLS.keys()
    assert all(not p["names"] for p in primes)

    root, task = idea_start("light", seed=37, depth="minimal")
    assert root.meta["init_depth"] == "minimal"
    assert "rough sketch" in task.payload["request"]
    assert not any(s in task.payload["request"] for s in ("Names (", "conversation_end", "kb/", "scenes/"))
