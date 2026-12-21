"""The registry sampler draws strictly from the canonical registry and raises on missing sources."""

import random

import pytest

from writing_assistant.makers import taxonomy as t
from writing_assistant.priming import registry as r
from writing_assistant.priming.contract import Term


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / "terms.jsonl"
    rows = [Term(term_id=f"editorial/tones:{x}", source="editorial/tones", path=["tone", x], term=x,
                 licence="test", purpose={}) for x in ("dry", "bleak")]
    path.write_text("".join(row.model_dump_json() + "\n" for row in rows))
    monkeypatch.setattr(r, "TERMS", path)
    for fn in (r.registry, r.paths, r._branches):
        fn.cache_clear()
    yield
    for fn in (r.registry, r.paths, r._branches):
        fn.cache_clear()


def test_strict_registry_sampler_reads_the_registry_and_never_falls_back(registry):
    tone = t.STORY_POOLS["tone"]
    assert {r.sample(random.Random(i), tone)["term"] for i in range(20)} == {"dry", "bleak"}
    with pytest.raises(r.MissingSource):
        r.sample(random.Random(0), t.STORY_POOLS["polti"])
    assert "editorial/polti: no terms" in " ".join(r.preflight())
