"""The repaired arm draws only from the registry; strict, it raises where the old arm falls back."""

import random

import pytest

from writing_assistant.makers import taxonomy as t


@pytest.fixture
def registry(tmp_path, monkeypatch):
    path = tmp_path / "terms.jsonl"
    rows = [t.Term(term_id=f"editorial/tones:{x}", source="editorial/tones", path=["tone", x], term=x,
                   licence="test", purpose={}) for x in ("dry", "bleak")]
    path.write_text("".join(r.model_dump_json() + "\n" for r in rows))
    monkeypatch.setattr(t, "REGISTRY", path)
    for fn in (t.registry, t.paths, t._branches):
        fn.cache_clear()
    yield
    for fn in (t.registry, t.paths, t._branches):
        fn.cache_clear()


def test_strict_repaired_arm_reads_the_registry_and_never_falls_back(registry):
    tone = t.STORY_POOLS["tone"]
    assert {t.sample(random.Random(i), tone, t.REPAIRED)["term"] for i in range(20)} == {"dry", "bleak"}
    with pytest.raises(t.MissingSource):
        t.sample(random.Random(0), t.STORY_POOLS["polti"], t.REPAIRED)
    assert "editorial/polti: no terms" in " ".join(t.preflight(t.REPAIRED))
