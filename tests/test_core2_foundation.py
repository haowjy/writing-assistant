import json

import httpx
import pytest

from writing_assistant.core2.beat_dataset import (
    build_clean_pre2022_pool,
    format_beat_to_prose_prompt,
    reverse_outline_pool,
)
from writing_assistant.core2.constraints import (
    evaluate_prompt_constraints,
    measure_neat_button_endings,
)
from writing_assistant.core2.jsonl_io import open_jsonl, read_jsonl
from writing_assistant.core2.nli_anchor import NLIAnchorScorer


@pytest.mark.parametrize("tail", [b'{"s":"\xe2\x80', b'{"s":', b'{"s":"cut', b'{"s":tru', b'{"s":1'])
def test_resume_torn_record(tmp_path, tail):
    path = tmp_path / "cache"
    path.write_bytes(b'{"a":1}\n' + tail)
    with open_jsonl(path) as (saved, append):
        assert saved == [{"a": 1}]
        append({"b": 2})
    assert list(read_jsonl(path)) == [{"a": 1}, {"b": 2}]


def test_resume_missing_lf(tmp_path):
    path = tmp_path / "cache"
    path.write_bytes(b'{"a":1}')
    with open_jsonl(path) as (saved, append):
        assert saved == [{"a": 1}]
        append({})
    assert path.read_bytes() == b'{"a":1}\n{}\n'


@pytest.mark.parametrize("bad", [b"{\n{}", b"\xff\n{}", b'{"a": bad', b'{"a":\n', b"[]"])
def test_corruption_preserved(tmp_path, bad):
    path = tmp_path / "cache"
    path.write_bytes(bad)
    with pytest.raises(ValueError), open_jsonl(path):
        pytest.fail("opened corrupt cache")
    assert path.read_bytes() == bad


def test_first_past_low():
    text = "I was cold. I had my coat. I was alone. I was tired. I was late. I was home."
    assert evaluate_prompt_constraints(text, pov="First person", tense="past", dialogue_density="low")[
        "passed"
    ]
    assert not evaluate_prompt_constraints(text, pov="omniscient")["passed"]
    assert not evaluate_prompt_constraints(text, tense="present")["passed"]
    assert not evaluate_prompt_constraints(text, dialogue_density="mid")["passed"]
    assert not evaluate_prompt_constraints("")["passed"]


@pytest.mark.parametrize("pov", ["Close third person", "Omniscient narrator"])
def test_third_present_mid(pov):
    text = "She is cold. He is tall. She is fast. He is ill. She is late. He is calm. “I was here.”"
    assert evaluate_prompt_constraints(text, pov=pov, tense="present", dialogue_density="mid")["passed"]
    assert not evaluate_prompt_constraints(text, dialogue_density="high")["passed"]
    assert evaluate_prompt_constraints("“I am done here.”", dialogue_density="high")["passed"]


def test_buttons():
    button = "She came to the house on the corner. Nobody answered the knock on the door. She left."
    assert measure_neat_button_endings(button)["final_para_button"]
    result = measure_neat_button_endings(button + "\nI came. He left. I ran.\n“Run. Hurry. Go.”")
    assert result == {
        "eligible_paras": 2,
        "button_paras": 1,
        "button_para_rate": 0.5,
        "short_final_sent_rate": 1,
        "final_para_button": False,
    }


def test_pool(tmp_path):
    train, test, extra = (tmp_path / f"{name}.jsonl" for name in ("train", "test", "extra"))
    leak = "The green phone rang twice in the hallway."
    test.write_text('{"chosen_comment_id":"x","rejected_comment_id":"y"}\n')
    extra.write_text(json.dumps({"text": leak.upper()}) + "\n")

    def story(name, date="2021-12-31T23:59:59", prefix=""):
        prose = " ".join(f"I was at {name}{i} by the time she reached {i}." for i in range(28))
        return {
            "chosen_timestamp": date,
            "chosen_upvotes": 20,
            "prompt": name,
            "chosen_story": prefix + prose + "\nEdit: More stories\nr/writing",
        }

    rows = [
        story("late", "2022-01-01"),
        story("overlap", prefix=leak + " "),
        story("a"),
        story("b"),
        dict(story("a"), prompt="c"),
        dict(story("d"), prompt="b"),
    ]
    train.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pool = build_clean_pre2022_pool(
        train, test_path=test, exclusion_paths=(), extra_exclusion_paths=[extra], train_size=1, val_size=1
    )
    assert {r["prompt"] for r in pool} == {"a", "b"}
    assert {r["split"] for r in pool} == {"train", "val"}
    assert all("Edit" not in r["prose"] and "r/writing" not in r["prose"] for r in pool)


def test_outline_resume_and_format(tmp_path, monkeypatch):
    def respond(client, url, *, json):
        assert json["messages"][-1]["content"] == "story"
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {"message": {"content": '{"genre":"noir","tone":"dry","beats":["A","B","C","D","E"]}'}}
                ]
            },
        )

    monkeypatch.setattr(httpx.Client, "post", respond)
    pool = [
        {
            "story_hash": "abc",
            "prose": "story",
            "pov": "first_person",
            "tense": "past",
            "dialogue_density": "low",
        }
    ]
    path = tmp_path / "out"
    rows = reverse_outline_pool(pool, path)
    monkeypatch.setattr(httpx.Client, "post", lambda *a, **kw: pytest.fail("replayed"))
    assert reverse_outline_pool(pool, path) == rows
    assert format_beat_to_prose_prompt(rows[0]["beat_sheet"]) == (
        "[BEAT SHEET]\nGenre: noir\nTone: dry\nPOV: first_person\nTense: past\nDialogue density: low\n"
        "1. A\n2. B\n3. C\n4. D\n5. E\n[PROSE]\n"
    )


def test_nli_windows_and_maxima(monkeypatch):
    scorer = NLIAnchorScorer(batch_size=3)

    def entailment(premises, hypotheses):
        return [0.5 if h in p else 0.25 for p, h in zip(premises, hypotheses, strict=True)]

    monkeypatch.setattr(scorer, "_entailment", entailment)
    result = scorer.score(["He left. She stayed.", "He ran."], "It rained. He left. She stayed.")
    assert result == {
        "mean_recall": 0.375,
        "min_recall": 0.25,
        "covered_frac": 0.5,
        "per_beat_scores": [0.5, 0.25],
    }
    assert scorer.score(["He ran."], "")["mean_recall"] == 0
