import json
from threading import Event
from unittest.mock import Mock

import httpx
import pytest

from writing_assistant.core2.beat_dataset import (
    format_beat_to_prose_prompt,
    plan_test_beats,
    reverse_outline_pool,
)
from writing_assistant.core2.jsonl_io import read_jsonl
from writing_assistant.core2.run_ab_eval import select_and_score, select_candidate
from writing_assistant.core2.train_base_renderer import (
    encode_example,
    freeze_and_find_targets,
)

_TAGS = {"pov": "First person", "tense": "past", "dialogue_density": "low"}
_PROMPT = dict(**_TAGS, title="A <key>", prompt="Find it.", genre="noir", tone="dry", prompt_id="a")
_SHEET = dict(**_TAGS, genre="noir", tone="dry", beats=list("ABCDE"))


def test_completion_mask():
    tokenizer = Mock(eos_token="!")
    tokenizer.encode.side_effect = lambda text, add_special_tokens: list(map(ord, text))
    row = {"beat_sheet": _SHEET, "prose": "  Story.\n"}
    prefix = format_beat_to_prose_prompt(_SHEET)
    n = len(prefix)
    encoded = encode_example(row, tokenizer, 2048)
    assert encoded["input_ids"] == list(map(ord, prefix + "Story.!"))
    assert encoded["labels"] == [-100] * n + list(map(ord, "Story.!"))
    assert encoded["tokens"] == 7
    assert encode_example(row, tokenizer, n + 2)["labels"] == [-100] * n + [83, 116]
    assert encode_example(row, tokenizer, n) is None


def test_only_text_adapters():
    model = Mock()
    names = [
        "model.language_model.layers.0." + name
        for name in ("linear_attn.in_proj_z", "linear_attn.out_proj", "mlp.up_proj", "self_attn.q_proj")
    ]
    model.named_modules.return_value = [
        (name, Mock())
        for name in names
        + ["model.visual.layers.0.mlp.up_proj", "lm_head", "model.language_model.layers.0.norm"]
    ]
    assert freeze_and_find_targets(model) == names
    model.requires_grad_.assert_called_once_with(False)


def test_ordered_retry(tmp_path, monkeypatch):
    second = Event()
    failures = iter([503, "{", "{}"])
    calls = []

    def post(client, url, *, json):
        assert json["temperature"] == 0.2 and json["top_p"] == 0.8
        story = json["messages"][-1]["content"]
        calls.append(story)
        request = httpx.Request("POST", url)
        if story == "first":
            assert second.wait(5)
            error = next(failures, None)
            if error == 503:
                return httpx.Response(503, request=request)
        else:
            second.set()
            error = None
        content = error or '```json\n{"genre":"g","tone":"t","beats":["A","B","C","D","E"]}\n```'
        return httpx.Response(
            200, request=request, json={"choices": [{"message": {"content": content}}]}
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.setattr("time.sleep", lambda s: None)
    pool = [dict(**_TAGS, prose=s, story_hash=s) for s in ("first", "second")]
    path = tmp_path / "pairs"
    rows = reverse_outline_pool(pool, path, max_workers=2)
    assert [r["prose"] for r in rows] == ["first", "second"]
    assert rows == list(read_jsonl(path)) == reverse_outline_pool(pool, path)
    assert calls.count("first") == 4 and calls.count("second") == 1


def test_selection():
    def candidate(layer0, style, nli):
        checks = {key: {"ok": i < style} for i, key in enumerate(("pov", "tense", "dialogue_density"))}
        return {
            "constraints": dict(layer0={"passed": layer0}, passed=layer0 and style == 3, **checks),
            "nli": {"mean_recall": nli},
        }

    veto = candidate(False, 3, 1)
    partial = candidate(True, 2, 0.5)
    clean_zero = candidate(True, 0, 0.0)
    best = candidate(True, 3, 0.3)
    assert select_candidate([veto, partial, best, candidate(True, 3, 0.2)]) is best
    assert select_candidate([partial, veto]) is partial
    assert select_candidate([veto, clean_zero]) is clean_zero
    assert select_candidate([candidate(False, 2, 1), veto]) is veto
    assert select_candidate([candidate(False, 2, 1), partial, candidate(True, 2, 0.4)]) is partial


def test_plan_score_resume_and_atlas(tmp_path, monkeypatch):
    def post(client, url, *, json):
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={"choices": [{"message": {"content": '{"beats":["A","B","C","D","E"]}'}}]},
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    plans = plan_test_beats([_PROMPT], tmp_path / "beats")
    assert plans[0]["beat_sheet"] == _SHEET
    story = "I was cold. I had my coat. I was alone. I was tired. I was late. I was home."
    candidates = [
        {
            "prompt_id": "a",
            "base_model": "tiny",
            "adapter_sha256": "digest",
            "sample_idx": i,
            "beat_sheet": _SHEET,
            "prose": story if i == 4 else "",
        }
        for i in range(6)
    ]
    control = [dict(_PROMPT, sample_idx=0, prose="</script><b>Control</b>")]
    scorer = Mock()
    scorer.score.return_value = {"mean_recall": 0.2}
    select_and_score(plans, candidates, control, tmp_path, scorer)
    scorer.score.side_effect = AssertionError("replayed")
    select_and_score(plans, candidates, control, tmp_path, scorer)
    (row,) = read_jsonl(tmp_path / "base_renderer_rollouts.jsonl")
    assert row["selected_idx"] == 4 and row["sample_idx"] == 0 and row["prose"] == story
    assert len(row["candidates"]) == 6
    summary = json.loads((tmp_path / "ab_summary.json").read_text())
    assert summary["base_renderer"]["joint_pass_rate"] == 1
    page = (tmp_path / "ab_atlas.html").read_text()
    assert story in page and "A &lt;key&gt;" in page and "&lt;/script&gt;" in page
    assert "<b>Control" not in page and "data-search" in page
    with pytest.raises(ValueError, match="Mismatched"):
        select_and_score(plans, candidates[::-1], control, tmp_path, scorer)
