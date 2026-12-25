"""Unit tests for local Dr. GRPO writer RL loop and OOD eval helpers."""

from __future__ import annotations

import json
from pathlib import Path

from writing_assistant.judges.adapters import PairwiseOpenAIAdapter
from writing_assistant.priming.ral.eval_ood import distinct_n
from writing_assistant.priming.ral.writer_rl import (
    WriterRLConfig,
    WriterRLState,
    WriterRollout,
    build_stratified_splits,
    check_stop_rules,
    score_group_tournament,
)


def test_build_stratified_splits_excludes_cowrite_and_balances(tmp_path: Path) -> None:
    rows = []
    idx = 0
    for task_type in ("fresh_draft", "continue_scene", "edit_draft"):
        for genre in ("literary", "fantasy", "horror"):
            for k in range(6):
                rows.append(
                    {
                        "prompt_id": f"p_{idx}",
                        "task_type": task_type,
                        "genre": genre,
                        "prompt": f"Write a {genre} {task_type} #{k}.",
                        "requires_workspace": False,
                    }
                )
                idx += 1
    # Add cowrite_turn rows that must be excluded
    for k in range(5):
        rows.append(
            {
                "prompt_id": f"cw_{k}",
                "task_type": "cowrite_turn",
                "genre": "literary",
                "prompt": "Workspace task",
                "requires_workspace": True,
            }
        )

    mix_path = tmp_path / "rl_mix.jsonl"
    mix_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    val_rows, train_rows = build_stratified_splits(mix_path, val_size=9, seed=42)
    assert len(val_rows) == 9
    assert len(train_rows) == 54 - 9
    val_ids = {r["prompt_id"] for r in val_rows}
    train_ids = {r["prompt_id"] for r in train_rows}
    assert val_ids.isdisjoint(train_ids)
    assert all(r["task_type"] != "cowrite_turn" for r in val_rows + train_rows)
    # Every task_type is represented in val
    assert {r["task_type"] for r in val_rows} == {"fresh_draft", "continue_scene", "edit_draft"}


def test_score_group_tournament_veto_and_truncation() -> None:
    # Deterministic mock judge that prefers longer prose ("Passage A" vs "Passage B")
    def mock_call(messages: list[dict[str, str]]) -> dict[str, float]:
        user = messages[-1]["content"]
        part_a = user.split("[Passage A]\n")[1].split("\n\n[Passage B]")[0]
        part_b = user.split("[Passage B]\n")[1].split("\n\nWhich passage")[0]
        if len(part_a) > len(part_b):
            return {"A": -0.2, "B": -1.6}
        if len(part_b) > len(part_a):
            return {"A": -1.6, "B": -0.2}
        return {"A": -0.7, "B": -0.7}

    adapter = PairwiseOpenAIAdapter(
        checkpoint_id="mock-judge",
        temperature=1.4472,
        call_fn=mock_call,
    )

    rollouts = [
        WriterRollout(
            prompt_id="p1",
            task_type="fresh_draft",
            genre="literary",
            prompt="Write a scene.",
            sample_idx=0,
            prompt_token_ids=[1, 2],
            completion_token_ids=[3, 4],
            raw_text="Short clean prose.",
            prose="Short clean prose.",
            hit_eos=True,
            word_count=3,
            layer0_passed=True,
        ),
        WriterRollout(
            prompt_id="p1",
            task_type="fresh_draft",
            genre="literary",
            prompt="Write a scene.",
            sample_idx=1,
            prompt_token_ids=[1, 2],
            completion_token_ids=[3, 4, 5],
            raw_text="A much longer clean prose passage that wins the mock judge.",
            prose="A much longer clean prose passage that wins the mock judge.",
            hit_eos=True,
            word_count=11,
            layer0_passed=True,
        ),
        WriterRollout(
            prompt_id="p1",
            task_type="fresh_draft",
            genre="literary",
            prompt="Write a scene.",
            sample_idx=2,
            prompt_token_ids=[1, 2],
            completion_token_ids=[3, 4, 5, 6],
            raw_text="Truncated prose that is even longer than the other two passages here.",
            prose="Truncated prose that is even longer than the other two passages here.",
            hit_eos=False,
            word_count=12,
            layer0_passed=True,
        ),
        WriterRollout(
            prompt_id="p1",
            task_type="fresh_draft",
            genre="literary",
            prompt="Write a scene.",
            sample_idx=3,
            prompt_token_ids=[1, 2],
            completion_token_ids=[3],
            raw_text="Vetoed CJK 太快",
            prose="Vetoed CJK 太快",
            hit_eos=True,
            word_count=3,
            layer0_passed=False,
            layer0_reasons=["non_target_script_or_mojibake:cjk"],
        ),
    ]

    stats = score_group_tournament(rollouts, adapter, trunc_penalty=0.25)
    # 3 valid rollouts -> 3 pairs
    assert stats["judge_pairs"] == 3.0
    assert stats["judge_valid_rate"] == 1.0
    assert rollouts[3].reward == 0.0
    # Truncated rollout won both pairs (~0.72) but lost 0.25 penalty
    assert rollouts[2].win_rate > rollouts[1].win_rate
    assert rollouts[2].reward == max(0.0, rollouts[2].win_rate - 0.25)
    # Dr. GRPO advantages sum to 0 within group
    assert abs(sum(r.advantage for r in rollouts)) < 1e-6


def test_check_stop_rules_triggers_on_kl_veto_and_length(tmp_path: Path) -> None:
    cfg = WriterRLConfig(out_dir=tmp_path)
    st = WriterRLState()

    stop, reason = check_stop_rules(cfg, st, kl=0.01, median_words=500.0, veto_rate=0.0)
    assert not stop and reason == ""
    assert st.baseline_median_words == 500.0

    # Immediate stop on KL explosion
    stop, reason = check_stop_rules(cfg, st, kl=0.15, median_words=500.0, veto_rate=0.0)
    assert stop and "kl_exploded" in reason

    # Two consecutive length collapses trigger stop
    stop, _ = check_stop_rules(cfg, st, kl=0.01, median_words=300.0, veto_rate=0.0)
    assert not stop
    stop, reason = check_stop_rules(cfg, st, kl=0.01, median_words=300.0, veto_rate=0.0)
    assert stop and "length_collapse_or_spike" in reason


def test_distinct_n_basic() -> None:
    assert distinct_n(["the cat sat on the mat"], 2) == 1.0
    assert distinct_n(["the cat the cat the cat"], 2) < 0.5


def test_eval_rejects_unverified_cache_and_missing_adapter(tmp_path: Path) -> None:
    import pytest
    from writing_assistant.priming.ral.eval_ood import generate_arm_rollouts, score_head_to_head

    path = tmp_path / "cached.jsonl"
    path.write_text('{"prompt_id":"wrong"}\n')
    prompts = [{"prompt_id": "new", "prompt": "New"}]
    with pytest.raises(ValueError, match="generation cache"):
        generate_arm_rollouts(prompts, out_path=path)
    with pytest.raises(FileNotFoundError):
        generate_arm_rollouts(prompts, out_path=path, lora_dir=tmp_path)
    with pytest.raises(ValueError, match="matching"):
        score_head_to_head(prompts, [dict(prompts[0], prompt="Changed")])


async def test_tinker_rejudges_changed_prose(tmp_path, monkeypatch):
    from writing_assistant.priming.ral import eval_tinker_crossfamily as cross

    calls = []

    class FakeSampler:
        def __init__(self, **kwargs):
            pass

        async def initialize(self):
            pass

        async def sample_judge(self, messages, **kwargs):
            calls.append(messages)
            return {"ok": True, "content": "A"}

    monkeypatch.setattr(cross, "TinkerFreeSampler", FakeSampler)
    pair = dict(prompt_id="p", prompt="Write", base_prose="Base")
    (tmp_path / "cache.jsonl").write_bytes(b'{"x":')
    for text in ("First", "First", "Changed"):
        await cross.score_pairs_tinker_crossfamily(
            [dict(pair, cand_prose=text)], cache_path=tmp_path / "cache.jsonl"
        )
    assert len(calls) == 4


def test_prompt_budget_does_not_drop_chat_suffix():
    import pytest
    from unittest.mock import Mock
    from writing_assistant.priming.ral.writer_rl import _encode_prompt

    tok = Mock()
    tok.encode.return_value = [1, 2, 3]
    assert _encode_prompt(tok, "prompt", False, 3) == [1, 2, 3]
    with pytest.raises(ValueError, match="only 2"):
        _encode_prompt(tok, "prompt", False, 2)
