"""Minimal CPU unit tests for the pairwise judge trainer, GGUF export, and calibration math."""

from __future__ import annotations

import math
from pathlib import Path

import torch

from writing_assistant.priming.judge.calibrate import (
    LogprobCache,
    compute_pair_metrics,
    compute_parity,
    compute_roc_auc,
    compute_rollout_stats,
    fit_temperature,
    render_calibration_readme,
    summarize_split,
)
from writing_assistant.priming.judge.prompts import (
    extract_ab_logprobs,
    format_pairwise_messages,
    sigmoid,
    swap_debiased_score,
)
from writing_assistant.priming.judge.train_judge import (
    VerdictDataCollator,
    build_gguf_export_cmd,
    build_symmetric_examples,
    compute_verdict_loss,
)


def test_prompts_and_swap_debiasing():
    prose_msgs = format_pairwise_messages("Human prose.", "AI prose.", context="Scene 1", kind="prose")
    assert len(prose_msgs) == 2
    assert "[Context]" in prose_msgs[1]["content"]
    assert "[Passage A]" in prose_msgs[1]["content"]

    plot_msgs = format_pairwise_messages("Plot A.", "Plot B.", kind="plot")
    assert "[Plot Summary A]" in plot_msgs[1]["content"]
    assert "[Context]" not in plot_msgs[1]["content"]

    la, lb = extract_ab_logprobs([{"token": "A", "logprob": -0.1}, {"token": "B", "logprob": -2.5}])
    assert math.isclose(la, -0.1) and math.isclose(lb, -2.5)

    # Constant additive +3.0 position-A bias should cancel out cleanly.
    res = swap_debiased_score(la_fwd=4.0, lb_fwd=0.0, la_rev=2.0, lb_rev=0.0, temperature=1.0)
    assert math.isclose(res["delta_ab"], 1.0)
    assert math.isclose(res["pos_bias"], 3.0)
    assert math.isclose(res["p_a"], sigmoid(1.0))


def test_symmetric_expansion_and_verdict_only_loss_gradient():
    pairs = [
        {"pair_id": "p1", "chosen": "Good", "rejected": "Bad", "bucket": "prose_narration", "subsource": "s1", "kind": "prose"},
        {"pair_id": "p2", "chosen": "Sharp", "rejected": "Flat", "bucket": "plot_concept", "subsource": "s2", "kind": "plot"},
    ]
    ex_a = build_symmetric_examples(pairs, seed=7, shuffle=True)
    ex_b = build_symmetric_examples(pairs, seed=7, shuffle=True)
    assert len(ex_a) == 4
    assert ex_a == ex_b
    assert sorted(e["verdict"] for e in ex_a) == ["A", "A", "B", "B"]

    collator = VerdictDataCollator(pad_token_id=0)
    batch = collator(
        [
            {"input_ids": [10, 11, 12], "verdict_label": 0},
            {"input_ids": [10, 11, 12, 13, 14], "verdict_label": 1},
        ]
    )
    assert batch["verdict_pos"].tolist() == [2, 4]
    assert batch["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]

    for mode in ("ce2", "masked_lm"):
        logits = torch.zeros((2, 5, 40), requires_grad=True)
        loss = compute_verdict_loss(
            logits,
            batch["verdict_pos"],
            batch["verdict_label"],
            token_id_a=32,
            token_id_b=33,
            loss_mode=mode,
        )
        loss.backward()
        grad = logits.grad
        assert grad is not None
        # Only verdict positions (row 0 pos 2, row 1 pos 4) receive non-zero gradients.
        for row, vp in ((0, 2), (1, 4)):
            for pos in range(5):
                norm = float(grad[row, pos].abs().sum())
                if pos == vp:
                    assert norm > 0.0
                else:
                    assert norm == 0.0
            if mode == "ce2":
                # Exact 2-class CE touches ONLY token_id_a and token_id_b.
                non_ab = grad[row, vp].clone()
                non_ab[32] = 0.0
                non_ab[33] = 0.0
                assert float(non_ab.abs().sum()) == 0.0


def test_temperature_fitting_metrics_cache_and_parity(tmp_path: Path):
    # Overconfident logits with 20% errors -> optimal T should be > 1.0 and strictly reduce NLL.
    deltas = [6.0] * 16 + [-6.0] * 4
    t_fit = fit_temperature(deltas)
    assert t_fit > 1.5

    scored = [
        {
            "pair_id": f"p{i}",
            "bucket": "prose_narration" if i % 2 == 0 else "craft_edit",
            "subsource": "qwen3-8b" if i < 10 else "inkling-2-small",
            "delta_ab": d,
            "pos_bias": 0.2,
            "margin_fwd": d + 0.2,
            "margin_rev": -d + 0.2,
            "p_a": sigmoid(d),
        }
        for i, d in enumerate(deltas)
    ]
    m_uncal = compute_pair_metrics(scored, temperature=1.0)
    m_cal = compute_pair_metrics(scored, temperature=t_fit)
    assert m_cal["nll"] < m_uncal["nll"]
    assert math.isclose(m_cal["acc"], 0.8)
    assert compute_roc_auc([3.0, 2.0, -1.0, -2.0], [1, 1, 0, 0]) == 1.0

    summary = summarize_split(scored, temperature=t_fit)
    assert set(summary["by_bucket"]) == {"prose_narration", "craft_edit"}
    rollout = compute_rollout_stats(scored, temperature=t_fit)
    assert set(rollout["by_subsource"]) == {"qwen3-8b", "inkling-2-small"}

    parity = compute_parity(scored[:5], scored[:5])
    assert parity["n"] == 5 and math.isclose(parity["mae"], 0.0) and parity["sign_agreement"] == 1.0

    readme = render_calibration_readme(
        {
            "meta": {"backend": "openai", "model": "qwen3-14b"},
            "temperature": t_fit,
            "calib_uncalibrated": summary,
            "calib_calibrated": summary,
            "base_rollout": rollout,
            "parity": parity,
        }
    )
    assert "Pairwise Judge Calibration Report" in readme and "GGUF vs PyTorch Parity Check" in readme

    # Cache round-trip + resilience to truncated trailing line.
    cache_file = tmp_path / "cache.jsonl"
    c1 = LogprobCache(cache_file)
    c1.put("qwen3-14b", "p1", "fwd", -0.2, -3.1)
    with cache_file.open("a", encoding="utf-8") as fh:
        fh.write('{"model": "qwen3-14b", "pair_id": "corrupt')  # simulated crash mid-write
    with cache_file.open("ab") as fh:
        fh.write(b"\xe2")
    c2 = LogprobCache(cache_file)
    c2.put("qwen3-14b", "p1", "rev", -3.1, -0.2)
    assert LogprobCache(cache_file).get("qwen3-14b", "p1", "rev") == (-3.1, -0.2)
    assert c2.get("qwen3-14b", "p1", "fwd") == (-0.2, -3.1)


def test_gguf_export_cmd_flags():
    cmd = build_gguf_export_cmd(
        "/tmp/best_lora",
        "/tmp/judge-lora-f16.gguf",
        base_model_id="Qwen/Qwen3-14B",
        outtype="f16",
        dry_run=True,
    )
    assert "--outfile" in cmd and "/tmp/judge-lora-f16.gguf" in cmd
    assert "--outtype" in cmd and "f16" in cmd
    assert "--base-model-id" in cmd and "Qwen/Qwen3-14B" in cmd
    assert "--dry-run" in cmd


def test_empty_judge_batch_counts_as_skip_without_fabricating_accuracy():
    from writing_assistant.priming.ral import JudgeUpdateGate, effective_polyak_tau

    gate = JudgeUpdateGate(acc_ema=0.6, skip_streak=4)
    assert not gate.step_decision(10, None)[0]
    assert gate.acc_ema == 0.6
    update, _, skipped = gate.step_decision(11, 0.6)
    assert update and skipped == 5
    assert math.isclose(effective_polyak_tau(0.1, skipped), 1 - 0.9**6)


def test_excluded_task_is_not_available_for_prose_or_plot_matching(tmp_path: Path):
    import json
    import random

    from writing_assistant.priming.judge.dataset import ExclusionIndex, load_local_ai_dumps

    source = tmp_path / "baseline-jsonl-originals/base-1a-gemma-4-26b"
    source.mkdir(parents=True)
    episode = {"task_id": "dev:1", "calls": [{"response": "a story. " * 150}]}
    (source / "episodes.jsonl").write_text(json.dumps(episode))
    index = ExclusionIndex(set(), set(), {"dev:1"}, set())
    assert index.excludes_group("human:2__local:bench1a:dev:1")
    assert load_local_ai_dumps(tmp_path, tmp_path, rng=random.Random(1), exclusions=index) == ([], [])


def test_judge_resume_ignores_torn_state_and_finishes_best_publish(tmp_path: Path):
    from writing_assistant.priming.judge.train_judge import SwapDebiasedEvalCallback, find_latest_checkpoint

    for step, state in [(1, '{"global_step":1}'), (2, '{"global_step":')]:
        checkpoint = tmp_path / f"checkpoint-{step}"
        checkpoint.mkdir()
        (checkpoint / "trainer_state.json").write_text(state)
    assert find_latest_checkpoint(tmp_path) == str(tmp_path / "checkpoint-1")

    (tmp_path / "best_lora").mkdir()
    staged = tmp_path / ".best_lora.next"
    staged.mkdir()
    (staged / "adapter_model.safetensors").write_bytes(b"new")
    (tmp_path / ".best_metrics.pending").write_text('{"nll":0.4}')
    callback = SwapDebiasedEvalCallback(val_pairs=[], tokenizer=None, output_dir=tmp_path, eval_steps=1)
    assert callback.best_nll == 0.4
    assert (tmp_path / "best_lora/adapter_model.safetensors").read_bytes() == b"new"
