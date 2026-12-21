"""CPU unit tests for shared `judges/pairwise/`, dataset helpers, and RAL pilot fixes."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from writing_assistant.judges.pairwise import (
    LogprobCache,
    compute_pair_metrics,
    compute_parity,
    compute_roc_auc,
    compute_rollout_stats,
    encode_verdict_prompt,
    extract_ab_logprobs,
    find_latest_checkpoint,
    fit_temperature,
    render_calibration_readme,
    score_pairs_with_loaded_model,
    sigmoid,
    summarize_split,
    swap_debiased_score,
)
from writing_assistant.priming.judge.build_dataset import assert_gates_passed
from writing_assistant.priming.judge.corruptions import normalize_typography
from writing_assistant.priming.judge.gates import check_near_duplicate_leakage, run_formatting_probe_gate
from writing_assistant.priming.judge.prompts import format_fiction_messages, format_pairwise_messages
from writing_assistant.priming.judge.sources import ExclusionIndex, load_local_ai_dumps
from writing_assistant.priming.ral import (
    JudgeUpdateGate,
    assemble_two_stage_rollout,
    assign_stratum,
    compute_masked_dr_grpo_loss,
    effective_polyak_tau,
    summarize_and_render_eval,
)


class _ToyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(self, messages, *, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        joined = "|".join(f"{m['role']}:{m['content']}" for m in messages)
        return joined + ("|assistant:" if add_generation_prompt else "")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == "A":
            return [2]
        if text == "B":
            return [3]
        return [4 + (ord(ch) % 20) for ch in text]


def _make_toy_lm(vocab_size: int = 32):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab_size, 8)
            self.proj = nn.Linear(8, vocab_size)

        def forward(self, input_ids, attention_mask=None):
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    return _ToyLM()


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


def test_judges_pairwise_domain_agnostic_formatter_and_scoring(tmp_path: Path):
    """`judges/pairwise/` works for any domain via `format_messages(pair, order)` without fiction branching."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from writing_assistant.judges.pairwise import VerdictPairwiseDataset, build_symmetric_examples

    tok = _ToyTokenizer()
    model = _make_toy_lm()

    def format_nonfiction(pair: dict, order: str) -> list[dict[str, str]]:
        a, b = (pair["essay_1"], pair["essay_2"]) if order == "fwd" else (pair["essay_2"], pair["essay_1"])
        return [{"role": "system", "content": "Pick A or B."}, {"role": "user", "content": f"A={a}\nB={b}"}]

    pairs = [
        {"pair_id": "nf1", "essay_1": "Clear argument.", "essay_2": "Rambling note.", "bucket": "essay"},
        {"pair_id": "nf2", "essay_1": "Cited claim.", "essay_2": "Vague claim.", "bucket": "wiki"},
    ]
    examples = build_symmetric_examples(pairs, seed=3, shuffle=False)
    ds = VerdictPairwiseDataset(examples, tok, format_messages=format_nonfiction, max_seq_length=128)
    assert len(ds) == 4
    assert [ds[i]["verdict_label"] for i in range(4)] == [0, 1, 0, 1]

    # Over-budget prompt preserves assistant suffix via hard tail fallback.
    long_ids = encode_verdict_prompt(
        tok,
        {"pair_id": "nf_long", "essay_1": "x" * 200, "essay_2": "y" * 200},
        "fwd",
        format_messages=format_nonfiction,
        max_seq_length=64,
    )
    assert len(long_ids) <= 63

    cache = LogprobCache(tmp_path / "nf_cache.jsonl")
    scored_1 = score_pairs_with_loaded_model(
        model, tok, pairs, format_messages=format_nonfiction, max_seq_length=128, batch_size=2, cache=cache
    )
    scored_2 = score_pairs_with_loaded_model(
        model, tok, pairs, format_messages=format_nonfiction, max_seq_length=128, batch_size=2, cache=cache
    )
    assert len(scored_1) == 2 and len(cache) == 4
    assert scored_1 == scored_2


def test_symmetric_expansion_and_verdict_only_loss_gradient():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from writing_assistant.judges.pairwise import (
        VerdictDataCollator,
        build_symmetric_examples,
        compute_verdict_loss,
    )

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
        for row, vp in ((0, 2), (1, 4)):
            for pos in range(5):
                norm = float(grad[row, pos].abs().sum())
                assert norm > 0.0 if pos == vp else norm == 0.0
            if mode == "ce2":
                non_ab = grad[row, vp].clone()
                non_ab[32] = 0.0
                non_ab[33] = 0.0
                assert float(non_ab.abs().sum()) == 0.0


def test_temperature_fitting_metrics_cache_and_parity(tmp_path: Path):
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

    cache_file = tmp_path / "cache.jsonl"
    c1 = LogprobCache(cache_file)
    c1.put("qwen3-14b", "p1", "fwd", -0.2, -3.1)
    with cache_file.open("a", encoding="utf-8") as fh:
        fh.write('{"model": "qwen3-14b", "pair_id": "corrupt')
    with cache_file.open("ab") as fh:
        fh.write(b"\xe2")
    c2 = LogprobCache(cache_file)
    c2.put("qwen3-14b", "p1", "rev", -3.1, -0.2)
    assert LogprobCache(cache_file).get("qwen3-14b", "p1", "rev") == (-3.1, -0.2)
    assert c2.get("qwen3-14b", "p1", "fwd") == (-0.2, -3.1)


def test_gguf_export_cmd_flags():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from writing_assistant.judges.pairwise import build_gguf_export_cmd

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


def test_token_loss_mask_excludes_forced_control_tokens_from_pg_and_kl():
    torch = pytest.importorskip("torch")

    think_ids, prose_ids, comp_ids, mask = assemble_two_stage_rollout(
        stage1_ids=[10, 11],
        stage2_ids=[20, 21, 22],
        forced_close_ids=[98, 99],
        forced_close_applied=True,
    )
    assert think_ids == [10, 11, 98, 99]
    assert prose_ids == [20, 21, 22]
    assert comp_ids == [10, 11, 98, 99, 20, 21, 22]
    assert mask == [1, 1, 0, 0, 1, 1, 1]

    # Put extreme ref-vs-pi divergence on forced positions (indices 2, 3); they must have 0 gradient and 0 KL impact.
    logp_pi = torch.tensor([-1.0, -1.0, -12.0, -12.0, -1.0, -1.0, -1.0], requires_grad=True)
    logp_old = logp_pi.detach().clone()
    logp_ref = torch.tensor([-1.0, -1.0, -0.1, -0.1, -1.0, -1.0, -1.0])
    loss, pg_val, kl_val = compute_masked_dr_grpo_loss(
        logp_pi,
        logp_old,
        logp_ref,
        torch.tensor(mask, dtype=torch.float32),
        advantage=0.5,
        kl_beta=0.1,
        clip_low=0.2,
        clip_high=0.28,
        norm_len=10.0,
    )
    loss.backward()
    assert logp_pi.grad is not None
    assert float(logp_pi.grad[2].abs()) == 0.0
    assert float(logp_pi.grad[3].abs()) == 0.0
    assert float(logp_pi.grad[0].abs()) > 0.0
    assert float(logp_pi.grad[4].abs()) > 0.0
    assert math.isclose(kl_val, 0.0, abs_tol=1e-6)
    assert pg_val < 0.0


def test_empty_judge_batch_and_saturated_gate_modes():
    gate = JudgeUpdateGate(acc_ema=0.6, skip_streak=4)
    assert not gate.step_decision(10, None)[0]
    assert gate.acc_ema == 0.6
    update, _, skipped = gate.step_decision(11, 0.6)
    assert update and skipped == 5
    assert math.isclose(effective_polyak_tau(0.1, skipped), 1 - 0.9**6)

    # Saturated judge must NOT force warmup or max_skip_streak updates.
    sat_gate = JudgeUpdateGate(warmup_steps=2, max_skip_streak=2, sat_prob=0.90)
    for step in range(5):
        upd, reason, _ = sat_gate.step_decision(step, 1.0, current_batch_mean_p_ref=0.98)
        assert not upd and reason == "saturated_skip"

    # Explicit frozen_ema mode never updates.
    frozen = JudgeUpdateGate(mode="frozen_ema")
    upd, reason, _ = frozen.step_decision(0, 0.4, current_batch_mean_p_ref=0.5)
    assert not upd and reason == "frozen_ema"


def test_eval_persisted_pair_scores_and_paired_strata(tmp_path: Path):
    eval_dir = tmp_path / "eval_before_after"
    eval_dir.mkdir()

    # Pair 0 starts as narration in Before; even if After has higher dialogue_ratio, fixed stratum stays "narration".
    before_rows = [
        {
            "prompt_id": "p1",
            "prompt": "A quiet room.",
            "sample_idx": 0,
            "ideas": [{"term": "Quiet", "gloss": "A quiet scene."}],
            "is_valid": True,
            "stratum": assign_stratum(0.05),
            "prose": "Quiet narration paragraph.",
            "diag": {"word_count": 200.0, "dialogue_ratio": 0.05, "participial_rate": 1.0, "cliche_rate": 0.0},
            "judge_vs_human_p": 0.30,
            "wqrm_pre": 5.0,
        },
        {
            "prompt_id": "p2",
            "prompt": "An argument.",
            "sample_idx": 0,
            "ideas": [{"term": "Clash", "gloss": "Two rivals argue."}],
            "is_valid": True,
            "stratum": assign_stratum(0.40),
            "prose": '"Wait," she said.',
            "diag": {"word_count": 210.0, "dialogue_ratio": 0.40, "participial_rate": 0.5, "cliche_rate": 0.0},
            "judge_vs_human_p": 0.40,
            "wqrm_pre": 6.0,
        },
    ]
    after_rows = [
        {
            **before_rows[0],
            "diag": {"word_count": 205.0, "dialogue_ratio": 0.35, "participial_rate": 0.5, "cliche_rate": 0.0},
            "judge_vs_human_p": 0.65,
            "wqrm_pre": 7.0,
        },
        {
            **before_rows[1],
            "judge_vs_human_p": 0.55,
            "wqrm_pre": 6.5,
        },
    ]
    pair_scores = [
        {"prompt_id": "p1", "sample_idx": 0, "stratum": "narration", "delta_after_vs_before": 1.2, "p_after_vs_before": 0.77, "after_won": True},
        {"prompt_id": "p2", "sample_idx": 0, "stratum": "dialogue", "delta_after_vs_before": 0.4, "p_after_vs_before": 0.60, "after_won": True},
    ]

    for name, rows in (("scored_before.jsonl", before_rows), ("scored_after.jsonl", after_rows), ("pair_scores.jsonl", pair_scores)):
        (eval_dir / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    summary = summarize_and_render_eval(eval_dir, arm_div={"before": 12.0, "after": 13.5})
    assert math.isclose(summary["after"]["wqrm_narration"], 7.0)  # Paired stratum from Before, not After's dialogue_ratio!
    assert math.isclose(summary["after"]["wqrm_dialogue"], 6.5)
    assert math.isclose(summary["head_to_head"]["after_win_rate"], 1.0)
    assert (eval_dir / "metrics.json").exists()
    assert "paired narration stratum" in (eval_dir / "README.md").read_text(encoding="utf-8")


def test_normalize_typography_helper():
    raw = "“Wait,” she said — don’t go…\n\n* * *\n\nHe paused -- quiet."
    norm = normalize_typography(raw)
    assert norm == '"Wait," she said—don\'t go...\n\nHe paused—quiet.'


def test_excluded_task_is_not_available_for_prose_or_plot_matching(tmp_path: Path):
    source = tmp_path / "baseline-jsonl-originals/base-1a-gemma-4-26b"
    source.mkdir(parents=True)
    episode = {"task_id": "dev:1", "calls": [{"response": "a story. " * 150}]}
    (source / "episodes.jsonl").write_text(json.dumps(episode))
    index = ExclusionIndex(set(), set(), {"dev:1"})
    assert index.excludes_group("human:2__local:bench1a:dev:1")
    assert load_local_ai_dumps(tmp_path, None, rng=random.Random(1), exclusions=index) == ([], [])


def test_judge_resume_ignores_torn_state_and_finishes_best_publish(tmp_path: Path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from writing_assistant.judges.pairwise import SwapDebiasedEvalCallback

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
    callback = SwapDebiasedEvalCallback(
        val_pairs=[], tokenizer=None, output_dir=tmp_path, eval_steps=1, format_messages=format_fiction_messages
    )
    assert callback.best_nll == 0.4
    assert (tmp_path / "best_lora/adapter_model.safetensors").read_bytes() == b"new"


def test_formatting_probe_gate_fails_on_prose_shortcut_and_passes_when_balanced():
    def _pair(pid: str, bucket: str, sub: str, chosen: str, rejected: str) -> dict:
        return {"pair_id": pid, "bucket": bucket, "subsource": sub, "chosen": chosen, "rejected": rejected}

    # Case A: clear formatting shortcut in prose_narration -> gate must fail.
    tr_bad = [
        _pair(
            f"pn_tr_{i}",
            "prose_narration",
            "storyscope:gpt-5.4",
            f"She walked home.  He waited by the door—quiet and still.  Night fell {i}.",
            f"She walked home. He waited by the door, quiet and still. Night fell {i}.",
        )
        for i in range(40)
    ]
    ca_bad = [
        _pair(
            f"pn_ca_{i}",
            "prose_narration",
            "storyscope:gpt-5.4",
            f"The rain stopped.  A lantern flickered—bright in the mist.  Dawn came {i}.",
            f"The rain stopped. A lantern flickered, bright in the mist. Dawn came {i}.",
        )
        for i in range(20)
    ]
    res_bad = run_formatting_probe_gate(tr_bad, ca_bad, max_prose_acc=0.60)
    assert not res_bad["passed"]
    assert res_bad["slices"]["prose_narration"]["accuracy"] > 0.60
    assert any(f["slice"] == "prose_narration" for f in res_bad["failures"])
    with pytest.raises(AssertionError, match="Formatting probe gate FAILED"):
        assert_gates_passed({"formatting_probe": res_bad, "leakage_checks": {"near_duplicate": {"passed": True}}})

    # Case B: balanced prose_narration + format-distinct surface_hack -> gate passes; surface_hack reported only.
    tr_ok = []
    ca_ok = []
    for i in range(40):
        a = f"She walked home through the quiet lane, watching the rain gather on the stone wall number {i}."
        b = f"He waited near the wooden gate, listening to the wind move through the pine trees number {i}."
        chosen, rejected = (a, b) if i % 2 == 0 else (b, a)
        tr_ok.append(_pair(f"pn_ok_tr_{i}", "prose_narration", "storyscope:gpt-5.4", chosen, rejected))
        tr_ok.append(_pair(f"sh_tr_{i}", "surface_hack", "hack:asterisk_rp", a, f"*{a}*"))
    for i in range(20):
        a = f"The harbor stayed silent until the first ferry horn echoed across the dark water mark {i}."
        b = f"A small lantern swung above the pier while the tide pulled gently against the pilings mark {i}."
        chosen, rejected = (a, b) if i % 2 == 0 else (b, a)
        ca_ok.append(_pair(f"pn_ok_ca_{i}", "prose_narration", "storyscope:gpt-5.4", chosen, rejected))
        ca_ok.append(_pair(f"sh_ca_{i}", "surface_hack", "hack:asterisk_rp", a, f"*{a}*"))
    res_ok = run_formatting_probe_gate(tr_ok, ca_ok, max_prose_acc=0.60)
    assert res_ok["passed"]
    assert res_ok["slices"]["prose_narration"]["accuracy"] <= 0.60
    assert res_ok["slices"]["surface_hack"]["gated"] is False
    assert res_ok["slices"]["surface_hack"]["accuracy"] > 0.90


def test_near_duplicate_leakage_gate_fails_cross_split_and_reports_within_split():
    shared = (
        "The old lighthouse keeper climbed the narrow iron stairs carrying a brass lantern "
        "while the autumn storm hammered against the salt-crusted glass panes above the rocky shore."
    )
    other_a = (
        "Beneath the market awning a baker stacked warm loaves of rye bread onto cedar trays "
        "as early commuters hurried past the puddles in the cobblestone alley."
    )
    other_b = (
        "At the observatory dome the astronomer adjusted the brass vernier scale by hand "
        "and logged the faint comet trail in a clothbound notebook before sunrise."
    )

    # Same passage reused within train only (and same-pair overlap): passes gate, reports within-split count.
    clean_splits = {
        "train": [
            {"pair_id": "p1", "subsource": "lamp", "chosen": shared, "rejected": shared + " Extra sentence."},
            {"pair_id": "p2", "subsource": "storyscope:gpt-5.4", "chosen": shared, "rejected": other_a},
        ],
        "val": [],
        "calib": [
            {"pair_id": "p3", "subsource": "storyscope:gpt-5.4", "chosen": other_b, "rejected": other_b + " Tail."},
        ],
    }
    res_clean = check_near_duplicate_leakage(clean_splits, ngram_n=8, min_overlap=0.30)
    assert res_clean["passed"]
    assert res_clean["cross_split_count"] == 0
    assert res_clean["within_split_count"] >= 1

    # Add cross-split near-duplicate (train rejected vs calib chosen) -> gate must fail.
    leaky_splits = {
        **clean_splits,
        "calib": [
            *clean_splits["calib"],
            {"pair_id": "p4", "subsource": "local:glm-5.2", "chosen": other_a, "rejected": other_b},
        ],
    }
    res_leaky = check_near_duplicate_leakage(leaky_splits, ngram_n=8, min_overlap=0.30)
    assert not res_leaky["passed"]
    assert res_leaky["cross_split_count"] == 1
    assert res_leaky["cross_split_by_splits"] == {"calib~train": 1}
    with pytest.raises(AssertionError, match="Near-duplicate cross-split leakage gate FAILED"):
        assert_gates_passed({"formatting_probe": {"passed": True}, "leakage_checks": {"near_duplicate": res_leaky}})
