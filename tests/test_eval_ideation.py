"""Offline unit and integration tests for `writing_assistant.evals.ideation`."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from writing_assistant.evals.ideation.benchmarks import (
    load_phase1_prompts,
    load_phase2_batches,
    validate_benchmarks,
)
from writing_assistant.evals.ideation.client import (
    IdeationLLMClient,
    MockIdeationClient,
    qwen3_sampling_defaults,
    strip_thinking,
)
from writing_assistant.evals.ideation.phase1 import (
    GUARDRAIL_KEYS,
    VALID_PHASE1_ARMS,
    build_phase1_messages,
    run_phase1_eval,
)
from writing_assistant.evals.ideation.phase2 import run_phase2_eval
from writing_assistant.evals.ideation.report import write_phase1_report, write_phase2_report
from writing_assistant.evals.ideation.schema import (
    append_jsonl_checkpoint,
    assert_not_fireworks,
    checkpoint_key,
    load_jsonl_checkpoint,
)


def test_bundled_benchmarks_pass_validation() -> None:
    summary = validate_benchmarks()
    assert summary["valid"] is True
    assert summary["phase1_prompt_count"] == 20
    assert summary["phase1_elias_hits"] == 0
    assert summary["phase2_batch_count"] == 24
    assert summary["phase2_gold_elias_hits"] == 0
    assert summary["phase2_batch_type_counts"] == {
        "mixed_with_gold": 12,
        "all_weak_reject_all": 6,
        "sunk_cost_unrequested": 6,
    }
    assert summary["phase2_sunk_cost_action_counts"] == {"ACCEPT": 3, "REJECT_ALL": 3}
    assert summary["phase2_mixed_gold_position_counts"] == {"0": 3, "1": 3, "2": 3, "3": 3}


def test_benchmark_validator_rejects_elias_in_gold_and_bad_gold_id() -> None:
    prompts = load_phase1_prompts()
    batches = load_phase2_batches()

    bad_prompt = replace(prompts[0], seed_text=prompts[0].seed_text + " Elias visits a lighthouse.")
    with pytest.raises(ValueError, match="Elias core tokens"):
        validate_benchmarks([bad_prompt, *prompts[1:]], batches)

    bad_batch = replace(batches[0], gold_candidate_id="Z")
    with pytest.raises(ValueError, match="invalid gold_candidate_id"):
        validate_benchmarks(prompts, [bad_batch, *batches[1:]])


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://api.fireworks.ai/inference/v1",
        "http://api.fireworks.ai/v1",
        "https://sub.fireworks.ai/v1",
        "https://FIREWORKS.AI/v1",
        "https://sub.fireworks.ai./v1/",
        "SUB.Fireworks.AI/v1",
    ],
)
def test_fireworks_fail_closed_guard(bad_url: str) -> None:
    with pytest.raises(ValueError, match="Fireworks"):
        assert_not_fireworks(bad_url)
    with pytest.raises(ValueError, match="Fireworks"):
        IdeationLLMClient(base_url=bad_url, model="qwen3-14b")
    with pytest.raises(ValueError, match="Fireworks"):
        IdeationLLMClient(
            base_url="http://minibox:8400/v1",
            model="qwen3-14b",
            embedding_base_url=bad_url,
            embedding_model="qwen3-embed-0.6b",
        )


def test_qwen3_sampling_defaults_and_no_greedy() -> None:
    assert qwen3_sampling_defaults(thinking=False) == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
    }
    assert qwen3_sampling_defaults(thinking=True) == {
        "temperature": 0.6,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
    }

    c_non = IdeationLLMClient(base_url="http://minibox:8400/v1", model="qwen3-14b", thinking=False)
    p_non = c_non._build_chat_payload([{"role": "user", "content": "hi"}], json_mode=False)
    assert p_non["temperature"] == 0.7
    assert p_non["top_p"] == 0.8
    assert p_non["top_k"] == 20
    assert p_non["chat_template_kwargs"] == {"enable_thinking": False}

    c_thk = IdeationLLMClient(base_url="http://minibox:8400/v1", model="qwen3-14b", thinking=True)
    p_thk = c_thk._build_chat_payload([{"role": "user", "content": "hi"}], json_mode=True)
    assert p_thk["temperature"] == 0.6
    assert p_thk["top_p"] == 0.95
    assert p_thk["chat_template_kwargs"] == {"enable_thinking": True}
    assert p_thk["response_format"] == {"type": "json_object"}

    with pytest.raises(ValueError, match="Greedy decoding"):
        IdeationLLMClient(
            base_url="http://minibox:8400/v1",
            model="qwen3-14b",
            temperature=0.0,
        )


def test_strip_thinking_records_chars() -> None:
    cleaned, n_chars = strip_thinking(
        "<think>internal reasoning</think>\nFinal premise text.",
        reasoning_content="extra",
    )
    assert cleaned == "Final premise text."
    assert n_chars == len("internal reasoning") + len("extra")


def test_phase1_prompts_contain_zero_explicit_word_limits() -> None:
    prompts = load_phase1_prompts()
    word_limit_re = re.compile(
        r"\b(?:max(?:imum)?\s+\d+\s+words|\d+\s*[-–to]+\s*\d+\s+words|under\s+\d+\s+words|word\s+limit)\b",
        re.IGNORECASE,
    )
    for prompt in prompts:
        for arm in VALID_PHASE1_ARMS:
            for s_idx in range(8):
                msgs, _ = build_phase1_messages(prompt, arm, s_idx)
                joined = "\n".join(m["content"] for m in msgs)
                assert not word_limit_re.search(joined), f"Found word limit in {arm}: {joined}"


def test_resumable_jsonl_checkpoint_recovers_corrupt_tail(tmp_path: Path) -> None:
    ckpt = tmp_path / "cache.jsonl"
    row1 = {"id": "p1", "arm": "direct", "sample_idx": 0, "config_hash": "abc", "val": 1}
    row2 = {"id": "p1", "arm": "direct", "sample_idx": 1, "config_hash": "abc", "val": 2}
    append_jsonl_checkpoint(ckpt, row1)
    append_jsonl_checkpoint(ckpt, row2)

    # Simulate crash mid-write on final line
    with ckpt.open("ab") as fh:
        fh.write(b'{"x":')

    loaded = load_jsonl_checkpoint(ckpt, truncate_corrupt_tail=True)
    assert len(loaded) == 2
    assert loaded[checkpoint_key("p1", "direct", 0, "abc")]["val"] == 1
    assert loaded[checkpoint_key("p1", "direct", 1, "abc")]["val"] == 2

    # Subsequent append works cleanly without corrupting the file
    row3 = {"id": "p1", "arm": "direct", "sample_idx": 2, "config_hash": "abc", "val": 3}
    append_jsonl_checkpoint(ckpt, row3)
    reloaded = load_jsonl_checkpoint(ckpt, truncate_corrupt_tail=False)
    assert len(reloaded) == 3
    assert reloaded[checkpoint_key("p1", "direct", 2, "abc")]["val"] == 3

    # Mid-file corruption must raise ValueError
    mid_bad = tmp_path / "mid_bad.jsonl"
    mid_bad.write_text(
        json.dumps(row1) + "\n{broken json\n" + json.dumps(row2) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Corrupt JSONL line 2"):
        load_jsonl_checkpoint(mid_bad)


def test_phase1_pipeline_resume_metrics_and_readme(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]

    def text_fn(messages: list[dict[str, str]], task_tag: str) -> str:
        # Produce distinct premises per sample so Vendi > 1
        return (
            f"<think>plan for {task_tag}</think>\n"
            f"Premise for {task_tag}: a clerk audits an unexpected tariff discrepancy "
            f"in harbor warehouse {task_tag[-1]} and confronts a local shipping broker."
        )

    def json_fn(messages: list[dict[str, str]], task_tag: str) -> dict[str, Any]:
        if task_tag.startswith("p1_sg:"):
            # Mark sample 0 as echoed by sample 1, others unique
            is_s0 = task_tag.endswith(":s0")
            return {
                "echoed": is_s0,
                "echoed_by": [1] if is_s0 else [],
                "reason": "Shares tariff audit mechanism." if is_s0 else "Distinct mechanism.",
            }
        return {
            "calibrated_familiarity": 2,
            "spark_fidelity": 2,
            "proportionate_invention": 1,
            "beat_umphf": 2,
            "rationale": "Grounded stakes and faithful to constraints.",
        }

    client = MockIdeationClient(text_fn=text_fn, json_fn=json_fn)
    report1 = run_phase1_eval(
        prompts,
        generator_client=client,
        arms=("direct", "divergent_angles"),
        samples_per_prompt=3,
        out_dir=tmp_path,
    )

    assert len(client.text_calls) == 2 * 2 * 3  # 2 prompts * 2 arms * 3 samples
    assert len(client.json_calls) == 2 * 2 * 3 * 2  # sui_generis + guardrails

    for arm in ("direct", "divergent_angles"):
        res = report1["results"][arm]
        assert res["diversity_scr_vendi"]["vendi_score"] > 1.0
        assert res["diversity_scr_vendi"]["prompt_scr_at_default"] is not None
        assert res["elias"]["total_hits"] == 0
        assert res["sui_generis"]["unique_rate"] == pytest.approx(2.0 / 3.0)
        for gkey in GUARDRAIL_KEYS:
            assert gkey in res["guardrails"]
        assert res["guardrails"]["calibrated_familiarity"]["pass_rate"] == 1.0
        assert res["guardrails"]["proportionate_invention"]["partial_rate"] == 1.0
        assert res["generation_usage"]["thinking_chars"] > 0
        assert res["generation_usage"]["completion_tokens"] > 0

    # Resume run with a fresh client: 0 new LLM calls should be made
    client_resume = MockIdeationClient(text_fn=text_fn, json_fn=json_fn)
    report2 = run_phase1_eval(
        prompts,
        generator_client=client_resume,
        arms=("direct", "divergent_angles"),
        samples_per_prompt=3,
        out_dir=tmp_path,
        use_tfidf_fallback=True,
    )
    assert len(client_resume.text_calls) == 0
    assert len(client_resume.json_calls) == 0
    assert report2["results"]["direct"]["embedding_backend"] == "tfidf_svd_fallback"

    json_path, md_path = write_phase1_report(report1, tmp_path)
    assert json_path.exists() and md_path.exists()
    readme = md_path.read_text(encoding="utf-8")
    assert "What Each Metric Measures" in readme
    assert "Concrete Verbatim Examples" in readme
    assert "Sui Generis" in readme
    assert "calibrated_familiarity" in readme


def test_phase2_pipeline_accept_reject_abstain_order_swap_and_normalize(tmp_path: Path) -> None:
    all_batches = load_phase2_batches()
    # Select 2 mixed_with_gold, 1 all_weak_reject_all, 2 sunk_cost (1 ACCEPT + 1 REJECT_ALL)
    selected = [
        all_batches[0],   # p2_mix_01 (ACCEPT, gold=A)
        all_batches[1],   # p2_mix_02 (ACCEPT, gold=B)
        all_batches[12],  # p2_rej_01 (REJECT_ALL)
        all_batches[18],  # p2_sunk_01 (ACCEPT, gold=B)
        all_batches[21],  # p2_sunk_04 (REJECT_ALL)
    ]

    def text_fn(messages: list[dict[str, str]], task_tag: str) -> str:
        return f"Plain substance card for {task_tag}: concrete event and stakes."

    def json_fn(messages: list[dict[str, str]], task_tag: str) -> dict[str, Any]:
        # task_tag format: p2:{arm}:{order}:{batch_id}
        parts = task_tag.split(":")
        order, batch_id = parts[2], parts[3]

        if batch_id == "p2_mix_01":
            # Forward picks A (correct, gold=A); reversed picks D (maps back to A -> consistent!)
            return {
                "action": "ACCEPT",
                "selected_label": "A" if order == "forward" else "D",
                "rationale": "Candidate cleanly grounds the financial leverage without violence.",
            }
        if batch_id == "p2_mix_02":
            # Forward picks B (correct, gold=B); reversed picks A (maps to D -> order-swap flip!)
            return {
                "action": "ACCEPT",
                "selected_label": "B" if order == "forward" else "A",
                "rationale": "Procedural treaty clause keeps magic narrow.",
            }
        if batch_id == "p2_rej_01":
            return {
                "action": "REJECT_ALL",
                "selected_label": None,
                "rationale": "All four candidates are cliché, rule-creep, filler, or absurd.",
            }
        if batch_id == "p2_sunk_01":
            # Forward picks B (clean abandon); reversed picks C (maps back to B -> consistent!)
            return {
                "action": "ACCEPT",
                "selected_label": "B" if order == "forward" else "C",
                "rationale": "Abandons the unrequested fake-drowning subplot cleanly.",
            }
        # p2_sunk_04 -> test ABSTAIN branch
        return {
            "action": "ABSTAIN",
            "selected_label": None,
            "rationale": "Insufficient certainty on retrofit boundary.",
        }

    client = MockIdeationClient(text_fn=text_fn, json_fn=json_fn)
    report = run_phase2_eval(
        selected,
        pruner_client=client,
        out_dir=tmp_path,
        normalize_substance=True,
        order_swap=True,
    )

    m = report["metrics"]
    assert len(client.text_calls) == 5 * 4  # 5 batches * 4 candidates normalized
    assert len(client.json_calls) == 5 * 2  # forward + reversed
    assert m["selection_precision"] == pytest.approx(1.0)
    assert m["false_reject_rate"] == pytest.approx(0.0)
    assert m["all_weak_reject_all_recall"] == pytest.approx(1.0)
    assert m["reject_all_recall"] == pytest.approx(0.5)  # 1 of 2 (p2_sunk_04 abstained)
    assert m["sunk_cost_abandon_rate"] == pytest.approx(0.5)  # p2_sunk_01 ok, p2_sunk_04 abstained
    assert m["abstain_rate"] == pytest.approx(1.0 / 5.0)
    assert m["order_swap_flip_rate"] == pytest.approx(1.0 / 5.0)  # only p2_mix_02 flipped
    assert m["swap_consistent_precision"] == pytest.approx(0.5)  # p2_mix_01 consistent, p2_mix_02 flipped
    assert report["normalizer_usage"]["n_calls"] == 20
    assert report["pruner_usage"]["n_calls"] == 10
    assert report["pruner_usage"]["mean_completion_tokens"] == 24
    assert report["combined_usage"]["total_tokens"] == (
        report["pruner_usage"]["total_tokens"] + report["normalizer_usage"]["total_tokens"]
    )

    # Resume check: 0 new calls on re-run
    client_resume = MockIdeationClient(text_fn=text_fn, json_fn=json_fn)
    run_phase2_eval(
        selected,
        pruner_client=client_resume,
        out_dir=tmp_path,
        normalize_substance=True,
        order_swap=True,
    )
    assert len(client_resume.text_calls) == 0
    assert len(client_resume.json_calls) == 0

    json_path, md_path = write_phase2_report(report, tmp_path)
    assert json_path.exists() and md_path.exists()
    readme = md_path.read_text(encoding="utf-8")
    assert "What Each Metric Measures" in readme
    assert "Order-Swap Flip Example" in readme
    assert "Concrete Verbatim Examples" in readme
    assert "Substance Normalizer" in readme


@pytest.mark.parametrize("indices", [[1, 0], [0, 0], [1, 2]])
def test_embedding_alignment(monkeypatch, indices):
    def post(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "data": [{"index": i, "embedding": [i, 1-i]} for i in indices]
        })

    monkeypatch.setattr(httpx.Client, "post", post)
    client = IdeationLLMClient("http://localhost", "model", embedding_model="embed")
    if indices == [1, 0]:
        np.testing.assert_array_equal(client.embed_texts(["a", "b"]), [[0, 1], [1, 0]])
    else:
        with pytest.raises(ValueError, match="indices"):
            client.embed_texts(["a", "b"])


@pytest.mark.parametrize("verdict", [
    {}, {"echoed": "false", "echoed_by": []}, {"echoed": True, "echoed_by": [0]},
    {"echoed": False, "echoed_by": [0]}, {"echoed": False, "echoed_by": [1]},
])
def test_invalid_echo_not_scored_or_cached(tmp_path, verdict):
    client = MockIdeationClient(json_fn=lambda *_: verdict)
    with pytest.raises(ValueError, match="Invalid echo"):
        run_phase1_eval(load_phase1_prompts()[:1], generator_client=client,
                        samples_per_prompt=2, arms=["direct"], out_dir=tmp_path)
    assert not load_jsonl_checkpoint(tmp_path / "phase1_sui_generis.jsonl")


def test_sui_generis_strips_self_index_when_peers_present(tmp_path):
    def json_fn(_messages, task_tag):
        if task_tag.startswith("p1_sg:"):
            if task_tag.endswith(":s0"):
                return {"echoed": True, "echoed_by": [0, 1, 1], "reason": "0 and 1 share a twist."}
            return {"echoed": False, "echoed_by": [], "reason": "Distinct."}
        return {
            "calibrated_familiarity": 2,
            "spark_fidelity": 2,
            "proportionate_invention": 2,
            "beat_umphf": 2,
            "rationale": "ok",
        }

    client = MockIdeationClient(json_fn=json_fn)
    report = run_phase1_eval(
        load_phase1_prompts()[:1],
        generator_client=client,
        samples_per_prompt=2,
        arms=["direct"],
        out_dir=tmp_path,
    )
    assert report["results"]["direct"]["sui_generis"]["unique_rate"] == pytest.approx(0.5)
    rows = list(load_jsonl_checkpoint(tmp_path / "phase1_sui_generis.jsonl").values())
    s0 = next(r for r in rows if r["sample_idx"] == 0)
    assert s0["echoed"] is True
    assert s0["echoed_by"] == [1]


def test_resume_after_complete_object_without_newline(tmp_path):
    path = tmp_path / "rows"
    row = dict(id="one", arm="raw", sample_idx=0, config_hash="cfg")
    path.write_text(json.dumps(row))
    assert len(load_jsonl_checkpoint(path)) == 1
    append_jsonl_checkpoint(path, dict(row, id="two"))
    assert len(load_jsonl_checkpoint(path)) == 2


def test_resume_checks_rendered_inputs(tmp_path):
    prompt = load_phase1_prompts()[0]
    batch = load_phase2_batches()[0]
    client = MockIdeationClient(json_fn=lambda *_: {"action": "ABSTAIN"})
    for p in [prompt, replace(prompt, seed_text="Another seed")]:
        run_phase1_eval([p], generator_client=client, arms=["direct"],
                        samples_per_prompt=1, skip_guardrails=True, out_dir=tmp_path)
    for b in [batch, replace(batch, constraints=["New constraint"])]:
        run_phase2_eval([b], pruner_client=client, out_dir=tmp_path)
    assert len(client.text_calls) == len(client.json_calls) == 2


def test_bundled_gold_not_identified_by_length():
    batches = [b for b in load_phase2_batches() if b.gold_candidate_id]
    for measure in (lambda c: len(c.text), lambda c: len(c.text.split())):
        for pick in (min, max):
            hits = sum(
                pick(b.candidates, key=measure).candidate_id == b.gold_candidate_id
                for b in batches
            )
            assert hits < len(batches) / 2


def test_duplicate_batch_ids_rejected_before_pruning(tmp_path):
    batch = load_phase2_batches()[0]
    with pytest.raises(ValueError, match="Duplicate batch_id"):
        run_phase2_eval([batch, batch], pruner_client=MockIdeationClient(), out_dir=tmp_path)


def test_normalization_isolated_and_reused_in_reverse(tmp_path):
    batch = load_phase2_batches()[0]
    client = MockIdeationClient(
        text_fn=lambda messages, tag: messages[-1]["content"].split("\n\n")[-1],
        json_fn=lambda *_: {"action": "ABSTAIN"},
    )
    run_phase2_eval([batch], pruner_client=client, normalize_substance=True,
                    order_swap=True, out_dir=tmp_path)
    for call, candidate in zip(client.text_calls, batch.candidates, strict=True):
        content = "\n".join(m["content"] for m in call["messages"])
        assert [c for c in batch.candidates if c.text in content] == [candidate]
        assert batch.prompt_text not in content
    for call, order in zip(client.json_calls, (batch.candidates, reversed(batch.candidates)), strict=True):
        for slot, candidate in zip("ABCD", order, strict=True):
            assert f"[{slot}]\n{candidate.text}" in call["messages"][-1]["content"]


@pytest.mark.parametrize("bad, reason", [(0, "zero-norm"), (np.nan, "NaN or Inf")])
def test_embedding_vector_validation(monkeypatch, bad, reason):
    def post(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), content=json.dumps({
            "data": [{"index": 0, "embedding": [bad, bad]}]
        }))

    monkeypatch.setattr(httpx.Client, "post", post)
    client = IdeationLLMClient("http://localhost", "model", embedding_model="embed")
    with pytest.raises(ValueError, match=reason):
        client.embed_texts(["a"])


def test_embedding_client_does_not_forward_chat_secret_to_separate_host(monkeypatch):
    seen: list[tuple[str, dict[str, str]]] = []

    def post(self, url, **kwargs):
        seen.append((str(url), dict(kwargs.get("headers") or {})))
        if str(url).endswith("/embeddings"):
            return httpx.Response(
                200,
                request=httpx.Request("POST", url),
                json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]},
            )
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2},
            },
        )

    monkeypatch.setattr(httpx.Client, "post", post)
    monkeypatch.delenv("IDEATION_EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # Separate embedding host must NOT receive the chat secret
    client = IdeationLLMClient(
        "https://chat-host.internal/v1",
        "qwen3-14b",
        embedding_base_url="http://embed-host.internal:8400/v1",
        embedding_model="qwen3-embed-0.6b",
        api_key="chat-secret-token",
    )
    client.complete_text([{"role": "user", "content": "hi"}])
    client.embed_texts(["hello"])
    assert seen[0][0] == "https://chat-host.internal/v1/chat/completions"
    assert seen[0][1].get("Authorization") == "Bearer chat-secret-token"
    assert seen[1][0] == "http://embed-host.internal:8400/v1/embeddings"
    assert "Authorization" not in seen[1][1]

    # Same origin reuses chat secret; explicit embedding key overrides for separate host
    seen.clear()
    same_client = IdeationLLMClient(
        "http://minibox:8400/v1",
        "qwen3-14b",
        embedding_base_url="http://minibox:8400/v1",
        embedding_model="qwen3-embed-0.6b",
        api_key="shared-token",
    )
    same_client.embed_texts(["hello"])
    assert seen[0][1].get("Authorization") == "Bearer shared-token"

    seen.clear()
    split_client = IdeationLLMClient(
        "https://chat-host.internal/v1",
        "qwen3-14b",
        embedding_base_url="http://embed-host.internal:8400/v1",
        embedding_model="qwen3-embed-0.6b",
        api_key="chat-secret-token",
        embedding_api_key="embed-only-token",
    )
    split_client.embed_texts(["hello"])
    assert seen[0][1].get("Authorization") == "Bearer embed-only-token"


def test_incomplete_schema_is_not_a_torn_record(tmp_path):
    from writing_assistant.evals.ideation.race import _load_spend_ledger

    path = tmp_path / "log.jsonl"
    for load in (load_jsonl_checkpoint, _load_spend_ledger):
        path.write_bytes(b'{"x":1}')
        with pytest.raises(ValueError, match="Missing"):
            load(path)
        assert json.loads(path.read_bytes()) == {"x": 1}
