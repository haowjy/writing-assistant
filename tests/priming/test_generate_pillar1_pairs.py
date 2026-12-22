"""Unit tests for the 100% local $0 Pillar 1 multi-model & same-model fiction prose pair generator."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

import httpx
import pytest

from writing_assistant.priming.judge.build_deconfounded_prose import (
    DEFAULT_HELDOUT_PROMPT_PATHS,
    load_extra_multimodel_pairs,
    load_heldout_prompt_ngrams,
    overlaps_heldout_ngrams,
)
from writing_assistant.priming.judge.generate_pillar1_pairs import (
    DEFAULT_LOCAL_JUDGE_URL,
    DEFAULT_LOCAL_THINKING_MODEL_ID,
    DIALOGUE_WEIGHT_CHOICES,
    ELIAS11_RE,
    FIREWORKS_FREE_BASE_URL,
    FIREWORKS_GLM53_MODEL_ID,
    PACING_CHOICES,
    PROSE_DENSITY_CHOICES,
    QWEN_MODEL_ID,
    STARVED_GENRES,
    STOCK_NAMES_RE,
    TINKER_FREE_MODEL_ID,
    TONE_CHOICES,
    WORD_LIMIT_RE,
    CandidatePair,
    FatalAPIError,
    FireworksFreeSampler,
    TinkerFreeSampler,
    append_jsonl_record,
    assemble_two_family_from_caches,
    assert_safe_fireworks_free_config,
    assert_safe_local_url,
    assert_safe_tinker_free_model,
    build_chat_request,
    build_judge_messages_brief_cot,
    build_prompt_locked_briefs,
    call_chat_completion,
    evaluate_four_way_consensus,
    extract_inkling_parsed_response,
    extract_thinking_and_content,
    infer_cws_axes,
    load_jsonl_cache,
    make_fireworks_judgment_key,
    make_local_thinking_judgment_key,
    make_tinker_judgment_key,
    parse_ab_verdict,
    score_candidates_fireworks_free,
    score_candidates_local_thinking,
    score_candidates_tinker_free,
    select_stratified_candidates,
    summarize_single_judge_stats,
    validate_rollout,
    write_assembled_outputs,
)


def _make_candidate(**overrides: object) -> CandidatePair:
    defaults: dict[str, object] = {
        "pair_key": "cand_0",
        "source_bucket": "source_a_storyscope",
        "subsource": "pillar1_storyscope",
        "group_id": "g_0",
        "prompt": "Prompt 0",
        "text_a": "Alpha prose 0",
        "text_b": "Beta prose 0",
        "model_a": "storyscope:gpt",
        "model_b": "storyscope:claude",
        "genre": "mystery",
        "pov": "third_limited",
        "tense": "past",
        "pacing": "slow_burn_atmospheric",
        "tone": "tense_dread",
        "dialogue_weight": "balanced",
        "prose_density": "spare_lean",
        "same_model": False,
        "words_a": 200,
        "words_b": 200,
    }
    defaults.update(overrides)
    return CandidatePair(**defaults)  # type: ignore[arg-type]


def _sample_prose(n_words: int, *, token: str) -> str:
    sents = [
        f"Nadia set the {token} ledger beside the brass lamp and listened to rain on the courtyard slate.",
        f'"You promised the {token} invoice would arrive before dusk," Hector said without turning from the glass.',
        f"The corridor smelled of wet wool and cold {token} varnish as footsteps faded down the stairs.",
        f'"Check the third {token} drawer," she answered, sliding a folded receipt across the scarred oak desk.',
    ]
    words: list[str] = []
    i = 0
    while len(words) < n_words:
        words.extend(sents[i % len(sents)].split())
        i += 1
    out = " ".join(words[:n_words]).rstrip(",;:")
    return out if out.endswith((".", "!", "?", '"')) else out + "."


def test_prompt_locked_briefs_hygiene_and_stratification():
    briefs = build_prompt_locked_briefs()
    assert len(briefs) == 160

    genre_counts = Counter(b.genre for b in briefs)
    assert set(genre_counts.keys()) == set(STARVED_GENRES)
    assert all(c == 20 for c in genre_counts.values())

    pov_counts = Counter(b.pov for b in briefs)
    assert set(pov_counts.keys()) == {"first_person", "third_limited", "third_omniscient"}
    assert min(pov_counts.values()) >= 53

    tense_counts = Counter(b.tense for b in briefs)
    assert tense_counts == {"past": 80, "present": 80}

    # 4 Creative Writing Craft (CWS) styling axes evenly stratified across all 160 briefs.
    pacing_counts = Counter(b.pacing for b in briefs)
    assert set(pacing_counts.keys()) == set(PACING_CHOICES)
    assert all(c == 32 for c in pacing_counts.values())

    tone_counts = Counter(b.tone for b in briefs)
    assert set(tone_counts.keys()) == set(TONE_CHOICES)
    assert all(c == 32 for c in tone_counts.values())

    dw_counts = Counter(b.dialogue_weight for b in briefs)
    assert set(dw_counts.keys()) == set(DIALOGUE_WEIGHT_CHOICES)
    assert min(dw_counts.values()) >= 53

    pd_counts = Counter(b.prose_density for b in briefs)
    assert pd_counts == {"spare_lean": 80, "textured_sensory": 80}

    # Zero word limits, zero Elias-11 tokens, zero stock names, unique IDs & prompts.
    assert len({b.brief_id for b in briefs}) == 160
    assert len({b.prompt for b in briefs}) == 160
    for b in briefs:
        assert not WORD_LIMIT_RE.search(b.prompt), f"word limit in {b.brief_id}: {b.prompt}"
        assert not ELIAS11_RE.search(b.prompt), f"Elias-11 token in {b.brief_id}: {b.prompt}"
        assert not STOCK_NAMES_RE.search(b.prompt), f"stock name in {b.brief_id}: {b.prompt}"

    # Zero 8-gram overlap against held-out eval prompts when present on disk.
    existing_heldout = [p for p in DEFAULT_HELDOUT_PROMPT_PATHS if p.exists()]
    if existing_heldout:
        ngrams, _ = load_heldout_prompt_ngrams(existing_heldout, ngram_n=8)
        for b in briefs:
            assert not overlaps_heldout_ngrams((b.prompt,), ngrams), f"held-out overlap in {b.brief_id}"


def test_fail_closed_fireworks_rejection_and_local_qwen_payloads():
    with pytest.raises(ValueError, match="paid remote endpoint"):
        assert_safe_local_url("https://api.fireworks.ai/inference/v1/chat/completions")

    msgs = [{"role": "user", "content": "Write a scene."}]
    with pytest.raises(ValueError, match="paid remote endpoint"):
        build_chat_request(QWEN_MODEL_ID, msgs, mode="generate", base_url="https://api.fireworks.ai/inference/v1")

    with pytest.raises(ValueError, match="Unsupported local"):
        build_chat_request("accounts/fireworks/models/glm-5p3-flash", msgs, mode="generate")

    url_14, p_14 = build_chat_request(QWEN_MODEL_ID, msgs, mode="generate")
    assert "minibox:8400" in url_14
    assert p_14["temperature"] == 0.7
    assert p_14["top_p"] == 0.8
    assert p_14["top_k"] == 20
    assert p_14["chat_template_kwargs"] == {"enable_thinking": False}
    assert p_14["max_tokens"] == 2048


@pytest.mark.parametrize("status_code", [401, 402, 403, 412])
def test_fail_fast_on_fatal_http_status(status_code: int):
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, text='{"error":"suspended"}')

    async def _run() -> None:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            await call_chat_completion(
                client,
                model_id=QWEN_MODEL_ID,
                messages=[{"role": "user", "content": "Write a scene."}],
                mode="generate",
                semaphore=asyncio.Semaphore(2),
                max_retries=5,
            )

    with pytest.raises(FatalAPIError, match=f"HTTP {status_code}"):
        asyncio.run(_run())
    assert calls == 1  # Must abort immediately without retrying.


def test_four_way_consensus_rejects_flips_and_disagreements():
    assert parse_ab_verdict("A") == "A"
    assert parse_ab_verdict("  Passage B. ") == "B"
    assert parse_ab_verdict("Both are good") is None
    assert parse_ab_verdict("") is None

    # 100% 4-way agreement on A and B.
    assert evaluate_four_way_consensus("A", "B", "A", "B") == "A"
    assert evaluate_four_way_consensus("B", "A", "B", "A") == "B"

    # Position flips (either judge picks A in both orders or B in both orders).
    assert evaluate_four_way_consensus("A", "A", "A", "B") is None
    assert evaluate_four_way_consensus("A", "B", "B", "B") is None

    # Cross-judge disagreement (both swap-consistent, opposite winners).
    assert evaluate_four_way_consensus("A", "B", "B", "A") is None

    # Missing/None verdict.
    assert evaluate_four_way_consensus("A", "B", "A", None) is None


def test_cache_resume_and_rollout_validation(tmp_path: Path):
    cache_path = tmp_path / "rollouts_cache.jsonl"
    append_jsonl_record(cache_path, {"rollout_key": "k1", "ok": False, "content": ""})
    append_jsonl_record(cache_path, {"rollout_key": "k1", "ok": True, "content": "recovered"})
    append_jsonl_record(cache_path, {"rollout_key": "k2", "ok": True, "content": "second"})

    loaded = load_jsonl_cache(cache_path, "rollout_key")
    assert set(loaded.keys()) == {"k1", "k2"}
    assert loaded["k1"]["ok"] is True
    assert loaded["k1"]["content"] == "recovered"

    # Rollout vetoes.
    good = _sample_prose(220, token="harbor")
    clean, reason = validate_rollout(good, "stop")
    assert clean is not None and reason == "ok"

    assert validate_rollout(good, "length") == (None, "truncated_finish_length")
    assert validate_rollout("Here is the scene:\n\n" + good, "stop") == (None, "meta_chatter")
    assert validate_rollout("Too short.", "stop") == (None, "word_bounds")
    assert validate_rollout(good[:-1] + " cutting off mid", "stop") == (None, "unterminated_ending")


@pytest.mark.parametrize(
    "bad_model",
    [
        "",
        "thinkingmachines/Inkling-2-Mini",
        "thinkingmachines/Inkling-2-Small",
        "thinkingmachines/Inkling-2-Mini:peft:65536",
        "Qwen/Qwen4-35B-A3B",
        "https://tinker.thinkingmachines.ai/v1/chat/completions",
        "https://api.fireworks.ai/inference/v1",
    ],
)
def test_tinker_free_rejects_non_free_models_fail_closed(bad_model: str, tmp_path: Path):
    with pytest.raises(ValueError):
        assert_safe_tinker_free_model(bad_model)
    with pytest.raises(ValueError):
        TinkerFreeSampler(model_id=bad_model, effort=0.2)
    with pytest.raises(ValueError):
        asyncio.run(
            score_candidates_tinker_free(
                [],
                cache_path=tmp_path / "judgments_tinker_free.jsonl",
                model_id=bad_model,
            )
        )

    assert assert_safe_tinker_free_model(TINKER_FREE_MODEL_ID) == TINKER_FREE_MODEL_ID


def test_tinker_free_parsing_cache_resume_and_summary(tmp_path: Path):
    # Verify thinking blocks are stripped and only Text content is extracted.
    class Thinking:
        def __init__(self, text: str) -> None:
            self.text = text

    class Text:
        def __init__(self, text: str) -> None:
            self.text = text

    class ModelEndSampling:
        pass

    class _Msg:
        def __init__(self, content: object) -> None:
            self.content = content

    class _Parsed:
        def __init__(self, messages: list[object]) -> None:
            self.messages = messages

    parsed = _Parsed([
        _Msg(Thinking("Passage A has stronger subtext; Passage B is flat.")),
        _Msg(Text("**A**")),
        _Msg(ModelEndSampling()),
    ])
    final_text, thinking_text = extract_inkling_parsed_response(parsed)
    assert final_text == "**A**"
    assert "stronger subtext" in thinking_text
    assert parse_ab_verdict(final_text) == "A"

    # Build 4 candidates across subsources and verify stratified selection + cache resume.
    cands = [
        _make_candidate(
            pair_key=f"cand_{i}",
            source_bucket="source_a_storyscope" if i < 2 else "source_b_live",
            subsource="pillar1_storyscope" if i < 2 else ("pillar1_live_same_model" if i == 2 else "pillar1_live_cross_family"),
            group_id=f"g_{i}",
            prompt=f"Prompt {i}",
            text_a=f"Alpha prose {i}",
            text_b=f"Beta prose {i}",
            model_a="storyscope:gpt" if i < 2 else "glm-5p3-flash",
            model_b="storyscope:claude" if i < 2 else ("glm-5p3-flash" if i == 2 else "qwen3-14b"),
            genre=STARVED_GENRES[i],
            same_model=(i == 2),
        )
        for i in range(4)
    ]
    strat = select_stratified_candidates(cands, 3, seed=42)
    assert len(strat) == 3
    assert len({c.subsource for c in strat}) == 3

    cache_path = tmp_path / "judgments_tinker_free.jsonl"
    # Pre-seed 1 ok record and 1 failed record (failed must be retried; ok must be skipped).
    k_ok = make_tinker_judgment_key("cand_0", TINKER_FREE_MODEL_ID, 0.2, "AB")
    k_fail = make_tinker_judgment_key("cand_0", TINKER_FREE_MODEL_ID, 0.2, "BA")
    append_jsonl_record(cache_path, {"judgment_key": k_ok, "ok": True, "verdict": "A", "finish_reason": "stop"})
    append_jsonl_record(cache_path, {"judgment_key": k_fail, "ok": False, "verdict": None, "finish_reason": "error"})

    calls: list[str] = []

    class _FakeSampler:
        async def sample_judge(self, messages: list[dict[str, str]], *, max_tokens: int = 4096) -> dict[str, object]:
            user_msg = messages[-1]["content"]
            calls.append(user_msg)
            # Pick whichever slot holds "Alpha prose" -> 100% swap-consistent on cand_0..cand_2,
            # and always pick slot A on cand_3 (position flip).
            if "Alpha prose 3" in user_msg:
                verdict = "A"
            else:
                a_idx = user_msg.index("--- Passage A ---")
                b_idx = user_msg.index("--- Passage B ---")
                alpha_idx = user_msg.index("Alpha prose")
                verdict = "A" if a_idx < alpha_idx < b_idx else "B"
            return {
                "ok": True,
                "content": verdict,
                "thinking_chars": 42,
                "n_tokens": 25,
                "finish_reason": "stop",
                "parse_error": "",
            }

    cache, _ = asyncio.run(
        score_candidates_tinker_free(
            cands,
            cache_path=cache_path,
            model_id=TINKER_FREE_MODEL_ID,
            effort=0.2,
            max_tokens=4096,
            concurrency=2,
            sampler=_FakeSampler(),
        )
    )
    # 4 candidates * 2 orders = 8 calls total, minus 1 pre-cached ok = 7 calls made.
    assert len(calls) == 7

    # Second run at same effort should make 0 calls.
    calls.clear()
    asyncio.run(
        score_candidates_tinker_free(
            cands,
            cache_path=cache_path,
            model_id=TINKER_FREE_MODEL_ID,
            effort=0.2,
            sampler=_FakeSampler(),
        )
    )
    assert len(calls) == 0

    # Different effort uses distinct cache keys -> runs all 8 calls.
    asyncio.run(
        score_candidates_tinker_free(
            cands,
            cache_path=cache_path,
            model_id=TINKER_FREE_MODEL_ID,
            effort=0.7,
            sampler=_FakeSampler(),
        )
    )
    assert len(calls) == 8

    summary = summarize_single_judge_stats(
        cands, cache, judge_model=TINKER_FREE_MODEL_ID, effort=0.2, elapsed_s=10.0
    )
    assert summary["parse_rate"] == 1.0
    assert summary["pairs_both_parsed"] == 4
    assert summary["pairs_swap_consistent"] == 3
    assert summary["swap_consistency_over_parsed"] == 0.75
    assert summary["ab_position_bias"]["flip_aa"] == 1
    assert summary["ab_position_bias"]["flip_bb"] == 0
    assert summary["throughput_pairs_per_min"] == 24.0


def test_local_thinking_payload_guard_parsing_and_cache_resume(tmp_path: Path):
    # Fail-closed URL validation: accept local/LAN/tailnet, reject Fireworks and other remote hosts.
    assert assert_safe_local_url("http://127.0.0.1:8000/v1") == "http://127.0.0.1:8000/v1"
    assert assert_safe_local_url("http://localhost:8000/v1") == "http://localhost:8000/v1"
    assert assert_safe_local_url("http://minibox:8400/v1") == "http://minibox:8400/v1"
    assert assert_safe_local_url("http://100.64.0.5:8000/v1") == "http://100.64.0.5:8000/v1"

    for bad_url in (
        "https://api.fireworks.ai/inference/v1",
        "https://api.fireworks.ai/inference/v1/chat/completions",
        "https://api.openai.com/v1",
        "https://example.com/v1",
        "http://8.8.8.8:8000/v1",
    ):
        with pytest.raises(ValueError, match="paid remote endpoint"):
            assert_safe_local_url(bad_url)

    brief_msgs = build_judge_messages_brief_cot("Prompt text", "Alpha passage.", "Beta passage.")
    for m in brief_msgs:
        assert "/no_think" not in m["content"].lower()

    with pytest.raises(ValueError, match="paid remote endpoint"):
        build_chat_request(
            DEFAULT_LOCAL_THINKING_MODEL_ID,
            brief_msgs,
            mode="judge_thinking",
            base_url="https://api.fireworks.ai/inference/v1",
        )
    with pytest.raises(ValueError, match="paid remote endpoint"):
        asyncio.run(
            score_candidates_local_thinking(
                [],
                cache_path=tmp_path / "judgments_qwen3_thinking.jsonl",
                base_url="https://api.fireworks.ai/inference/v1",
            )
        )

    endpoint, payload = build_chat_request(
        DEFAULT_LOCAL_THINKING_MODEL_ID,
        brief_msgs,
        mode="judge_thinking",
        base_url=DEFAULT_LOCAL_JUDGE_URL,
        max_tokens=2048,
    )
    assert endpoint == "http://127.0.0.1:8000/v1/chat/completions"
    assert payload["model"] == DEFAULT_LOCAL_THINKING_MODEL_ID
    assert payload["temperature"] == 0.6
    assert payload["top_p"] == 0.95
    assert payload["top_k"] == 20
    assert payload["chat_template_kwargs"] == {"enable_thinking": True}
    assert payload["max_tokens"] == 2048

    # Thinking stripping & Brief-CoT verdict extraction.
    final_inline, think_inline = extract_thinking_and_content(
        "<think>Initial thought: maybe B? Actually A has better dialogue.</think>\n\n"
        "Passage A uses concrete sensory anchors and natural subtext. Passage B tells instead of showing.\nA"
    )
    assert "maybe B" in think_inline
    assert "<think>" not in final_inline
    assert parse_ab_verdict(final_inline) == "A"
    assert parse_ab_verdict("<think>I lean B</think>\n\nPassage A wins cleanly.\nA") == "A"

    final_rc, think_rc = extract_thinking_and_content(
        "Passage B sustains tighter pacing and voice.\n\n**Verdict: B**",
        reasoning_content="Let's compare both passages on subtext and rhythm.",
    )
    assert "subtext and rhythm" in think_rc
    assert parse_ab_verdict(final_rc) == "B"

    # Pre-opened thinking ended by </think> and truncated unclosed <think>.
    final_pre, think_pre = extract_thinking_and_content("Thinking steps...\n</think>\nStronger voice in A.\nA")
    assert think_pre == "Thinking steps..."
    assert parse_ab_verdict(final_pre) == "A"

    final_trunc, think_trunc = extract_thinking_and_content("<think>Comparing A and B\nA")
    assert final_trunc == ""
    assert "Comparing A and B" in think_trunc
    assert parse_ab_verdict("<think>Comparing A and B\nA") is None

    # End-to-end resumable mock vLLM HTTP flow.
    cands = [
        _make_candidate(
            pair_key=f"lt_cand_{i}",
            source_bucket="source_a_storyscope" if i < 2 else "source_b_live",
            subsource="pillar1_storyscope" if i < 2 else "pillar1_live_same_model",
            group_id=f"g_{i}",
            prompt=f"Prompt {i}",
            text_a=f"Alpha prose {i}",
            text_b=f"Beta prose {i}",
            model_a="storyscope:gpt" if i < 2 else "qwen3-14b",
            model_b="storyscope:claude" if i < 2 else "qwen3-14b",
            genre=STARVED_GENRES[i],
            same_model=(i >= 2),
        )
        for i in range(4)
    ]

    cache_path = tmp_path / "judgments_qwen3_thinking.jsonl"
    k_ok = make_local_thinking_judgment_key("lt_cand_0", DEFAULT_LOCAL_THINKING_MODEL_ID, "AB")
    k_fail = make_local_thinking_judgment_key("lt_cand_0", DEFAULT_LOCAL_THINKING_MODEL_ID, "BA")
    append_jsonl_record(
        cache_path,
        {
            "judgment_key": k_ok,
            "pair_key": "lt_cand_0",
            "judge_model": DEFAULT_LOCAL_THINKING_MODEL_ID,
            "order": "AB",
            "ok": True,
            "verdict": "A",
            "finish_reason": "stop",
        },
    )
    append_jsonl_record(
        cache_path,
        {
            "judgment_key": k_fail,
            "pair_key": "lt_cand_0",
            "judge_model": DEFAULT_LOCAL_THINKING_MODEL_ID,
            "order": "BA",
            "ok": False,
            "verdict": None,
            "finish_reason": "error",
        },
    )

    seen_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        user_msg = body["messages"][-1]["content"]
        # Pick Alpha on cand_0..cand_2 (swap-consistent), always pick A on cand_3 (position flip).
        if "Alpha prose 3" in user_msg:
            verdict = "A"
        else:
            a_idx = user_msg.index("--- Passage A ---")
            b_idx = user_msg.index("--- Passage B ---")
            alpha_idx = user_msg.index("Alpha prose")
            verdict = "A" if a_idx < alpha_idx < b_idx else "B"

        # Alternate inline <think>...</think> and OpenAI reasoning_content formats.
        if len(seen_payloads) % 2 == 1:
            msg_obj = {
                "role": "assistant",
                "content": (
                    f"<think>Weighing subtext and rhythm; choosing {verdict}.</think>\n\n"
                    f"Passage {verdict} has sharper detail and cleaner voice.\n{verdict}"
                ),
            }
        else:
            msg_obj = {
                "role": "assistant",
                "reasoning_content": f"Detailed check of sensory grounding favors {verdict}.",
                "content": f"Passage {verdict} lands the beat without melodrama.\n{verdict}",
            }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": msg_obj, "finish_reason": "stop"}],
                "usage": {"completion_tokens": 90},
            },
        )

    async def _run_twice() -> tuple[dict[str, dict[str, object]], int]:
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as client:
            cache1, _ = await score_candidates_local_thinking(
                cands,
                cache_path=cache_path,
                base_url=DEFAULT_LOCAL_JUDGE_URL,
                model_id=DEFAULT_LOCAL_THINKING_MODEL_ID,
                max_tokens=2048,
                concurrency=4,
                client=client,
            )
            first_count = len(seen_payloads)
            await score_candidates_local_thinking(
                cands,
                cache_path=cache_path,
                base_url=DEFAULT_LOCAL_JUDGE_URL,
                model_id=DEFAULT_LOCAL_THINKING_MODEL_ID,
                max_tokens=2048,
                concurrency=4,
                client=client,
            )
            return cache1, first_count

    cache, first_calls = asyncio.run(_run_twice())
    assert first_calls == 7  # 8 total calls minus 1 pre-cached ok (failed row was retried)
    assert len(seen_payloads) == 7  # Second run made 0 HTTP calls

    for body in seen_payloads:
        assert body["temperature"] == 0.6
        assert body["top_p"] == 0.95
        assert body["top_k"] == 20
        assert body["chat_template_kwargs"] == {"enable_thinking": True}
        assert body["max_tokens"] == 2048
        for m in body["messages"]:
            assert "/no_think" not in m["content"].lower()

    summary = summarize_single_judge_stats(
        cands, cache, judge_model=DEFAULT_LOCAL_THINKING_MODEL_ID, effort=None, elapsed_s=12.0
    )
    assert summary["parse_rate"] == 1.0
    assert summary["pairs_both_parsed"] == 4
    assert summary["pairs_swap_consistent"] == 3
    assert summary["swap_consistency_over_parsed"] == 0.75
    assert summary["ab_position_bias"]["flip_aa"] == 1


def test_assemble_two_family_from_caches_and_manifest(tmp_path: Path):
    cands: list[CandidatePair] = []
    f1_cache = tmp_path / "judgments_tinker_free.jsonl"
    f2_cache = tmp_path / "judgments_qwen3_thinking.jsonl"

    # 36 candidates: 12 same-model (0..11), 24 cross-family (12..35).
    # Outcome breakdown:
    # - 0..9 (10 same-model) + 12..30 (19 cross-model) -> 4-way consensus (29 total)
    # - 10 (same-model): Family 1 position flip (AA), Family 2 consistent (AB)
    # - 11 (same-model): Family 1 consistent (AB), Family 2 position flip (BB)
    # - 31, 32, 33 (3 cross-model): both families swap-consistent, opposite winners (disagreement)
    # - 34 (cross-model): Family 2 position flip (AA)
    # - 35 (cross-model): Family 2 ok=False / missing verdict
    for i in range(36):
        same = i < 12
        genre = STARVED_GENRES[i % len(STARVED_GENRES)]
        m_a = "glm-5p3-flash" if same else ("storyscope:gpt" if i % 2 == 0 else "storyscope:claude")
        m_b = m_a if same else ("storyscope:claude" if i % 2 == 0 else "storyscope:gpt")
        pkey = f"tf_cand_{i:02d}"
        cands.append(
            _make_candidate(
                pair_key=pkey,
                source_bucket="source_b_live" if same else "source_a_storyscope",
                subsource="pillar1_live_same_model" if same else "pillar1_storyscope",
                group_id=f"grp_{i:02d}",
                prompt=f"Scene brief {i} in {genre} with Nadia and Hector.",
                text_a=_sample_prose(190, token=f"alpha{i}"),
                text_b=_sample_prose(180, token=f"beta{i}"),
                model_a=m_a,
                model_b=m_b,
                genre=genre,
                pacing=PACING_CHOICES[i % len(PACING_CHOICES)],
                tone=TONE_CHOICES[i % len(TONE_CHOICES)],
                dialogue_weight=DIALOGUE_WEIGHT_CHOICES[i % len(DIALOGUE_WEIGHT_CHOICES)],
                prose_density=PROSE_DENSITY_CHOICES[i % len(PROSE_DENSITY_CHOICES)],
                same_model=same,
                words_a=190,
                words_b=180,
            )
        )

        if i == 10:
            f1_ab, f1_ba, f2_ab, f2_ba = "A", "A", "A", "B"
        elif i == 11:
            f1_ab, f1_ba, f2_ab, f2_ba = "A", "B", "B", "B"
        elif i in (31, 32, 33):
            f1_ab, f1_ba, f2_ab, f2_ba = "A", "B", "B", "A"
        elif i == 34:
            f1_ab, f1_ba, f2_ab, f2_ba = "B", "A", "A", "A"
        elif i == 35:
            f1_ab, f1_ba, f2_ab, f2_ba = "A", "B", None, "B"
        else:
            f1_ab, f1_ba, f2_ab, f2_ba = ("A", "B", "A", "B") if i % 2 == 0 else ("B", "A", "B", "A")

        for order, v in (("AB", f1_ab), ("BA", f1_ba)):
            append_jsonl_record(
                f1_cache,
                {
                    "judgment_key": make_tinker_judgment_key(pkey, TINKER_FREE_MODEL_ID, 0.2, order),
                    "pair_key": pkey,
                    "candidate_id": pkey,
                    "judge_model": TINKER_FREE_MODEL_ID,
                    "effort": 0.2,
                    "order": order,
                    "ok": True,
                    "verdict": v,
                },
            )
        for order, v in (("AB", f2_ab), ("BA", f2_ba)):
            append_jsonl_record(
                f2_cache,
                {
                    "judgment_key": make_local_thinking_judgment_key(
                        pkey, DEFAULT_LOCAL_THINKING_MODEL_ID, order
                    ),
                    "pair_key": pkey,
                    "candidate_id": pkey,
                    "judge_model": DEFAULT_LOCAL_THINKING_MODEL_ID,
                    "backend": "local_thinking",
                    "order": order,
                    "ok": v is not None,
                    "verdict": v,
                },
            )

    # Guardrails: missing cache and duplicate cache fail closed.
    with pytest.raises(FileNotFoundError):
        assemble_two_family_from_caches(cands, f1_cache, tmp_path / "missing.jsonl")
    with pytest.raises(ValueError, match="must be distinct"):
        assemble_two_family_from_caches(cands, f1_cache, f1_cache)

    records, stats = assemble_two_family_from_caches(cands, f1_cache, f2_cache, seed=42)

    assert stats["consensus_outcomes"] == {
        "consensus_4way": 29,
        "position_flip": 3,
        "cross_judge_disagreement": 3,
        "missing_or_unparseable": 1,
    }
    assert 0.35 <= stats["final_same_model_frac"] <= 0.45

    ja = stats["judge_agreement"]
    assert ja["family1"]["judge_model"] == TINKER_FREE_MODEL_ID
    assert ja["family1"]["pairs_both_parsed"] == 36
    assert ja["family1"]["pairs_swap_consistent"] == 35  # only i=10 flipped
    assert ja["family2"]["judge_model"] == DEFAULT_LOCAL_THINKING_MODEL_ID
    assert ja["family2"]["pairs_both_parsed"] == 35  # i=35 had ok=False on AB
    assert ja["family2"]["pairs_swap_consistent"] == 33  # i=11 and i=34 flipped
    assert ja["both_families_swap_consistent"] == 32  # 29 agreed + 3 disagreed
    assert ja["cross_family_agreed"] == 29
    assert ja["cross_family_disagreed"] == 3
    assert ja["cross_family_agreement_rate"] == round(29 / 32, 4)
    assert ja["consensus_4way_yield_over_total"] == round(29 / 36, 4)

    for r in records:
        assert r["consensus_judges"] == [TINKER_FREE_MODEL_ID, DEFAULT_LOCAL_THINKING_MODEL_ID]

    # Write manifest + README + JSONL and validate outputs & ingestion compatibility.
    out_jsonl = tmp_path / "pillar1_multimodel_pairs.jsonl"
    manifest_json = tmp_path / "pillar1_manifest.json"
    readme_md = tmp_path / "pillar1_README.md"
    manifest = write_assembled_outputs(
        records,
        stats,
        output_jsonl=out_jsonl,
        manifest_json=manifest_json,
        readme_md=readme_md,
        cache_dir=tmp_path,
        seed=42,
        judge_backend="assemble_two_family",
        judge_models=[TINKER_FREE_MODEL_ID, DEFAULT_LOCAL_THINKING_MODEL_ID],
        heldout_files=[],
        heldout_ngrams_count=0,
        source_a_stats={},
        source_b_stats={},
        extra_manifest_fields={
            "family1_cache_path": str(f1_cache),
            "family2_cache_path": str(f2_cache),
        },
    )
    disk_manifest = json.loads(manifest_json.read_text(encoding="utf-8"))
    assert disk_manifest["judge_backend"] == "assemble_two_family"
    assert disk_manifest["judge_models"] == [TINKER_FREE_MODEL_ID, DEFAULT_LOCAL_THINKING_MODEL_ID]
    assert disk_manifest["judge_agreement"]["cross_family_agreement_rate"] == round(29 / 32, 4)
    assert disk_manifest["judge_agreement"]["consensus_4way_yield_over_total"] == round(29 / 36, 4)
    assert disk_manifest["length_balance"]["mean_len_ratio"] >= 1.0
    assert disk_manifest["assembly"]["final_total"] == len(records)
    assert manifest == disk_manifest

    readme_text = readme_md.read_text(encoding="utf-8")
    assert "Judge Consensus & Cross-Family Agreement" in readme_text
    assert TINKER_FREE_MODEL_ID in readme_text
    assert DEFAULT_LOCAL_THINKING_MODEL_ID in readme_text

    splits, extra_stats = load_extra_multimodel_pairs(out_jsonl, heldout_ngrams=set(), seed=42)
    assert sum(extra_stats["kept_by_split"].values()) == len(records)
    assert all(p.genre in STARVED_GENRES for sp in splits.values() for p in sp)

    # Heuristic CWS axis tagger for StoryScope pairs returns valid enum values.
    p, t, dw, pd = infer_cws_axes(
        _sample_prose(180, token="oak"), _sample_prose(180, token="slate"), genre="mystery"
    )
    assert p in PACING_CHOICES
    assert t in TONE_CHOICES
    assert dw in DIALOGUE_WEIGHT_CHOICES
    assert pd in PROSE_DENSITY_CHOICES


@pytest.mark.parametrize(
    ("bad_url", "bad_tier", "bad_model"),
    [
        ("https://api.fireworks.ai/inference/v1", "free", FIREWORKS_GLM53_MODEL_ID),
        ("https://api.fireworks.ai/inference/v1/chat/completions", "free", FIREWORKS_GLM53_MODEL_ID),
        ("https://api.fireworks.ai/v1", "free", FIREWORKS_GLM53_MODEL_ID),
        ("", "free", FIREWORKS_GLM53_MODEL_ID),
        (FIREWORKS_FREE_BASE_URL, "paid", FIREWORKS_GLM53_MODEL_ID),
        (FIREWORKS_FREE_BASE_URL, "standard", FIREWORKS_GLM53_MODEL_ID),
        (FIREWORKS_FREE_BASE_URL, "", FIREWORKS_GLM53_MODEL_ID),
        (FIREWORKS_FREE_BASE_URL, "free", "accounts/fireworks/models/deepseek-v3"),
        (FIREWORKS_FREE_BASE_URL, "free", "accounts/fireworks/models/qwen3-235b"),
        (FIREWORKS_FREE_BASE_URL, "free", ""),
    ],
)
def test_fireworks_free_guard_rejects_unsafe_configs_fail_closed(
    bad_url: str, bad_tier: str, bad_model: str, tmp_path: Path
):
    with pytest.raises(ValueError):
        assert_safe_fireworks_free_config(bad_url, bad_tier, bad_model)
    with pytest.raises(ValueError):
        FireworksFreeSampler(base_url=bad_url, training_tier=bad_tier, base_model=bad_model)
    with pytest.raises(ValueError):
        asyncio.run(
            score_candidates_fireworks_free(
                [],
                cache_path=tmp_path / "judgments_glm53_free.jsonl",
                base_url=bad_url,
                training_tier=bad_tier,
                model_id=bad_model,
            )
        )

    assert assert_safe_fireworks_free_config(
        FIREWORKS_FREE_BASE_URL, "free", FIREWORKS_GLM53_MODEL_ID
    ) == (FIREWORKS_FREE_BASE_URL, "free", FIREWORKS_GLM53_MODEL_ID)
    assert assert_safe_fireworks_free_config(
        FIREWORKS_FREE_BASE_URL + "/", "free", "accounts/fireworks/models/inkling-2-small"
    ) == (FIREWORKS_FREE_BASE_URL, "free", "accounts/fireworks/models/inkling-2-small")


def test_fireworks_free_rejects_invalid_glm53_reasoning_effort(tmp_path: Path):
    for bad_effort in ("none", "medium", "disabled", "xhigh", ""):
        with pytest.raises(ValueError, match="reasoning_effort"):
            FireworksFreeSampler(reasoning_effort=bad_effort)
        with pytest.raises(ValueError, match="reasoning_effort"):
            asyncio.run(
                score_candidates_fireworks_free(
                    [],
                    cache_path=tmp_path / "judgments_glm53_free.jsonl",
                    reasoning_effort=bad_effort,
                )
            )


def test_fireworks_free_parsing_cache_resume_and_summary(tmp_path: Path):
    cands = [
        _make_candidate(
            pair_key=f"fw_cand_{i}",
            source_bucket="source_a_storyscope" if i < 2 else "source_b_live",
            subsource="pillar1_storyscope" if i < 2 else "pillar1_live_same_model",
            group_id=f"g_{i}",
            prompt=f"Prompt {i}",
            text_a=f"Alpha prose {i}",
            text_b=f"Beta prose {i}",
            model_a="storyscope:gpt" if i < 2 else "glm-5p3-flash",
            model_b="storyscope:claude" if i < 2 else "glm-5p3-flash",
            genre=STARVED_GENRES[i],
            same_model=(i >= 2),
        )
        for i in range(4)
    ]

    cache_path = tmp_path / "judgments_glm53_free.jsonl"
    k_ok = make_fireworks_judgment_key("fw_cand_0", FIREWORKS_GLM53_MODEL_ID, "low", "AB")
    k_fail = make_fireworks_judgment_key("fw_cand_0", FIREWORKS_GLM53_MODEL_ID, "low", "BA")
    append_jsonl_record(
        cache_path,
        {
            "judgment_key": k_ok,
            "pair_key": "fw_cand_0",
            "judge_model": FIREWORKS_GLM53_MODEL_ID,
            "order": "AB",
            "ok": True,
            "verdict": "A",
            "finish_reason": "stop",
        },
    )
    append_jsonl_record(
        cache_path,
        {
            "judgment_key": k_fail,
            "pair_key": "fw_cand_0",
            "judge_model": FIREWORKS_GLM53_MODEL_ID,
            "order": "BA",
            "ok": False,
            "verdict": None,
            "finish_reason": "error",
        },
    )

    calls: list[str] = []

    class _FakeFireworksSampler:
        async def sample_judge(
            self, messages: list[dict[str, str]], *, max_tokens: int = 4096
        ) -> dict[str, object]:
            user_msg = messages[-1]["content"]
            calls.append(user_msg)
            if "Alpha prose 3" in user_msg:
                verdict = "A"
            else:
                a_idx = user_msg.index("--- Passage A ---")
                b_idx = user_msg.index("--- Passage B ---")
                alpha_idx = user_msg.index("Alpha prose")
                verdict = "A" if a_idx < alpha_idx < b_idx else "B"
            return {
                "ok": True,
                "content": f"<think>Weighing craft and voice.</think>\n{verdict}",
                "thinking_chars": 26,
                "n_tokens": 35,
                "finish_reason": "stop",
            }

    cache, _ = asyncio.run(
        score_candidates_fireworks_free(
            cands,
            cache_path=cache_path,
            model_id=FIREWORKS_GLM53_MODEL_ID,
            reasoning_effort="low",
            max_tokens=4096,
            concurrency=4,
            sampler=_FakeFireworksSampler(),
        )
    )
    assert len(calls) == 7  # 8 total minus 1 pre-cached ok (failed row retried)

    # Second run at same reasoning_effort makes 0 calls.
    calls.clear()
    asyncio.run(
        score_candidates_fireworks_free(
            cands,
            cache_path=cache_path,
            model_id=FIREWORKS_GLM53_MODEL_ID,
            reasoning_effort="low",
            sampler=_FakeFireworksSampler(),
        )
    )
    assert len(calls) == 0

    # Different reasoning_effort uses distinct cache keys -> runs all 8 calls.
    asyncio.run(
        score_candidates_fireworks_free(
            cands,
            cache_path=cache_path,
            model_id=FIREWORKS_GLM53_MODEL_ID,
            reasoning_effort="high",
            sampler=_FakeFireworksSampler(),
        )
    )
    assert len(calls) == 8

    summary = summarize_single_judge_stats(
        cands,
        cache,
        judge_model=FIREWORKS_GLM53_MODEL_ID,
        effort=None,
        elapsed_s=10.0,
        key_fn=lambda pkey, order: make_fireworks_judgment_key(
            pkey, FIREWORKS_GLM53_MODEL_ID, "low", order
        ),
    )
    assert summary["parse_rate"] == 1.0
    assert summary["pairs_both_parsed"] == 4
    assert summary["pairs_swap_consistent"] == 3
    assert summary["swap_consistency_over_parsed"] == 0.75
    assert summary["ab_position_bias"]["flip_aa"] == 1
    assert summary["ab_position_bias"]["flip_bb"] == 0
