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
    DIALOGUE_WEIGHT_CHOICES,
    ELIAS11_RE,
    PACING_CHOICES,
    PROSE_DENSITY_CHOICES,
    QWEN32_MODEL_ID,
    QWEN_MODEL_ID,
    STARVED_GENRES,
    STOCK_NAMES_RE,
    TINKER_FREE_MODEL_ID,
    TONE_CHOICES,
    WORD_LIMIT_RE,
    CandidatePair,
    FatalAPIError,
    TinkerFreeSampler,
    append_jsonl_record,
    assemble_consensus_pairs,
    assert_safe_local_endpoint,
    assert_safe_tinker_free_model,
    build_batched_judge_jobs,
    build_chat_request,
    build_prompt_locked_briefs,
    call_chat_completion,
    evaluate_four_way_consensus,
    extract_inkling_parsed_response,
    infer_cws_axes,
    load_jsonl_cache,
    make_tinker_judgment_key,
    parse_ab_verdict,
    score_candidates_tinker_free,
    select_stratified_candidates,
    summarize_single_judge_stats,
    validate_rollout,
)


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
        assert_safe_local_endpoint("https://api.fireworks.ai/inference/v1/chat/completions")

    msgs = [{"role": "user", "content": "Write a scene."}]
    with pytest.raises(ValueError, match="paid remote endpoint"):
        build_chat_request(QWEN_MODEL_ID, msgs, mode="judge", base_url="https://api.fireworks.ai/inference/v1")

    with pytest.raises(ValueError, match="Unsupported local"):
        build_chat_request("accounts/fireworks/models/glm-5p3-flash", msgs, mode="judge")

    url_14, p_14 = build_chat_request(QWEN_MODEL_ID, msgs, mode="generate")
    assert "minibox:8400" in url_14
    assert p_14["temperature"] == 0.7
    assert p_14["top_p"] == 0.8
    assert p_14["top_k"] == 20
    assert p_14["chat_template_kwargs"] == {"enable_thinking": False}
    assert p_14["max_tokens"] == 2048

    url_32, p_32 = build_chat_request(QWEN32_MODEL_ID, msgs, mode="judge")
    assert "minibox:8400" in url_32
    assert p_32["model"] == QWEN32_MODEL_ID
    assert p_32["max_tokens"] == 16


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
                messages=[{"role": "user", "content": "A or B?"}],
                mode="judge",
                semaphore=asyncio.Semaphore(2),
                max_retries=5,
            )

    with pytest.raises(FatalAPIError, match=f"HTTP {status_code}"):
        asyncio.run(_run())
    assert calls == 1  # Must abort immediately without retrying.


def test_batched_judge_jobs_groups_by_model_for_single_swap():
    cands = [
        CandidatePair(
            pair_key=f"c_{i}",
            source_bucket="source_a_storyscope",
            subsource="pillar1_storyscope",
            group_id=f"g_{i}",
            prompt="Prompt",
            text_a="A",
            text_b="B",
            model_a="storyscope:gpt",
            model_b="storyscope:claude",
            genre="mystery",
            pov="third_limited",
            tense="past",
            pacing="slow_burn_atmospheric",
            tone="tense_dread",
            dialogue_weight="balanced",
            prose_density="spare_lean",
            same_model=False,
            words_a=200,
            words_b=200,
        )
        for i in range(3)
    ]
    batches = build_batched_judge_jobs(cands, cache={})
    assert [m for m, _ in batches] == [QWEN_MODEL_ID, QWEN32_MODEL_ID]
    assert len(batches[0][1]) == 6  # 3 candidates x 2 orders (AB, BA)
    assert len(batches[1][1]) == 6
    assert all(j[2] == QWEN_MODEL_ID for j in batches[0][1])
    assert all(j[2] == QWEN32_MODEL_ID for j in batches[1][1])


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


def test_assemble_consensus_pairs_and_extra_multimodel_compatibility(tmp_path: Path):
    cands: list[CandidatePair] = []
    judgments: dict[str, dict[str, object]] = {}

    # 10 same-model pairs + 20 cross-model pairs (some with flips/disagreements).
    for i in range(30):
        same = i < 10
        genre = STARVED_GENRES[i % len(STARVED_GENRES)]
        m_a = "glm-5p3-flash" if same else ("storyscope:gpt" if i % 2 == 0 else "storyscope:claude")
        m_b = m_a if same else ("storyscope:claude" if i % 2 == 0 else "storyscope:gpt")
        pkey = f"cand_{i:02d}"
        cands.append(
            CandidatePair(
                pair_key=pkey,
                source_bucket="source_b_live" if same else "source_a_storyscope",
                subsource="pillar1_live_same_model" if same else "pillar1_storyscope",
                group_id=f"grp_{i:02d}",
                prompt=f"Scene brief number {i} in {genre} about Nadia and Hector.",
                text_a=_sample_prose(180, token=f"alpha{i}"),
                text_b=_sample_prose(175, token=f"beta{i}"),
                model_a=m_a,
                model_b=m_b,
                genre=genre,
                pov="third_limited",
                tense="past",
                pacing=PACING_CHOICES[i % len(PACING_CHOICES)],
                tone=TONE_CHOICES[i % len(TONE_CHOICES)],
                dialogue_weight=DIALOGUE_WEIGHT_CHOICES[i % len(DIALOGUE_WEIGHT_CHOICES)],
                prose_density=PROSE_DENSITY_CHOICES[i % len(PROSE_DENSITY_CHOICES)],
                same_model=same,
                words_a=180,
                words_b=175,
            )
        )
        # Inject 2 flips and 2 disagreements among cross-model candidates.
        if i in (26, 27):
            v1_ab, v1_ba, v2_ab, v2_ba = "A", "A", "A", "B"  # flip
        elif i in (28, 29):
            v1_ab, v1_ba, v2_ab, v2_ba = "A", "B", "B", "A"  # cross-judge disagree
        else:
            v1_ab, v1_ba, v2_ab, v2_ba = ("A", "B", "A", "B") if i % 2 == 0 else ("B", "A", "B", "A")
        for j_short, (v_ab, v_ba) in (
            ("qwen3-14b", (v1_ab, v1_ba)),
            ("qwen3-32b", (v2_ab, v2_ba)),
        ):
            judgments[f"{pkey}__{j_short}__AB"] = {"verdict": v_ab, "ok": True}
            judgments[f"{pkey}__{j_short}__BA"] = {"verdict": v_ba, "ok": True}

    records, stats = assemble_consensus_pairs(cands, judgments, seed=42)
    assert stats["consensus_outcomes"]["position_flip"] == 2
    assert stats["consensus_outcomes"]["cross_judge_disagreement"] == 2
    assert stats["consensus_outcomes"]["consensus_4way"] == 26
    assert 0.35 <= stats["final_same_model_frac"] <= 0.45

    # Verify required schema fields and direct ingestion by build_deconfounded_prose.py.
    out_jsonl = tmp_path / "pillar1_multimodel_pairs.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for r in records:
            for req_key in (
                "pair_id", "group_id", "prompt", "chosen", "rejected",
                "chosen_model", "rejected_model", "genre", "pov",
                "pacing", "tone", "dialogue_weight", "prose_density",
                "same_model", "consensus_judges",
            ):
                assert req_key in r
            fh.write(json.dumps(r) + "\n")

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
        CandidatePair(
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
            pov="third_limited",
            tense="past",
            pacing="slow_burn_atmospheric",
            tone="tense_dread",
            dialogue_weight="balanced",
            prose_density="spare_lean",
            same_model=(i == 2),
            words_a=200,
            words_b=200,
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
