import json
from collections import Counter
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from writing_assistant.append_log import read_records
from writing_assistant.phase2 import trajectory_extractor as ex
from writing_assistant.phase2.free_tier_guard import (
    ALLOWED_MODAL_PROFILES, FreeTierGuardError, InfrastructurePause, guard_free_tier_sampling,
    guard_modal_profile, guard_transfer, validate_url, with_backoff, workers_ai_credentials,
)
from writing_assistant.phase2.trajectory_schema import (
    CompactArcV1, StoryContextProfile, StoryTrajectoryV1, compute_local_prose_density,
    validate_trajectory,
)

TEXT = "A fox ran. " * 40
STORY = ex.Story("wikiplots", "story", "franchise", TEXT, ex.DATASET_LINEAGE_REGISTRY["en/wikiplots"],
                 "pilot-eval", True)


def raw(n=5):
    beats = [
        dict(beat_id=f"b{i:02}", t_page=i, referenced_event_id=f"e{i}", t_story_rank=i,
             temporal_rel="sequential" if i else None, causal_parents=[f"b{i-1:02}"] if i else [],
             foreshadow_setups=["b00"] if i else [], summary_only="A fox ran.",
             evidence_spans=[[11*i, 11*i+10]], concept_tags=[], active_char_ids=[],
             dramatic_state=dict(tension=i % 5 + 1, stakes_scope="personal", valence_shift="negative",
                                 revelation_kind="none", agency_driver="world_event"),
             pacing_profile=dict(duration_mode="scene", story_duration_bucket="minutes",
                                 litvista_anchor_kind=None, beat_word_count=500))
        for i in range(n)
    ]
    return dict(**STORY.metadata(), extractor_provenance="local", beats=beats)


@pytest.mark.parametrize("n,length,expected", [(3, 300, CompactArcV1), (4, 400, CompactArcV1),
                                               (5, 299, CompactArcV1), (5, 300, StoryTrajectoryV1),
                                               (24, 400, StoryTrajectoryV1)])
def test_routes_and_gates(n, length, expected):
    result = validate_trajectory(json.dumps(raw(n)), TEXT[:length])
    assert result.valid and isinstance(result.trajectory, expected)
    assert result.trajectory.story_context is None
    assert validate_trajectory(result.trajectory, TEXT[:length]) == result
    assert all(b.pacing_profile.beat_word_count == 3 and b.pacing_profile.prose_density is None
               for b in result.trajectory.beats)


def test_story_context_profile_optional_and_validated():
    base = raw(5)
    assert validate_trajectory(base, TEXT).trajectory.story_context is None

    explicit_none = {**base, "story_context": None}
    assert validate_trajectory(explicit_none, TEXT).trajectory.story_context is None

    populated = {
        **base,
        "story_context": {
            "cultural_tradition_era": "90s JP mecha",
            "tone_register": "deadpan satire",
        },
    }
    res = validate_trajectory(populated, TEXT)
    assert res.valid and isinstance(res.trajectory, StoryTrajectoryV1)
    assert res.trajectory.story_context == StoryContextProfile(
        cultural_tradition_era="90s JP mecha",
        tone_register="deadpan satire",
    )

    partial_compact = {
        **raw(3),
        "story_context": {"cultural_tradition_era": "2020s KR regression webnovel"},
    }
    res_compact = validate_trajectory(partial_compact, TEXT)
    assert res_compact.valid and isinstance(res_compact.trajectory, CompactArcV1)
    assert res_compact.trajectory.story_context == StoryContextProfile(
        cultural_tradition_era="2020s KR regression webnovel",
        tone_register=None,
    )

    for bad_ctx in (
        {"cultural_tradition_era": ""},
        {"tone_register": "   "},
        {"unknown_field": "nope"},
    ):
        assert not validate_trajectory({**base, "story_context": bad_ctx}, TEXT).valid


@pytest.mark.parametrize("n,length", [(2, 400), (25, 400), (6, 299)])
def test_no_padding(n, length):
    assert not validate_trajectory(raw(n), TEXT[:length]).valid


@pytest.mark.parametrize("i,change", [
    (1, {"t_page": "1"}), (0, {"extra": None}), (0, {"summary_only": " "}),
    (1, {"beat_id": "b00"}), (1, {"t_page": 2}),
    (0, {"temporal_rel": "flashback"}), (1, {"temporal_rel": None}),
    (1, {"causal_parents": ["b88"]}), (1, {"foreshadow_setups": ["b99"]}),
    (4, {"causal_parents": ["b00", "b01", "b02", "b03"]}),
    (1, {"t_story_rank": 0}), (1, {"t_story_rank": -1}),
    (1, {"foreshadow_setups": ["b01"]}), (1, {"foreshadow_setups": ["b02"]}),
    (1, {"evidence_spans": []}), (1, {"evidence_spans": [[-1, 1]]}),
    (1, {"evidence_spans": [[0, 0]]}), (1, {"evidence_spans": [[0, len(TEXT)+1]]}),
])
def test_invalid_beat(i, change):
    row = raw()
    row["beats"][i].update(change)
    assert not validate_trajectory(row, TEXT).valid


def test_partial_order_and_overlapping_spans():
    row = raw()
    row["beats"][0].update(causal_parents=["b02"], t_story_rank=None)
    assert "cycle" in validate_trajectory(row, TEXT).error
    row["beats"][1].update(causal_parents=[], temporal_rel="flashback", evidence_spans=[[0, 5], [2, 10]])
    arc = validate_trajectory(row, TEXT).trajectory
    assert arc.beats[1].pacing_profile.beat_word_count == 3


@pytest.mark.parametrize(
    "bad_summary",
    [
        "In b01, the fox ran.",
        "前b00后",
        "t_page: 0 the fox ran.",
        '"t_page":0',
        "t_page=0",
        "causal_parents: [b00] fox ran.",
        "foreshadow_setups : [] fox ran.",
        "t_story_rank: 2 fox ran.",
    ],
)
def test_summary_only_rejects_annotation_leakage(bad_summary):
    row = raw()
    row["beats"][1]["summary_only"] = bad_summary
    res = validate_trajectory(row, TEXT)
    assert not res.valid and "leakage" in res.error.lower()


@pytest.mark.parametrize("field", ["beats_per_1k_words", "latent_velocity", "state_change_rate"])
def test_rejects_model_supplied_derived_pacing_fields(field):
    row = raw()
    row["beats"][0]["pacing_profile"][field] = 1.5
    res = validate_trajectory(row, TEXT)
    assert not res.valid and "derived pacing" in res.error.lower()


def test_transitive_ancestor_rank_monotonicity():
    row = raw()
    # b00(rank=10) -> b01(rank=None) -> b02(rank=2) must be rejected
    row["beats"][0].update(t_story_rank=10, causal_parents=[])
    row["beats"][1].update(t_story_rank=None, causal_parents=["b00"])
    row["beats"][2].update(t_story_rank=2, causal_parents=["b01"])
    row["beats"][3].update(t_story_rank=12, causal_parents=["b02"])
    row["beats"][4].update(t_story_rank=15, causal_parents=["b03"])
    res = validate_trajectory(row, TEXT)
    assert not res.valid and "story time" in res.error.lower()

    # Valid transitive ordering: b00(rank=2) -> b01(rank=None) -> b02(rank=10)
    row["beats"][0].update(t_story_rank=2)
    row["beats"][2].update(t_story_rank=10)
    assert validate_trajectory(row, TEXT).valid


def test_prose_fidelity():
    row = raw()
    row["beats"][0]["pacing_profile"]["prose_density"] = compute_local_prose_density("月。", "zh").model_dump()
    with pytest.raises(ValidationError, match="plot_summary"):
        StoryTrajectoryV1.model_validate_json(json.dumps(row))
    assert not validate_trajectory(row, TEXT).valid
    row.update(prose_fidelity="original_prose", source_id="webnovelbench", language="zh")
    assert not validate_trajectory(row, TEXT).valid
    row.update(coverage_scope="chapter_window")
    assert validate_trajectory(row, "月光落在地上。" * 50).trajectory.beats[1].pacing_profile.prose_density


@pytest.mark.parametrize("text,language,xml,ratio", [
    ('He said, “Go now!”', "en", False, 0.5), ("月。「你好！」", "zh", False, 2/3),
    ("月。「雪」", "ja", False, 0.5), ("달 “별”", "ko", False, 0.5),
    ("<character>Joe</character><dialogue>Go now!</dialogue>", "en", True, 2/3),
])
def test_density(text, language, xml, ratio):
    density = compute_local_prose_density(text, language, xml)
    assert density.gzip_ratio > 0 and 0 < density.lexical_density <= 1
    assert density.dialogue_ratio == pytest.approx(ratio)
    assert density.sent_len_cv == pytest.approx(density.sent_len_std / density.sent_len_mean)
    assert density.small_lm_surprisal_mean is density.small_lm_surprisal_std is None


def test_transfer_and_urls():
    for host in ("127.0.0.1", "localhost"):
        guard_transfer("local_openai", f"http://{host}:18086/v1", set())
    with pytest.raises(FreeTierGuardError):
        validate_url("https://API.FIREWORKS.AI./inference/v1/chat/completions")
    for backend, url in [("local_openai", "http://localhost.example/v1"), ("fireworks_free", ex.LOCAL_URL)]:
        with pytest.raises(FreeTierGuardError):
            guard_transfer(backend, url, {"local_research"})
        guard_transfer(backend, url, {"external_hosted_processing"})


def test_accounts(monkeypatch):
    assert ALLOWED_MODAL_PROFILES == frozenset({"haowjy", "jimmyhaoyao"})
    monkeypatch.delenv("MODAL_PROFILE", raising=False)
    with pytest.raises(FreeTierGuardError):
        guard_modal_profile()
    for bad in ("", "   ", "voluma-bio", "personal", "other", "Haowjy", "HAOWJY", " haowjy ", "haowjy "):
        monkeypatch.setenv("MODAL_PROFILE", bad)
        with pytest.raises(FreeTierGuardError):
            guard_modal_profile()
    for allowed in ("haowjy", "jimmyhaoyao"):
        monkeypatch.setenv("MODAL_PROFILE", allowed)
        guard_modal_profile()
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "wrong")
    monkeypatch.delenv("CF_WORKERS_AI_API_TOKEN", raising=False)
    monkeypatch.setenv("CF_WORKERS_AI_ACCOUNT_ID", "abc")
    with pytest.raises(FreeTierGuardError):
        workers_ai_credentials()
    monkeypatch.setenv("CF_WORKERS_AI_API_TOKEN", "dedicated")
    assert workers_ai_credentials() == ("abc", "dedicated")


async def test_checkpoint_ownership_and_sdk_restore():
    class Client:
        def create_sampling_client(self, base_model, model_path=None, deployment_sampler=None):
            return model_path

        async def create_sampling_client_async(self, model_path=None, deployment_sampler=None):
            return model_path

        def _create_sampling_client(self, model_path=None, deployment_sampler=None):
            return model_path

        def create_deployment_sampler(self, model_path=None):
            return model_path

        def create_deployment_sampler_for_model(self, model, url=None):
            return (model, url)

        def create_inference_deployment_sampler(self, model, url=None):
            return (model, url)

    active = {"step-0"}
    c = Client()
    with guard_free_tier_sampling(Client):
        with pytest.raises(FreeTierGuardError):
            c.create_deployment_sampler("step-0")
        with pytest.raises(FreeTierGuardError, match="deployment sampler"):
            c.create_deployment_sampler_for_model("arbitrary-model", url="https://example.com")
        with pytest.raises(FreeTierGuardError, match="deployment sampler"):
            c.create_inference_deployment_sampler("arbitrary-model", url="https://example.com")
    with guard_free_tier_sampling(Client, verify_active_run=active.__contains__):
        assert await c.create_sampling_client_async("step-0") == "step-0"
        assert c.create_sampling_client("base", model_path="step-0") == "step-0"
        assert c._create_sampling_client(model_path="step-0") == "step-0"
        # Unconditionally block create_deployment_sampler_for_model and create_inference_deployment_sampler
        with pytest.raises(FreeTierGuardError, match="deployment sampler"):
            c.create_deployment_sampler_for_model("step-0")
        with pytest.raises(FreeTierGuardError, match="deployment sampler"):
            c.create_inference_deployment_sampler("step-0")
        # Reject non-None deployment_sampler BEFORE checking model_path
        ext_sampler = object()
        with pytest.raises(FreeTierGuardError, match="deployment_sampler"):
            c.create_sampling_client("base", model_path="step-0", deployment_sampler=ext_sampler)
        with pytest.raises(FreeTierGuardError, match="deployment_sampler"):
            await c.create_sampling_client_async(model_path="step-0", deployment_sampler=ext_sampler)
        with pytest.raises(FreeTierGuardError, match="deployment_sampler"):
            c._create_sampling_client(model_path="step-0", deployment_sampler=ext_sampler)
        active.clear()
        for path in (None, "", " ", "expired", "step-0"):
            with pytest.raises(FreeTierGuardError):
                c.create_sampling_client("base", path)
            with pytest.raises(FreeTierGuardError):
                await c.create_sampling_client_async(model_path=path)
            with pytest.raises(FreeTierGuardError):
                c._create_sampling_client(model_path=path)
            with pytest.raises(FreeTierGuardError):
                c.create_deployment_sampler(path)
    assert c.create_sampling_client("base") is None
    assert c.create_deployment_sampler_for_model("m", "u") == ("m", "u")
    assert c.create_inference_deployment_sampler("m", "u") == ("m", "u")


def http_error(code):
    response = httpx.Response(code, request=httpx.Request("POST", ex.LOCAL_URL))
    return httpx.HTTPStatusError("failure", request=response.request, response=response)


@pytest.mark.parametrize("code", [401, 402, 403, 412])
async def test_fatal(code):
    sample = AsyncMock(side_effect=[http_error(code), "paid"])
    with pytest.raises(FreeTierGuardError, match=str(code)):
        await with_backoff(sample, sleep=AsyncMock())
    assert sample.await_count == 1


async def test_pause():
    sleep = AsyncMock()
    failures = [http_error(429), http_error(503), httpx.ReadTimeout("timeout"), ConnectionError()]
    with pytest.raises(InfrastructurePause):
        await with_backoff(AsyncMock(side_effect=failures), sleep=sleep)
    assert [c.args[0] for c in sleep.await_args_list] == [1, 2, 4]
    assert await with_backoff(AsyncMock(side_effect=[http_error(500), "ok"]), sleep=sleep) == "ok"


def test_key():
    args = ("a", "bc", "content", "story", "model", "prompt", "schema")
    key = ex.dedup_key(*args, {"a": 1, "b": 2})
    assert key == ex.dedup_key(*args, {"b": 2, "a": 1})
    assert key != ex.dedup_key("ab", "c", *args[2:], {"a": 1, "b": 2})
    assert key != ex.dedup_key(*args, {"a": 2, "b": 1})


@pytest.mark.parametrize("status", ["accepted", "rejected"])
async def test_resume_after_kill(tmp_path, status):
    answers = iter(["bad", 402, json.dumps(raw()["beats"]) if status == "accepted" else "bad"])

    def sample(request):
        assert str(request.url) == ex.LOCAL_URL + "/chat/completions"
        answer = next(answers)
        return (httpx.Response(answer) if isinstance(answer, int) else
                httpx.Response(200, json={"choices": [{"message": {"content": answer}}]}))

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client)
        with ex.shard_logs(tmp_path) as records:
            with pytest.raises(BlockingIOError), ex.shard_logs(tmp_path):
                pass
            with pytest.raises(FreeTierGuardError):
                await ex.extract_story(tmp_path, records, STORY, backend)
        with ex.shard_logs(tmp_path) as records:
            assert await ex.extract_story(tmp_path, records, STORY, backend) == status
        for name in ["accepted", "rejected", "audit"]:
            with (tmp_path / f"{name}.jsonl").open("ab") as f:
                f.write(b'{"torn":')
        with ex.shard_logs(tmp_path) as records:
            assert await ex.extract_story(tmp_path, records, STORY, backend) == status
        [(number, result)] = read_records(tmp_path / f"{status}.jsonl")
        assert number == 1 and result["attempt"] == 2


def test_g3():
    arc = validate_trajectory(raw(), TEXT).trajectory
    assert ex.evaluate_g3_overlap(arc, arc)["passed"]
    row = raw()
    for beat in row["beats"]:
        beat["dramatic_state"]["tension"] = 6 - beat["dramatic_state"]["tension"]
    row["beats"][0]["evidence_spans"] = [[200, 210]]
    metrics = ex.evaluate_g3_overlap(arc, validate_trajectory(row, TEXT).trajectory)
    assert metrics["alignment_f1"] == 0.8
    assert metrics["tension_spearman"] == pytest.approx(-1)
    assert not metrics["passed"]


def test_doubao():
    row = dict(novel_info=["<主要情节>月</主要情节>"], novel_score=[
        "<主要人物及其对白>雪</主要人物及其对白><评分结果>好</评分结果>"])
    assert ex.parse_webnovelbench_doubao_candidates(row) == dict(
        coverage_scope="chapter_window", extractor_provenance="webnovelbench_doubao_candidate",
        主要情节=[["月"]], 主要人物及其对白=[["雪"]], 评分结果=[["好"]])
    with pytest.raises(ValueError):
        ex.parse_webnovelbench_doubao_candidates(row, build_track="v5-open")


def test_pilot_and_g1(monkeypatch, tmp_path):
    def reader(path):
        for i in range(40):
            yield dict(record=i, title=f"{path.name}-{i}", plot=TEXT, script=TEXT, chapters=[TEXT],
                       text=" あらすじ \n" + TEXT + "\n== 줄거리 ==\n" + TEXT)

    for source, (path, _, fidelity) in ex.SOURCES.items():
        monkeypatch.setitem(ex.SOURCES, source, (path, reader, fidelity))
    pilot = ex.build_shard_000(tmp_path)
    assert pilot == ex.build_shard_000(tmp_path)
    assert len({s.franchise_component_id for s in pilot}) == 200
    assert Counter(s.split for s in pilot) == {"pilot-dev": 120, "pilot-eval": 80}
    assert Counter(s.source_id for s in pilot if s.g3_overlap) == dict.fromkeys(ex.SOURCES, 8)
    statuses = {s.story_id: "accepted" for s in pilot}
    statuses[pilot[-1].story_id] = "rejected"
    assert ex.g1_report(pilot, statuses)["release_shards"]
    statuses[pilot[-2].story_id] = "rejected"
    report = ex.g1_report(pilot, statuses)
    assert not report["release_shards"] and report["failed_sources"] == ["namuwiki"]


async def test_hosted_preflight_and_lifecycle(monkeypatch):
    monkeypatch.setenv("FIREWORKS_API_KEY", "unit")
    monkeypatch.setenv("CF_WORKERS_AI_ACCOUNT_ID", "abc")
    monkeypatch.setenv("CF_WORKERS_AI_API_TOKEN", "cf")
    active = {"step-0"}
    allowed = replace(STORY, lineage=STORY.lineage.model_copy(
        update={"permitted_uses": frozenset({"external_hosted_processing"})}))
    requests = []

    def sample(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        with pytest.raises(FreeTierGuardError):
            ex.Backend(client, base_url="http://example.org")
        with pytest.raises(FreeTierGuardError):
            ex.Backend(client, "fireworks_free", base_url="https://api.fireworks.ai/inference/v1",
                       model_path="step-0", verify_active_run=active.__contains__)
        cf = ex.Backend(client, "cf_workers_ai")
        fw = ex.Backend(client, "fireworks_free", base_url="https://run.fireworks.ai/v1",
                        model_path="step-0", verify_active_run=active.__contains__)
        for backend in (cf, fw, ex.Backend(client, "tinker_free")):
            with pytest.raises(FreeTierGuardError):
                await backend.sample(STORY, [])
        assert not requests
        assert await cf.sample(allowed, []) == "ok"
        assert requests[-1].headers["Authorization"] == "Bearer cf"
        assert await fw.sample(allowed, []) == "ok"
        assert json.loads(requests[-1].content)["model"] == "step-0"
        active.clear()
        with pytest.raises(FreeTierGuardError):
            await fw.sample(allowed, [])
        assert len(requests) == 2


async def test_release_bound_to_model(tmp_path):
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda request: None)) as client:
        backend = ex.Backend(client)
        with pytest.raises(ValueError, match="Invalid pilot list"):
            await ex.run_canary(tmp_path, [], backend)
        report = await ex.run_canary(tmp_path, [], None)
        assert not report["release_shards"]
        with pytest.raises(ValueError, match="G1"):
            await ex.run_shard(tmp_path, 1, [], backend)
        report.update(release_shards=True, **backend.identity())
        (tmp_path / "shard_000_gate_report.json").write_text(json.dumps(report))
        await ex.run_shard(tmp_path, 1, [], backend)
        with pytest.raises(ValueError, match="G1"):
            await ex.run_shard(tmp_path, 2, [], ex.Backend(client, model="changed"))


async def test_pilot_validation_enforced_before_sampling_and_release(monkeypatch, tmp_path):
    def reader(path):
        for i in range(40):
            yield dict(record=i, title=f"{path.name}-{i}", plot=TEXT, script=TEXT, chapters=[TEXT],
                       text=" あらすじ \n" + TEXT + "\n== 줄거리 ==\n" + TEXT)

    for source, (path, _, fidelity) in ex.SOURCES.items():
        monkeypatch.setitem(ex.SOURCES, source, (path, reader, fidelity))
    valid_pilot = ex.build_shard_000(tmp_path)
    all_accepted = {s.story_id: "accepted" for s in valid_pilot}
    assert ex.g1_report(valid_pilot, all_accepted)["release_shards"]

    # Duplicate franchise across pilot-dev and pilot-eval
    dup_franchise = list(valid_pilot)
    dup_franchise[24] = replace(dup_franchise[24], franchise_component_id=dup_franchise[0].franchise_component_id)
    rep = ex.g1_report(dup_franchise, all_accepted)
    assert not rep["release_shards"] and rep["pilot_errors"]

    # Wrong g3_overlap count for a source
    bad_g3 = list(valid_pilot)
    bad_g3[39] = replace(bad_g3[39], g3_overlap=False)
    rep_g3 = ex.g1_report(bad_g3, all_accepted)
    assert not rep_g3["release_shards"] and rep_g3["pilot_errors"]

    # run_canary refuses to sample malformed pilot before making any HTTP call
    called = False

    def fail_if_called(request):
        nonlocal called
        called = True
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        with pytest.raises(ValueError, match="Invalid pilot list"):
            await ex.run_canary(tmp_path / "out", dup_franchise, ex.Backend(client))
    assert not called


async def test_local_openai_json_schema_and_2slot_concurrency(tmp_path):
    import asyncio

    seen_payloads = []
    in_flight = 0
    max_in_flight = 0

    async def sample(request):
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        try:
            seen_payloads.append(json.loads(request.content))
            await asyncio.sleep(0.02)
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": json.dumps({"beats": raw()["beats"]})}}]},
            )
        finally:
            in_flight -= 1

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client, "local_openai")
        rf = backend.decoding["response_format"]
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["strict"] is True
        assert rf["json_schema"]["schema"] == ex.BEATS_WRAPPER_SCHEMA
        assert rf["json_schema"]["schema"]["type"] == "object"
        assert rf["json_schema"]["schema"]["additionalProperties"] is False
        assert "beats_per_1k_words" not in rf["json_schema"]["schema"]["$defs"]["PacingProfile"]["properties"]

        report = dict(release_shards=True, **backend.identity())
        (tmp_path / "shard_000_gate_report.json").write_text(json.dumps(report))
        stories = [replace(STORY, story_id=f"s{i}", franchise_component_id=f"f{i}") for i in range(4)]
        await ex.run_shard(tmp_path, 1, stories, backend, concurrency=2)
        assert max_in_flight == 2
        assert len(seen_payloads) == 4
        assert all(p["response_format"]["type"] == "json_schema" for p in seen_payloads)
        accepted = list(read_records(tmp_path / "shard_001" / "accepted.jsonl"))
        assert len(accepted) == 4


async def test_concurrent_duplicate_stories_in_shard_and_frozen_identity_resume(tmp_path):
    import asyncio

    calls = 0

    async def sample(request):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.02)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"beats": raw()["beats"]})}}]},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client, "local_openai")
        report = dict(release_shards=True, **backend.identity())
        (tmp_path / "shard_000_gate_report.json").write_text(json.dumps(report))

        # #6: Two identical stories in a shard under concurrency=2 produce ONE call & ONE accepted record
        dup_story = replace(STORY, story_id="dup_s0", franchise_component_id="dup_f0", split="pilot-dev")
        await ex.run_shard(tmp_path, 1, [dup_story, dup_story], backend, concurrency=2)
        assert calls == 1
        accepted = list(read_records(tmp_path / "shard_001" / "accepted.jsonl"))
        assert len(accepted) == 1

        # #4: Resuming with same story_id but conflicting franchise_component_id or split is rejected
        for changed in (
            replace(dup_story, franchise_component_id="other_franchise"),
            replace(dup_story, split="pilot-eval"),
        ):
            with pytest.raises(ValueError, match="Frozen identity conflict"):
                await ex.run_shard(tmp_path, 1, [changed], backend, concurrency=2)

        # #4: Existing pilot.json mismatch is rejected rather than silently overwritten
        pilot_dir = tmp_path / "canary_test"
        await ex.run_canary(pilot_dir, [dup_story], None)
        with pytest.raises(ValueError, match="pilot.json"):
            await ex.run_canary(pilot_dir, [replace(dup_story, split="pilot-eval")], None)


def test_manifest_excludes_formal_splits(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def reader(path):
        for i in range(44):
            yield dict(record=i, title=str(i), plot=TEXT)

    monkeypatch.setattr(ex, "SOURCES", {"wikiplots": ("en/wikiplots", reader, "plot_summary")})
    rows = [
        dict(source_record_id=ex.graph.source_record_id("en/wikiplots", row),
             franchise_component_id=str(max(3, i)),
             split=["test", "audit-dev", None][i] if i < 3 else "train")
        for i, row in enumerate(reader(None))
    ]
    rows[4]["franchise_component_id"] = "3"
    manifest = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), manifest)
    pilot = ex.build_shard_000(tmp_path, manifest)
    assert len(set(s.franchise_component_id for s in pilot)) == 40
    assert all(int(s.story_id.split(":")[-1]) not in {0, 1, 2, 4} for s in pilot)


async def test_upgrade_resume_rejects_incompatible_legacy_shard_key(tmp_path):
    """Resuming a shard written under an older dedup_key scheme must fail closed before sampling."""
    story = ex.Story(
        "wikiplots", "s-legacy", "f-legacy", TEXT, ex.DATASET_LINEAGE_REGISTRY["en/wikiplots"], "pilot-dev", False
    )
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"beats": _beats()})}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        backend = ex.Backend(client, "local_openai")
        shard_dir = tmp_path / "shard_001"
        shard_dir.mkdir(parents=True)
        # Simulate a legacy accepted record for the same story_id/franchise/split with an older key hash.
        legacy_row = {
            "key": "0" * 64,
            "story_id": story.story_id,
            "franchise_component_id": story.franchise_component_id,
            "split": story.split,
            "attempt": 1,
            "error": None,
        }
        (shard_dir / "accepted.jsonl").write_text(json.dumps(legacy_row) + "\n")
        (tmp_path / "shard_000_gate_report.json").write_text(
            json.dumps({"release_shards": True, **backend.identity()})
        )
        with pytest.raises(ValueError, match="Incompatible shard key schema"):
            await ex.run_shard(tmp_path, 1, [story], backend, concurrency=2)
        assert calls == 0
        assert len((shard_dir / "accepted.jsonl").read_text().splitlines()) == 1

    assert ex.BEATS_WRAPPER_SCHEMA["properties"]["beats"]["minItems"] == 3
    assert ex.BEATS_WRAPPER_SCHEMA["properties"]["beats"]["maxItems"] == 24


def test_prompt_contains_beat_id_and_span_constraints():
    assert "foreshadow_setups on beat b{k} lists ONLY strictly earlier setup beat_ids (t_page < k)" in ex.PROMPT
    assert "causal_parents on beat b{k} lists ONLY existing earlier beat_ids in beats" in ex.PROMPT
    assert "0 <= start < end <= input_length" in ex.PROMPT
    assert ex.PROMPT_VERSION == ex.sha256(ex.PROMPT)


async def test_retry_hint_and_attempt2_prompt(tmp_path):
    assert "t_page < k" in ex._retry_hint("Setup must precede payoff")
    assert "b00..b{k-1}" in ex._retry_hint("Unknown beat reference")
    assert "0 <= start < end <= input_length" in ex._retry_hint("Missing or invalid evidence span")
    assert ex._retry_hint("Causal cycle") == "Causal cycle"

    bad = raw()
    bad["beats"][1]["foreshadow_setups"] = ["b02"]
    good = raw()
    seen_systems: list[str] = []
    answers = iter([json.dumps({"beats": bad["beats"]}), json.dumps({"beats": good["beats"]})])

    def sample(request):
        payload = json.loads(request.content)
        seen_systems.append(payload["messages"][0]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": next(answers)}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client, "local_openai")
        with ex.shard_logs(tmp_path) as records:
            status = await ex.extract_story(tmp_path, records, STORY, backend)
    assert status == "accepted"
    assert len(seen_systems) == 2
    assert "Correct the previous error:" not in seen_systems[0]
    assert ex._retry_hint("Setup must precede payoff") in seen_systems[1]


def test_build_bulk_shard_disjoint_and_manifest_splits(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wiki_reader(_path):
        for i in range(60):
            yield dict(record=i, title=f"w-{i}", plot=TEXT)

    def movie_reader(_path):
        for i in range(60):
            yield dict(record=i, title=f"m-{i}", script=TEXT)

    monkeypatch.setattr(
        ex,
        "SOURCES",
        {
            "wikiplots": ("en/wikiplots", wiki_reader, "plot_summary"),
            "moviesum": ("en/moviesum", movie_reader, "screenplay_script"),
        },
    )

    rows = []
    for i, row in enumerate(wiki_reader(None)):
        split = "test" if i == 0 else "audit-dev" if i == 1 else ("loop-dev" if i % 3 == 0 else "train")
        comp = "shared_franchise" if i == 45 else f"w_comp_{i}"
        rows.append(dict(source_record_id=ex.graph.source_record_id("en/wikiplots", row),
                         franchise_component_id=comp, split=split))
    for i, row in enumerate(movie_reader(None)):
        split = "test" if i == 0 else "audit-dev" if i == 1 else ("loop-dev" if i % 4 == 0 else "train")
        comp = "shared_franchise" if i == 45 else f"m_comp_{i}"
        rows.append(dict(source_record_id=ex.graph.source_record_id("en/moviesum", row),
                         franchise_component_id=comp, split=split))

    manifest = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), manifest)

    with pytest.raises(ValueError, match=">= 1"):
        ex.build_bulk_shard(0, tmp_path, manifest)
    with pytest.raises(ValueError, match="manifest"):
        ex.build_bulk_shard(1, tmp_path, None)

    pilot = ex.build_shard_000(tmp_path, manifest)
    shard1 = ex.build_bulk_shard(1, tmp_path, manifest, per_source=5)
    shard2 = ex.build_bulk_shard(2, tmp_path, manifest, per_source=5)
    assert shard1 == ex.build_bulk_shard(1, tmp_path, manifest, per_source=5)
    assert len(shard1) == 10 and len(shard2) == 10

    pilot_comps = {s.franchise_component_id for s in pilot}
    s1_comps = {s.franchise_component_id for s in shard1}
    s2_comps = {s.franchise_component_id for s in shard2}
    assert len(s1_comps) == 10 and len(s2_comps) == 10
    assert pilot_comps.isdisjoint(s1_comps)
    assert pilot_comps.isdisjoint(s2_comps)
    assert s1_comps.isdisjoint(s2_comps)

    split_by_record = {r["source_record_id"]: r["split"] for r in rows}
    for s in shard1 + shard2:
        assert s.split in {"train", "loop-dev"}
        assert s.split == split_by_record[s.story_id]
        assert s.g3_overlap is False

    # Cross-source shared franchise appears at most once across all bulk shards
    all_bulk = (
        ex.build_bulk_shard(1, tmp_path, manifest, per_source=20)
        + ex.build_bulk_shard(2, tmp_path, manifest, per_source=20)
    )
    assert sum(s.franchise_component_id == "shared_franchise" for s in all_bulk) == 1

    # Explicit exclude_components skips additional franchises
    extra_excluded = {shard1[0].franchise_component_id}
    shard1_excl = ex.build_bulk_shard(1, tmp_path, manifest, per_source=5, exclude_components=extra_excluded)
    assert shard1[0].franchise_component_id not in {s.franchise_component_id for s in shard1_excl}


async def test_extract_jsonl_file_local_resume_and_fail_closed(tmp_path, monkeypatch):
    jsonl_path = tmp_path / "human_vs_ai.jsonl"
    jsonl_rows = [
        {"story_id": "human_01", "text": TEXT, "source_id": "human_eval", "prose_fidelity": "original_prose"},
        {"story_id": "ai_01", "text": TEXT, "source_id": "ai_eval", "prose_fidelity": "original_prose"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in jsonl_rows) + "\n", encoding="utf-8")

    calls = 0

    def sample(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"beats": raw()["beats"]})}}]},
        )

    out_dir = tmp_path / "jsonl_out"
    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        local_backend = ex.Backend(client, "local_openai")
        summary = await ex.extract_jsonl_file(jsonl_path, out_dir, local_backend, concurrency=2)
        assert summary == {"total": 2, "accepted": 2, "rejected": 0}
        assert calls == 2

        accepted = [rec for _, rec in read_records(out_dir / "accepted.jsonl")]
        assert len(accepted) == 2
        assert {r["story_id"] for r in accepted} == {"human_01", "ai_01"}
        assert all(r["prose_fidelity"] == "original_prose" for r in accepted)
        assert all(r["trajectory"]["beats"][0]["pacing_profile"]["prose_density"] is not None for r in accepted)

        # Resuming skips already-accepted stories with zero additional LLM calls
        summary_resume = await ex.extract_jsonl_file(jsonl_path, out_dir, local_backend, concurrency=2)
        assert summary_resume == {"total": 2, "accepted": 2, "rejected": 0}
        assert calls == 2

        # Non-local backends fail closed via guard_transfer with zero HTTP calls
        monkeypatch.setenv("CF_WORKERS_AI_ACCOUNT_ID", "abc")
        monkeypatch.setenv("CF_WORKERS_AI_API_TOKEN", "cf")
        for remote in (ex.Backend(client, "cf_workers_ai"), ex.Backend(client, "tinker_free")):
            with pytest.raises(FreeTierGuardError, match="external_hosted_processing"):
                await ex.extract_jsonl_file(jsonl_path, tmp_path / f"remote_{remote.name}", remote, concurrency=1)
        assert calls == 2


async def test_cli_bulk_shard_and_input_jsonl_routing(tmp_path, monkeypatch, capsys):
    import pyarrow as pa
    import pyarrow.parquet as pq

    jsonl_path = tmp_path / "stories.jsonl"
    jsonl_path.write_text(
        json.dumps({"story_id": "s1", "text": TEXT, "source_id": "custom_src", "prose_fidelity": "original_prose"})
        + "\n",
        encoding="utf-8",
    )
    await ex.main(["--out", str(tmp_path / "j_out"), "--input-jsonl", str(jsonl_path)])
    out_data = json.loads(capsys.readouterr().out)
    assert out_data["stories"] == 1 and out_data["ran"] is False

    def reader(_path):
        for i in range(50):
            yield dict(record=i, title=f"t-{i}", plot=TEXT)

    monkeypatch.setattr(ex, "SOURCES", {"wikiplots": ("en/wikiplots", reader, "plot_summary")})
    rows = [
        dict(source_record_id=ex.graph.source_record_id("en/wikiplots", row),
             franchise_component_id=f"c-{i}", split="train")
        for i, row in enumerate(reader(None))
    ]
    manifest = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), manifest)

    await ex.main([
        "--out", str(tmp_path / "b_out"),
        "--data-root", str(tmp_path),
        "--manifest", str(manifest),
        "--shard-num", "1",
        "--per-source", "5",
    ])
    bulk_data = json.loads(capsys.readouterr().out)
    assert bulk_data == {"shard": "shard_001", "stories": 5, "ran": False}


async def test_jsonl_lineage_never_downgraded_and_quarantine_fails_upfront(tmp_path):
    from writing_assistant.phase2.lineage import LineageViolationError

    # Stricter declared tier (B_noncommercial) is NOT downgraded by wikiplots (A_sharealike),
    # and stricter registry tier (moviesum = B_noncommercial) is NOT downgraded by declared A_permissive.
    ok_jsonl = tmp_path / "strictest.jsonl"
    ok_jsonl.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"story_id": "s1", "text": TEXT, "source_id": "wikiplots", "license_tier": "B_noncommercial"},
                {"story_id": "s2", "text": TEXT, "source_id": "moviesum", "license_tier": "A_permissive"},
            )
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = ex._load_jsonl_stories(ok_jsonl)
    assert [s.lineage.license_tier for s in loaded] == ["B_noncommercial", "B_noncommercial"]

    # Quarantined / prohibited rows fail upfront BEFORE any HTTP calls.
    calls = 0

    def fail_if_called(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    bad_rows = [
        {"story_id": "q1", "text": TEXT, "source_id": "wikiplots", "license_tier": "C_quarantine"},
        {"story_id": "q2", "text": TEXT, "source_id": "ja/pixiv-dic-202506", "license_tier": "A_permissive"},
        {"story_id": "q3", "text": TEXT, "source_id": "pixiv-dic-202506"},
        {"story_id": "q4", "text": TEXT, "source_id": "en/tvtropes-2023", "license_tier": "A_sharealike"},
        {"story_id": "q5", "text": TEXT, "source_id": "custom_src", "license_tier": "C_quarantine"},
    ]
    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        backend = ex.Backend(client, "local_openai")
        for i, row in enumerate(bad_rows):
            bad_path = tmp_path / f"bad_{i}.jsonl"
            bad_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with pytest.raises(LineageViolationError):
                await ex.extract_jsonl_file(bad_path, tmp_path / f"out_{i}", backend)
    assert calls == 0


async def test_conflicting_story_id_content_fails_preflight(tmp_path):
    calls = 0

    def fail_if_called(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    story_a = replace(STORY, story_id="conflict_id", franchise_component_id="f1", split="train", text=TEXT)
    story_b = replace(STORY, story_id="conflict_id", franchise_component_id="f1", split="train", text=TEXT + " Extra.")

    async with httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)) as client:
        backend = ex.Backend(client, "local_openai")
        (tmp_path / "shard_000_gate_report.json").write_text(
            json.dumps({"release_shards": True, **backend.identity()})
        )
        with pytest.raises(ValueError, match="Conflicting content/key"):
            await ex.run_shard(tmp_path, 1, [story_a, story_b], backend, concurrency=2)
    assert calls == 0


async def test_shard_plan_mismatch_and_excluded_from_clean_eval(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wiki_reader(_path):
        for i in range(55):
            yield dict(record=i, title=f"w-{i}", plot=TEXT)

    monkeypatch.setattr(ex, "SOURCES", {"wikiplots": ("en/wikiplots", wiki_reader, "plot_summary")})
    rows = []
    for i, row in enumerate(wiki_reader(None)):
        # Mark first 5 rows as excluded_from_clean_eval=True:
        # i in {0, 1} are loop-dev (must be excluded everywhere),
        # i in {2, 3, 4} are train (must be excluded from shard_000/pilot-eval, allowed in bulk train).
        rows.append(
            dict(
                source_record_id=ex.graph.source_record_id("en/wikiplots", row),
                franchise_component_id=f"comp_{i}",
                split="loop-dev" if i in {0, 1, 50, 51} else "train",
                excluded_from_clean_eval=i < 5,
            )
        )
    manifest = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(rows), manifest)

    pilot = ex.build_shard_000(tmp_path, manifest)
    pilot_comps = {s.franchise_component_id for s in pilot}
    assert pilot_comps.isdisjoint({f"comp_{i}" for i in range(5)})

    bulk = ex.build_bulk_shard(1, tmp_path, manifest, per_source=20)
    bulk_comps = {s.franchise_component_id for s in bulk}
    assert "comp_0" not in bulk_comps and "comp_1" not in bulk_comps
    assert {"comp_2", "comp_3", "comp_4"}.issubset(bulk_comps)

    # shard_plan.json freezes manifest_sha256, per_source, and sources across shards
    calls = 0

    def sample(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"beats": raw()["beats"]})}}]})

    out_dir = tmp_path / "run_out"
    out_dir.mkdir()
    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client, "local_openai")
        (out_dir / "shard_000_gate_report.json").write_text(
            json.dumps({"release_shards": True, **backend.identity()})
        )
        await ex.run_shard(out_dir, 1, bulk[:2], backend, manifest=manifest, per_source=10)
        assert calls == 2
        plan = json.loads((out_dir / "shard_plan.json").read_text())
        assert plan["per_source"] == 10
        assert plan["sources"] == ["wikiplots"]
        assert isinstance(plan["manifest_sha256"], str) and len(plan["manifest_sha256"]) == 64

        with pytest.raises(ValueError, match="Bulk shard plan mismatch"):
            await ex.run_shard(out_dir, 2, bulk[2:4], backend, manifest=manifest, per_source=5)
        assert calls == 2
        assert not (out_dir / "shard_002").exists()


async def test_c2_jsonl_license_tier_conflict_fails_preflight_and_resume(tmp_path):
    calls = 0

    def sample(_request):
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": json.dumps({"beats": raw()["beats"]})}}]},
        )

    # 1. Duplicate JSONL rows with same story_id but conflicting effective license_tier
    # (wikiplots: A_permissive -> A_sharealike vs B_noncommercial -> B_noncommercial)
    dup_jsonl = tmp_path / "dup_tier_conflict.jsonl"
    dup_jsonl.write_text(
        "\n".join(
            json.dumps(row)
            for row in (
                {"story_id": "wp_same", "text": TEXT, "source_id": "wikiplots", "license_tier": "A_permissive"},
                {"story_id": "wp_same", "text": TEXT, "source_id": "wikiplots", "license_tier": "B_noncommercial"},
            )
        )
        + "\n",
        encoding="utf-8",
    )

    async with httpx.AsyncClient(transport=httpx.MockTransport(sample)) as client:
        backend = ex.Backend(client, "local_openai")
        with pytest.raises(ValueError, match="Conflicting frozen identity"):
            await ex.extract_jsonl_file(dup_jsonl, tmp_path / "out_dup", backend, concurrency=2)
        assert calls == 0

        # 2. Resume conflict: extract A_permissive (effective A_sharealike) first,
        # then resume same output dir with B_noncommercial -> rejected in preflight with 0 extra calls.
        first_jsonl = tmp_path / "first.jsonl"
        first_jsonl.write_text(
            json.dumps(
                {"story_id": "wp_resume", "text": TEXT, "source_id": "wikiplots", "license_tier": "A_permissive"}
            )
            + "\n",
            encoding="utf-8",
        )
        second_jsonl = tmp_path / "second.jsonl"
        second_jsonl.write_text(
            json.dumps(
                {"story_id": "wp_resume", "text": TEXT, "source_id": "wikiplots", "license_tier": "B_noncommercial"}
            )
            + "\n",
            encoding="utf-8",
        )
        resume_dir = tmp_path / "out_resume"
        summary = await ex.extract_jsonl_file(first_jsonl, resume_dir, backend, concurrency=1)
        assert summary == {"total": 1, "accepted": 1, "rejected": 0}
        assert calls == 1

        with pytest.raises(ValueError, match="Frozen identity conflict on resume"):
            await ex.extract_jsonl_file(second_jsonl, resume_dir, backend, concurrency=1)
        assert calls == 1


async def test_m8_candidate_only_fallback_restricted_to_namuwiki_and_labeled(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    def wiki_reader(_path):
        for i in range(45):
            yield dict(record=i, title=f"w-{i}", plot=TEXT)

    def namu_reader(_path):
        for i in range(45):
            yield dict(record=i, title=f"n-{i}", text="== 줄거리 ==\n" + TEXT)

    # 1. Non-namuwiki source with ONLY excluded train rows MUST raise ValueError
    # rather than leaking excluded rows into pilot-eval.
    monkeypatch.setattr(
        ex,
        "SOURCES",
        {"wikiplots": ("en/wikiplots", wiki_reader, "plot_summary")},
    )
    wiki_only_excluded = [
        dict(
            source_record_id=ex.graph.source_record_id("en/wikiplots", row),
            franchise_component_id=f"w_comp_{i}",
            split="train",
            excluded_from_clean_eval=True,
        )
        for i, row in enumerate(wiki_reader(None))
    ]
    manifest_wiki = tmp_path / "manifest_wiki_excl.parquet"
    pq.write_table(pa.Table.from_pylist(wiki_only_excluded), manifest_wiki)
    with pytest.raises(ValueError, match="wikiplots: only 0 eligible pilot franchises"):
        ex.build_shard_000(tmp_path, manifest_wiki)

    # 2. namuwiki is explicitly allowed candidate-only fallback and labeled clean_eval=False
    # in both g1_report() and pilot.json receipt, while clean sources are labeled clean_eval=True.
    monkeypatch.setattr(
        ex,
        "SOURCES",
        {
            "wikiplots": ("en/wikiplots", wiki_reader, "plot_summary"),
            "namuwiki": ("ko/namuwiki-20210301", namu_reader, "plot_summary"),
        },
    )
    mixed_rows = [
        dict(
            source_record_id=ex.graph.source_record_id("en/wikiplots", row),
            franchise_component_id=f"w_comp_{i}",
            split="train",
            excluded_from_clean_eval=False,
        )
        for i, row in enumerate(wiki_reader(None))
    ] + [
        dict(
            source_record_id=ex.graph.source_record_id("ko/namuwiki-20210301", row),
            franchise_component_id=f"n_comp_{i}",
            split="train",
            excluded_from_clean_eval=True,
        )
        for i, row in enumerate(namu_reader(None))
    ]
    manifest_mixed = tmp_path / "manifest_mixed.parquet"
    pq.write_table(pa.Table.from_pylist(mixed_rows), manifest_mixed)

    pilot = ex.build_shard_000(tmp_path, manifest_mixed)
    assert len(pilot) == 80
    assert all(not s.excluded_from_clean_eval for s in pilot if s.source_id == "wikiplots")
    assert all(s.excluded_from_clean_eval for s in pilot if s.source_id == "namuwiki")

    report = await ex.run_canary(tmp_path / "canary_out", pilot, None)
    assert report["per_source"]["wikiplots"]["clean_eval"] is True
    assert report["per_source"]["namuwiki"]["clean_eval"] is False

    pilot_receipt = json.loads((tmp_path / "canary_out" / "shard_000" / "pilot.json").read_text())
    assert pilot_receipt["per_source"]["wikiplots"]["clean_eval"] is True
    assert pilot_receipt["per_source"]["namuwiki"]["clean_eval"] is False
    namu_receipts = [r for r in pilot_receipt["stories"] if r["source_id"] == "namuwiki"]
    assert len(namu_receipts) == 40
    assert all(r["clean_eval"] is False and r["excluded_from_clean_eval"] is True for r in namu_receipts)
