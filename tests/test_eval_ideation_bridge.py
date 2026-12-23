"""Offline tests for 4-form prior ablation (`priors.py`) and Goal 3 Stage A bridge (`bridge.py`)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest

from writing_assistant.evals.ideation.__main__ import _build_parser
from writing_assistant.evals.ideation.benchmarks import load_phase1_prompts
from writing_assistant.evals.ideation.bridge import (
    DEFAULT_CRAFT_JUDGE_TEMPERATURE,
    STAGE_A_ARMS,
    PairwiseCraftJudgeClient,
    build_bridge_writer_messages,
    build_direct_writer_messages,
    run_stage_a_bridge,
)
from writing_assistant.evals.ideation.client import IdeationLLMClient, MockIdeationClient
from writing_assistant.evals.ideation.priors import (
    PRIOR_FORMS,
    PriorSeed,
    build_prior_premise_messages,
    draw_decoy_prior,
    load_eval_priors,
    render_prior_form,
    run_prior_ablation,
)
from writing_assistant.evals.ideation.report import (
    write_prior_ablation_report,
    write_stage_a_report,
)

_WORD_LIMIT_RE = re.compile(
    r"\b(?:under|at most|no more than|maximum|max|limit(?:ed)? to|within)\s+\d+\s+words?\b"
    r"|\b\d+\s*[-–]\s*\d+\s+words?\b",
    re.IGNORECASE,
)


def _write_tiny_prior_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    registry_path = tmp_path / "terms.jsonl"
    tvtropes_path = tmp_path / "tvtropes.json"

    rows = [
        {
            "term_id": "tvtropes/tvtropes_index_edges:p001",
            "source": "tvtropes/tvtropes_index_edges",
            "path": ["Plots", "Against the Setting Sun"],
            "term": "Against the Setting Sun",
            "gloss": "",
            "licence": "CC BY-NC-SA 3.0 (TV Tropes)",
            "purpose": {"eval": True, "train": False},
        },
        {
            "term_id": "tvtropes/tvtropes_index_edges:p002",
            "source": "tvtropes/tvtropes_index_edges",
            "path": ["Plots", '"Getting Ready for Bed" Plot'],
            "term": '"Getting Ready for Bed" Plot',
            "gloss": "",
            "licence": "CC BY-NC-SA 3.0 (TV Tropes)",
            "purpose": {"eval": True, "train": False},
        },
        {
            "term_id": "editorial/social_friction:sf001",
            "source": "editorial/social_friction",
            "path": ["Social", "Debt of Hospitality"],
            "term": "Debt of Hospitality",
            "gloss": "Accepting shelter obligates a guest to defend a host whose goals they distrust.",
            "licence": "CC0 1.0",
            "purpose": {"eval": True, "train": True},
        },
        {
            "term_id": "scholarly/thompson:K100",
            "source": "scholarly/thompson",
            "path": ["Deceptions", "False Bargain"],
            "term": "False Bargain",
            "gloss": "",
            "licence": "CC BY 4.0",
            "purpose": {"eval": True, "train": True},
        },
        {
            "term_id": "editorial/social_friction:sf002",
            "source": "editorial/social_friction",
            "path": ["Social", "Audited Alibi"],
            "term": "Audited Alibi",
            "gloss": "A minor clerk notices a ledger timestamp that breaks a respected witness's story.",
            "licence": "CC0 1.0",
            "purpose": {"eval": True, "train": True},
        },
        {
            "term_id": "editorial/social_friction:sf003",
            "source": "editorial/social_friction",
            "path": ["Social", "Shared Liability"],
            "term": "Shared Liability",
            "gloss": "Two rivals are legally bound to cover each other's defaults until the cargo clears.",
            "licence": "CC0 1.0",
            "purpose": {"eval": True, "train": True},
        },
        {
            "term_id": "train_only:blocked001",
            "source": "editorial/social_friction",
            "path": ["Blocked", "Train Only"],
            "term": "Train Only Secret",
            "gloss": "Should never load when filtering purpose.eval == True.",
            "licence": "CC0 1.0",
            "purpose": {"eval": False, "train": True},
        },
        {
            "term_id": "no_purpose:blocked002",
            "source": "editorial/social_friction",
            "path": ["Blocked", "Missing Purpose"],
            "term": "Missing Purpose Term",
            "gloss": "Also excluded.",
            "licence": "CC0 1.0",
        },
    ]
    for value in (1, "true"):
        rows.append({**rows[0], "term_id": str(value), "purpose": {"eval": value}})
    registry_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )

    tvtropes_payload = {
        "descriptions": {
            "Main/AgainstTheSettingSun": "A final confrontation staged at dusk so dwindling daylight forces a decisive move.",
            "Main/GettingReadyForBedPlot": "A quiet evening routine derailed by small domestic interruptions that expose hidden tension.",
            "Main/UnmatchedTrope": "Unused in registry.",
        }
    }
    tvtropes_path.write_text(json.dumps(tvtropes_payload), encoding="utf-8")
    return registry_path, tvtropes_path


def test_load_eval_priors_filters_eval_and_matches_tvtropes(tmp_path: Path) -> None:
    registry_path, tvtropes_path = _write_tiny_prior_fixtures(tmp_path)
    priors = load_eval_priors(registry_path, tvtropes_path)

    ids = [p.term_id for p in priors]
    assert "train_only:blocked001" not in ids
    assert "no_purpose:blocked002" not in ids
    assert len(priors) == 6

    by_id = {p.term_id: p for p in priors}
    assert "dwindling daylight" in by_id["tvtropes/tvtropes_index_edges:p001"].raw_gloss
    assert "domestic interruptions" in by_id["tvtropes/tvtropes_index_edges:p002"].raw_gloss
    assert "Accepting shelter" in by_id["editorial/social_friction:sf001"].raw_gloss
    assert by_id["scholarly/thompson:K100"].raw_gloss == ""

    gloss_only = load_eval_priors(registry_path, tvtropes_path, require_gloss=True)
    assert len(gloss_only) == 5
    assert "scholarly/thompson:K100" not in {p.term_id for p in gloss_only}


def test_all_four_prior_forms_caching_and_zero_word_limits(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    registry_path, tvtropes_path = _write_tiny_prior_fixtures(tmp_path)
    priors = load_eval_priors(registry_path, tvtropes_path)
    by_id = {p.term_id: p for p in priors}

    client = MockIdeationClient(
        text_fn=lambda msgs, tag: f"Rendered text for {tag} showing concrete human pressure."
    )
    cache: dict[tuple[str, str, int, str], dict[str, Any]] = {}
    cache_path = tmp_path / "renders.jsonl"

    # bare_label -> 0 LLM calls
    r_bare = render_prior_form(
        by_id["editorial/social_friction:sf001"], "bare_label", client=client, cache=cache, cache_path=cache_path
    )
    assert r_bare.rendered_form == "Debt of Hospitality"
    assert r_bare.used_llm is False
    assert len(client.text_calls) == 0

    # mechanism_gloss with on-disk gloss -> 0 LLM calls
    r_gloss_disk = render_prior_form(
        by_id["tvtropes/tvtropes_index_edges:p001"],
        "mechanism_gloss",
        client=client,
        cache=cache,
        cache_path=cache_path,
    )
    assert r_gloss_disk.used_llm is False
    assert "Against the Setting Sun:" in r_gloss_disk.rendered_form
    assert len(client.text_calls) == 0

    # mechanism_gloss without on-disk gloss -> 1 LLM call, then cached
    r_gloss_llm = render_prior_form(
        by_id["scholarly/thompson:K100"],
        "mechanism_gloss",
        client=client,
        cache=cache,
        cache_path=cache_path,
    )
    assert r_gloss_llm.used_llm is True
    assert r_gloss_llm.rendered_form.startswith("False Bargain:")
    assert len(client.text_calls) == 1

    r_gloss_llm_cached = render_prior_form(
        by_id["scholarly/thompson:K100"],
        "mechanism_gloss",
        client=client,
        cache=cache,
        cache_path=cache_path,
    )
    assert r_gloss_llm_cached.rendered_form == r_gloss_llm.rendered_form
    assert len(client.text_calls) == 1

    # concrete_example & causal_question -> cached LLM calls, zero word limits in prompts
    for form in ("concrete_example", "causal_question"):
        rp = render_prior_form(
            by_id["editorial/social_friction:sf001"],
            form,
            client=client,
            cache=cache,
            cache_path=cache_path,
        )
        assert rp.used_llm is True
        msgs, meta = build_prior_premise_messages(prompts[0], [rp], form)
        combined_text = "\n".join(m["content"] for m in msgs)
        assert not _WORD_LIMIT_RE.search(combined_text), f"Word limit found in {form}: {combined_text}"
        assert meta["priors"][0]["term_id"] == "editorial/social_friction:sf001"
        assert meta["priors"][0]["licence"] == "CC0 1.0"
        assert meta["priors"][0]["rendered_form"] == rp.rendered_form

    # Also verify Stage A writer prompts contain zero explicit word limits
    for msgs in (
        build_direct_writer_messages(prompts[0]),
        build_bridge_writer_messages(prompts[0], "A compact grounded premise note."),
    ):
        combined_text = "\n".join(m["content"] for m in msgs)
        assert not _WORD_LIMIT_RE.search(combined_text)


def test_prior_ablation_blind_enactment_decoy_fp_resume_and_readme(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    registry_path, tvtropes_path = _write_tiny_prior_fixtures(tmp_path)
    priors = load_eval_priors(registry_path, tvtropes_path)

    def _text_fn(msgs: list[dict[str, str]], tag: str) -> str:
        # Include the supplied prior spark block (or concept name) so mock enactment detects it.
        user_msg = msgs[-1]["content"]
        if tag.startswith("prior_render:"):
            first_line = user_msg.splitlines()[0] if user_msg.splitlines() else tag
            return f"Rendered ({tag}) for {first_line}: concrete dramatic tension."
        if "Creative prior spark(s):" in user_msg:
            sparks = user_msg.split("Creative prior spark(s):", 1)[1].strip()
        else:
            sparks = user_msg
        return f"Premise ({tag}): A clerk navigates the conflict while enacting {sparks[:320]}"

    def _json_fn(msgs: list[dict[str, str]], tag: str) -> dict[str, Any]:
        if tag.startswith("prior_sg:"):
            return {"echoed": False, "echoed_by": [], "reason": "Distinct plot mechanisms."}
        if tag.startswith("prior_gr:"):
            return {
                "calibrated_familiarity": 2,
                "spark_fidelity": 2,
                "proportionate_invention": 2,
                "beat_umphf": 2,
                "rationale": "Grounded and specific.",
            }
        if tag.startswith("prior_en:"):
            user_msg = msgs[-1]["content"]
            # Parse candidate premise and concepts [P1], [P2], [P3]
            premise_part = user_msg.split("Concepts to classify:", 1)[0]
            concepts_part = user_msg.split("Concepts to classify:", 1)[1].split("Return JSON", 1)[0]
            verdicts: dict[str, str] = {}
            for line in concepts_part.splitlines():
                m = re.match(r"\[(P\d+)\]\s+(.+)", line.strip())
                if not m:
                    continue
                lbl, desc = m.group(1), m.group(2)
                term_head = desc.split(":", 1)[0].strip()
                if term_head in premise_part:
                    verdicts[lbl] = "enacted_in_plot"
                else:
                    # Simulate a deliberate 0% or partial decoy FP: mark P1 decoy absent, others absent
                    verdicts[lbl] = "absent"
            # Force 1 controlled decoy false positive on causal_question s0 to test decoy FP math
            if ":causal_question:" in tag and tag.endswith(":s0"):
                for lbl, v in list(verdicts.items()):
                    if v == "absent":
                        verdicts[lbl] = "enacted_in_plot"
                        break
            return {"verdicts": verdicts, "rationale": "Checked against premise causality."}
        raise AssertionError(f"Unexpected JSON tag: {tag}")

    client = MockIdeationClient(text_fn=_text_fn, json_fn=_json_fn)
    out_dir = tmp_path / "prior_ablation_out"

    report = run_prior_ablation(
        prompts,
        priors,
        generator_client=client,
        forms=PRIOR_FORMS,
        samples_per_prompt=2,
        priors_per_sample=2,
        seed=7,
        out_dir=out_dir,
    )

    assert report["eval"] == "ideation_prior_ablation"
    assert set(report["results"].keys()) == set(PRIOR_FORMS)

    # bare_label should enact supplied priors cleanly with 0% decoy FP in this mock
    bare_en = report["results"]["bare_label"]["blind_enactment"]
    assert bare_en["n_premises_scored"] == 4
    assert bare_en["n_true_priors"] == 8
    assert bare_en["n_decoy_priors"] == 4
    assert bare_en["true_enacted_rate"] == pytest.approx(1.0)
    assert bare_en["decoy_false_positive_rate"] == pytest.approx(0.0)
    assert bare_en["enactment_lift_over_decoy"] == pytest.approx(1.0)

    # causal_question had 2 forced decoy FPs (one per prompt s0 -> 2/4 = 0.50)
    cq_en = report["results"]["causal_question"]["blind_enactment"]
    assert cq_en["decoy_false_positive_rate"] == pytest.approx(0.5)

    # Traceability check in checkpoint file
    gen_rows = [
        json.loads(line)
        for line in (out_dir / "prior_ablation_generations.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(gen_rows) == 2 * 2 * 4  # 2 prompts * 2 samples * 4 forms
    for form in PRIOR_FORMS:
        assert report["results"][form]["render_usage"]["n_calls"] == sum(
            call["task_tag"].startswith(f"prior_render:{form}:") for call in client.text_calls
        )
    assert len({
        (r["prompt_id"], r["sample_idx"], tuple(p["term_id"] for p in r["raw_meta"]["priors"]))
        for r in gen_rows
    }) == 4
    for r in gen_rows:
        priors_meta = r["raw_meta"]["priors"]
        assert len(priors_meta) == 2
        for p in priors_meta:
            assert {"term_id", "source", "licence", "raw_term", "rendered_form"} <= set(p.keys())

    # Resumability: second run makes 0 new text or json calls
    text_calls_before = len(client.text_calls)
    json_calls_before = len(client.json_calls)
    report_resumed = run_prior_ablation(
        prompts,
        priors,
        generator_client=client,
        forms=PRIOR_FORMS,
        samples_per_prompt=2,
        priors_per_sample=2,
        seed=7,
        out_dir=out_dir,
    )
    assert len(client.text_calls) == text_calls_before
    assert len(client.json_calls) == json_calls_before
    assert report_resumed["results"]["bare_label"]["blind_enactment"]["true_enacted_rate"] == pytest.approx(1.0)

    # README & JSON report writer
    json_path, md_path = write_prior_ablation_report(report, out_dir)
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Blind Plot-Enactment" in md_text
    assert "Decoy FP Rate" in md_text
    assert "bare_label" in md_text
    assert "causal_question" in md_text


def test_stage_a_bridge_three_arms_reject_all_retry_layer0_and_craft_judge(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    registry_path, tvtropes_path = _write_tiny_prior_fixtures(tmp_path)
    priors = load_eval_priors(registry_path, tvtropes_path)

    # Track what Model 2 writer sees to verify it NEVER sees rejected notes
    writer_inputs_seen: list[str] = []

    def _primer_text(msgs: list[dict[str, str]], tag: str) -> str:
        # Embed unique candidate tag so we can verify writer only sees the selected one
        return f"COMPACT_NOTE[{tag}]: A grounded harbor conflict driven by a ledger discrepancy."

    def _pruner_json(msgs: list[dict[str, str]], tag: str) -> dict[str, Any]:
        # Prompt 0, sample 0: REJECT_ALL on attempt 0, ACCEPT B on attempt 1 (tests retry=1)
        if f"{prompts[0].prompt_id}:s0:a0" in tag:
            return {"action": "REJECT_ALL", "selected_label": None, "rationale": "All weak on pass 0."}
        if f"{prompts[0].prompt_id}:s0:a1" in tag:
            return {"action": "ACCEPT", "selected_label": "B", "rationale": "Candidate B is grounded."}
        # Prompt 1, sample 0: REJECT_ALL on BOTH attempt 0 and attempt 1 (tests max 1 retry + fallback)
        if f"{prompts[1].prompt_id}:s0:" in tag:
            return {"action": "REJECT_ALL", "selected_label": None, "rationale": "Still weak."}
        return {"action": "ACCEPT", "selected_label": "A", "rationale": "Candidate A is strongest."}

    def _direct_writer_text(msgs: list[dict[str, str]], tag: str) -> str:
        user_msg = msgs[-1]["content"]
        if tag.startswith("bridge_writer:"):
            writer_inputs_seen.append(user_msg)
            return (
                f"BRIDGE_SCENE ({tag}): Rain drummed on the slate roof as Mara checked the salt ledger. "
                "The dockmaster set a brass key beside the inkwell and waited for her answer."
            )
        # Inject a Layer-0 CJK leak on prompt 1 direct scene to verify Layer-0 veto accounting
        if f"one_model_direct:{prompts[1].prompt_id}:s0" in tag:
            return "DIRECT_SCENE: Rain fell over the courtyard 太快 before the bell rang."
        return (
            f"DIRECT_SCENE ({tag}): Fog clung to the quay while the clerk balanced the morning tally. "
            "She closed the ledger and stepped into the cold yard."
        )

    def _thinking_writer_text(msgs: list[dict[str, str]], tag: str) -> str:
        return (
            "<think>Plan the beat around the missing receipt and quiet tension.</think>"
            f"THINKING_SCENE ({tag}): The lantern smoked above the counter as the inspector counted "
            "the wax seals twice, saying nothing until the apprentice looked up."
        )

    direct_client = MockIdeationClient(model="mock-direct", text_fn=_direct_writer_text)
    thinking_client = MockIdeationClient(model="mock-thinking", text_fn=_thinking_writer_text)
    primer_client = MockIdeationClient(model="mock-primer", text_fn=_primer_text)
    pruner_client = MockIdeationClient(model="mock-pruner", json_fn=_pruner_json)

    # Mock HTTP transport for PairwiseCraftJudgeClient:
    # Always prefers BRIDGE_SCENE > THINKING_SCENE > DIRECT_SCENE with a deliberate +0.4 position bias
    # so we verify swap debiasing cancels pos_bias cleanly.
    judge_http_calls: list[dict[str, Any]] = []

    def _rank_passage(text: str) -> int:
        if "BRIDGE_SCENE" in text:
            return 3
        if "THINKING_SCENE" in text:
            return 2
        return 1

    def _mock_judge_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        judge_http_calls.append(body)
        user_content = body["messages"][-1]["content"]
        pa = user_content.split("[Passage A]\n", 1)[1].split("\n\n[Passage B]\n", 1)[0]
        pb = user_content.split("[Passage B]\n", 1)[1].split("\n\nWhich passage", 1)[0]
        ra, rb = _rank_passage(pa), _rank_passage(pb)
        # True quality margin + additive position bias (+0.4 toward A)
        true_margin = 2.0 * (ra - rb)
        pos_bias = 0.4
        la = -0.2 + 0.5 * (true_margin + pos_bias)
        lb = -0.2 - 0.5 * (true_margin + pos_bias)
        payload = {
            "choices": [
                {
                    "message": {"content": "A" if la >= lb else "B"},
                    "logprobs": {
                        "content": [
                            {
                                "token": "A",
                                "logprob": la,
                                "top_logprobs": [
                                    {"token": "A", "logprob": la},
                                    {"token": "B", "logprob": lb},
                                ],
                            }
                        ]
                    },
                }
            ]
        }
        return httpx.Response(200, json=payload)

    mock_http_client = httpx.Client(transport=httpx.MockTransport(_mock_judge_handler))
    out_dir = tmp_path / "stage_a_out"

    report = run_stage_a_bridge(
        prompts,
        priors,
        direct_writer_client=direct_client,
        thinking_writer_client=thinking_client,
        primer_client=primer_client,
        pruner_client=pruner_client,
        arms=STAGE_A_ARMS,
        prior_form="mechanism_gloss",
        k_candidates=4,
        priors_per_candidate=2,
        samples_per_prompt=1,
        seed=11,
        out_dir=out_dir,
        craft_judge_base_url="http://minibox:8401/v1",
        craft_judge_model="qwen3-14b-judge-v3.1",
        craft_judge_temperature=DEFAULT_CRAFT_JUDGE_TEMPERATURE,
        craft_judge_http_client=mock_http_client,
    )

    assert report["eval"] == "ideation_stage_a_bridge"
    assert set(report["results"].keys()) == set(STAGE_A_ARMS)

    # 1. Verify REJECT_ALL retry bound (prompt 0 retried once and accepted B; prompt 1 retried once and fell back)
    bridge_ta = report["results"]["two_model_bridge"]["token_accounting"]
    assert bridge_ta["reject_all_retries"] == 2  # 1 retry per prompt (never > 1 per sample)
    assert bridge_ta["fallback_count"] == 1
    assert bridge_ta["primer_tokens"] > 0
    assert bridge_ta["pruner_tokens"] > 0
    assert bridge_ta["writer_tokens"] > 0
    assert bridge_ta["total_tokens"] == (
        bridge_ta["primer_tokens"] + bridge_ta["pruner_tokens"] + bridge_ta["writer_tokens"]
    )

    # 2. Verify Model 2 writer ONLY saw the winning note (never rejected notes)
    assert len(writer_inputs_seen) == 2
    # For prompt 0: attempt 1 candidate k1 ("B") won; attempt 0 notes and k0/k2/k3 must NOT appear
    assert f"bridge_primer:{prompts[0].prompt_id}:s0:a1:k1" in writer_inputs_seen[0]
    assert f"bridge_primer:{prompts[0].prompt_id}:s0:a0:k0" not in writer_inputs_seen[0]
    assert f"bridge_primer:{prompts[0].prompt_id}:s0:a1:k0" not in writer_inputs_seen[0]
    assert writer_inputs_seen[1] == build_direct_writer_messages(prompts[1])[-1]["content"]
    assert "Candidate B is grounded" not in writer_inputs_seen[0]

    # 3. Verify direct & thinking arms have 0 primer/pruner tokens and thinking tracked thinking_chars
    direct_ta = report["results"]["one_model_direct"]["token_accounting"]
    assert direct_ta["primer_tokens"] == 0
    assert direct_ta["pruner_tokens"] == 0
    assert direct_ta["total_tokens"] == direct_ta["writer_tokens"]

    thinking_ta = report["results"]["one_model_thinking"]["token_accounting"]
    assert thinking_ta["thinking_chars"] > 0

    # 4. Verify Layer-0 hard veto caught the CJK leak in one_model_direct
    direct_l0 = report["results"]["one_model_direct"]["layer0_veto"]
    assert direct_l0["n_scenes"] == 2
    assert direct_l0["n_vetoed"] == 1
    assert direct_l0["pass_rate"] == pytest.approx(0.5)
    assert "non_target_script_or_mojibake" in direct_l0["reason_counts"]

    # 5. Verify swap-debiased craft judge results (3 comparisons * 2 prompts * 2 orders = 12 HTTP calls)
    assert len(judge_http_calls) == 12
    comps = report["craft_comparisons"]
    assert comps["two_model_bridge_vs_one_model_direct"]["a_win_rate"] == pytest.approx(1.0)
    assert comps["two_model_bridge_vs_one_model_thinking"]["a_win_rate"] == pytest.approx(1.0)
    assert comps["one_model_thinking_vs_one_model_direct"]["a_win_rate"] == pytest.approx(1.0)
    # Position bias (+0.4) should be measured and canceled in delta_ab
    assert comps["two_model_bridge_vs_one_model_thinking"]["mean_abs_pos_bias"] == pytest.approx(0.4, abs=1e-4)
    assert comps["two_model_bridge_vs_one_model_thinking"]["mean_delta_ab"] == pytest.approx(2.0, abs=1e-4)

    # 6. Resumability: re-running makes 0 new LLM or HTTP judge calls
    primer_before = len(primer_client.text_calls)
    pruner_before = len(pruner_client.json_calls)
    direct_before = len(direct_client.text_calls)
    judge_before = len(judge_http_calls)

    run_stage_a_bridge(
        prompts,
        priors,
        direct_writer_client=direct_client,
        thinking_writer_client=thinking_client,
        primer_client=primer_client,
        pruner_client=pruner_client,
        arms=STAGE_A_ARMS,
        prior_form="mechanism_gloss",
        k_candidates=4,
        priors_per_candidate=2,
        samples_per_prompt=1,
        seed=11,
        out_dir=out_dir,
        craft_judge_base_url="http://minibox:8401/v1",
        craft_judge_model="qwen3-14b-judge-v3.1",
        craft_judge_temperature=DEFAULT_CRAFT_JUDGE_TEMPERATURE,
        craft_judge_http_client=mock_http_client,
    )
    assert len(primer_client.text_calls) == primer_before
    assert len(pruner_client.json_calls) == pruner_before
    assert len(direct_client.text_calls) == direct_before
    assert len(judge_http_calls) == judge_before

    # 7. README.md and report.json output
    json_path, md_path = write_stage_a_report(report, out_dir)
    assert json_path.exists()
    md_text = md_path.read_text(encoding="utf-8")
    assert "Token & Latency Budget Comparison" in md_text
    assert "Pairwise Prose-Craft Win Rates" in md_text
    assert "Layer-0 Pass" in md_text
    assert "two_model_bridge" in md_text
    assert "one_model_thinking" in md_text
    assert "one_model_direct" in md_text
    mock_http_client.close()


def test_craft_judge_fireworks_fail_closed_guard(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    client = MockIdeationClient()

    with pytest.raises(ValueError, match="Fireworks"):
        PairwiseCraftJudgeClient(base_url="https://api.fireworks.ai/inference/v1")

    with pytest.raises(ValueError, match="Fireworks"):
        run_stage_a_bridge(
            prompts,
            [],
            direct_writer_client=client,
            arms=("one_model_direct",),
            samples_per_prompt=1,
            out_dir=tmp_path / "fw_blocked",
            craft_judge_base_url="https://api.fireworks.ai/inference/v1",
            skip_craft_judge=False,
        )


def test_cli_parser_supports_prior_ablation_and_stage_a(tmp_path: Path) -> None:
    parser = _build_parser()
    pa_args = parser.parse_args(
        ["prior-ablation", "--out-dir", str(tmp_path / "pa"), "--samples-per-prompt", "2"]
    )
    assert pa_args.command == "prior-ablation"
    assert pa_args.forms == list(PRIOR_FORMS)

    sa_args = parser.parse_args(
        ["stage-a", "--out-dir", str(tmp_path / "sa"), "--prior-form", "causal_question", "--skip-craft-judge"]
    )
    assert sa_args.command == "stage-a"
    assert sa_args.arms == list(STAGE_A_ARMS)
    assert sa_args.prior_form == "causal_question"
    assert sa_args.skip_craft_judge is True

def test_abstention_drafts_directly_and_pool_change_invalidates_scene(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:1]
    priors = load_eval_priors(*_write_tiny_prior_fixtures(tmp_path))
    client = MockIdeationClient(json_fn=lambda *_: {"action": "ABSTAIN"})
    for pool in (priors[:2], priors[2:4]):
        result = run_stage_a_bridge(
            prompts, pool, direct_writer_client=client, arms=["two_model_bridge"],
            samples_per_prompt=1, out_dir=tmp_path, skip_craft_judge=True,
        )["results"]["two_model_bridge"]
        assert result["token_accounting"]["reject_all_retries"] == 0
        assert not result["examples"][0]["winning_priors"]
        assert client.text_calls[-1]["messages"] == build_direct_writer_messages(prompts[0])
    assert len(client.json_calls) == 2


def test_shared_render_costs_across_retries_and_resume(tmp_path: Path) -> None:
    prompts = load_phase1_prompts()[:2]
    priors = load_eval_priors(*_write_tiny_prior_fixtures(tmp_path))[:2]
    client = MockIdeationClient(json_fn=lambda *_: {"action": "REJECT_ALL"})

    def run(batch):
        return run_stage_a_bridge(
            batch, priors, direct_writer_client=client, arms=["two_model_bridge"],
            samples_per_prompt=1, k_candidates=2, prior_form="concrete_example",
            out_dir=tmp_path, skip_craft_judge=True,
        )["results"]["two_model_bridge"]["token_accounting"]

    first = run(prompts[:1])
    full = run(prompts)
    assert full == run(prompts)
    assert len(client.text_calls) == 12  # two renders, eight notes, two scenes
    assert first["primer_latency_s"] == pytest.approx(0.06)
    assert full["primer_latency_s"] == pytest.approx(0.10)
    assert full["total_tokens"] == sum(
        sum(len(m["content"].split()) for m in call["messages"]) + completion
        for calls, completion in [(client.text_calls, 8), (client.json_calls, 24)]
        for call in calls
    )
    assert run(prompts[1:])["primer_latency_s"] == pytest.approx(0.06)


def test_missing_judge_verdict_is_not_a_tie() -> None:
    content = [{"top_logprobs": [{"token": "<think>", "logprob": 0.0}]}]
    transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"choices": [{"logprobs": {"content": content}}]})
    )
    with httpx.Client(transport=transport) as http:
        judge = PairwiseCraftJudgeClient(http_client=http, max_retries=1)
        with pytest.raises(RuntimeError, match="No A/B"):
            judge.score_pair(text_a="first", text_b="second", context="story")

def test_no_decoy_from_same_concept(tmp_path: Path) -> None:
    priors = load_eval_priors(*_write_tiny_prior_fixtures(tmp_path))
    alias = PriorSeed("other", "tvtropes", "Main/AgainstTheSettingSun", "", "", [])
    with pytest.raises(ValueError, match="decoy"):
        draw_decoy_prior(priors[:1], [alias], seed_key="test")


@pytest.mark.parametrize("verdicts", [
    {"P1": "absent"},
    {"P1": "absent", "P2": "invalid"},
    {"P1": "absent", "P2": "absent", "P3": "absent"},
])
def test_invalid_blind_verdict_is_not_scored(tmp_path: Path, verdicts) -> None:
    priors = load_eval_priors(*_write_tiny_prior_fixtures(tmp_path))
    client = MockIdeationClient(text_fn=lambda *_: "A clerk resigns.", json_fn=lambda *_: {"verdicts": verdicts})
    with pytest.raises(ValueError, match="enactment"):
        run_prior_ablation(
            load_phase1_prompts()[:1], priors, generator_client=client,
            forms=["bare_label"], samples_per_prompt=1, priors_per_sample=1,
            skip_guardrails=True, out_dir=tmp_path,
        )
    assert "bare_label" not in str(client.json_calls[0]["messages"])


def test_pruner_counts_invalid_json_before_retry(monkeypatch) -> None:
    replies = iter(["invalid", '{"action":"ABSTAIN"}'])

    def post(self, url, **kwargs):
        return httpx.Response(200, request=httpx.Request("POST", url), json={
            "choices": [{"message": {"content": next(replies)}}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3},
        })

    monkeypatch.setattr(httpx.Client, "post", post)
    client = IdeationLLMClient("http://localhost", "qwen3", retry_backoff_s=0)
    response = client.complete_json([])
    assert (response.prompt_tokens, response.completion_tokens) == (10, 6)
