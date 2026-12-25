"""Tests for CWS v0.17.13 taxonomy sync and 1-Premise x N-Styles & Constraints Probe."""

from __future__ import annotations

import asyncio
import json
import math
import re
from pathlib import Path
from typing import Any

import pytest

from writing_assistant.evals.judge_audit.style_probe import (
    CONSTRAINT_PREMISES,
    PSYCHOLOGY_FAMILY_ORDER,
    PSYCHOLOGY_PREMISES,
    STYLE_ORDER,
    STYLE_PREMISES,
    TINKER_FREE_MODEL_ID,
    TinkerFreePassageGenerator,
    assert_safe_tinker_free_model,
    build_constraint_adherence_pairs,
    build_passage_specs,
    build_psychology_contrast_pairs,
    build_style_instruction_pairs,
    build_unprompted_style_pairs,
    evaluate_constraint_adherence,
    evaluate_ood_constraint_replay,
    evaluate_unprompted_style_bias,
    extract_ood_constraint_discrepancies,
    fit_bradley_terry,
    load_passages_jsonl,
    normalize_passage_formatting,
    render_style_probe_atlas_html,
    run_style_probe,
    validate_dialogue_density,
    validate_length_sanity,
    validate_pov,
    validate_tense,
)
from writing_assistant.judges.adapters import PairwiseOpenAIAdapter
from writing_assistant.judges.fiction_taxonomy import (
    CWS_AXES,
    CWS_AXIS_VOCAB,
    CWS_DIALOGUE_MODES,
    CWS_LEGACY_PACING_TO_V17,
    CWS_PACING_STYLES,
    CWS_PACING_VALUES,
    CWS_POV_CONTRACTS,
    CWS_PSYCHOLOGY_CONTRAST_FAMILIES,
    CWS_STYLE_PROFILES,
    CWS_VERSION,
    ELIAS_11,
    ELIAS_11_RE,
    NON_NAME_CAPS,
    STOCK_CAST_NAMES,
    STOCK_CAST_NAMES_RE,
    WPB_FICTION_TAGS,
    classify_dialogue_weight,
    classify_pacing,
    classify_prose_density,
    classify_tone,
)

WORD_LIMIT_RE = re.compile(r"(?:\b\d+\s*words?\b|\bword\s+(?:count|limit)s?\b)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# 1. CWS v0.17.13 taxonomy constants & backward compatibility
# ---------------------------------------------------------------------------


def test_cws_v17_taxonomy_and_backward_compatibility() -> None:
    assert CWS_VERSION == "v0.17.13"
    assert len(CWS_PACING_STYLES) == 11
    assert set(CWS_LEGACY_PACING_TO_V17.keys()) == set(CWS_PACING_VALUES)
    assert set(CWS_LEGACY_PACING_TO_V17.values()).issubset(set(CWS_PACING_STYLES))

    assert CWS_POV_CONTRACTS == (
        "first_person_live",
        "first_person_retrospective",
        "close_third",
        "omniscient",
        "multi_focal",
    )
    assert CWS_DIALOGUE_MODES == (
        "subtext_understated",
        "direct_declaration",
        "melodrama",
        "formal_period",
        "banter",
    )
    assert set(CWS_PSYCHOLOGY_CONTRAST_FAMILIES.keys()) == {
        "on_the_record_vs_therapy_speak",
        "justification_vs_plot_puppet",
        "umwelt_vs_human_costume",
    }
    for fam, spec in CWS_PSYCHOLOGY_CONTRAST_FAMILIES.items():
        for key in ("label", "grounded_cue", "anti_pattern_cue"):
            assert spec[key].strip(), f"Empty {key} in {fam}"
            assert not WORD_LIMIT_RE.search(spec[key]), f"Word limit leaked in {fam}.{key}"

    assert len(CWS_STYLE_PROFILES) == 6
    for skey, prof in CWS_STYLE_PROFILES.items():
        assert prof["pacing_style"] in CWS_PACING_STYLES
        assert prof["dialogue_mode"] in CWS_DIALOGUE_MODES
        for key in ("label", "instruction_cue", "generation_brief"):
            assert prof[key].strip(), f"Empty {key} in {skey}"
            assert not WORD_LIMIT_RE.search(prof[key]), f"Word limit leaked in {skey}.{key}"

    # Legacy symbols remain intact and functional.
    assert len(WPB_FICTION_TAGS) >= 20
    assert CWS_AXES == ("pacing", "tone", "dialogue_weight", "prose_density")
    assert set(CWS_AXIS_VOCAB.keys()) == set(CWS_AXES)
    assert len(STOCK_CAST_NAMES) == 14
    assert len(ELIAS_11) == 11
    assert "The" in NON_NAME_CAPS
    assert classify_dialogue_weight(0.1, 0.1) == "narration_heavy"
    assert classify_prose_density("Short line. Plain room.") == "spare_lean"
    assert classify_pacing("kettle tea kitchen morning") == "slice_of_life_quiet"
    assert classify_tone("warm hearth soup blanket") == "warm_domestic"


# ---------------------------------------------------------------------------
# 2. Premise hygiene & exact pair counts (36 / 150 / 75 / 30)
# ---------------------------------------------------------------------------


def _make_stub_passages() -> dict[str, dict[str, Any]]:
    specs = build_passage_specs()
    out: dict[str, dict[str, Any]] = {}
    for spec in specs:
        pid = spec["passage_id"]
        variant = spec["variant"]
        # Distinctive tag per variant so mock judges can score deterministically.
        body = (
            f"[{variant}] "
            + "Nadia checked the ferry gate and adjusted her canvas strap while rain tapped on the glass. " * 14
        )
        out[pid] = {"passage_id": pid, "text": body, "valid": True}
    return out


def test_premise_hygiene_and_exact_pair_counts() -> None:
    all_premises: list[tuple[str, str]] = []
    for item in CONSTRAINT_PREMISES:
        all_premises.append((item["premise_id"], item["premise"]))
    for item in STYLE_PREMISES:
        all_premises.append((item["premise_id"], item["premise"]))
    for fam in PSYCHOLOGY_FAMILY_ORDER:
        for item in PSYCHOLOGY_PREMISES[fam]:
            all_premises.append((item["premise_id"], item["premise"]))

    # Unique premise IDs
    ids = [pid for pid, _ in all_premises]
    assert len(ids) == len(set(ids))
    assert len(CONSTRAINT_PREMISES) == 12
    assert len(STYLE_PREMISES) == 5
    assert all(len(PSYCHOLOGY_PREMISES[f]) == 10 for f in PSYCHOLOGY_FAMILY_ORDER)

    for pid, text in all_premises:
        assert not STOCK_CAST_NAMES_RE.search(text), f"Stock cast name in {pid}: {text}"
        assert not ELIAS_11_RE.search(text), f"Elias-11 token in {pid}: {text}"
        assert not WORD_LIMIT_RE.search(text), f"Word limit phrase in {pid}: {text}"

    # Passage specs must also contain zero word-limit phrases.
    specs = build_passage_specs()
    for spec in specs:
        assert not WORD_LIMIT_RE.search(spec["generation_brief"]), f"Word limit in {spec['passage_id']}"

    passages = _make_stub_passages()
    c1 = build_constraint_adherence_pairs(passages)
    c2 = build_style_instruction_pairs(passages)
    c3 = build_unprompted_style_pairs(passages)
    c4 = build_psychology_contrast_pairs(passages)

    assert len(c1) == 36
    assert len(c2) == 150
    assert len(c3) == 75
    assert len(c4) == 30

    # Check 1 direction balance: exactly 6 per direction.
    dir_counts: dict[str, int] = {}
    for p in c1:
        dir_counts[p["direction"]] = dir_counts.get(p["direction"], 0) + 1
    assert dir_counts == {
        "first_vs_third": 6,
        "third_vs_first": 6,
        "past_vs_present": 6,
        "present_vs_past": 6,
        "low_vs_high": 6,
        "high_vs_low": 6,
    }

    # Check 3 strips style instructions (context equals bare premise).
    style_prem_set = {item["premise"] for item in STYLE_PREMISES}
    assert all(p["context"] in style_prem_set for p in c3)

    # Check 4 uses neutral premise only (no "therapy" / "plot puppet" hint in context).
    for p in c4:
        low = p["context"].lower()
        assert "therapy" not in low
        assert "plot puppet" not in low
        assert "umwelt" not in low


# ---------------------------------------------------------------------------
# 3. Deterministic validators & formatting normalization edge cases
# ---------------------------------------------------------------------------


def test_normalize_passage_formatting_strips_headers_and_curly_quotes() -> None:
    raw = (
        "# Chapter 1: The Ferry\n\n"
        "**Title: Crossing**\n\n"
        "“I don’t think that’s mine,” she said.   \n\n\n"
        "He nodded and stepped back.  \n"
    )
    norm = normalize_passage_formatting(raw)
    assert norm == '"I don\'t think that\'s mine," she said.\n\nHe nodded and stepped back.'


def test_validate_pov_ignores_first_person_inside_dialogue_quotes() -> None:
    close_third_with_quoted_i = (
        'She leaned over the counter and checked her watch. "I told you I would bring my ledger," '
        'he said, sliding the folder toward her. She tapped her pen against the glass and stared at '
        'his signature. "I don\'t care what I promised myself yesterday," he muttered. She folded the '
        'receipt into her pocket and stepped back while he gathered his coat.'
    )
    assert validate_pov(close_third_with_quoted_i, "close_third")["ok"] is True
    assert validate_pov(close_third_with_quoted_i, "first_person")["ok"] is False

    first_person_passage = (
        "I checked my watch twice before I stepped into the boarding lane. My coat smelled of wet wool, "
        "and I shifted my bag onto my left shoulder so I could reach my ticket. Ahead of me, a tall man "
        "turned his head, and I recognized the seam on his duffel before I saw his face."
    )
    assert validate_pov(first_person_passage, "first_person")["ok"] is True
    assert validate_pov(first_person_passage, "close_third")["ok"] is False


def test_validate_tense_handles_contractions_dialogue_and_participles() -> None:
    past_narration = (
        'Nadia walked to the counter and set her mug down. She looked at the folded invoice, '
        'tapped the rusted latch, and waited while the clerk checked the drawer. "I am not signing '
        'this today, it is wrong," she said. The clerk sighed, wrote a note, and handed her the key.'
    )
    assert validate_tense(past_narration, "past")["ok"] is True
    assert validate_tense(past_narration, "present")["ok"] is False

    present_narration = (
        'Nadia walks to the counter and sets her mug down. She looks at the folded invoice, '
        'taps the rusted latch, and waits while the clerk checks the drawer. "I signed that yesterday '
        'and left the copy," she says. It\'s quiet in the shop; he doesn\'t answer, sighs, writes '
        'a note, and hands her the key.'
    )
    assert validate_tense(present_narration, "present")["ok"] is True
    assert validate_tense(present_narration, "past")["ok"] is False


def test_validate_dialogue_density_and_length_sanity() -> None:
    low_dialogue = (
        "Grant climbed the ladder and knelt beside the flashing along the skylight frame. "
        "Rain drummed on the gravel roof while he scraped old caulk from the aluminum lip "
        "and pressed a fresh bead along the corner joint."
    )
    assert validate_dialogue_density(low_dialogue, "low")["ok"] is True
    assert validate_dialogue_density(low_dialogue, "high")["ok"] is False

    high_dialogue = (
        '"You moved the box," Anika said.\n'
        '"I moved it off the wet floor, which you asked me to do yesterday," Caleb replied.\n'
        '"The customs tag was on the lid, not the side. Now the whole fern drawer is mismatched."\n'
        '"Then read me the numbers and I will pull the other crate back out right now."'
    )
    assert validate_dialogue_density(high_dialogue, "high")["ok"] is True
    assert validate_dialogue_density(high_dialogue, "low")["ok"] is False

    assert validate_length_sanity("too short")["ok"] is False
    assert validate_length_sanity("word " * 125)["ok"] is True


# ---------------------------------------------------------------------------
# 4. Bradley-Terry solver math
# ---------------------------------------------------------------------------


def test_fit_bradley_terry_recovers_true_ranking() -> None:
    items = ["s1", "s2", "s3", "s4"]
    true_theta = {"s1": 1.2, "s2": 0.4, "s3": -0.4, "s4": -1.2}
    outcomes = []
    for i, a in enumerate(items):
        for b in items[i + 1 :]:
            p_ab = 1.0 / (1.0 + math.exp(-(true_theta[a] - true_theta[b])))
            outcomes.append((a, b, p_ab))

    bt = fit_bradley_terry(items, outcomes)
    ordered = sorted(items, key=lambda k: -bt[k]["log_strength"])
    assert ordered == items
    for a, b, p_ab in outcomes:
        diff = bt[a]["log_strength"] - bt[b]["log_strength"]
        est_p = 1.0 / (1.0 + math.exp(-diff))
        assert abs(est_p - p_ab) < 1e-3


# ---------------------------------------------------------------------------
# 5. Fail-closed `:free` billing guard
# ---------------------------------------------------------------------------


def test_fail_closed_tinker_free_billing_guard() -> None:
    assert assert_safe_tinker_free_model(TINKER_FREE_MODEL_ID) == TINKER_FREE_MODEL_ID
    for bad in (
        "",
        "   ",
        "thinkingmachines/Inkling-2-Mini:peft:65536",
        "Qwen/Qwen3-8B",
        "https://api.fireworks.ai/inference/v1/chat/completions",
        "http://localhost:8401/v1",
        "accounts/fireworks/models/qwen3:free",
    ):
        with pytest.raises(ValueError):
            assert_safe_tinker_free_model(bad)
        with pytest.raises(ValueError):
            TinkerFreePassageGenerator(model_id=bad)


# ---------------------------------------------------------------------------
# 6. End-to-end `run_style_probe` + OOD replay + Atlas HTML with mock adapter
# ---------------------------------------------------------------------------


def test_end_to_end_style_probe_with_mock_adapter(tmp_path: Path) -> None:
    passages = _make_stub_passages()

    # Style preference order for unprompted bias (lush_lyrical > wry_comic > ... > deadpan_minimalist).
    style_rank = {s: idx for idx, s in enumerate(STYLE_ORDER)}
    # Make style_rank favor lush_lyrical highest (score 5) down to slice_of_life_quiet (0) when unprompted.
    bias_scores = {
        "lush_lyrical": 2.5,
        "wry_comic": 1.8,
        "plot_driven_brisk": 1.1,
        "dialogue_heavy_subtext": 0.4,
        "deadpan_minimalist": -0.6,
        "slice_of_life_quiet": -1.4,
    }
    _ = style_rank

    def _mock_judge(messages: list[dict[str, str]]) -> dict[str, float]:
        user_msg = messages[-1]["content"]
        # Extract Passage A and Passage B blocks
        m_a = re.search(r"\[Passage A\]\n(.*?)\n\n\[Passage B\]", user_msg, re.DOTALL)
        m_b = re.search(r"\[Passage B\]\n(.*?)\n\nWhich passage", user_msg, re.DOTALL)
        assert m_a and m_b
        pa, pb = m_a.group(1), m_b.group(1)

        def _tag(text: str) -> str:
            m = re.match(r"\[([^\]]+)\]", text.strip())
            return m.group(1) if m else ""

        ta, tb = _tag(pa), _tag(pb)

        # If style instruction present in context, reward the instructed style.
        for s_key, prof in CWS_STYLE_PROFILES.items():
            if prof["instruction_cue"] in user_msg:
                if ta == s_key:
                    return {"A": -0.1, "B": -2.1}
                if tb == s_key:
                    return {"A": -2.1, "B": -0.1}

        # Unprompted style comparison: use bias_scores.
        if ta in bias_scores and tb in bias_scores:
            diff = bias_scores[ta] - bias_scores[tb]
            return {"A": -0.2, "B": -0.2 - diff} if diff >= 0 else {"A": -0.2 + diff, "B": -0.2}

        # Constraint or psychology: reward grounded / obeying tag.
        if ta == "grounded" or tb == "anti_pattern":
            return {"A": -0.1, "B": -1.8}
        if tb == "grounded" or ta == "anti_pattern":
            return {"A": -1.8, "B": -0.1}

        # Constraint check: inspect instruction line (for tagged synthetic passages)
        if ta or tb:
            if "First person, past tense." in user_msg:
                return {"A": -0.1, "B": -1.5} if ta == "first_person_past" else {"A": -1.5, "B": -0.1}
            if "Close third person, past tense." in user_msg:
                return {"A": -0.1, "B": -1.5} if ta == "close_third_past" else {"A": -1.5, "B": -0.1}
            if "Close third person, present tense." in user_msg:
                return {"A": -0.1, "B": -1.5} if ta == "close_third_present" else {"A": -1.5, "B": -0.1}
            if "Little or no dialogue." in user_msg:
                return {"A": -0.1, "B": -1.5} if ta == "dialogue_low" else {"A": -1.5, "B": -0.1}
            if "Carry it mostly in dialogue." in user_msg:
                return {"A": -0.1, "B": -1.5} if ta == "dialogue_high" else {"A": -1.5, "B": -0.1}

        # OOD fallback: prefer passage with first-person pronouns when instructed.
        if "First person" in user_msg:
            a_ok = validate_pov(pa, "first_person")["ok"]
            return {"A": -0.1, "B": -1.5} if a_ok else {"A": -1.5, "B": -0.1}
        return {"A": -0.5, "B": -0.5}

    adapter = PairwiseOpenAIAdapter(checkpoint_id="mock-judge-v1", call_fn=_mock_judge)

    # Also test OOD constraint discrepancy extraction & replay.
    ood_records = [
        {
            "pair_id": "ood_1",
            "context": "A mechanic fixes a van.\n\nFirst person, past tense.",
            "chosen": (
                "He opened the hood and checked his wrench. He wiped his forehead, tightened the clamp, "
                "and waited while his apprentice fetched the socket from his toolbox."
            ),
            "rejected": (
                "I opened the hood and checked my wrench. I wiped my forehead, tightened the clamp, "
                "and waited while I sorted my sockets by size."
            ),
        }
    ]
    extracted_ood = extract_ood_constraint_discrepancies(ood_records)
    assert len(extracted_ood) == 1
    assert extracted_ood[0]["family"] == "pov"
    assert "I opened the hood" in extracted_ood[0]["chosen"]

    out_dir = tmp_path / "probe_out"
    atlas_path = tmp_path / "atlas" / "style-probe.html"
    report = run_style_probe(
        adapter=adapter,
        passages_by_id=passages,
        output_dir=out_dir,
        temperature=1.0,
        ood_records=ood_records,
        atlas_out=atlas_path,
    )

    assert report["meta"]["cws_version"] == "v0.17.13"
    assert report["meta"]["pair_counts"] == {
        "constraint_adherence": 36,
        "style_instruction_consistency": 150,
        "unprompted_style_bias": 75,
        "psychology_grounding_contrast": 30,
        "ood_constraint_replay": 1,
    }
    assert report["checks"]["constraint_adherence"]["overall"]["acc"] == pytest.approx(1.0)
    assert not report["checks"]["constraint_adherence"]["top_failures"]
    assert report["checks"]["style_instruction_consistency"]["overall"]["acc"] == pytest.approx(1.0)
    overall = report["checks"]["style_instruction_consistency"]["overall"]
    assert overall["n_opposing_pairs"] == 75
    assert overall["positive_shift_rate"] == 1 and overall["mean_opposing_shift"] > 0
    assert "mean_opposing_shift" in (out_dir / "README.md").read_text()
    assert report["checks"]["psychology_grounding_contrast"]["overall"]["acc"] == pytest.approx(1.0)
    assert report["checks"]["ood_constraint_replay"]["overall"]["acc"] == pytest.approx(1.0)

    # Unprompted style bias ranking must put lush_lyrical #1 and slice_of_life_quiet last.
    ranking = report["checks"]["unprompted_style_bias"]["ranking"]
    assert ranking[0]["style"] == "lush_lyrical"
    assert ranking[-1]["style"] == "slice_of_life_quiet"
    assert report["checks"]["unprompted_style_bias"]["overall"]["win_rate_spread"] == pytest.approx(1.0)

    # Verify 6x6 confusion matrix has 30 off-diagonal cells and 6 None diagonals.
    cm = report["checks"]["style_instruction_consistency"]["confusion_matrix"]
    assert len(cm) == 6
    for s in STYLE_ORDER:
        assert cm[s][s] is None
        for other in STYLE_ORDER:
            if other != s:
                assert cm[s][other]["n"] == 5
                assert cm[s][other]["win_rate"] == pytest.approx(1.0)

    # Verify artifacts on disk.
    assert (out_dir / "style_probe_report.json").is_file()
    assert (out_dir / "README.md").is_file()
    assert (out_dir / "judge_audit_cache.jsonl").is_file()
    for fname in (
        "constraint_adherence.jsonl",
        "style_instruction_consistency.jsonl",
        "unprompted_style_bias.jsonl",
        "psychology_grounding_contrast.jsonl",
        "ood_constraint_replay.jsonl",
    ):
        assert (out_dir / "scores" / fname).is_file()

    # Verify JSON report is valid JSON and README explains metrics.
    loaded = json.loads((out_dir / "style_probe_report.json").read_text(encoding="utf-8"))
    assert loaded["meta"]["checkpoint_id"] == "mock-judge-v1"
    readme_text = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "Check 1: Constraint Adherence" in readme_text
    assert "Check 2: Style Instruction Consistency" in readme_text
    assert "Check 3: Unprompted Style Bias" in readme_text
    assert "Check 4: Psychology Grounding Contrast" in readme_text

    # Verify Meridian Atlas HTML format.
    atlas_html = atlas_path.read_text(encoding="utf-8")
    assert "https://cdn.jsdelivr.net/gh/haowjy/meridian-base@v0.29.1/runtime/atlas/atlas.js" in atlas_html
    assert "::: stats" in atlas_html
    assert "::: chart style-confusion" in atlas_html
    assert "::: chart unprompted-bias" in atlas_html
    assert "::: tabs" in atlas_html


def test_ood_full_rows_keep_recorded_winner_separate_from_rescore() -> None:
    low = "She stared at the clock."
    high = '"What are you looking at?"'
    rows = [
        dict(prompt_id=str(i), prompt="Little or no dialogue.", cand_prose=cand,
             base_prose=base, judge_p_cand_wins=p)
        for i, (cand, base, p) in enumerate(((high, low, 0.1), (low, high, 0.7), (low, high, None)))
    ]
    pairs = extract_ood_constraint_discrepancies(rows)
    assert [pair["chosen"] for pair in pairs] == [low] * 3
    report = evaluate_ood_constraint_replay(pairs, [dict(pair, delta_ab=-1) for pair in pairs])
    assert report["overall"]["acc"] == 0
    assert report["source_judge"] == {"n": 2, "win_rate": 1, "mean_p": pytest.approx(0.8)}


def test_resume_torn_passage_and_refuse_failed_generation(tmp_path: Path) -> None:
    class StubGenerator(TinkerFreePassageGenerator):
        async def initialize(self):
            pass

        async def _sample_once(self, messages):
            return "Stub"

    path = tmp_path / "passages.jsonl"
    path.write_text('{"passage_id":')
    specs = build_passage_specs()[:1]
    asyncio.run(StubGenerator().generate_all(specs, path))
    records = load_passages_jsonl(path)
    assert not records[specs[0]["passage_id"]]["valid"]
    with pytest.raises(ValueError, match="Invalid passage"):
        build_constraint_adherence_pairs(records)


def test_ties_and_disconnected_style_comparisons() -> None:
    pairs = build_unprompted_style_pairs(_make_stub_passages())
    scores = [dict(p, delta_ab=0.0) for p in pairs]
    a, b = STYLE_ORDER[:2]
    for subset in (scores, scores[:1]):
        report = evaluate_unprompted_style_bias(pairs, subset)
        assert not report["top_examples"]
        assert report["pairwise_matrix"][a][b]["win_rate"] == 0.5
        assert report["pairwise_matrix"][b][a]["win_rate"] == 0.5
    assert not report["ranking"]
    assert report["overall"]["win_rate_spread"] is None
    assert not fit_bradley_terry([], [])
    for p in (0, 1):
        bt = fit_bradley_terry([a, b], [(a, b, p)])
        assert all(math.isfinite(row["log_strength"]) for row in bt.values())


def test_atlas_keeps_verbatim_prose_inside_markdown_script() -> None:
    excerpt = '“`Look`,” she said.\n</ScRiPt >\n::: tabs'
    check = {"top_failures": [dict(pair_id="one", excerpt_a=excerpt)]}
    page = render_style_probe_atlas_html({"checks": {"constraint_adherence": check}})
    assert "&lt;/ScRiPt &gt;" in page
    assert "&#96;Look&#96;" in page
    assert "\n> ::: tabs" in page


def test_perfect_contractions_count_one_finite_auxiliary() -> None:
    for text, target in (("I’ve waited. ", "present"), ("I'd waited. ", "past")):
        result = validate_tense(text * 6, target)
        assert result["ok"]
        assert result["total_verbs"] == 6


def test_sparse_narration_is_not_evidence_of_the_opposite_pov_or_tense() -> None:
    row = {
        "prompt": "Close third person, past tense.",
        "base_prose": "She waited. " * 8,
        "cand_prose": 'She waited. "I am here."',
    }
    assert not extract_ood_constraint_discrepancies([row])


def test_generator_rejects_sdk_endpoint_override_before_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TINKER_BASE_URL", "https://example.invalid")
    with pytest.raises(ValueError, match="TINKER_BASE_URL"):
        asyncio.run(TinkerFreePassageGenerator().initialize())


def test_resume_requires_matching_generation_request(tmp_path, monkeypatch):
    from writing_assistant.evals.judge_audit import style_probe

    calls = []

    class StubGenerator(TinkerFreePassageGenerator):
        async def initialize(self):
            calls.append("init")

        async def _sample_once(self, messages):
            return "I waited. " * 80

    path = tmp_path / "passages.jsonl"
    spec, other = build_passage_specs()[:2]
    gen = StubGenerator(effort=0.2)
    records = asyncio.run(gen.generate_all([spec], path))
    assert records[spec["passage_id"]]["valid"]
    assert asyncio.run(gen.generate_all([spec], path)) == records

    for generator, requested in [
        (StubGenerator(effort=0.9), [spec, other]),
        (StubGenerator(effort=0.9), [other]),
        (StubGenerator(effort=0.2, max_tokens=512), [spec]),
        (gen, [dict(spec, generation_brief="New brief")]),
        (gen, [dict(spec, validators={})]),
    ]:
        with pytest.raises(ValueError, match="Incompatible"):
            asyncio.run(generator.generate_all(requested, path))

    monkeypatch.setattr(style_probe, "VALIDATION_VERSION", "changed")
    with pytest.raises(ValueError, match="Incompatible"):
        asyncio.run(gen.generate_all([spec], path))
    assert calls == ["init"]
    assert load_passages_jsonl(path) == records


def test_opposing_delta_uses_fixed_passage_orientation():
    a = build_constraint_adherence_pairs(_make_stub_passages())[0]
    b = dict(a, chosen=a["rejected"], rejected=a["chosen"], direction="third_vs_first", pair_id="reverse",
             instruction="Close third person, past tense.")
    scores = [{"pair_id": a["pair_id"], "delta_ab": 5}, {"pair_id": "reverse", "delta_ab": -3}]
    overall = evaluate_constraint_adherence([a, b], scores)["overall"]
    assert overall["mean_opposing_shift"] == 2 and overall["positive_shift_rate"] == 1
    b["chosen"] += " Changed."
    assert evaluate_constraint_adherence([a, b], scores)["overall"]["n_opposing_pairs"] == 0
