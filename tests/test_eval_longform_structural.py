"""Tests for Part B 3k–5k word long-form structural eval harness (evals/longform_structural)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import pytest

from evals.cpu_diagnostics.metrics import ELIAS_CORE_TOKENS
from evals.longform_structural.assets import (
    DEFAULT_ASSETS_ROOT,
    resolve_constory_assets,
    resolve_storyscope_assets,
)
from evals.longform_structural.constory_checker import CONSTORY_TAXONOMY, ConStoryChecker
from evals.longform_structural.llm_client import MockAnnotatorClient, extract_json_object
from evals.longform_structural.run_eval import main as run_eval_main
from evals.longform_structural.storyscope_scorer import (
    FrozenStoryScopeXGBoost,
    StoryScopeScorer,
    StoryScopeTaxonomy,
    encode_feature_rows,
    load_core30_manifest,
)

PROMPTS_PANEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "evals"
    / "longform_structural"
    / "prompts_3k_5k.jsonl"
)


# ---------------------------------------------------------------------------
# 1. Real local XGBoost binary_narrative.json check on StoryScope parquet rows
# ---------------------------------------------------------------------------

def test_storyscope_real_xgboost_on_parquet_human_and_ai_rows() -> None:
    assets = resolve_storyscope_assets(DEFAULT_ASSETS_ROOT, download_if_missing=False)
    assert assets.features_parquet_path.exists(), f"Missing {assets.features_parquet_path}"

    taxonomy = StoryScopeTaxonomy.from_json(assets.taxonomy_path)
    assert len(taxonomy.feature_map) == 304
    narrative_ids = taxonomy.get_feature_ids(feature_set="narrative")
    assert len(narrative_ids) == 265

    # Verify Table 16 30-core manifest maps cleanly onto taxonomy.json narrative features
    core30 = load_core30_manifest()
    assert len(core30) == 30
    core30_ids = {item["id"] for item in core30}
    assert len(core30_ids) == 30
    assert core30_ids.issubset(set(narrative_ids))

    # Load 12 human rows and 12 AI rows from the released StoryScope parquet
    table = pq.read_table(assets.features_parquet_path)
    sources = table["source"].to_pylist()
    human_idxs = [i for i, s in enumerate(sources) if s == "human"][:12]
    ai_idxs = [i for i, s in enumerate(sources) if s != "human"][:12]
    assert len(human_idxs) == 12 and len(ai_idxs) == 12

    sub_table = table.take(human_idxs + ai_idxs)
    rows = sub_table.to_pylist()

    X, cols = encode_feature_rows(rows, taxonomy, feature_set="narrative", mode="multi_hot")
    assert X.shape == (24, 410)

    xgb_scorer = FrozenStoryScopeXGBoost(
        assets.binary_narrative_model_path, taxonomy, feature_set="narrative"
    )
    assert cols == xgb_scorer.expected_feature_names

    probs = xgb_scorer.predict_p_human(rows)
    human_probs = probs[:12]
    ai_probs = probs[12:]

    assert float(np.mean(human_probs)) > 0.90
    assert float(np.mean(ai_probs)) < 0.25
    assert float(np.min(human_probs)) > float(np.max(ai_probs))


# ---------------------------------------------------------------------------
# 2. Strict JSON parser tests
# ---------------------------------------------------------------------------

def test_extract_json_object_handles_fences_wrappers_and_rejects_garbage() -> None:
    assert extract_json_object('{"a": 1}') == {"a": 1}
    assert extract_json_object('[{"a": 2}]') == {"a": 2}
    assert extract_json_object('Here is the result:\n```json\n{"k": "v"}\n```') == {"k": "v"}
    assert extract_json_object('Note: {"nested": {"x": "}"}} trailing') == {"nested": {"x": "}"}}
    with pytest.raises(ValueError):
        extract_json_object("not valid json at all")
    for broken in ('[{"leaks":[]},{"leaks":["later"]}]', '{"unclosed":{"leaks":[]}'):
        with pytest.raises(ValueError):
            extract_json_object(broken)


# ---------------------------------------------------------------------------
# 3. Mock LLM annotator end-to-end + crash-resume checkpointing tests
# ---------------------------------------------------------------------------

class _CrashOnceMockClient(MockAnnotatorClient):
    """Raises RuntimeError on the N-th call to simulate a mid-story crash."""

    def __init__(self, crash_on_call: int) -> None:
        super().__init__(inject_constory_error=True)
        self.crash_on_call = crash_on_call
        self.crashed = False

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.crashed and self.call_count + 1 == self.crash_on_call:
            self.crashed = True
            raise RuntimeError(f"Simulated crash at call {self.crash_on_call} ({task_tag})")
        return super().complete_json(messages, task_tag=task_tag, expected_schema=expected_schema)


def test_storyscope_and_constory_mock_e2e_and_resume_checkpointing(tmp_path: Path) -> None:
    # Ensure local MIT assets are present
    resolve_storyscope_assets(DEFAULT_ASSETS_ROOT)
    resolve_constory_assets(DEFAULT_ASSETS_ROOT)

    story_a = (
        "In October 1924 the county auditor arrived at the oyster wharf before sunrise. "
        "He checked the wooden manifests stacked behind the salt shed and copied three hull numbers. "
        "By noon the tide turned against the pilings and the clerk unlocked the iron ledger box. "
        "Two days later the harbor hearing opened with every waterman watching from the gallery. "
        "Six weeks after that Tuesday morning the auditor realized the second ledger had been altered."
    )
    story_b = (
        "The orbital salvage tug fired its aft verniers for fourteen seconds over the terminator. "
        "Telemetry packets queued in the compliance buffer while the pilot checked tether tension. "
        "Inside the docking ring a sheared titanium bolt floated past the inspection viewport. "
        "Neither officer shared the pressure log before the insurer requested a formal arbitration."
    )

    # A. Crash-resume test on StoryScopeScorer (9 narrative dimensions)
    ckpt_dir = tmp_path / "ckpt_resume"
    crashing_ss = _CrashOnceMockClient(crash_on_call=4)
    ss_scorer = StoryScopeScorer(crashing_ss, mode="narrative_265")
    with pytest.raises(RuntimeError, match="Simulated crash"):
        ss_scorer.score_story("story_a", story_a, checkpoint_dir=ckpt_dir)

    assert crashing_ss.call_count == 3  # 3 dimensions succeeded before crash on 4th
    resume_client = MockAnnotatorClient()
    ss_resumed = StoryScopeScorer(resume_client, mode="narrative_265")
    res_a = ss_resumed.score_story("story_a", story_a, checkpoint_dir=ckpt_dir)
    assert resume_client.call_count == 6  # Remaining 6 of 9 narrative dimensions only!
    assert res_a["status"] == "completed"
    assert res_a["feature_coverage"] == pytest.approx(1.0)
    assert 0.0 <= res_a["p_human_binary_narrative"] <= 1.0
    assert len(res_a["core30_values"]) == 30

    # Re-running after completion makes 0 additional LLM calls
    res_a_again = ss_resumed.score_story("story_a", story_a, checkpoint_dir=ckpt_dir)
    assert resume_client.call_count == 6
    assert res_a_again["p_human_binary_narrative"] == res_a["p_human_binary_narrative"]

    # B. Crash-resume + alias normalization + span verification test on ConStoryChecker
    crashing_cs = _CrashOnceMockClient(crash_on_call=3)
    cs_checker = ConStoryChecker(crashing_cs)
    with pytest.raises(RuntimeError, match="Simulated crash"):
        cs_checker.score_story("story_a", story_a, checkpoint_dir=ckpt_dir)
    assert crashing_cs.call_count == 2  # 2 of 5 categories completed

    resume_cs_client = MockAnnotatorClient(inject_constory_error=True)
    cs_resumed = ConStoryChecker(resume_cs_client)
    cs_res = cs_resumed.score_story("story_a", story_a, checkpoint_dir=ckpt_dir)
    assert resume_cs_client.call_count == 3  # Remaining 3 of 5 categories only!
    assert cs_res["status"] == "completed"
    # Mock emits upstream alias `duration_contradictions`, which must normalize to `duration_timeline_contradictions`
    dur_errs = cs_res["categories"]["timeline_plot"]["duration_timeline_contradictions"]
    assert len(dur_errs) == 1
    assert dur_errs[0]["quote_verified"] is True
    assert dur_errs[0]["positional_third"] == "late"
    assert cs_res["subtype_error_count"] == 1
    assert cs_res["ced_subtype"] > 0.0

    # C. Full CLI run_eval end-to-end with --mock
    in_jsonl = tmp_path / "stories.jsonl"
    in_jsonl.write_text(
        "\n".join(
            [
                json.dumps({"story_id": "s1", "story": story_a}),
                json.dumps({"story_id": "s2", "story": story_b}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "cli_out"
    rc = run_eval_main(
        [
            "--input",
            str(in_jsonl),
            "--mock",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    rep = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    assert rep["n_stories"] == 2
    assert rep["storyscope"]["n_stories"] == 2
    assert len(rep["storyscope"]["core30_vector"]) == 30
    assert rep["constory"]["n_stories"] == 2
    assert set(rep["constory"]["category_ced_subtype"].keys()) == set(CONSTORY_TAXONOMY.keys())
    assert "StoryScope 30-core" in readme
    assert "ConStory-Checker" in readme


# ---------------------------------------------------------------------------
# 4. 0-leakage & diversity check on prompts_3k_5k.jsonl
# ---------------------------------------------------------------------------

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", s.lower())).strip()


def _word_shingles(s: str, k: int = 8) -> set[tuple[str, ...]]:
    toks = _norm_text(s).split()
    if len(toks) < k:
        return set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def _collect_existing_prompt_texts() -> list[tuple[str, str]]:
    """Collect existing prompt texts from dev41, pilot-v2 (train/eval), and data-v2."""
    collected: list[tuple[str, str]] = []

    # 1. dev41
    dev41_path = Path("/data/jimyao/research/writing-assistant/blog-data/explorer-src/eval_dev41.jsonl")
    if dev41_path.exists():
        for line in dev41_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for field in ("prompt", "task", "objective"):
                if isinstance(r.get(field), str) and r[field].strip():
                    collected.append((f"dev41:{r.get('situation_id', '')}:{field}", r[field]))

    # 2. pilot-v2 train schedule + eval_before_after
    pilot_train = Path(
        "/data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/train_schedule.json"
    )
    if pilot_train.exists():
        for r in json.loads(pilot_train.read_text(encoding="utf-8")):
            if isinstance(r.get("text"), str):
                collected.append((f"pilot-v2-train:{r.get('row_id', '')}", r["text"]))

    pilot_eval = Path(
        "/data/jimyao/research/writing-assistant/creative-priming/v0/ral/pilot-v2/eval_before_after/before_generations.jsonl"
    )
    if pilot_eval.exists():
        for line in pilot_eval.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if isinstance(r.get("prompt"), str):
                collected.append((f"pilot-v2-eval:{r.get('prompt_id', '')}", r["prompt"]))

    # 3. data-v2 (creative-priming judge data-v2 + lane4-nonfiction data-v2)
    cp_data_v2_dir = Path(
        "/data/jimyao/research/writing-assistant/creative-priming/v0/judge/data-v2"
    )
    if cp_data_v2_dir.exists():
        for jf in sorted(cp_data_v2_dir.glob("*.jsonl")):
            for line in jf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                ctx = r.get("context")
                if isinstance(ctx, str) and ctx.strip():
                    collected.append((f"data-v2:{jf.name}:{r.get('pair_id', '')}", ctx))

    lane4_data_v2 = Path(
        "/data/jimyao/research/writing-assistant/lane4-nonfiction/data-v2/rl_prompts.jsonl"
    )
    if lane4_data_v2.exists():
        for line in lane4_data_v2.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            for field in ("prompt", "text", "topic"):
                if isinstance(r.get(field), str) and r[field].strip():
                    collected.append((f"lane4-data-v2:{field}", r[field]))

    return collected


def test_prompts_3k_5k_panel_structure_diversity_and_zero_leakage() -> None:
    rows = [
        json.loads(line)
        for line in PROMPTS_PANEL_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 16 <= len(rows) <= 20

    ids = [r["prompt_id"] for r in rows]
    assert len(ids) == len(set(ids)), "Duplicate prompt_id in prompts_3k_5k.jsonl"

    # 1. Stratified genre coverage (all 8 required buckets + non-LitRPG & web-serial progression fantasy)
    genre_buckets = {r["genre_bucket"] for r in rows}
    required_genres = {
        "literary_contemporary",
        "mystery_thriller",
        "historical",
        "scifi_hard_sf",
        "fantasy",
        "horror_weird",
        "comedy_satire",
        "romance_interpersonal",
    }
    assert required_genres.issubset(genre_buckets), (
        f"Missing genre buckets: {required_genres - genre_buckets}"
    )
    fantasy_rows = [r for r in rows if r["genre_bucket"] == "fantasy"]
    assert any("non_litrpg" in r["genre"] for r in fantasy_rows)
    assert sum(1 for r in fantasy_rows if r["genre"] == "web_serial_progression") == 1

    # 2. Stratified POV & tense coverage
    pov_tense = {(r["pov"], r["tense"]) for r in rows}
    assert ("first_person", "past") in pov_tense
    assert ("first_person", "present") in pov_tense
    assert any(r["pov"] == "third_person_close" for r in rows)
    assert any(r["pov"] == "third_person_ensemble" for r in rows)
    special_povs = {r["pov"] for r in rows} & {
        "epistolary_dossier",
        "screenplay",
        "nonhuman_umwelt",
    }
    assert len(special_povs) >= 2

    # 3. Stratified structural tasks
    task_types = {r["task_type"] for r in rows}
    assert task_types == {
        "complete_short_story",
        "chapter_continuation_from_kb",
        "story_plan_to_execution",
    }
    for r in rows:
        if r["task_type"] == "chapter_continuation_from_kb":
            assert "STORY BIBLE" in r["prompt"]
        if r["task_type"] == "story_plan_to_execution":
            assert "STORY PLAN" in r["prompt"]

    challenges = {c for r in rows for c in r["structural_challenges"]}
    assert {
        "nonlinear_time",
        "pov_knowledge_boundary",
        "causal_mystery_setup_payoff",
        "nonhuman_umwelt",
    }.issubset(challenges)

    # No Elias 11-token collapse triggers baked into the prompts themselves
    for r in rows:
        p_lower = r["prompt"].lower()
        for tok in ELIAS_CORE_TOKENS:
            assert not re.search(rf"\b{re.escape(tok)}\b", p_lower), (
                f"Prompt {r['prompt_id']} contains Elias token {tok!r}"
            )
        lo, hi = r["target_words"]
        assert 3000 <= lo < hi <= 5000

    # Zero overlap against dev41, pilot-v2 (train/eval), and data-v2
    existing = _collect_existing_prompt_texts()
    assert len(existing) > 100, "Expected existing prompt corpora on disk for leakage check"

    existing_norms = {_norm_text(txt) for _, txt in existing}
    existing_shingles: set[tuple[str, ...]] = set()
    for _, txt in existing:
        existing_shingles.update(_word_shingles(txt, k=8))

    for r in rows:
        p_norm = _norm_text(r["prompt"])
        assert p_norm not in existing_norms, f"Exact prompt leak for {r['prompt_id']}"
        p_shingles = _word_shingles(r["prompt"], k=8)
        overlap = p_shingles & existing_shingles
        assert not overlap, (
            f"8-gram overlap detected for {r['prompt_id']}: {list(overlap)[:3]}"
        )


@pytest.mark.parametrize("scorer", [StoryScopeScorer, ConStoryChecker])
def test_resume_requires_matching_text_and_annotator(tmp_path, scorer):
    for model, text in [("a", "one"), ("a", "two words"), ("b", "two words")]:
        client = MockAnnotatorClient(model=model)
        state = scorer(client).score_story("same", text, checkpoint_dir=tmp_path)
        assert client.call_count > 0
        assert state["annotator_model"] == model
        assert state["word_count"] == len(text.split())


@pytest.mark.parametrize("scorer", [StoryScopeScorer, ConStoryChecker])
def test_empty_annotation_never_completes_a_checkpoint(tmp_path, scorer):
    class Empty(MockAnnotatorClient):
        def complete_json(self, *args, **kwargs):
            return {}

    with pytest.raises(ValueError):
        scorer(Empty()).score_story("s", "Some prose", checkpoint_dir=tmp_path)
    assert not list(tmp_path.rglob("*.json"))
