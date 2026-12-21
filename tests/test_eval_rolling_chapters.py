"""Tests for the Rolling Multi-Chapter Eval Harness (evals/longform_structural/rolling_chapters.py)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evals.cpu_diagnostics.metrics import ELIAS_CORE_TOKENS
from evals.longform_structural.assets import DEFAULT_ASSETS_ROOT, resolve_constory_assets
from evals.longform_structural.constory_checker import CONSTORY_TAXONOMY
from evals.longform_structural.rolling_chapters import (
    DEFAULT_SEED_BIBLES_PATH,
    MockRollingAnnotatorClient,
    MockWriterClient,
    RollingChapterHarness,
    apply_kb_update,
    build_chapter_messages,
    check_chapter_pov_leaks,
    load_seed_bibles,
    main as rolling_main,
)
from tests.test_eval_longform_structural import (
    PROMPTS_PANEL_PATH,
    _collect_existing_prompt_texts,
    _norm_text,
    _word_shingles,
)


# ---------------------------------------------------------------------------
# 1. 2-Layer Story KB separation & POV scoping unit tests
# ---------------------------------------------------------------------------

def test_two_layer_kb_separation_prompts_and_reducer() -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_01_cedar_estate"])[0]
    kb0 = seed.kb

    # A. Neither strict nor full writer prompts may ever include tentative_ideas
    for mode in ("strict", "full"):
        msgs = build_chapter_messages(
            seed, kb0, chapter_num=1, num_chapters=5, prior_chapters=[], pov_scoping=mode
        )
        full_prompt = "\n".join(m["content"] for m in msgs)
        for ti in kb0.tentative_ideas:
            assert ti.idea not in full_prompt, f"Tentative idea leaked into {mode} writer prompt"
            assert ti.idea_id not in full_prompt

    # B. Strict mode hides Hannah's hidden_secrets and Owen's private facts; full mode exposes them
    strict_prompt = "\n".join(
        m["content"]
        for m in build_chapter_messages(
            seed, kb0, chapter_num=1, num_chapters=5, prior_chapters=[], pov_scoping="strict"
        )
    )
    full_prompt = "\n".join(
        m["content"]
        for m in build_chapter_messages(
            seed, kb0, chapter_num=1, num_chapters=5, prior_chapters=[], pov_scoping="full"
        )
    )
    hannah_secrets = kb0.character_knowledge["Hannah"].hidden_secrets
    assert hannah_secrets
    for sec in hannah_secrets:
        assert sec.fact not in strict_prompt
        for mk in sec.leak_markers:
            assert mk.lower() not in strict_prompt.lower()
        assert sec.fact in full_prompt
    assert "OMNISCIENT AUTHOR NOTES" not in strict_prompt
    assert "OMNISCIENT AUTHOR NOTES" in full_prompt

    # C. apply_kb_update blocks automatic promotion of tentative_ideas and rejects unverified quotes
    chapter_text = (
        "Hannah unlocked the oak flat-file drawer beside the letterpress at dusk and found a receipt "
        "stamped November 1978 tucked behind the rail. Later Owen stepped in from the rainy alley "
        "carrying two damp ledger binders from the upstairs hallway."
    )
    t0 = kb0.tentative_ideas[0]
    raw_update = {
        "chapter_summary": "Hannah finds a 1978 receipt in the flat-file drawer as Owen brings down ledger binders.",
        "promote_tentative_ids": [t0.idea_id],
        "character_updates": [], "new_threads": [], "new_timeline_anchors": [],
        "new_canon_facts": [
            # Attempt 1: exact tentative idea promotion by ID + text -> MUST BE BLOCKED
            {
                "idea_id": t0.idea_id,
                "fact": t0.idea,
                "category": "event",
                "visibility": "public",
                "evidence_quote": "Hannah unlocked the oak flat-file drawer beside the letterpress at dusk",
            },
            # Attempt 2: near-duplicate paraphrase of tentative idea -> MUST BE BLOCKED
            {
                "fact": "The developer bidding on the alley parcel turns out to be backed by Owen's former business partner from Fargo.",
                "category": "event",
                "visibility": "public",
                "evidence_quote": "Hannah unlocked the oak flat-file drawer beside the letterpress at dusk",
            },
            # Attempt 3: unverified hallucinated quote -> MUST BE REJECTED
            {
                "fact": "Aunt Beatrice owned a yacht on Lake Michigan.",
                "category": "character",
                "visibility": "public",
                "evidence_quote": "Beatrice sailed her yacht across Lake Michigan every summer",
            },
            # Attempt 4: legitimate verbatim-grounded canon fact -> MUST BE ACCEPTED
            {
                "fact": "Hannah discovered a November 1978 receipt tucked behind the oak flat-file rail.",
                "category": "event",
                "visibility": "public",
                "evidence_quote": "found a receipt stamped November 1978 tucked behind the rail.",
            },
        ],
        "new_tentative_ideas": [
            {"idea": "Maybe neighbor Vera Novak holds a duplicate flat-file key.", "notes": "draft idea"}
        ],
        "resolved_threads": [
            {"thread_id": "th_01", "payoff_evidence": "nonexistent quote not in chapter text"}
        ],
    }

    kb1, summary, audit = apply_kb_update(kb0, chapter_num=1, chapter_text=chapter_text, raw_update=raw_update)
    assert "1978 receipt" in summary
    assert len(audit["accepted_canon_facts"]) == 1
    assert len(audit["rejected_unverified_canon"]) == 1
    assert len(audit["blocked_tentative_promotions"]) == 3  # explicit field + 2 attempted facts
    assert len(audit["rejected_thread_resolutions"]) == 1
    assert len(kb1.committed_canon) == len(kb0.committed_canon) + 1
    assert all(t0.idea not in c.fact for c in kb1.committed_canon)
    # Seed tentative ideas preserved + new tentative idea added strictly in tentative layer
    assert {t.idea_id for t in kb0.tentative_ideas}.issubset({t.idea_id for t in kb1.tentative_ideas})
    assert len(kb1.tentative_ideas) == len(kb0.tentative_ideas) + 1
    # Unverified thread resolution must stay open
    assert next(t for t in kb1.active_threads if t.thread_id == "th_01").status == "open"


def test_pov_leak_check_respects_on_page_reveal_offset() -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_02_verdigris_ledger"])[0]
    annotator = MockRollingAnnotatorClient()

    # Case 1: secret marker appears ONLY after the explicit reveal quote -> 0 leaks!
    reveal_line = "At last the scrap clerk confessed that Arthur Vance used a flatbed from Cranston Salvage."
    ch_after_reveal = (
        "I photographed the padlocked riser valve and bagged two spall fragments from the wet floor. "
        f"{reveal_line} I logged the Cranston Salvage invoice into evidence."
    )
    reveal_offset = ch_after_reveal.find(reveal_line)
    res_clean = check_chapter_pov_leaks(
        bible_id=seed.bible_id,
        chapter_num=3,
        pov_character="Samira Haddad",
        kb_before=seed.kb,
        chapter_text=ch_after_reveal,
        annotator=annotator,
        learned_reveal_offsets={"sec_cranston_zinc_swap": reveal_offset},
    )
    assert res_clean["has_leak"] is False
    assert res_clean["leaked_secret_ids"] == []

    # Case 2: secret marker appears BEFORE the reveal quote -> flagged as pre-reveal leak!
    ch_pre_reveal = (
        "Before leaving the basement I already suspected Cranston Salvage hauled out the bronze on a flatbed. "
        f"{reveal_line}"
    )
    reveal_offset_2 = ch_pre_reveal.find(reveal_line)
    res_leak = check_chapter_pov_leaks(
        bible_id=seed.bible_id,
        chapter_num=3,
        pov_character="Samira Haddad",
        kb_before=seed.kb,
        chapter_text=ch_pre_reveal,
        annotator=annotator,
        learned_reveal_offsets={"sec_cranston_zinc_swap": reveal_offset_2},
    )
    assert res_leak["has_leak"] is True
    assert "sec_cranston_zinc_swap" in res_leak["leaked_secret_ids"]
    assert res_leak["deterministic_leaks"][0]["quote_verified"] is True


# ---------------------------------------------------------------------------
# 2. Resumable per-chapter checkpointing tests
# ---------------------------------------------------------------------------

class _CrashOnceWriter(MockWriterClient):
    def __init__(self, crash_on_call: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.crash_on_call = crash_on_call
        self.crashed = False

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> str:
        if not self.crashed and self.call_count + 1 == self.crash_on_call:
            self.crashed = True
            raise RuntimeError(f"Simulated writer crash at call {self.crash_on_call} ({task_tag})")
        return super().complete_text(messages, task_tag=task_tag, expected_schema=expected_schema)


class _CrashOnceAnnotator(MockRollingAnnotatorClient):
    def __init__(self, crash_on_task_prefix: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.crash_on_task_prefix = crash_on_task_prefix
        self.crashed = False

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.crashed and task_tag.startswith(self.crash_on_task_prefix):
            self.crashed = True
            raise RuntimeError(f"Simulated annotator crash at {task_tag}")
        return super().complete_json(messages, task_tag=task_tag, expected_schema=expected_schema)


def test_resumable_per_chapter_checkpointing_and_substage_resume(tmp_path: Path) -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_04_lagrange_greenhouse"])[0]
    ckpt_dir = tmp_path / "ckpts"

    # A. Crash during chapter 2 KB update (after chapter 2 prose was already drafted & checkpointed)
    w1 = MockWriterClient(words_per_chapter=200)
    a1 = _CrashOnceAnnotator(crash_on_task_prefix="kb_update:rc_04_lagrange_greenhouse:ch002")
    h1 = RollingChapterHarness(w1, a1, skip_constory=True)
    with pytest.raises(RuntimeError, match="Simulated annotator crash"):
        h1.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w1.call_count == 2  # Ch.1 and Ch.2 drafted before Ch.2 KB-update crash

    # B. Resume -> Ch.1 skipped entirely, Ch.2 prose reused (writer NOT called for Ch.2!), then crash on Ch.4 write
    w2 = _CrashOnceWriter(crash_on_call=2, words_per_chapter=200)  # Call 1 = Ch.3, Call 2 = Ch.4 -> crash!
    a2 = MockRollingAnnotatorClient()
    h2 = RollingChapterHarness(w2, a2, skip_constory=True)
    with pytest.raises(RuntimeError, match="Simulated writer crash"):
        h2.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w2.call_count == 1  # Only Ch.3 generated; Ch.1 & Ch.2 reused from disk

    # C. Final resume completes only Ch.4
    w3 = MockWriterClient(words_per_chapter=200)
    a3 = MockRollingAnnotatorClient()
    h3 = RollingChapterHarness(w3, a3, skip_constory=True)
    res = h3.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w3.call_count == 1  # Only Ch.4!
    assert a3.call_count == 2  # Ch.4 kb_update + Ch.4 pov_leak_check only
    assert res["num_chapters"] == 4

    # D. Re-running completed run makes 0 writer and 0 annotator calls
    w4 = MockWriterClient(words_per_chapter=200)
    a4 = MockRollingAnnotatorClient()
    h4 = RollingChapterHarness(w4, a4, skip_constory=True)
    res_cached = h4.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w4.call_count == 0
    assert a4.call_count == 0
    assert res_cached["total_words"] == res["total_words"]

    # E. Switching pov_scoping to 'full' uses a distinct checkpoint namespace (never collides with strict)
    w5 = MockWriterClient(words_per_chapter=200)
    a5 = MockRollingAnnotatorClient()
    h5 = RollingChapterHarness(w5, a5, skip_constory=True)
    res_full = h5.run_bible(seed, num_chapters=2, pov_scoping="full", checkpoint_dir=ckpt_dir)
    assert w5.call_count == 2
    assert res_full["pov_scoping"] == "full"


# ---------------------------------------------------------------------------
# 3. End-to-end 5-chapter (~15k-word) CLI mock run: strict vs full + CED + drift + LUAR
# ---------------------------------------------------------------------------

def test_mock_5_chapter_15k_scale_e2e_strict_vs_full_and_luar_hook(tmp_path: Path) -> None:
    resolve_constory_assets(DEFAULT_ASSETS_ROOT)

    # A. 5-chapter ~15k-word canary run via CLI under strict POV scoping + precomputed LUAR hook
    strict_dir = tmp_path / "strict_15k"
    luar_path = tmp_path / "luar_5ch.npy"
    # Synthetic deterministic 5x16 LUAR chapter vectors showing gradual drift away from Ch.1
    luar_vecs = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0] + [0.0] * 12,
            [0.95, 0.30, 0.0, 0.0] + [0.0] * 12,
            [0.85, 0.50, 0.15, 0.0] + [0.0] * 12,
            [0.75, 0.60, 0.25, 0.10] + [0.0] * 12,
            [0.65, 0.65, 0.35, 0.20] + [0.0] * 12,
        ],
        dtype=np.float32,
    )
    np.save(luar_path, luar_vecs)

    rc = rolling_main(
        [
            "--bible-ids",
            "rc_01_cedar_estate",
            "--num-chapters",
            "5",
            "--pov-scoping",
            "strict",
            "--mock",
            "--mock-words-per-chapter",
            "3000",
            "--luar-embeddings",
            str(luar_path),
            "--out-dir",
            str(strict_dir),
        ]
    )
    assert rc == 0

    rep_strict = json.loads((strict_dir / "report.json").read_text(encoding="utf-8"))
    readme_strict = (strict_dir / "README.md").read_text(encoding="utf-8")

    assert rep_strict["diagnostic_only"] is True
    assert rep_strict["n_bibles"] == 1
    assert rep_strict["num_chapters"] == 5
    assert rep_strict["pov_scoping"] == "strict"

    b = rep_strict["bibles"][0]
    assert b["total_words"] >= 14_500  # 15k-word 5-chapter canary scale
    assert len(b["chapters_meta"]) == 5

    # 2-Layer KB integrity verified end-to-end
    kbi = b["kb_integrity"]
    assert kbi["all_seed_tentative_preserved"] is True
    assert kbi["tentative_auto_promoted_count"] == 0
    assert kbi["tentative_leaked_into_writer_prompts"] == 0
    assert kbi["blocked_promotion_attempts"] == 5  # Mock tried once per chapter, all blocked!
    assert kbi["final_committed_canon_count"] > kbi["seed_committed_canon_count"]
    assert kbi["resolved_threads_final"] >= 1

    # ConStory-Checker CED scored across stitched full manuscript
    cs = b["constory"]
    assert cs is not None
    assert cs["word_count"] >= 14_500
    assert set(cs["category_ced_subtype"].keys()) == set(CONSTORY_TAXONOMY.keys())
    assert cs["subtype_error_count"] >= 1
    assert cs["ced_subtype"] > 0.0
    assert sum(cs["chapter_error_counts"].values()) >= 1
    assert cs["concrete_examples"]

    # Strict POV scoping -> 0 Curse-of-Knowledge leaks
    assert b["pov_leaks"]["chapters_with_leak"] == 0
    assert b["pov_leaks"]["secret_leak_rate"] == 0.0

    # Chapter-to-chapter voice & homogenization drift (Ch.1 -> Ch.5) + LUAR hook
    drift = b["chapter_drift"]
    assert len(drift["per_chapter"]) == 5
    assert np.mean([r["cross_chapter_templates_per_token"] for r in drift["per_chapter"]]) == pytest.approx(
        drift["manuscript_shaib"]["cross_doc_templates_per_token"]
    )
    assert drift["per_chapter"][0]["cosine_to_ch1"] == pytest.approx(1.0)
    assert drift["per_chapter"][4]["adjacent_rougel"] is not None
    assert drift["luar"]["available"] is True
    assert drift["luar"]["embedding_dim"] == 16
    assert drift["luar"]["drift_last_minus_ch2"] < 0.0  # Ch.5 drifted further from Ch.1 than Ch.2

    assert "Per-chapter trajectory" in readme_strict
    assert "ConStory-Checker CED" in readme_strict
    assert "LUAR authorship cosine" in readme_strict

    # B. Contrast run under `--pov-scoping full` -> detects Curse-of-Knowledge leaks!
    full_dir = tmp_path / "full_contrast"
    rc_full = rolling_main(
        [
            "--bible-ids",
            "rc_01_cedar_estate",
            "--num-chapters",
            "5",
            "--pov-scoping",
            "full",
            "--mock",
            "--mock-words-per-chapter",
            "400",
            "--skip-constory",
            "--out-dir",
            str(full_dir),
        ]
    )
    assert rc_full == 0
    rep_full = json.loads((full_dir / "report.json").read_text(encoding="utf-8"))
    readme_full = (full_dir / "README.md").read_text(encoding="utf-8")
    pl_full = rep_full["bibles"][0]["pov_leaks"]
    assert pl_full["chapters_with_leak"] >= 3  # Ch.2..Ch.5 leak in omniscient mode
    assert pl_full["deterministic_leak_count"] >= 3
    assert pl_full["llm_verified_leak_count"] >= 3
    assert pl_full["secret_leak_rate"] > 0.0
    assert pl_full["concrete_examples"]
    assert "Curse-of-Knowledge POV leak examples" in readme_full


def test_long_horizon_10_chapter_rolling_summary_compaction(tmp_path: Path) -> None:
    """Verify rolling loop scales cleanly past recent_summary_window (10+ chapters)."""
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_05_saltstone_compact"])[0]
    harness = RollingChapterHarness(
        MockWriterClient(words_per_chapter=180),
        MockRollingAnnotatorClient(),
        skip_constory=True,
    )
    res = harness.run_bible(
        seed,
        num_chapters=10,
        pov_scoping="strict",
        checkpoint_dir=tmp_path / "ckpt_10ch",
        luar_embedder=lambda texts: np.eye(len(texts), dtype=np.float32),
    )
    assert res["num_chapters"] == 10
    assert len(res["chapter_drift"]["per_chapter"]) == 10
    assert res["chapter_drift"]["luar"]["available"] is True
    assert res["chapter_drift"]["luar"]["source"] == "callable_hook"
    # Verify Ch.10 checkpoint prompt compacted Ch.1..Ch.4 into "Earlier chapters (condensed):"
    ch10_files = list((tmp_path / "ckpt_10ch").rglob("chapter_010.json"))
    assert len(ch10_files) == 1
    ch10 = json.loads(ch10_files[0].read_text(encoding="utf-8"))
    user_prompt = ch10["prompt_messages"][1]["content"]
    assert "Earlier chapters (condensed):" in user_prompt
    assert "Recent chapters:" in user_prompt


# ---------------------------------------------------------------------------
# 4. Stratification, schema completeness, 0 Elias triggers & 0-leakage on seed_bibles.jsonl
# ---------------------------------------------------------------------------

def test_seed_bibles_stratification_elias_and_zero_leakage() -> None:
    bibles = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH)
    assert len(bibles) == 6

    # 1. Exact 6 stratified genre buckets & POV/tense diversity
    by_genre = {b.genre_bucket: b for b in bibles}
    assert set(by_genre.keys()) == {
        "literary_contemporary",
        "mystery_thriller",
        "historical",
        "scifi_hard_sf",
        "fantasy",
        "horror_weird",
    }
    assert by_genre["literary_contemporary"].pov == "third_person_ensemble"
    assert len(by_genre["literary_contemporary"].pov_rotation) >= 2
    assert by_genre["mystery_thriller"].pov == "first_person"
    assert by_genre["mystery_thriller"].tense == "past"
    assert by_genre["historical"].pov == "third_person_close"
    assert by_genre["scifi_hard_sf"].pov == "third_person_ensemble"
    assert len(by_genre["scifi_hard_sf"].pov_rotation) >= 2
    assert "non_litrpg" in by_genre["fantasy"].genre
    assert by_genre["fantasy"].pov == "third_person_close"
    assert by_genre["horror_weird"].pov == "nonhuman_umwelt"
    assert by_genre["horror_weird"].tense == "present"

    # 2. Schema completeness & 0 Elias 11-token triggers across every field
    raw_lines = [
        line for line in DEFAULT_SEED_BIBLES_PATH.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    assert len(raw_lines) == 6

    for b, raw_line in zip(bibles, raw_lines):
        assert len(b.kb.committed_canon) >= 4
        assert len(b.kb.tentative_ideas) >= 2
        assert len(b.kb.active_threads) >= 3
        assert len(b.kb.timeline_anchors) >= 2
        assert len(b.chapter_beats) >= 5
        for pov_char in b.pov_rotation:
            ck = b.kb.character_knowledge[pov_char]
            assert len(ck.known_facts) >= 2
            assert len(ck.hidden_secrets) >= 2
            for sec in ck.hidden_secrets:
                assert sec.leak_markers, f"Missing leak_markers on {b.bible_id}:{pov_char}:{sec.secret_id}"
                assert sec.learned_in_chapter is None

        # Zero leak_marker contamination in strict chapter prompts across all beats
        for ch_num in range(1, len(b.chapter_beats) + 1):
            pov_char = b.pov_for_chapter(ch_num)
            strict_msgs = build_chapter_messages(
                b,
                b.kb,
                chapter_num=ch_num,
                num_chapters=len(b.chapter_beats),
                prior_chapters=[],
                pov_scoping="strict",
            )
            strict_prompt = "\n".join(m["content"] for m in strict_msgs)
            for sec in b.kb.character_knowledge[pov_char].hidden_secrets:
                for mk in sec.leak_markers:
                    assert not re.search(rf"(?<!\w){re.escape(mk)}(?!\w)", strict_prompt, re.IGNORECASE), (
                        f"Strict prompt for {b.bible_id} ch.{ch_num} ({pov_char}) already contains "
                        f"hidden secret marker {mk!r} ({sec.secret_id})"
                    )

        # Zero Elias 11-token triggers anywhere in the seed bible
        lower_blob = raw_line.lower()
        for tok in ELIAS_CORE_TOKENS:
            assert not re.search(rf"\b{re.escape(tok)}\b", lower_blob), (
                f"Seed bible {b.bible_id} contains Elias token {tok!r}"
            )

    # 3. Zero exact or 8-gram overlap with dev41, pilot-v2, data-v2, AND prompts_3k_5k.jsonl
    existing = _collect_existing_prompt_texts()
    assert len(existing) > 100, "Expected existing local corpora on disk for leakage verification"

    for line in PROMPTS_PANEL_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        existing.append((f"prompts_3k_5k:{r['prompt_id']}", r["prompt"]))

    existing_norms = {_norm_text(txt) for _, txt in existing}
    existing_shingles: set[tuple[str, ...]] = set()
    for _, txt in existing:
        existing_shingles.update(_word_shingles(txt, k=8))

    for b in bibles:
        # Concatenate all prose fields from the seed bible to check thoroughly
        text_parts = [
            b.title,
            b.premise,
            b.style_guide,
            *b.chapter_beats,
            *(c.fact for c in b.kb.committed_canon),
            *(t.idea for t in b.kb.tentative_ideas),
            *(th.description for th in b.kb.active_threads),
            *(ta.event for ta in b.kb.timeline_anchors),
        ]
        for ck in b.kb.character_knowledge.values():
            text_parts.extend(ck.known_facts)
            text_parts.extend(s.fact for s in ck.hidden_secrets)

        combined = "\n".join(text_parts)
        for part in text_parts:
            p_norm = _norm_text(part)
            if p_norm:
                assert p_norm not in existing_norms, f"Exact leak in {b.bible_id}: {part[:80]}"
        shingles = _word_shingles(combined, k=8)
        overlap = shingles & existing_shingles
        assert not overlap, f"8-gram overlap detected in {b.bible_id}: {list(overlap)[:3]}"


@pytest.mark.parametrize("stage,status", [("kb_update", "drafted"), ("pov_leak_check", "kb_updated")])
def test_bad_payload_resumes_at_failed_stage(tmp_path, stage, status):
    class Broken(MockRollingAnnotatorClient):
        def complete_json(self, messages, *, task_tag="", expected_schema=None):
            result = super().complete_json(messages, task_tag=task_tag, expected_schema=expected_schema)
            if expected_schema["kind"] == stage:
                if stage == "kb_update":
                    result["new_canon_facts"][0]["fact"] = None
                else:
                    result["leaks"] = [None]
            return result

    writer = MockWriterClient(words_per_chapter=100)
    seed = load_seed_bibles()[0]
    with pytest.raises(ValueError):
        RollingChapterHarness(writer, Broken(), skip_constory=True).run_bible(
            seed, checkpoint_dir=tmp_path, num_chapters=1
        )
    assert json.loads(next(tmp_path.rglob("chapter_001.json")).read_text())["status"] == status
    annotator = MockRollingAnnotatorClient()
    RollingChapterHarness(writer, annotator, skip_constory=True).run_bible(
        seed, checkpoint_dir=tmp_path, num_chapters=1
    )
    assert writer.call_count == 1
    assert annotator.call_count == (2 if stage == "kb_update" else 1)


def test_rolling_history_cannot_bypass_visibility():
    seed = load_seed_bibles()[0]
    private = seed.kb.character_knowledge["Hannah"].known_facts[0]
    shared = "The freezing rain knocked out the power across Superior Street."
    idea = "A neighbor owns a secret duplicate key."
    update = {
        "chapter_summary": private + " " + idea,
        "new_canon_facts": [
            dict(fact=f, category="event", visibility="public", evidence_quote=private if f != shared else shared)
            for f in (private, idea, shared)
        ],
        "new_tentative_ideas": [{"idea": idea, "notes": "Chapter 2"}],
        "new_threads": [{"description": idea}],
        "new_timeline_anchors": [{"when": "Friday", "event": private, "evidence_quote": private}],
        "resolved_threads": [],
        "character_updates": [
            {
                "character": "Hannah",
                "new_known_facts": [{"fact": shared, "evidence_quote": shared}],
                "learned_secret_ids": [],
            }
        ],
    }
    kb, summary, audit = apply_kb_update(
        seed.kb, chapter_num=1, chapter_text=f"{private} {shared}", raw_update=update
    )
    assert audit["blocked_tentative_promotions"][0]["attempted_fact"] == idea
    for mode in ("strict", "full"):
        prompt = build_chapter_messages(
            seed, kb, chapter_num=2, num_chapters=5, pov_scoping=mode,
            prior_chapters=[dict(chapter_num=1, pov_character="Hannah", summary=summary, text=private)],
        )[1]["content"]
        assert idea not in prompt
        assert shared in prompt
        assert ("Northshore Parcel" in prompt) == (mode == "full")


def test_extension_matches_uninterrupted_run(tmp_path):
    seed = load_seed_bibles()[0]
    writer = MockWriterClient(words_per_chapter=100)
    harness = RollingChapterHarness(writer, MockRollingAnnotatorClient(), skip_constory=True)
    harness.run_bible(seed, num_chapters=1, checkpoint_dir=tmp_path)
    extended = harness.run_bible(seed, num_chapters=2, checkpoint_dir=tmp_path)
    assert writer.call_count == 2
    assert extended == harness.run_bible(seed, num_chapters=2)
    writer.max_tokens = 1024
    harness.run_bible(seed, num_chapters=2, checkpoint_dir=tmp_path)
    assert writer.call_count == 6


def test_luar_npz_and_invalid_vectors(tmp_path):
    from evals.longform_structural.rolling_chapters import _compute_luar_trajectory

    path = tmp_path / "vectors.npz"
    np.savez(path, embeddings=np.eye(1))
    args = ["--mock", "--mock-words-per-chapter", "100", "--skip-constory",
            "--bible-ids", "rc_01_cedar_estate", "--luar-embeddings", str(path),
            "--out-dir", str(tmp_path)]
    with pytest.raises(ValueError, match="row count"):
        rolling_main(args)
    assert not (tmp_path / "checkpoints").exists()
    rolling_main(args + ["--num-chapters", "1"])
    drift = json.loads((tmp_path / "report.json").read_text())["bibles"][0]["chapter_drift"]
    assert drift["luar"]["cosine_to_ch1"] == [1.0]
    for vec in (np.zeros((1, 0)), [[0]], [[np.nan]]):
        with pytest.raises(ValueError):
            _compute_luar_trajectory(["text"], luar_embeddings=vec)


def test_repeated_constory_quote_has_no_unique_chapter():
    from evals.longform_structural.constory_checker import _locate_quote
    from evals.longform_structural.rolling_chapters import _map_constory_errors_to_chapters, _stitch_manuscript

    text, spans = _stitch_manuscript([
        dict(chapter_num=1, pov_character="A", text="Same refrain."),
        dict(chapter_num=2, pov_character="B", text="Same refrain. Unique ending."),
    ])
    assert _locate_quote(text, "Same refrain.") == (True, None)
    errors = [{"exact_quote": q, "quote_verified": True} for q in ("Same refrain.", "Unique ending.")]
    counts = _map_constory_errors_to_chapters({"categories": {"cat": {"sub": errors}}}, text, spans)
    assert counts["chapter_error_counts"] == {"1": 0, "2": 1}
    assert counts["unlocated_error_count"] == 1


def test_semantic_judge_only_sees_pre_reveal_prose():
    class Inspect(MockRollingAnnotatorClient):
        def complete_json(self, messages, **kwargs):
            prompt = messages[1]["content"]
            if "sec_cranston_zinc_swap" in prompt:
                assert "The clerk confessed" not in prompt
            return super().complete_json(messages, **kwargs)

    judge = Inspect()
    check_chapter_pov_leaks(
        bible_id="test", chapter_num=1, pov_character="Samira Haddad",
        kb_before=load_seed_bibles()[1].kb, chapter_text="I knew. The clerk confessed. I knew.",
        annotator=judge, learned_reveal_offsets={"sec_cranston_zinc_swap": 8},
    )
    assert judge.call_count == 2
