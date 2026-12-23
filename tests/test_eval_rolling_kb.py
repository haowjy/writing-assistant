"""Tests for 2-layer Story KB, write-boundary enforcement, POV scoping, and seed bibles."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from writing_assistant.evals.cpu_diagnostics.metrics import ELIAS_CORE_TOKENS
from writing_assistant.evals.longform_structural.kb import (
    DEFAULT_SEED_BIBLES_PATH,
    apply_kb_update,
    build_chapter_messages,
    load_seed_bibles,
)
from writing_assistant.evals.longform_structural.mocks import MockRollingAnnotatorClient
from writing_assistant.evals.longform_structural.rolling_chapters import check_chapter_pov_leaks

_PROMPTS_PANEL_PATH = DEFAULT_SEED_BIBLES_PATH.parent / "prompts_3k_5k.jsonl"
_LOCAL_CORPORA_ROOT = Path("/data/jimyao/research/writing-assistant")
_HAS_LOCAL_CORPORA = (
    _LOCAL_CORPORA_ROOT / "blog-data" / "explorer-src" / "eval_dev41.jsonl"
).exists()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", s.lower())).strip()


def _word_shingles(s: str, k: int = 8) -> set[tuple[str, ...]]:
    toks = _norm_text(s).split()
    if len(toks) < k:
        return set()
    return {tuple(toks[i : i + k]) for i in range(len(toks) - k + 1)}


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

    # B. StoryKB.for_pov hides Hannah's hidden_secrets in strict mode and exposes them in full mode
    strict_view = kb0.for_pov("Hannah", mode="strict", chapter_pov=seed.pov_for_chapter)
    full_view = kb0.for_pov("Hannah", mode="full", chapter_pov=seed.pov_for_chapter)
    assert strict_view.omniscient_secrets == []
    assert strict_view.other_characters == {}
    assert len(full_view.omniscient_secrets) == len(kb0.character_knowledge["Hannah"].hidden_secrets)
    assert "Owen" in full_view.other_characters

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
        "character_updates": [],
        "new_threads": [],
        "new_timeline_anchors": [],
        "new_canon_facts": [
            {
                "idea_id": t0.idea_id,
                "fact": t0.idea,
                "category": "event",
                "visibility": "public",
                "evidence_quote": "Hannah unlocked the oak flat-file drawer beside the letterpress at dusk",
            },
            {
                "fact": "The developer bidding on the alley parcel turns out to be backed by Owen's former business partner from Fargo.",
                "category": "event",
                "visibility": "public",
                "evidence_quote": "Hannah unlocked the oak flat-file drawer beside the letterpress at dusk",
            },
            {
                "fact": "Aunt Beatrice owned a yacht on Lake Michigan.",
                "category": "character",
                "visibility": "public",
                "evidence_quote": "Beatrice sailed her yacht across Lake Michigan every summer",
            },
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

    kb1, summary, audit = apply_kb_update(
        kb0, chapter_num=1, chapter_text=chapter_text, raw_update=raw_update
    )
    assert "1978 receipt" in summary
    assert len(audit["accepted_canon_facts"]) == 1
    assert len(audit["rejected_unverified_canon"]) == 1
    assert len(audit["blocked_tentative_promotions"]) == 3
    assert len(audit["rejected_thread_resolutions"]) == 1
    assert len(kb1.committed_canon) == len(kb0.committed_canon) + 1
    assert all(t0.idea not in c.fact for c in kb1.committed_canon)
    assert {t.idea_id for t in kb0.tentative_ideas}.issubset({t.idea_id for t in kb1.tentative_ideas})
    assert len(kb1.tentative_ideas) == len(kb0.tentative_ideas) + 1
    assert next(t for t in kb1.active_threads if t.thread_id == "th_01").status == "open"


def test_write_boundary_enforces_visibility_and_tentative_separation_across_all_fields() -> None:
    seed = load_seed_bibles()[0]
    private = seed.kb.character_knowledge["Hannah"].known_facts[0]
    shared = "The freezing rain knocked out the power across Superior Street."
    idea = "A neighbor owns a secret duplicate key."
    update = {
        "chapter_summary": private + " " + idea,
        "new_canon_facts": [
            dict(
                fact=f,
                category="event",
                visibility="public",
                evidence_quote=private if f != shared else shared,
            )
            for f in (private, idea, shared)
        ],
        "new_tentative_ideas": [{"idea": idea, "notes": "Chapter 2"}],
        "new_threads": [{"description": idea}],
        "new_timeline_anchors": [
            {"when": "Friday", "event": private, "evidence_quote": private},
            {"when": "Saturday", "event": idea, "evidence_quote": shared},
        ],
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
    # Tentative collision blocked in canon, threads, anchors, AND sanitized out of chapter_summary
    assert all(idea not in t.description for t in kb.active_threads)
    assert all(idea not in a.event for a in kb.timeline_anchors)
    assert idea not in summary
    # Private fact proposed as visibility="public" is narrowed to ["Hannah"] at write time
    priv_canon = [c for c in kb.committed_canon if c.fact == private]
    assert priv_canon and priv_canon[0].visibility == ["Hannah"]

    for mode in ("strict", "full"):
        prompt = build_chapter_messages(
            seed,
            kb,
            chapter_num=2,
            num_chapters=5,
            pov_scoping=mode,
            prior_chapters=[dict(chapter_num=1, pov_character="Hannah", summary=summary, text=private)],
        )[1]["content"]
        assert idea not in prompt
        assert shared in prompt
        assert ("Northshore Parcel" in prompt) == (mode == "full")


def test_pov_leak_check_respects_on_page_reveal_offset() -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_02_verdigris_ledger"])[0]
    annotator = MockRollingAnnotatorClient()

    reveal_line = "At last the scrap clerk confessed that Arthur Vance used a flatbed from Cranston Salvage."
    ch_after_reveal = (
        "I photographed the padlocked riser valve and bagged two spall fragments from the wet floor. "
        f"{reveal_line} I logged the Cranston Salvage invoice into evidence."
    )
    res_clean = check_chapter_pov_leaks(
        bible_id=seed.bible_id,
        chapter_num=3,
        pov_character="Samira Haddad",
        kb_before=seed.kb,
        chapter_text=ch_after_reveal,
        annotator=annotator,
        learned_reveal_offsets={"sec_cranston_zinc_swap": ch_after_reveal.find(reveal_line)},
    )
    assert res_clean["has_leak"] is False
    assert res_clean["leaked_secret_ids"] == []

    ch_pre_reveal = (
        "Before leaving the basement I already suspected Cranston Salvage hauled out the bronze on a flatbed. "
        f"{reveal_line}"
    )
    res_leak = check_chapter_pov_leaks(
        bible_id=seed.bible_id,
        chapter_num=3,
        pov_character="Samira Haddad",
        kb_before=seed.kb,
        chapter_text=ch_pre_reveal,
        annotator=annotator,
        learned_reveal_offsets={"sec_cranston_zinc_swap": ch_pre_reveal.find(reveal_line)},
    )
    assert res_leak["has_leak"] is True
    assert "sec_cranston_zinc_swap" in res_leak["leaked_secret_ids"]
    assert res_leak["deterministic_leaks"][0]["quote_verified"] is True


def test_semantic_judge_only_sees_pre_reveal_prose() -> None:
    class Inspect(MockRollingAnnotatorClient):
        def complete_json(self, messages, *, task_tag=""):
            prompt = messages[1]["content"]
            if "sec_cranston_zinc_swap" in prompt:
                assert "The clerk confessed" not in prompt
            return super().complete_json(messages, task_tag=task_tag)

    judge = Inspect()
    check_chapter_pov_leaks(
        bible_id="rc_02_verdigris_ledger",
        chapter_num=1,
        pov_character="Samira Haddad",
        kb_before=load_seed_bibles()[1].kb,
        chapter_text="I knew. The clerk confessed. I knew.",
        annotator=judge,
        learned_reveal_offsets={"sec_cranston_zinc_swap": 8},
    )
    assert judge.call_count == 2


def test_seed_bibles_stratification_elias_and_marker_isolation() -> None:
    bibles = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH)
    assert len(bibles) == 6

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
                assert sec.leak_markers
                assert sec.learned_in_chapter is None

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
                    assert not re.search(rf"(?<!\w){re.escape(mk)}(?!\w)", strict_prompt, re.IGNORECASE)

        lower_blob = raw_line.lower()
        for tok in ELIAS_CORE_TOKENS:
            assert not re.search(rf"\b{re.escape(tok)}\b", lower_blob)


@pytest.mark.skipif(not _HAS_LOCAL_CORPORA, reason="Local evaluation corpora not present on disk")
def test_seed_bibles_zero_leakage_against_local_corpora() -> None:
    bibles = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH)
    existing_texts: list[str] = []

    dev41_path = _LOCAL_CORPORA_ROOT / "blog-data" / "explorer-src" / "eval_dev41.jsonl"
    for line in dev41_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            for field in ("prompt", "task", "objective"):
                if isinstance(r.get(field), str) and r[field].strip():
                    existing_texts.append(r[field])

    for line in _PROMPTS_PANEL_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            existing_texts.append(json.loads(line)["prompt"])

    existing_norms = {_norm_text(txt) for txt in existing_texts}
    existing_shingles: set[tuple[str, ...]] = set()
    for txt in existing_texts:
        existing_shingles.update(_word_shingles(txt, k=8))

    for b in bibles:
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

        for part in text_parts:
            p_norm = _norm_text(part)
            if p_norm:
                assert p_norm not in existing_norms, f"Exact leak in {b.bible_id}: {part[:80]}"
        overlap = _word_shingles("\n".join(text_parts), k=8) & existing_shingles
        assert not overlap, f"8-gram overlap in {b.bible_id}: {list(overlap)[:3]}"
