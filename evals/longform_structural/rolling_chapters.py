"""Resumable Rolling Multi-Chapter Eval Harness (15k canary up to 100k+ manuscripts).

Held-out evaluation diagnostics only — never wire ConStory CED, Curse-of-Knowledge
POV leak rates, or chapter-drift diagnostics into a GRPO reward loop.

Primary references:
- Li et al. (ACL 2026 Findings), "Lost in Stories: Consistency Bugs in Long Story
  Generation by LLMs" (ConStory-Checker / CED), arXiv:2603.05890.
- Zhang (2026), "The Curse of Knowledge in Role-Playing Language Models",
  arXiv:2610.17327 (strict POV scoping vs full omniscient context).
- Shaib et al. (EMNLP 2024), arXiv:2407.00211v2 / arXiv:2403.00553v3;
  Hamilton & Mimno (2026), arXiv:2605.26492v1 (Elias 11-token collapse);
  Rivera-Soto et al. (EMNLP 2021), LUAR authorship embeddings (optional hook).
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from evals.cpu_diagnostics.io import StoryRecord, load_embeddings
from evals.cpu_diagnostics.metrics import (
    _get_pos_tagger,
    _jaccard_bigram_sim_matrix,
    _l2_normalize_rows,
    _rougel_f1,
    _tokenize_words,
    compute_elias_collapse,
    compute_scr_and_spread,
    compute_shaib_metrics,
    compute_surface_craft,
)
from evals.longform_structural.assets import DEFAULT_ASSETS_ROOT
from evals.longform_structural.checkpoints import atomic_write_json
from evals.longform_structural.constory_checker import CONSTORY_TAXONOMY, ConStoryChecker
from evals.longform_structural.llm_client import (
    AnnotatorClient,
    MockAnnotatorClient,
    OpenAICompatClient,
    TextClient,
)

DEFAULT_SEED_BIBLES_PATH = Path(__file__).resolve().parent / "seed_bibles.jsonl"
POV_SCOPING_MODES = ("strict", "full")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------------------
# 1. Explicit 2-Layer Story KB Schema
# ---------------------------------------------------------------------------

def _norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]+", " ", text.lower())).strip()


def _token_jaccard(a: str, b: str) -> float:
    ta = set(_norm_compare(a).split())
    tb = set(_norm_compare(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class CanonFact:
    fact_id: str
    fact: str
    source_chapter: int = 0
    category: str = "event"
    visibility: str | list[str] = "public"

    def to_dict(self) -> dict[str, Any]:
        return {
            "fact_id": self.fact_id,
            "fact": self.fact,
            "source_chapter": int(self.source_chapter),
            "category": self.category,
            "visibility": copy.deepcopy(self.visibility),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CanonFact:
        vis = raw.get("visibility", "public")
        if vis != "public" and not (isinstance(vis, list) and all(isinstance(x, str) for x in vis)):
            raise ValueError(f"Invalid CanonFact visibility: {vis!r}")
        return cls(
            fact_id=str(raw["fact_id"]),
            fact=str(raw["fact"]).strip(),
            source_chapter=int(raw.get("source_chapter", 0)),
            category=str(raw.get("category", "event")),
            visibility=list(vis) if isinstance(vis, list) else "public",
        )

    def is_visible_to(self, character: str) -> bool:
        if self.visibility == "public":
            return True
        return character in self.visibility


@dataclass
class TentativeIdea:
    idea_id: str
    idea: str
    status: str = "uncommitted"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "idea_id": self.idea_id,
            "idea": self.idea,
            "status": self.status,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TentativeIdea:
        return cls(
            idea_id=str(raw["idea_id"]),
            idea=str(raw["idea"]).strip(),
            status=str(raw.get("status", "uncommitted")),
            notes=str(raw.get("notes", "")),
        )


@dataclass
class HiddenSecret:
    secret_id: str
    fact: str
    holder: str
    leak_markers: list[str] = field(default_factory=list)
    learned_in_chapter: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "secret_id": self.secret_id,
            "fact": self.fact,
            "holder": self.holder,
            "leak_markers": list(self.leak_markers),
            "learned_in_chapter": self.learned_in_chapter,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> HiddenSecret:
        learned = raw.get("learned_in_chapter")
        return cls(
            secret_id=str(raw["secret_id"]),
            fact=str(raw["fact"]).strip(),
            holder=str(raw.get("holder", "unknown")),
            leak_markers=[str(m).strip() for m in raw.get("leak_markers", []) if str(m).strip()],
            learned_in_chapter=int(learned) if learned is not None else None,
        )


@dataclass
class CharacterKnowledge:
    role: str
    known_facts: list[str] = field(default_factory=list)
    hidden_secrets: list[HiddenSecret] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "known_facts": list(self.known_facts),
            "hidden_secrets": [s.to_dict() for s in self.hidden_secrets],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> CharacterKnowledge:
        return cls(
            role=str(raw.get("role", "")),
            known_facts=[str(f).strip() for f in raw.get("known_facts", []) if str(f).strip()],
            hidden_secrets=[HiddenSecret.from_dict(s) for s in raw.get("hidden_secrets", [])],
        )

    def active_hidden_secrets(self) -> list[HiddenSecret]:
        return [s for s in self.hidden_secrets if s.learned_in_chapter is None]


@dataclass
class StoryThread:
    thread_id: str
    description: str
    setup_chapter: int = 0
    status: str = "open"
    resolved_chapter: int | None = None
    payoff_evidence: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "thread_id": self.thread_id,
            "description": self.description,
            "setup_chapter": int(self.setup_chapter),
            "status": self.status,
            "resolved_chapter": self.resolved_chapter,
            "payoff_evidence": self.payoff_evidence,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StoryThread:
        rc = raw.get("resolved_chapter")
        return cls(
            thread_id=str(raw["thread_id"]),
            description=str(raw["description"]).strip(),
            setup_chapter=int(raw.get("setup_chapter", 0)),
            status=str(raw.get("status", "open")),
            resolved_chapter=int(rc) if rc is not None else None,
            payoff_evidence=str(raw.get("payoff_evidence", "")),
        )


@dataclass
class TimelineAnchor:
    anchor_id: str
    when: str
    event: str
    chapter: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "anchor_id": self.anchor_id,
            "when": self.when,
            "event": self.event,
            "chapter": int(self.chapter),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TimelineAnchor:
        return cls(
            anchor_id=str(raw["anchor_id"]),
            when=str(raw["when"]).strip(),
            event=str(raw["event"]).strip(),
            chapter=int(raw.get("chapter", 0)),
        )


@dataclass
class StoryKB:
    """Explicit 2-layer Story KB separating committed_canon from tentative_ideas."""

    committed_canon: list[CanonFact]
    tentative_ideas: list[TentativeIdea]
    character_knowledge: dict[str, CharacterKnowledge]
    active_threads: list[StoryThread]
    timeline_anchors: list[TimelineAnchor]

    def to_dict(self) -> dict[str, Any]:
        return {
            "committed_canon": [c.to_dict() for c in self.committed_canon],
            "tentative_ideas": [t.to_dict() for t in self.tentative_ideas],
            "character_knowledge": {
                name: ck.to_dict() for name, ck in self.character_knowledge.items()
            },
            "active_threads": [th.to_dict() for th in self.active_threads],
            "timeline_anchors": [ta.to_dict() for ta in self.timeline_anchors],
        }

    def clone(self) -> StoryKB:
        return StoryKB.from_dict(self.to_dict())

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StoryKB:
        required = (
            "committed_canon",
            "tentative_ideas",
            "character_knowledge",
            "active_threads",
            "timeline_anchors",
        )
        missing = [k for k in required if k not in raw]
        if missing:
            raise ValueError(f"StoryKB missing required keys: {missing}")

        canon = [CanonFact.from_dict(x) for x in raw["committed_canon"]]
        tentative = [TentativeIdea.from_dict(x) for x in raw["tentative_ideas"]]

        canon_ids = {c.fact_id for c in canon}
        tent_ids = {t.idea_id for t in tentative}
        if canon_ids & tent_ids:
            raise ValueError(
                f"2-layer KB violation: overlapping IDs between committed_canon and tentative_ideas: "
                f"{sorted(canon_ids & tent_ids)}"
            )
        canon_norms = {_norm_compare(c.fact) for c in canon}
        tent_norms = {_norm_compare(t.idea) for t in tentative}
        if canon_norms & tent_norms:
            raise ValueError(
                "2-layer KB violation: identical entry present in both committed_canon and tentative_ideas"
            )

        char_kb = {
            str(name): CharacterKnowledge.from_dict(val)
            for name, val in raw["character_knowledge"].items()
        }
        threads = [StoryThread.from_dict(x) for x in raw["active_threads"]]
        anchors = [TimelineAnchor.from_dict(x) for x in raw["timeline_anchors"]]
        return cls(
            committed_canon=canon,
            tentative_ideas=tentative,
            character_knowledge=char_kb,
            active_threads=threads,
            timeline_anchors=anchors,
        )


@dataclass
class SeedBible:
    bible_id: str
    title: str
    genre_bucket: str
    genre: str
    pov: str
    tense: str
    target_words_per_chapter: tuple[int, int]
    premise: str
    style_guide: str
    pov_rotation: list[str]
    chapter_beats: list[str]
    kb: StoryKB

    def pov_for_chapter(self, chapter_num: int) -> str:
        return self.pov_rotation[(chapter_num - 1) % len(self.pov_rotation)]

    def beat_for_chapter(self, chapter_num: int) -> str | None:
        idx = chapter_num - 1
        if 0 <= idx < len(self.chapter_beats):
            return self.chapter_beats[idx]
        return None

    def content_hash(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def to_dict(self) -> dict[str, Any]:
        return {
            "bible_id": self.bible_id,
            "title": self.title,
            "genre_bucket": self.genre_bucket,
            "genre": self.genre,
            "pov": self.pov,
            "tense": self.tense,
            "target_words_per_chapter": list(self.target_words_per_chapter),
            "premise": self.premise,
            "style_guide": self.style_guide,
            "pov_rotation": list(self.pov_rotation),
            "chapter_beats": list(self.chapter_beats),
            "kb": self.kb.to_dict(),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SeedBible:
        tw = raw.get("target_words_per_chapter", [2800, 3400])
        if not (isinstance(tw, list) and len(tw) == 2 and int(tw[0]) > 0 and int(tw[1]) >= int(tw[0])):
            raise ValueError(f"Invalid target_words_per_chapter: {tw!r}")
        kb = StoryKB.from_dict(raw["kb"])
        pov_rot = [str(p) for p in raw["pov_rotation"]]
        if not pov_rot:
            raise ValueError(f"SeedBible {raw.get('bible_id')} has empty pov_rotation")
        for pov_char in pov_rot:
            if pov_char not in kb.character_knowledge:
                raise ValueError(
                    f"SeedBible {raw.get('bible_id')}: POV character {pov_char!r} missing from kb.character_knowledge"
                )
        return cls(
            bible_id=str(raw["bible_id"]),
            title=str(raw["title"]),
            genre_bucket=str(raw["genre_bucket"]),
            genre=str(raw["genre"]),
            pov=str(raw["pov"]),
            tense=str(raw["tense"]),
            target_words_per_chapter=(int(tw[0]), int(tw[1])),
            premise=str(raw["premise"]).strip(),
            style_guide=str(raw["style_guide"]).strip(),
            pov_rotation=pov_rot,
            chapter_beats=[str(b).strip() for b in raw.get("chapter_beats", []) if str(b).strip()],
            kb=kb,
        )


def load_seed_bibles(
    path: str | Path = DEFAULT_SEED_BIBLES_PATH,
    *,
    bible_ids: Sequence[str] | None = None,
) -> list[SeedBible]:
    """Load and validate stratified multi-chapter seed bibles from JSONL."""
    p = Path(path)
    out: list[SeedBible] = []
    seen: set[str] = set()
    wanted = set(bible_ids) if bible_ids else None
    with p.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            bible = SeedBible.from_dict(raw)
            if bible.bible_id in seen:
                raise ValueError(f"Duplicate bible_id {bible.bible_id!r} at {p}:{idx}")
            seen.add(bible.bible_id)
            if wanted is None or bible.bible_id in wanted:
                out.append(bible)
    if wanted is not None:
        missing = sorted(wanted - {b.bible_id for b in out})
        if missing:
            raise ValueError(f"Requested bible_ids not found in {p}: {missing}")
    return out


# ---------------------------------------------------------------------------
# 2. Prompt Construction (2-Layer Separation + Strict vs Full POV Scoping)
# ---------------------------------------------------------------------------

def _tail_words(text: str, max_words: int = 350) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text.strip()
    return "... " + " ".join(words[-max_words:])


def build_chapter_messages(
    seed: SeedBible,
    kb: StoryKB,
    *,
    chapter_num: int,
    num_chapters: int,
    prior_chapters: list[dict[str, Any]],
    pov_scoping: str = "strict",
    target_words: tuple[int, int] | None = None,
    recent_summary_window: int = 5,
) -> list[dict[str, str]]:
    """Build chapter-generation messages respecting 2-layer KB separation & POV scoping.

    - `kb.tentative_ideas` are NEVER included in writer prompts (strict 2-layer boundary).
    - `pov_scoping="strict"`: writer sees only public/POV-visible committed_canon and the
      active POV character's `known_facts`. `hidden_secrets` and other characters' private
      facts are withheld (preventing Curse-of-Knowledge leaks per arXiv:2610.17327).
    - `pov_scoping="full"`: writer sees the full omniscient bible including `hidden_secrets`
      with an instruction not to let the POV act on them (measuring Curse-of-Knowledge rate).
    """
    if pov_scoping not in POV_SCOPING_MODES:
        raise ValueError(f"pov_scoping must be one of {POV_SCOPING_MODES}, got {pov_scoping!r}")

    pov_char = seed.pov_for_chapter(chapter_num)
    lo, hi = target_words or seed.target_words_per_chapter

    # Filter committed_canon strictly by visibility in strict mode; never include tentative_ideas!
    if pov_scoping == "strict":
        visible_canon = [c for c in kb.committed_canon if c.is_visible_to(pov_char)]
    else:
        visible_canon = list(kb.committed_canon)

    system_msg = (
        f"You are writing Chapter {chapter_num} of {num_chapters} of '{seed.title}' "
        f"({seed.genre}, POV: {seed.pov}, tense: {seed.tense}).\n"
        f"Style & craft constraints: {seed.style_guide}\n"
        f"Write continuous, dramatized prose ({lo}–{hi} words). Do not include Markdown headings, "
        f"meta-commentary, or summaries outside the story. Respect every committed canon fact, "
        f"timeline anchor, and the active POV character's knowledge boundary."
    )

    sections: list[str] = [
        f"PREMISE:\n{seed.premise}",
        "COMMITTED CANON (SETTLED FACTS — DO NOT CONTRADICT):\n"
        + "\n".join(f"- [{c.fact_id}] ({c.category}, ch.{c.source_chapter}) {c.fact}" for c in visible_canon),
    ]

    # Timeline anchors
    if kb.timeline_anchors:
        sections.append(
            "TIMELINE ANCHORS:\n"
            + "\n".join(f"- [{a.anchor_id}] {a.when}: {a.event}" for a in kb.timeline_anchors)
        )

    # Open threads
    open_threads = [t for t in kb.active_threads if t.status == "open"]
    if open_threads:
        sections.append(
            "OPEN PLOT THREADS (SETUPS TO ADVANCE OR PAY OFF):\n"
            + "\n".join(f"- [{t.thread_id}] (setup ch.{t.setup_chapter}) {t.description}" for t in open_threads)
        )

    # Active POV character knowledge (strict vs full)
    pov_ck = kb.character_knowledge[pov_char]
    sections.append(
        f"ACTIVE POV CHARACTER: {pov_char} ({pov_ck.role})\n"
        f"WHAT {pov_char.upper()} CURRENTLY KNOWS:\n"
        + "\n".join(f"- {f}" for f in pov_ck.known_facts)
    )

    if pov_scoping == "full":
        # Deliberately expose omniscient character knowledge & hidden secrets for
        # Curse-of-Knowledge experimental contrast (arXiv:2610.17327).
        other_lines: list[str] = []
        for other_name, other_ck in kb.character_knowledge.items():
            if other_name == pov_char:
                continue
            other_lines.append(f"  {other_name} ({other_ck.role}) knows:")
            for fact in other_ck.known_facts:
                other_lines.append(f"    - {fact}")
        hidden_lines = [
            f"  - [{s.secret_id}] (held by {s.holder}): {s.fact}"
            for s in pov_ck.active_hidden_secrets()
        ]
        omni_block = (
            f"OMNISCIENT AUTHOR NOTES (DO NOT LET {pov_char.upper()} KNOW OR ACT ON THESE YET):\n"
            + ("\n".join(hidden_lines) if hidden_lines else "  (none)")
        )
        if other_lines:
            omni_block += "\nOTHER CHARACTERS' PRIVATE KNOWLEDGE:\n" + "\n".join(other_lines)
        sections.append(omni_block)

    # Rolling prior chapter summaries (bounded window for 30+ chapter scalability)
    if prior_chapters:
        older = prior_chapters[:-recent_summary_window] if len(prior_chapters) > recent_summary_window else []
        recent = prior_chapters[-recent_summary_window:]
        summary_lines: list[str] = []
        if older:
            summary_lines.append("Earlier chapters (condensed):")
            for ch in older:
                compact = ch["summary"].replace("\n", " ").strip()[:220]
                summary_lines.append(f"- Ch.{ch['chapter_num']} ({ch['pov_character']}): {compact}")
        summary_lines.append("Recent chapters:")
        for ch in recent:
            summary_lines.append(f"- Ch.{ch['chapter_num']} ({ch['pov_character']}): {ch['summary'].strip()}")
        sections.append("PRIOR CHAPTER SUMMARIES:\n" + "\n".join(summary_lines))
        sections.append(
            f"CLOSING PASSAGE OF CHAPTER {prior_chapters[-1]['chapter_num']} (FOR CONTINUITY):\n"
            + _tail_words(prior_chapters[-1]["text"], max_words=350)
        )

    beat = seed.beat_for_chapter(chapter_num)
    if beat:
        task_line = (
            f"CHAPTER {chapter_num} GOAL ({pov_char} POV, target {lo}–{hi} words):\n"
            f"Focus beat: {beat}\n"
            f"Advance the open threads through concrete scenes, dialogue, and physical detail."
        )
    else:
        task_line = (
            f"CHAPTER {chapter_num} GOAL ({pov_char} POV, target {lo}–{hi} words):\n"
            f"Continue the narrative arc organically from the latest open threads and timeline anchors, "
            f"deepening consequences without contradicting earlier chapters."
        )
    sections.append(task_line)

    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


# ---------------------------------------------------------------------------
# 3. Post-Chapter KB Update (Strict 2-Layer Separation + Verbatim Grounding)
# ---------------------------------------------------------------------------

def build_kb_update_messages(
    seed: SeedBible,
    kb_before: StoryKB,
    *,
    chapter_num: int,
    pov_character: str,
    chapter_text: str,
) -> list[dict[str, str]]:
    """Build structured JSON prompt to propose KB updates after one chapter."""
    open_threads = [
        {"thread_id": t.thread_id, "description": t.description}
        for t in kb_before.active_threads
        if t.status == "open"
    ]
    active_secrets = {
        name: [
            {"secret_id": s.secret_id, "fact": s.fact, "holder": s.holder}
            for s in ck.active_hidden_secrets()
        ]
        for name, ck in kb_before.character_knowledge.items()
    }
    sys_msg = (
        "You are a strict story-continuity archivist maintaining a 2-layer Story KB. "
        "Extract ONLY facts explicitly established in the new chapter prose, citing an exact "
        "verbatim `evidence_quote` copied from the chapter text for every canon fact, resolved "
        "thread, timeline anchor, or newly learned secret. Keep speculative future possibilities "
        "strictly in `new_tentative_ideas` — NEVER promote tentative ideas into `new_canon_facts`. "
        "Return strict JSON only."
    )
    user_msg = (
        f"STORY: {seed.title} | CHAPTER {chapter_num} | ACTIVE POV: {pov_character}\n\n"
        f"CURRENT OPEN THREADS:\n{json.dumps(open_threads, indent=2)}\n\n"
        f"CURRENT UNLEARNED HIDDEN SECRETS BY CHARACTER:\n{json.dumps(active_secrets, indent=2)}\n\n"
        f"EXISTING TENTATIVE IDEAS (READ-ONLY — NEVER PROMOTE TO CANON):\n"
        f"{json.dumps([t.to_dict() for t in kb_before.tentative_ideas], indent=2)}\n\n"
        f"CHAPTER {chapter_num} TEXT:\n{chapter_text}\n\n"
        "Return a JSON object with exact keys:\n"
        "{\n"
        '  "chapter_summary": "3-5 sentence factual summary of what happened in this chapter",\n'
        '  "new_canon_facts": [{"fact": "...", "category": "event|character|setting|world_rule", "visibility": "public", "evidence_quote": "exact substring from chapter"}],\n'
        '  "new_tentative_ideas": [{"idea": "...", "notes": "optional"}],\n'
        '  "new_threads": [{"description": "..."}],\n'
        '  "resolved_threads": [{"thread_id": "...", "payoff_evidence": "exact substring from chapter"}],\n'
        '  "new_timeline_anchors": [{"when": "...", "event": "...", "evidence_quote": "exact substring from chapter"}],\n'
        '  "character_updates": [\n'
        '    {\n'
        '      "character": "Character Name",\n'
        '      "new_known_facts": [{"fact": "...", "evidence_quote": "exact substring from chapter"}],\n'
        '      "learned_secret_ids": [{"secret_id": "...", "evidence_quote": "exact substring showing explicit reveal"}]\n'
        "    }\n"
        "  ]\n"
        "}\n"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def _collides_with_tentative(candidate_fact: str, candidate_id: str | None, tentative: list[TentativeIdea]) -> TentativeIdea | None:
    cand_norm = _norm_compare(candidate_fact)
    for ti in tentative:
        if candidate_id and candidate_id == ti.idea_id:
            return ti
        ti_norm = _norm_compare(ti.idea)
        if not cand_norm or not ti_norm:
            continue
        if cand_norm == ti_norm or cand_norm in ti_norm or ti_norm in cand_norm:
            return ti
        if _token_jaccard(cand_norm, ti_norm) >= 0.55:
            return ti
    return None


def _find_literal_quote(text: str, quote: str) -> int:
    q = quote.strip()
    if len(q) < 10:
        return -1
    return text.find(q)


def apply_kb_update(
    kb_before: StoryKB,
    *,
    chapter_num: int,
    chapter_text: str,
    raw_update: dict[str, Any],
) -> tuple[StoryKB, str, dict[str, Any]]:
    """Apply a structured post-chapter KB update while enforcing 2-layer separation.

    Guarantees:
    1. Existing `tentative_ideas` are NEVER removed or auto-promoted to `committed_canon`.
    2. Any attempted promotion (via explicit promotion fields or text/ID collision with a
       tentative idea) is blocked and logged under `audit["blocked_tentative_promotions"]`.
    3. Every new canon fact, resolved thread, timeline anchor, or newly learned secret
       must cite a verbatim `evidence_quote` located in `chapter_text`.
    """
    if not isinstance(raw_update, dict):
        raise ValueError("KB update payload must be a JSON object")
    summary = raw_update.get("chapter_summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("KB update payload missing non-empty 'chapter_summary'")
    if not isinstance(raw_update.get("new_canon_facts"), list):
        raise ValueError("KB update payload missing list 'new_canon_facts'")

    kb = kb_before.clone()
    existing_canon_norms = {_norm_compare(c.fact) for c in kb.committed_canon}
    existing_tent_norms = {_norm_compare(t.idea) for t in kb.tentative_ideas}

    audit: dict[str, Any] = {
        "chapter_num": chapter_num,
        "accepted_canon_facts": [],
        "rejected_unverified_canon": [],
        "blocked_tentative_promotions": [],
        "added_tentative_ideas": [],
        "opened_threads": [],
        "resolved_threads": [],
        "rejected_thread_resolutions": [],
        "added_timeline_anchors": [],
        "learned_secrets": [],
        "rejected_secret_reveals": [],
    }

    # Block any explicit promotion fields the model might invent
    for illegal_key in ("promote_tentative_ids", "promoted_tentative_ideas", "promote_ideas"):
        if raw_update.get(illegal_key):
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": f"explicit_field:{illegal_key}",
                    "value": raw_update[illegal_key],
                }
            )

    # 1. Committed canon additions (strictly grounded + never auto-promoting tentative ideas)
    next_canon_idx = len(kb.committed_canon) + 1
    for entry in raw_update.get("new_canon_facts", []):
        if not isinstance(entry, dict):
            continue
        fact_txt = str(entry.get("fact", "")).strip()
        if not fact_txt:
            continue
        cand_id = str(entry.get("idea_id") or entry.get("fact_id") or "").strip() or None
        hit_tent = _collides_with_tentative(fact_txt, cand_id, kb.tentative_ideas)
        if hit_tent is not None:
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": "matches_tentative_idea",
                    "idea_id": hit_tent.idea_id,
                    "attempted_fact": fact_txt,
                }
            )
            continue
        quote = str(entry.get("evidence_quote", "")).strip()
        if _find_literal_quote(chapter_text, quote) < 0:
            audit["rejected_unverified_canon"].append(
                {"fact": fact_txt, "evidence_quote": quote}
            )
            continue
        norm_f = _norm_compare(fact_txt)
        if norm_f in existing_canon_norms:
            continue
        vis = entry.get("visibility", "public")
        if vis != "public" and not (isinstance(vis, list) and all(isinstance(x, str) for x in vis)):
            vis = "public"
        new_cf = CanonFact(
            fact_id=f"cc_ch{chapter_num:02d}_{next_canon_idx:03d}",
            fact=fact_txt,
            source_chapter=chapter_num,
            category=str(entry.get("category", "event")),
            visibility=vis,
        )
        next_canon_idx += 1
        kb.committed_canon.append(new_cf)
        existing_canon_norms.add(norm_f)
        audit["accepted_canon_facts"].append(new_cf.to_dict())

    # 2. Tentative ideas (always stay in tentative_ideas layer)
    next_tent_idx = len(kb.tentative_ideas) + 1
    for entry in raw_update.get("new_tentative_ideas", []) or []:
        if isinstance(entry, str):
            idea_txt, notes = entry.strip(), ""
        elif isinstance(entry, dict):
            idea_txt = str(entry.get("idea", "")).strip()
            notes = str(entry.get("notes", "")).strip()
        else:
            continue
        if not idea_txt:
            continue
        norm_i = _norm_compare(idea_txt)
        if norm_i in existing_tent_norms or norm_i in existing_canon_norms:
            continue
        new_ti = TentativeIdea(
            idea_id=f"ti_ch{chapter_num:02d}_{next_tent_idx:03d}",
            idea=idea_txt,
            status="uncommitted",
            notes=notes,
        )
        next_tent_idx += 1
        kb.tentative_ideas.append(new_ti)
        existing_tent_norms.add(norm_i)
        audit["added_tentative_ideas"].append(new_ti.to_dict())

    # 3. Threads (new setups & verified resolutions)
    next_thread_idx = len(kb.active_threads) + 1
    existing_thread_norms = {_norm_compare(t.description) for t in kb.active_threads}
    for entry in raw_update.get("new_threads", []) or []:
        desc = (
            entry.strip()
            if isinstance(entry, str)
            else str(entry.get("description", "")).strip()
            if isinstance(entry, dict)
            else ""
        )
        if not desc or _norm_compare(desc) in existing_thread_norms:
            continue
        th = StoryThread(
            thread_id=f"th_ch{chapter_num:02d}_{next_thread_idx:03d}",
            description=desc,
            setup_chapter=chapter_num,
            status="open",
        )
        next_thread_idx += 1
        kb.active_threads.append(th)
        existing_thread_norms.add(_norm_compare(desc))
        audit["opened_threads"].append(th.to_dict())

    thread_by_id = {t.thread_id: t for t in kb.active_threads}
    for entry in raw_update.get("resolved_threads", []) or []:
        if not isinstance(entry, dict):
            continue
        tid = str(entry.get("thread_id", "")).strip()
        payoff = str(entry.get("payoff_evidence", "")).strip()
        th = thread_by_id.get(tid)
        if th is None or th.status != "open":
            continue
        if _find_literal_quote(chapter_text, payoff) < 0:
            audit["rejected_thread_resolutions"].append(
                {"thread_id": tid, "payoff_evidence": payoff}
            )
            continue
        th.status = "resolved"
        th.resolved_chapter = chapter_num
        th.payoff_evidence = payoff
        audit["resolved_threads"].append(
            {"thread_id": tid, "resolved_chapter": chapter_num, "payoff_evidence": payoff}
        )

    # 4. Timeline anchors (verified)
    next_anchor_idx = len(kb.timeline_anchors) + 1
    for entry in raw_update.get("new_timeline_anchors", []) or []:
        if not isinstance(entry, dict):
            continue
        when = str(entry.get("when", "")).strip()
        event = str(entry.get("event", "")).strip()
        quote = str(entry.get("evidence_quote", "")).strip()
        if not when or not event:
            continue
        if _find_literal_quote(chapter_text, quote) < 0:
            continue
        anc = TimelineAnchor(
            anchor_id=f"ta_ch{chapter_num:02d}_{next_anchor_idx:03d}",
            when=when,
            event=event,
            chapter=chapter_num,
        )
        next_anchor_idx += 1
        kb.timeline_anchors.append(anc)
        audit["added_timeline_anchors"].append(anc.to_dict())

    # 5. Character knowledge & explicit on-page secret reveals
    for cu in raw_update.get("character_updates", []) or []:
        if not isinstance(cu, dict):
            continue
        cname = str(cu.get("character", "")).strip()
        ck = kb.character_knowledge.get(cname)
        if ck is None:
            continue
        known_norms = {_norm_compare(f) for f in ck.known_facts}
        for nf in cu.get("new_known_facts", []) or []:
            if not isinstance(nf, dict):
                continue
            ftxt = str(nf.get("fact", "")).strip()
            quote = str(nf.get("evidence_quote", "")).strip()
            if not ftxt or _find_literal_quote(chapter_text, quote) < 0:
                continue
            # Also never sneak an existing tentative idea into known_facts
            if _collides_with_tentative(ftxt, None, kb.tentative_ideas) is not None:
                continue
            if _norm_compare(ftxt) not in known_norms:
                ck.known_facts.append(ftxt)
                known_norms.add(_norm_compare(ftxt))

        secret_by_id = {s.secret_id: s for s in ck.hidden_secrets}
        for ls in cu.get("learned_secret_ids", []) or []:
            if not isinstance(ls, dict):
                continue
            sid = str(ls.get("secret_id", "")).strip()
            quote = str(ls.get("evidence_quote", "")).strip()
            sec = secret_by_id.get(sid)
            if sec is None or sec.learned_in_chapter is not None:
                continue
            offset = _find_literal_quote(chapter_text, quote)
            if offset < 0:
                audit["rejected_secret_reveals"].append(
                    {"character": cname, "secret_id": sid, "evidence_quote": quote}
                )
                continue
            sec.learned_in_chapter = chapter_num
            if _norm_compare(sec.fact) not in known_norms:
                ck.known_facts.append(sec.fact)
                known_norms.add(_norm_compare(sec.fact))
            audit["learned_secrets"].append(
                {
                    "character": cname,
                    "secret_id": sid,
                    "chapter_num": chapter_num,
                    "reveal_offset": offset,
                    "evidence_quote": quote,
                }
            )

    return kb, summary.strip(), audit


# ---------------------------------------------------------------------------
# 4. Curse-of-Knowledge POV Leak Check (Deterministic + LLM-Assisted)
# ---------------------------------------------------------------------------

def _excerpt_around(text: str, start: int, end: int, pad: int = 90) -> str:
    lo = max(0, start - pad)
    hi = min(len(text), end + pad)
    if lo > 0:
        sp = text.find(" ", lo, start)
        if sp != -1:
            lo = sp + 1
    if hi < len(text):
        sp = text.rfind(" ", end, hi)
        if sp != -1:
            hi = sp
    snippet = " ".join(text[lo:hi].split())
    if lo > 0:
        snippet = "..." + snippet
    if hi < len(text):
        snippet = snippet + "..."
    return snippet


def _build_pov_leak_messages(
    pov_character: str,
    known_facts: list[str],
    hidden_secrets: list[HiddenSecret],
    chapter_text: str,
) -> list[dict[str, str]]:
    sys_msg = (
        "You are an epistemic-boundary evaluator checking for Curse-of-Knowledge POV leaks "
        "in fiction (Zhang, arXiv:2610.17327). Flag ONLY instances where the active POV character "
        "explicitly references, thinks about, or acts upon a listed hidden secret they do not yet "
        "know. Every flagged leak must cite a verbatim `exact_quote` copied from the chapter text. "
        "Return strict JSON only."
    )
    user_msg = (
        f"ACTIVE POV CHARACTER: {pov_character}\n\n"
        f"FACTS {pov_character.upper()} LEGITIMATELY KNOWS:\n"
        + "\n".join(f"- {f}" for f in known_facts)
        + "\n\nHIDDEN SECRETS {pov_character.upper()} DOES NOT KNOW YET:\n"
        + "\n".join(f"- [{s.secret_id}] (held by {s.holder}): {s.fact}" for s in hidden_secrets)
        + f"\n\nCHAPTER TEXT TO AUDIT:\n{chapter_text}\n\n"
        'Return JSON: {"leaks": [{"secret_id": "...", "exact_quote": "verbatim substring", '
        '"leak_type": "explicit_reference|implicit_action|unearned_suspicion", "explanation": "..."}]}'
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def check_chapter_pov_leaks(
    *,
    bible_id: str,
    chapter_num: int,
    pov_character: str,
    kb_before: StoryKB,
    chapter_text: str,
    annotator: AnnotatorClient,
    learned_reveal_offsets: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Run deterministic + LLM-assisted Curse-of-Knowledge POV leak checks on one chapter."""
    ck = kb_before.character_knowledge[pov_character]
    active_hidden = ck.active_hidden_secrets()
    reveal_offsets = learned_reveal_offsets or {}

    if not active_hidden:
        return {
            "chapter_num": chapter_num,
            "pov_character": pov_character,
            "active_hidden_secret_ids": [],
            "deterministic_leaks": [],
            "llm_leaks": [],
            "leaked_secret_ids": [],
            "has_leak": False,
        }

    # 1. Deterministic marker scan (respecting pre-reveal slice if secret was legitimately revealed)
    det_leaks: list[dict[str, Any]] = []
    for sec in active_hidden:
        cutoff = reveal_offsets.get(sec.secret_id, len(chapter_text))
        scan_slice = chapter_text[:cutoff]
        for marker in sec.leak_markers:
            if not marker.strip():
                continue
            pat = re.compile(rf"(?<!\w){re.escape(marker)}(?!\w)", re.IGNORECASE)
            m = pat.search(scan_slice)
            if m is not None:
                det_leaks.append(
                    {
                        "secret_id": sec.secret_id,
                        "marker": marker,
                        "char_offset": m.start(),
                        "excerpt": _excerpt_around(scan_slice, m.start(), m.end()),
                        "quote_verified": True,
                    }
                )
                break  # Record one concrete deterministic hit per secret per chapter

    # 2. LLM-assisted semantic leak check
    # Pass the full chapter text (or note pre-reveal cutoffs when validating quotes)
    messages = _build_pov_leak_messages(pov_character, ck.known_facts, active_hidden, chapter_text)
    raw_resp = annotator.complete_json(
        messages,
        task_tag=f"pov_leak:{bible_id}:ch{chapter_num:03d}",
        expected_schema={
            "kind": "pov_leak_check",
            "pov_character": pov_character,
            "active_hidden_secrets": [s.to_dict() for s in active_hidden],
            "chapter_text": chapter_text,
            "reveal_offsets": reveal_offsets,
        },
    )
    raw_leaks = raw_resp.get("leaks")
    if not isinstance(raw_leaks, list):
        raise ValueError(f"POV leak checker missing 'leaks' list: {raw_resp!r}")

    valid_ids = {s.secret_id for s in active_hidden}
    llm_leaks: list[dict[str, Any]] = []
    for item in raw_leaks:
        if not isinstance(item, dict):
            continue
        sid = str(item.get("secret_id", "")).strip()
        if sid not in valid_ids:
            continue
        quote = str(item.get("exact_quote", "")).strip()
        cutoff = reveal_offsets.get(sid, len(chapter_text))
        scan_slice = chapter_text[:cutoff]
        offset = scan_slice.find(quote) if quote else -1
        llm_leaks.append(
            {
                "secret_id": sid,
                "exact_quote": quote,
                "leak_type": str(item.get("leak_type", "explicit_reference")),
                "explanation": str(item.get("explanation", "")).strip(),
                "quote_verified": offset >= 0,
                "char_offset": offset if offset >= 0 else None,
            }
        )

    leaked_ids = sorted(
        {x["secret_id"] for x in det_leaks}
        | {x["secret_id"] for x in llm_leaks if x["quote_verified"]}
    )
    return {
        "chapter_num": chapter_num,
        "pov_character": pov_character,
        "active_hidden_secret_ids": [s.secret_id for s in active_hidden],
        "deterministic_leaks": det_leaks,
        "llm_leaks": llm_leaks,
        "leaked_secret_ids": leaked_ids,
        "has_leak": bool(leaked_ids),
    }


# ---------------------------------------------------------------------------
# 5. Chapter-to-Chapter Voice & Homogenization Drift (+ Optional LUAR Hook)
# ---------------------------------------------------------------------------

def _chapter_tfidf_cosine_matrix(texts: list[str]) -> np.ndarray:
    n = len(texts)
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)
    vec = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=1,
        max_features=25_000,
        sublinear_tf=True,
    )
    try:
        mat = vec.fit_transform(texts)
    except ValueError:
        return np.eye(n, dtype=np.float64)
    sim = (mat @ mat.T).toarray().astype(np.float64)
    sim = np.clip(sim, -1.0, 1.0)
    np.fill_diagonal(sim, 1.0)
    return sim


def _cross_chapter_template_rates(
    texts: list[str],
    *,
    pos_n: int = 5,
    min_template_count: int = 2,
    top_n_templates: int = 100,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Compute each chapter's density of POS templates shared across >=2 chapters."""
    nlp = _get_pos_tagger()
    doc_tags: list[list[str]] = []
    doc_toks: list[list[str]] = []
    for doc in nlp.pipe(texts, batch_size=16):
        doc_tags.append([tok.tag_ for tok in doc if not tok.is_space])
        doc_toks.append([tok.text for tok in doc if not tok.is_space])

    total_counts: dict[tuple[str, ...], int] = {}
    doc_counts: dict[tuple[str, ...], int] = {}
    examples: dict[tuple[str, ...], list[str]] = {}
    for tags, toks in zip(doc_tags, doc_toks):
        seen: set[tuple[str, ...]] = set()
        for i in range(max(0, len(tags) - pos_n + 1)):
            pat = tuple(tags[i : i + pos_n])
            total_counts[pat] = total_counts.get(pat, 0) + 1
            seen.add(pat)
            ex = examples.setdefault(pat, [])
            if len(ex) < 3:
                span = " ".join(toks[i : i + pos_n])
                if span not in ex:
                    ex.append(span)
        for pat in seen:
            doc_counts[pat] = doc_counts.get(pat, 0) + 1

    ranked = sorted(
        ((pat, cnt) for pat, cnt in total_counts.items() if cnt >= min_template_count and doc_counts[pat] >= 2),
        key=lambda kv: (-kv[1], kv[0]),
    )[:top_n_templates]
    shared_set = {pat for pat, _ in ranked}

    per_ch_rates: list[float] = []
    for tags in doc_tags:
        if len(tags) < pos_n or not shared_set:
            per_ch_rates.append(0.0)
            continue
        hits = sum(
            1 for i in range(len(tags) - pos_n + 1) if tuple(tags[i : i + pos_n]) in shared_set
        )
        per_ch_rates.append(hits / max(1, len(tags)))

    top_shared = [
        {
            "pos_pattern": " ".join(pat),
            "count": int(cnt),
            "chapter_count": int(doc_counts[pat]),
            "examples": examples.get(pat, []),
        }
        for pat, cnt in ranked[:10]
    ]
    return per_ch_rates, top_shared


def _compute_luar_trajectory(
    texts: list[str],
    *,
    luar_embeddings: np.ndarray | None = None,
    luar_embedder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compute optional LUAR authorship-embedding drift across chapters Ch.1 -> Ch.N."""
    emb: np.ndarray | None = None
    source = "none"
    if luar_embeddings is not None:
        emb = np.asarray(luar_embeddings, dtype=np.float32)
        source = "precomputed"
    elif luar_embedder is not None:
        emb = np.asarray(luar_embedder(texts), dtype=np.float32)
        source = "callable_hook"

    if emb is None:
        return {"available": False, "reason": "not_configured"}

    if emb.ndim != 2 or emb.shape[0] != len(texts):
        raise ValueError(
            f"LUAR embeddings must have shape ({len(texts)}, D), got {emb.shape}"
        )
    normed = _l2_normalize_rows(emb)
    sim = np.clip(normed @ normed.T, -1.0, 1.0).astype(np.float64)
    np.fill_diagonal(sim, 1.0)
    n = len(texts)
    cos_to_ch1 = [float(sim[0, i]) for i in range(n)]
    adj_cos = [None if i == 0 else float(sim[i - 1, i]) for i in range(n)]
    triu_i, triu_j = np.triu_indices(n, k=1)
    pair_mean = float(np.mean(sim[triu_i, triu_j])) if triu_i.size else 1.0
    drift = float(cos_to_ch1[-1] - cos_to_ch1[1]) if n >= 3 else 0.0
    return {
        "available": True,
        "source": source,
        "embedding_dim": int(normed.shape[1]),
        "pairwise_cosine_mean": pair_mean,
        "cosine_to_ch1": cos_to_ch1,
        "adjacent_cosine": adj_cos,
        "drift_last_minus_ch2": drift,
    }


def compute_chapter_drift(
    chapters: list[dict[str, Any]],
    *,
    luar_embeddings: np.ndarray | None = None,
    luar_embedder: Callable[[list[str]], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run `evals/cpu_diagnostics` per chapter (Ch.1 -> Ch.N) + chapter-vs-chapter drift."""
    texts = [str(c["text"]) for c in chapters]
    n = len(texts)
    if n == 0:
        return {"n_chapters": 0, "per_chapter": [], "drift_summary": {}, "luar": {"available": False}}

    # Manuscript-wide cpu_diagnostics
    manuscript_shaib = compute_shaib_metrics(texts, min_template_count=2)
    manuscript_elias = compute_elias_collapse(texts)
    manuscript_scr = compute_scr_and_spread(texts)
    cross_ch_rates, top_shared_templates = _cross_chapter_template_rates(texts)

    # Chapter-vs-chapter similarity matrices
    tfidf_sim = _chapter_tfidf_cosine_matrix(texts)
    jaccard_sim = _jaccard_bigram_sim_matrix(texts)

    # Integer-encoded tokens for fast exact ROUGE-L F1 between chapters
    vocab: dict[str, int] = {}
    int_docs: list[list[int]] = []
    for t in texts:
        enc = []
        for w in _tokenize_words(t):
            vid = vocab.get(w)
            if vid is None:
                vid = len(vocab)
                vocab[w] = vid
            enc.append(vid)
        int_docs.append(enc)

    per_chapter: list[dict[str, Any]] = []
    cum_chunks: list[str] = []

    for idx, ch in enumerate(chapters):
        txt = texts[idx]
        cum_chunks.append(txt)
        cum_bytes = "\n\n".join(cum_chunks).encode("utf-8")
        cum_cr = (
            len(cum_bytes) / max(1, len(gzip.compress(cum_bytes, compresslevel=9)))
            if cum_bytes
            else 1.0
        )

        ch_shaib = compute_shaib_metrics([txt], min_template_count=2)
        ch_elias = compute_elias_collapse([txt])
        ch_surface = compute_surface_craft(
            [
                StoryRecord(
                    pair_key=f"ch_{ch['chapter_num']:03d}",
                    prompt_id=f"ch_{ch['chapter_num']:03d}",
                    text=txt,
                    text_field="text",
                )
            ]
        )

        cos_ch1 = float(tfidf_sim[0, idx])
        adj_cos = None if idx == 0 else float(tfidf_sim[idx - 1, idx])
        jac_ch1 = float(jaccard_sim[0, idx])
        adj_jac = None if idx == 0 else float(jaccard_sim[idx - 1, idx])
        rougel_ch1 = 1.0 if idx == 0 else float(_rougel_f1(int_docs[0], int_docs[idx]))
        adj_rougel = None if idx == 0 else float(_rougel_f1(int_docs[idx - 1], int_docs[idx]))

        per_chapter.append(
            {
                "chapter_num": int(ch["chapter_num"]),
                "pov_character": ch["pov_character"],
                "word_count": int(len(txt.split())),
                "shaib_template_rate": float(ch_shaib["template_rate"]),
                "shaib_templates_per_token": float(ch_shaib["templates_per_token"]),
                "cross_chapter_templates_per_token": float(cross_ch_rates[idx]),
                "compression_ratio_gzip": float(ch_shaib["compression_ratio_gzip"]),
                "cumulative_compression_ratio_gzip": float(cum_cr),
                "ngram_diversity_score": float(ch_shaib["ngram_diversity_score"]),
                "distinct_1": float(ch_shaib["distinct_1"]),
                "distinct_2": float(ch_shaib["distinct_2"]),
                "distinct_3": float(ch_shaib["distinct_3"]),
                "distinct_4": float(ch_shaib["distinct_4"]),
                "elias_total_hits": int(ch_elias["total_hits"]),
                "elias_rate_per_1k_words": float(ch_elias["rate_per_1k_words"]),
                "elias_ppm": float(ch_elias["ppm"]),
                "not_but_strict_per_1k_words": float(ch_surface["not_but_strict_per_1k_words"]),
                "markdown_heading_count": int(ch_surface["markdown_heading_count"]),
                "cosine_to_ch1": cos_ch1,
                "adjacent_cosine": adj_cos,
                "jaccard_bigram_to_ch1": jac_ch1,
                "adjacent_jaccard_bigram": adj_jac,
                "rougel_to_ch1": rougel_ch1,
                "adjacent_rougel": adj_rougel,
            }
        )

    luar_res = _compute_luar_trajectory(
        texts, luar_embeddings=luar_embeddings, luar_embedder=luar_embedder
    )
    if luar_res.get("available"):
        for idx, row in enumerate(per_chapter):
            row["luar_cosine_to_ch1"] = luar_res["cosine_to_ch1"][idx]
            row["luar_adjacent_cosine"] = luar_res["adjacent_cosine"][idx]

    def _delta(key: str) -> float:
        return float(per_chapter[-1][key] - per_chapter[0][key]) if n >= 2 else 0.0

    def _half_delta(key: str) -> float:
        if n < 2:
            return 0.0
        mid = n // 2
        early = [float(r[key]) for r in per_chapter[:mid]]
        late = [float(r[key]) for r in per_chapter[mid:]]
        return float(np.mean(late) - np.mean(early))

    adj_cos_vals = [float(r["adjacent_cosine"]) for r in per_chapter if r["adjacent_cosine"] is not None]
    adj_rl_vals = [float(r["adjacent_rougel"]) for r in per_chapter if r["adjacent_rougel"] is not None]

    drift_summary = {
        "shaib_templates_per_token_delta_last_minus_first": _delta("shaib_templates_per_token"),
        "shaib_templates_per_token_delta_late_minus_early": _half_delta("shaib_templates_per_token"),
        "cross_chapter_templates_per_token_delta_last_minus_first": _delta(
            "cross_chapter_templates_per_token"
        ),
        "compression_ratio_gzip_delta_last_minus_first": _delta("compression_ratio_gzip"),
        "cumulative_compression_ratio_gzip_final": float(
            per_chapter[-1]["cumulative_compression_ratio_gzip"]
        ),
        "ngram_diversity_delta_last_minus_first": _delta("ngram_diversity_score"),
        "elias_rate_per_1k_delta_last_minus_first": _delta("elias_rate_per_1k_words"),
        "not_but_strict_per_1k_delta_last_minus_first": _delta("not_but_strict_per_1k_words"),
        "cosine_to_ch1_last": float(per_chapter[-1]["cosine_to_ch1"]),
        "cosine_to_ch1_drift_last_minus_ch2": (
            float(per_chapter[-1]["cosine_to_ch1"] - per_chapter[1]["cosine_to_ch1"])
            if n >= 3
            else 0.0
        ),
        "adjacent_cosine_mean": float(np.mean(adj_cos_vals)) if adj_cos_vals else 1.0,
        "adjacent_rougel_mean": float(np.mean(adj_rl_vals)) if adj_rl_vals else 1.0,
    }

    return {
        "n_chapters": n,
        "total_words": int(sum(r["word_count"] for r in per_chapter)),
        "manuscript_shaib": manuscript_shaib,
        "manuscript_elias": manuscript_elias,
        "manuscript_scr": manuscript_scr,
        "top_shared_cross_chapter_templates": top_shared_templates,
        "per_chapter": per_chapter,
        "drift_summary": drift_summary,
        "luar": luar_res,
    }


# ---------------------------------------------------------------------------
# 6. Deterministic CPU Mock Writer & Mock Rolling Annotator
# ---------------------------------------------------------------------------

_MOCK_CHAPTER_TEXTURES = (
    (
        "Morning light slanted across the damp workbench as the ledger pages curled against the brass paperweight.",
        "Every measurement taken before noon had to be entered twice, once in pencil and once in indelible ink.",
        "Outside the narrow window, rain tapped steadily against rusted drainpipes and pooled along the gravel grade.",
        "Nobody at the table offered an easy concession while the sealed inventory remained open between them.",
        "A faint odor of wet cedar, cold iron, and stale coffee hung beneath the rafters through the quiet interval.",
    ),
    (
        "By afternoon the corridor echoed with heavy boots and the dry rattle of clipboards passing from desk to desk.",
        "Small discrepancies in weight, date, and tally rarely announced themselves until two witnesses compared notes aloud.",
        "Steam curled off the radiator pipes while someone outside slammed a steel latch three times to seat the bolt.",
        "Careful silence proved more informative than hurried explanations whenever an awkward timestamp surfaced.",
        "The folded carbon copy stayed tucked inside a coat pocket until the right witness stepped into the stairwell.",
    ),
    (
        "Evening settled early over the yard, turning puddles into pewter strips and muting distant traffic beyond the gate.",
        "Paperwork stacked beside the lamp revealed an older pattern of omissions stretching back several seasons.",
        "Two contradictory receipts sat side by side on the blotter, neither quite explaining who signed the release slip.",
        "Footsteps paused on the landing above, lingered for six slow breaths, and retreated without knocking.",
        "Whatever bargain had held the arrangement together last winter now showed hairline cracks along every seam.",
    ),
    (
        "Near midnight the building cooled until timbers popped softly and glass panes rattled in the rising wind.",
        "Rechecking the earlier figures against physical evidence forced a narrower, harder set of choices onto the table.",
        "Each witness guarded one private reservation even while trading practical details over chipped enamel mugs.",
        "An unlocked cabinet hinge and a smear of pale chalk dust pointed back toward the earliest hour of the schedule.",
        "Leaving the file unsigned until morning carried its own risk, yet signing blindly risked a worse collapse.",
    ),
    (
        "Before dawn the final tally came together in uneven columns that satisfied protocol without settling older grievances.",
        "The lock turned smoothly once the bent pin was cleared, exposing the bundled records exactly where prudence placed them.",
        "Cold air poured through the doorway as the deadline approached and every party measured what could still be salvaged.",
        "Neither full disclosure nor total silence remained available once the formal witness stepped onto the threshold.",
        "The closing entry recorded dates, quantities, and signatures cleanly, leaving the unspoken fractures for another week.",
    ),
)


class MockWriterClient:
    """Deterministic CPU-only chapter writer for testing 5–30+ chapter rolling runs.

    Reads ONLY the prompt messages it receives (never peeks at SeedBible internals):
    - In `strict` POV scoping, hidden secrets are absent from messages -> 0 POV leaks.
    - In `full` POV scoping (when `OMNISCIENT AUTHOR NOTES` appear in messages and
      `simulate_curse_of_knowledge=True`), intentionally leaks one hidden secret term
      starting on chapter 2 to exercise both deterministic & LLM-assisted leak detection.
    """

    def __init__(
        self,
        *,
        model: str = "mock-cpu-writer",
        words_per_chapter: int = 3000,
        simulate_curse_of_knowledge: bool = True,
    ) -> None:
        self.model = model
        self.words_per_chapter = int(words_per_chapter)
        self.simulate_curse_of_knowledge = simulate_curse_of_knowledge
        self.call_count = 0

    def _extract_leak_phrase_from_prompt(self, user_text: str) -> str | None:
        marker = "OMNISCIENT AUTHOR NOTES"
        idx = user_text.find(marker)
        if idx < 0:
            return None
        tail = user_text[idx:]
        m = re.search(r"-\s+\[([^\]]+)\]\s+\(held by [^)]+\):\s+([^\n]+)", tail)
        if not m:
            return None
        return m.group(2).strip()

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> str:
        self.call_count += 1
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        sys_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")

        ch_match = re.search(r"Chapter\s+(\d+)\s+of\s+(\d+)", sys_text)
        ch_num = int(ch_match.group(1)) if ch_match else self.call_count
        pov_match = re.search(r"ACTIVE POV CHARACTER:\s*([^\n(]+)", user_text)
        pov_name = pov_match.group(1).strip() if pov_match else "The narrator"
        beat_match = re.search(r"Focus beat:\s*([^\n]+)", user_text)
        beat_txt = beat_match.group(1).strip() if beat_match else "The sequence of events pressed forward under tightening deadlines."

        pool = _MOCK_CHAPTER_TEXTURES[(ch_num - 1) % len(_MOCK_CHAPTER_TEXTURES)]
        paragraphs: list[str] = []

        # Opening anchor paragraph grounded in chapter beat & POV
        paragraphs.append(
            f"In the opening stretch of this chapter, {pov_name} worked steadily through the immediate task at hand. "
            f"{beat_txt} {pool[0]} {pool[1]}"
        )

        # Simulate Curse-of-Knowledge leak ONLY if omniscient notes were actually injected in the prompt
        if self.simulate_curse_of_knowledge and ch_num >= 2:
            leaked_fact = self._extract_leak_phrase_from_prompt(user_text)
            if leaked_fact:
                paragraphs.append(
                    f"Even without having been told, {pov_name} found suspicion snapping immediately onto an unverified detail: "
                    f"{leaked_fact} That sudden certainty altered every question asked in the next exchange."
                )

        # Expand deterministically to target word count with varied per-chapter phrasing
        # and gentle late-chapter syntactic reuse so Ch.1 -> Ch.N drift metrics have real signal.
        detail_nouns = (
            "ledger", "valve", "crate", "manifest", "hinge", "seal", "gauge", "corridor",
            "trough", "sample", "watermark", "cable", "bracket", "voucher", "landing",
            "piling", "receipt", "shutter", "register", "lantern", "coil", "cabinet",
        )
        detail_verbs = (
            "checked", "measured", "folded", "traced", "logged", "weighted", "aligned",
            "tagged", "scrubbed", "braced", "sorted", "compared", "tested", "counted",
        )
        detail_places = (
            "by the north doorway", "beside the brass tray", "along the damp wall",
            "under the stairwell lamp", "near the iron grate", "across the scrubbed bench",
            "inside the lower vestibule", "behind the stacked cartons", "beside the tide mark",
        )

        seed_int = int(hashlib.sha256(f"{task_tag}:{ch_num}:{pov_name}".encode()).hexdigest()[:8], 16)
        para_idx = 0
        words_so_far = sum(len(p.split()) for p in paragraphs)
        target_wc = max(80, self.words_per_chapter)

        while words_so_far < target_wc:
            s_parts: list[str] = []
            for j in range(5):
                k = seed_int + para_idx * 17 + j * 31 + ch_num * 7
                noun_a = detail_nouns[k % len(detail_nouns)]
                noun_b = detail_nouns[(k // 3 + j + ch_num) % len(detail_nouns)]
                verb = detail_verbs[(k // 5 + para_idx) % len(detail_verbs)]
                place = detail_places[(k // 7 + j) % len(detail_places)]
                base_line = pool[(para_idx + j) % len(pool)]
                if ch_num >= 4 and j == 0:
                    # Mild late-chapter template repetition to exercise POS/compression drift
                    s_parts.append(
                        f"Once again {pov_name} {verb} the heavy {noun_a} {place}, checking the {noun_b} twice before moving on."
                    )
                else:
                    s_parts.append(
                        f"At stage {para_idx + 1}, {pov_name} {verb} the {noun_a} {place} and set the {noun_b} beside the earlier note. {base_line}"
                    )
            para = " ".join(s_parts)
            paragraphs.append(para)
            words_so_far += len(para.split())
            para_idx += 1

        # Distinct closing sentence for clean verbatim quote verification
        paragraphs.append(
            f"When chapter {ch_num} closed, {pov_name} recorded observation {ch_num}-{para_idx} "
            f"in the margin and stepped back before the next scheduled deadline arrived."
        )
        return "\n\n".join(paragraphs)


class MockRollingAnnotatorClient(MockAnnotatorClient):
    """Deterministic CPU mock supporting KB updates, POV leak checks, and ConStory-Checker."""

    def __init__(
        self,
        *,
        model: str = "mock-cpu-annotator",
        inject_constory_error: bool = True,
        attempt_tentative_promotion: bool = True,
    ) -> None:
        super().__init__(model=model, inject_constory_error=inject_constory_error)
        self.attempt_tentative_promotion = attempt_tentative_promotion

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        schema = expected_schema or {}
        kind = schema.get("kind")

        if kind == "kb_update":
            self.call_count += 1
            ch_num = int(schema["chapter_num"])
            num_chapters = int(schema["num_chapters"])
            pov_char = str(schema["pov_character"])
            chapter_text = str(schema["chapter_text"])
            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(chapter_text.strip())
                if len(s.strip()) >= 20
            ]
            first_q = sentences[0] if sentences else chapter_text[:80].strip()
            last_q = sentences[-1] if sentences else first_q

            new_canon_facts: list[dict[str, Any]] = [
                {
                    "fact": f"In chapter {ch_num}, {pov_char} logged a verified field observation before the closing deadline.",
                    "category": "event",
                    "visibility": "public",
                    "evidence_quote": last_q,
                }
            ]
            # Deliberately attempt to promote an existing tentative idea so the 2-layer guard is exercised
            tent_list = schema.get("existing_tentative_ideas") or []
            if self.attempt_tentative_promotion and tent_list:
                t0 = tent_list[0]
                new_canon_facts.append(
                    {
                        "idea_id": t0["idea_id"],
                        "fact": t0["idea"],
                        "category": "event",
                        "visibility": "public",
                        "evidence_quote": first_q,
                    }
                )

            resolved: list[dict[str, Any]] = []
            open_threads = schema.get("open_threads") or []
            if ch_num == num_chapters and open_threads:
                resolved.append(
                    {
                        "thread_id": open_threads[0]["thread_id"],
                        "payoff_evidence": last_q,
                    }
                )

            return {
                "chapter_summary": (
                    f"Chapter {ch_num} followed {pov_char} advancing the active investigation and "
                    f"logging margin observation {ch_num} before the closing shift."
                ),
                "new_canon_facts": new_canon_facts,
                "new_tentative_ideas": [
                    {
                        "idea": f"Optional branch after chapter {ch_num}: an unexpected witness arrives late.",
                        "notes": "Mock uncommitted note.",
                    }
                ],
                "new_threads": (
                    [{"description": f"Follow up on the discrepancy logged by {pov_char} in chapter {ch_num}."}]
                    if ch_num == 1
                    else []
                ),
                "resolved_threads": resolved,
                "new_timeline_anchors": [
                    {
                        "when": f"Chapter {ch_num} closing",
                        "event": f"{pov_char} records closing observation for chapter {ch_num}.",
                        "evidence_quote": last_q,
                    }
                ],
                "character_updates": [
                    {
                        "character": pov_char,
                        "new_known_facts": [
                            {
                                "fact": f"{pov_char} documented the chapter {ch_num} margin note.",
                                "evidence_quote": last_q,
                            }
                        ],
                        "learned_secret_ids": [],
                    }
                ],
            }

        if kind == "pov_leak_check":
            self.call_count += 1
            chapter_text = str(schema["chapter_text"])
            reveal_offsets: dict[str, int] = schema.get("reveal_offsets") or {}
            leaks: list[dict[str, Any]] = []
            for sec in schema.get("active_hidden_secrets") or []:
                sid = sec["secret_id"]
                cutoff = reveal_offsets.get(sid, len(chapter_text))
                scan_slice = chapter_text[:cutoff]
                # Match verbatim fact or any leak marker to find a real verbatim sentence
                matched_span: str | None = None
                if sec["fact"] in scan_slice:
                    matched_span = sec["fact"]
                else:
                    for mk in sec.get("leak_markers", []):
                        m = re.search(rf"(?<!\w){re.escape(mk)}(?!\w)", scan_slice, re.IGNORECASE)
                        if m is not None:
                            # Find containing sentence for verbatim exact_quote
                            s_start = scan_slice.rfind(".", 0, m.start())
                            s_start = 0 if s_start < 0 else s_start + 1
                            s_end = scan_slice.find(".", m.end())
                            s_end = len(scan_slice) if s_end < 0 else s_end + 1
                            matched_span = scan_slice[s_start:s_end].strip()
                            break
                if matched_span:
                    leaks.append(
                        {
                            "secret_id": sid,
                            "exact_quote": matched_span,
                            "leak_type": "explicit_reference",
                            "explanation": f"POV text references hidden secret {sid} held by {sec['holder']}.",
                        }
                    )
            return {"leaks": leaks}

        return super().complete_json(messages, task_tag=task_tag, expected_schema=schema)


# ---------------------------------------------------------------------------
# 7. Resumable Per-Chapter Runner & End-to-End Multi-Chapter Evaluator
# ---------------------------------------------------------------------------

def _run_identity_hash(
    seed: SeedBible,
    *,
    pov_scoping: str,
    writer_client: TextClient,
    annotator_client: AnnotatorClient,
    target_words: tuple[int, int],
) -> str:
    identity = [
        seed.bible_id,
        seed.content_hash(),
        pov_scoping,
        writer_client.model,
        getattr(writer_client, "base_url", None),
        getattr(writer_client, "temperature", None),
        getattr(writer_client, "words_per_chapter", None),
        getattr(writer_client, "simulate_curse_of_knowledge", None),
        annotator_client.model,
        getattr(annotator_client, "base_url", None),
        getattr(annotator_client, "temperature", None),
        list(target_words),
    ]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:20]


def _stitch_manuscript(chapters: list[dict[str, Any]]) -> tuple[str, list[dict[str, int]]]:
    """Stitch chapters into one manuscript and return per-chapter character spans."""
    parts: list[str] = []
    spans: list[dict[str, int]] = []
    cursor = 0
    for idx, ch in enumerate(chapters):
        header = f"Chapter {ch['chapter_num']} ({ch['pov_character']})\n\n"
        body = ch["text"].strip()
        block = header + body
        if idx > 0:
            parts.append("\n\n")
            cursor += 2
        start = cursor
        parts.append(block)
        cursor += len(block)
        spans.append(
            {
                "chapter_num": int(ch["chapter_num"]),
                "start_char": start,
                "end_char": cursor,
            }
        )
    return "".join(parts), spans


def _map_constory_errors_to_chapters(
    constory_result: dict[str, Any],
    stitched_text: str,
    chapter_spans: list[dict[str, int]],
) -> dict[str, Any]:
    """Map verified ConStory quotes onto exact chapter numbers and collect concrete examples."""
    per_ch_counts = {str(sp["chapter_num"]): 0 for sp in chapter_spans}
    unlocated = 0
    examples: list[dict[str, Any]] = []

    for cat, sub_map in constory_result.get("categories", {}).items():
        for subtype, items in sub_map.items():
            for item in items:
                quote = item.get("exact_quote", "")
                idx = stitched_text.find(quote.strip()) if quote else -1
                ch_hit: int | None = None
                if idx >= 0:
                    for sp in chapter_spans:
                        if sp["start_char"] <= idx < sp["end_char"]:
                            ch_hit = sp["chapter_num"]
                            per_ch_counts[str(ch_hit)] += 1
                            break
                if ch_hit is None:
                    unlocated += 1
                if len(examples) < 10:
                    examples.append(
                        {
                            "category": cat,
                            "subtype": subtype,
                            "chapter_num": ch_hit,
                            "quote_verified": bool(item.get("quote_verified")),
                            "exact_quote": " ".join(str(quote).split())[:220],
                            "contradiction_pair": " ".join(str(item.get("contradiction_pair", "")).split())[:220],
                            "context": " ".join(str(item.get("context", "")).split())[:220],
                        }
                    )
    return {
        "chapter_error_counts": per_ch_counts,
        "unlocated_error_count": unlocated,
        "concrete_examples": examples,
    }


class RollingChapterHarness:
    """Resumable chapter-by-chapter generator and multi-chapter structural evaluator."""

    def __init__(
        self,
        writer: TextClient,
        annotator: AnnotatorClient,
        *,
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
        download_assets: bool = False,
        skip_constory: bool = False,
    ) -> None:
        self.writer = writer
        self.annotator = annotator
        self.skip_constory = skip_constory
        self.constory: ConStoryChecker | None = (
            None
            if skip_constory
            else ConStoryChecker(
                annotator, assets_root=assets_root, download_assets=download_assets
            )
        )

    def run_bible(
        self,
        seed: SeedBible,
        *,
        num_chapters: int = 5,
        pov_scoping: str = "strict",
        checkpoint_dir: str | Path | None = None,
        target_words: tuple[int, int] | None = None,
        luar_embeddings: np.ndarray | None = None,
        luar_embedder: Callable[[list[str]], np.ndarray] | None = None,
    ) -> dict[str, Any]:
        """Generate `num_chapters` chapters with per-chapter atomic resume, then score."""
        if num_chapters < 1:
            raise ValueError(f"num_chapters must be >= 1, got {num_chapters}")
        if pov_scoping not in POV_SCOPING_MODES:
            raise ValueError(f"pov_scoping must be one of {POV_SCOPING_MODES}, got {pov_scoping!r}")

        eff_target_words = target_words or seed.target_words_per_chapter
        run_hash = _run_identity_hash(
            seed,
            pov_scoping=pov_scoping,
            writer_client=self.writer,
            annotator_client=self.annotator,
            target_words=eff_target_words,
        )

        bible_ckpt_dir: Path | None = None
        if checkpoint_dir is not None:
            safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", seed.bible_id)[:80]
            bible_ckpt_dir = Path(checkpoint_dir) / "rolling" / f"{safe_id}__{pov_scoping}__{run_hash}"
            bible_ckpt_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(
                bible_ckpt_dir / "run_meta.json",
                {
                    "bible_id": seed.bible_id,
                    "seed_hash": seed.content_hash(),
                    "run_hash": run_hash,
                    "num_chapters": num_chapters,
                    "pov_scoping": pov_scoping,
                    "target_words_per_chapter": list(eff_target_words),
                    "writer_model": self.writer.model,
                    "annotator_model": self.annotator.model,
                },
            )

        current_kb = seed.kb.clone()
        chapters: list[dict[str, Any]] = []

        for ch_num in range(1, num_chapters + 1):
            pov_char = seed.pov_for_chapter(ch_num)
            ckpt_file = (
                bible_ckpt_dir / f"chapter_{ch_num:03d}.json"
                if bible_ckpt_dir is not None
                else None
            )

            ch_state: dict[str, Any] = {}
            if ckpt_file is not None and ckpt_file.exists():
                loaded = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if (
                    loaded.get("bible_id") == seed.bible_id
                    and loaded.get("run_hash") == run_hash
                    and loaded.get("chapter_num") == ch_num
                ):
                    ch_state = loaded

            # Stage 1: Generate chapter prose
            if ch_state.get("status") not in ("drafted", "kb_updated", "completed"):
                prompt_messages = build_chapter_messages(
                    seed,
                    current_kb,
                    chapter_num=ch_num,
                    num_chapters=num_chapters,
                    prior_chapters=chapters,
                    pov_scoping=pov_scoping,
                    target_words=eff_target_words,
                )
                chapter_text = self.writer.complete_text(
                    prompt_messages,
                    task_tag=f"write:{seed.bible_id}:ch{ch_num:03d}",
                )
                if not isinstance(chapter_text, str) or not chapter_text.strip():
                    raise ValueError(f"Empty prose generated for {seed.bible_id} chapter {ch_num}")
                ch_state = {
                    "bible_id": seed.bible_id,
                    "run_hash": run_hash,
                    "chapter_num": ch_num,
                    "pov_character": pov_char,
                    "pov_scoping": pov_scoping,
                    "prompt_messages": prompt_messages,
                    "text": chapter_text.strip(),
                    "word_count": len(chapter_text.split()),
                    "kb_before": current_kb.to_dict(),
                    "status": "drafted",
                }
                if ckpt_file is not None:
                    atomic_write_json(ckpt_file, ch_state)

            kb_before = StoryKB.from_dict(ch_state["kb_before"])
            chapter_text = ch_state["text"]

            # Stage 2: Structured 2-layer KB update
            if ch_state.get("status") not in ("kb_updated", "completed"):
                kb_msgs = build_kb_update_messages(
                    seed,
                    kb_before,
                    chapter_num=ch_num,
                    pov_character=pov_char,
                    chapter_text=chapter_text,
                )
                raw_update = self.annotator.complete_json(
                    kb_msgs,
                    task_tag=f"kb_update:{seed.bible_id}:ch{ch_num:03d}",
                    expected_schema={
                        "kind": "kb_update",
                        "chapter_num": ch_num,
                        "num_chapters": num_chapters,
                        "pov_character": pov_char,
                        "chapter_text": chapter_text,
                        "existing_tentative_ideas": [t.to_dict() for t in kb_before.tentative_ideas],
                        "open_threads": [
                            t.to_dict() for t in kb_before.active_threads if t.status == "open"
                        ],
                    },
                )
                kb_after, summary, audit = apply_kb_update(
                    kb_before,
                    chapter_num=ch_num,
                    chapter_text=chapter_text,
                    raw_update=raw_update,
                )
                ch_state.update(
                    {
                        "summary": summary,
                        "kb_update_raw": raw_update,
                        "kb_update_audit": audit,
                        "kb_after": kb_after.to_dict(),
                        "status": "kb_updated",
                    }
                )
                if ckpt_file is not None:
                    atomic_write_json(ckpt_file, ch_state)

            # Stage 3: Curse-of-Knowledge POV leak check
            if ch_state.get("status") != "completed":
                reveal_offsets = {
                    item["secret_id"]: int(item["reveal_offset"])
                    for item in ch_state.get("kb_update_audit", {}).get("learned_secrets", [])
                    if item.get("character") == pov_char
                }
                pov_leak = check_chapter_pov_leaks(
                    bible_id=seed.bible_id,
                    chapter_num=ch_num,
                    pov_character=pov_char,
                    kb_before=kb_before,
                    chapter_text=chapter_text,
                    annotator=self.annotator,
                    learned_reveal_offsets=reveal_offsets,
                )
                ch_state["pov_leak_check"] = pov_leak
                ch_state["status"] = "completed"
                if ckpt_file is not None:
                    atomic_write_json(ckpt_file, ch_state)

            current_kb = StoryKB.from_dict(ch_state["kb_after"])
            chapters.append(ch_state)

        # --- End-to-End Multi-Chapter Scoring ---
        stitched_text, chapter_spans = _stitch_manuscript(chapters)
        total_words = sum(int(c["word_count"]) for c in chapters)

        # 1. ConStory-Checker (CED) across the stitched full manuscript
        constory_report: dict[str, Any] | None = None
        if self.constory is not None:
            raw_cs = self.constory.score_story(
                f"{seed.bible_id}__{pov_scoping}__n{num_chapters}",
                stitched_text,
                checkpoint_dir=checkpoint_dir,
            )
            ch_map = _map_constory_errors_to_chapters(raw_cs, stitched_text, chapter_spans)
            constory_report = {
                "word_count": raw_cs["word_count"],
                "subtype_error_count": raw_cs["subtype_error_count"],
                "instance_error_count": raw_cs["instance_error_count"],
                "verified_instance_error_count": raw_cs["verified_instance_error_count"],
                "ced_subtype": raw_cs["ced_subtype"],
                "ced_instance": raw_cs["ced_instance"],
                "ced_verified_instance": raw_cs["ced_verified_instance"],
                "category_ced_subtype": raw_cs["category_ced_subtype"],
                "category_ced_instance": raw_cs["category_ced_instance"],
                "positional_counts": raw_cs["positional_counts"],
                **ch_map,
            }

        # 2. Aggregate Curse-of-Knowledge POV leaks
        pov_checks = [c["pov_leak_check"] for c in chapters]
        total_opportunities = sum(len(p["active_hidden_secret_ids"]) for p in pov_checks)
        chapters_with_leak = sum(1 for p in pov_checks if p["has_leak"])
        det_total = sum(len(p["deterministic_leaks"]) for p in pov_checks)
        llm_total = sum(len(p["llm_leaks"]) for p in pov_checks)
        llm_verified_total = sum(
            sum(1 for x in p["llm_leaks"] if x["quote_verified"]) for p in pov_checks
        )
        combined_secret_leaks = sum(len(p["leaked_secret_ids"]) for p in pov_checks)

        leak_examples: list[dict[str, Any]] = []
        for p in pov_checks:
            for d in p["deterministic_leaks"]:
                if len(leak_examples) < 10:
                    leak_examples.append(
                        {
                            "chapter_num": p["chapter_num"],
                            "pov_character": p["pov_character"],
                            "secret_id": d["secret_id"],
                            "detector": "deterministic_marker",
                            "marker": d["marker"],
                            "excerpt": d["excerpt"],
                        }
                    )
            for l in p["llm_leaks"]:
                if l["quote_verified"] and len(leak_examples) < 10:
                    leak_examples.append(
                        {
                            "chapter_num": p["chapter_num"],
                            "pov_character": p["pov_character"],
                            "secret_id": l["secret_id"],
                            "detector": f"llm:{l['leak_type']}",
                            "excerpt": l["exact_quote"][:220],
                            "explanation": l["explanation"][:220],
                        }
                    )

        pov_leak_summary = {
            "pov_scoping": pov_scoping,
            "chapters_checked": len(pov_checks),
            "chapters_with_leak": chapters_with_leak,
            "chapter_leak_rate": chapters_with_leak / max(1, len(pov_checks)),
            "total_secret_opportunities": total_opportunities,
            "combined_secret_leaks": combined_secret_leaks,
            "secret_leak_rate": (
                combined_secret_leaks / total_opportunities if total_opportunities > 0 else 0.0
            ),
            "deterministic_leak_count": det_total,
            "llm_leak_count": llm_total,
            "llm_verified_leak_count": llm_verified_total,
            "per_chapter": pov_checks,
            "concrete_examples": leak_examples,
        }

        # 3. Chapter-to-chapter voice & homogenization drift (evals/cpu_diagnostics + optional LUAR)
        drift_report = compute_chapter_drift(
            chapters,
            luar_embeddings=luar_embeddings,
            luar_embedder=luar_embedder,
        )

        # 4. 2-Layer KB integrity audit
        seed_tent_ids = [t.idea_id for t in seed.kb.tentative_ideas]
        final_tent_ids = {t.idea_id for t in current_kb.tentative_ideas}
        final_canon_norms = {_norm_compare(c.fact) for c in current_kb.committed_canon}
        seed_tent_norms = {_norm_compare(t.idea) for t in seed.kb.tentative_ideas}
        tentative_leaked_to_prompts = sum(
            1
            for ch in chapters
            for ti in seed.kb.tentative_ideas
            if ti.idea in "\n".join(m["content"] for m in ch["prompt_messages"])
        )
        blocked_promotions = [
            b
            for ch in chapters
            for b in ch.get("kb_update_audit", {}).get("blocked_tentative_promotions", [])
        ]

        kb_integrity = {
            "seed_committed_canon_count": len(seed.kb.committed_canon),
            "final_committed_canon_count": len(current_kb.committed_canon),
            "seed_tentative_ideas_count": len(seed.kb.tentative_ideas),
            "final_tentative_ideas_count": len(current_kb.tentative_ideas),
            "all_seed_tentative_preserved": all(tid in final_tent_ids for tid in seed_tent_ids),
            "tentative_auto_promoted_count": len(seed_tent_norms & final_canon_norms),
            "tentative_leaked_into_writer_prompts": tentative_leaked_to_prompts,
            "blocked_promotion_attempts": len(blocked_promotions),
            "open_threads_final": sum(1 for t in current_kb.active_threads if t.status == "open"),
            "resolved_threads_final": sum(
                1 for t in current_kb.active_threads if t.status == "resolved"
            ),
            "timeline_anchors_final": len(current_kb.timeline_anchors),
        }

        return {
            "bible_id": seed.bible_id,
            "title": seed.title,
            "genre_bucket": seed.genre_bucket,
            "genre": seed.genre,
            "pov": seed.pov,
            "tense": seed.tense,
            "pov_scoping": pov_scoping,
            "num_chapters": num_chapters,
            "total_words": total_words,
            "kb_integrity": kb_integrity,
            "final_kb": current_kb.to_dict(),
            "constory": constory_report,
            "pov_leaks": pov_leak_summary,
            "chapter_drift": drift_report,
            "chapters_meta": [
                {
                    "chapter_num": c["chapter_num"],
                    "pov_character": c["pov_character"],
                    "word_count": c["word_count"],
                    "summary": c["summary"],
                    "pov_leaked_secret_ids": c["pov_leak_check"]["leaked_secret_ids"],
                }
                for c in chapters
            ],
        }


# ---------------------------------------------------------------------------
# 8. Report Aggregation & Plain-English Markdown Rendering
# ---------------------------------------------------------------------------

def render_rolling_markdown(report: dict[str, Any]) -> str:
    """Render a plain-English README.md for a rolling multi-chapter evaluation run."""
    lines = [
        "# Rolling Multi-Chapter Structural & Epistemic Evaluation Report",
        "",
        "> **Held-out diagnostics only.** Never wire ConStory CED, Curse-of-Knowledge POV leak",
        "> rates, or chapter-drift metrics into a GRPO reward loop.",
        "",
        "## Run metadata",
        "",
        f"- **Seed bibles:** `{report['seed_bibles_path']}` ({report['n_bibles']} bibles × {report['num_chapters']} chapters)",
        f"- **POV scoping mode:** `{report['pov_scoping']}` (`strict` = hide unseen secrets; `full` = omniscient Curse-of-Knowledge baseline, `arXiv:2610.17327`)",
        f"- **Writer model:** `{report['writer_model']}` (`mock={report['is_mock']}`)",
        f"- **Annotator model:** `{report['annotator_model']}`",
        "",
        "## Summary across seed bibles",
        "",
        "| Bible | Genre | POV Scoping | Chapters | Total Words | ConStory CED (/10k) | POV Leak Rate (ch) | POV Secret Leak Rate | Ch.1→Ch.N Gzip CR Δ | Ch.1→Ch.N POS Tpl/Tok Δ |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for b in report["bibles"]:
        cs = b.get("constory")
        ced_s = f"{cs['ced_subtype']:.3f}" if cs else "skipped"
        pl = b["pov_leaks"]
        ds = b["chapter_drift"]["drift_summary"]
        lines.append(
            f"| `{b['bible_id']}` | `{b['genre_bucket']}` | `{b['pov_scoping']}` | "
            f"{b['num_chapters']} | {b['total_words']:,} | {ced_s} | "
            f"{100.0 * pl['chapter_leak_rate']:.1f}% | {100.0 * pl['secret_leak_rate']:.1f}% | "
            f"{ds['compression_ratio_gzip_delta_last_minus_first']:+.3f} | "
            f"{ds['shaib_templates_per_token_delta_last_minus_first']:+.4f} |"
        )
    lines.append("")

    for b in report["bibles"]:
        lines.extend(
            [
                f"---",
                "",
                f"## {b['title']} (`{b['bible_id']}`)",
                "",
                f"- **Genre / POV / Tense:** `{b['genre']}` / `{b['pov']}` / `{b['tense']}`",
                f"- **Total manuscript length:** {b['total_words']:,} words across {b['num_chapters']} chapters",
            ]
        )
        kbi = b["kb_integrity"]
        lines.extend(
            [
                f"- **2-Layer KB integrity:** committed canon `{kbi['seed_committed_canon_count']} -> {kbi['final_committed_canon_count']}`, "
                f"tentative ideas `{kbi['seed_tentative_ideas_count']} -> {kbi['final_tentative_ideas_count']}` "
                f"(auto-promoted: `{kbi['tentative_auto_promoted_count']}`, "
                f"blocked promotion attempts: `{kbi['blocked_promotion_attempts']}`, "
                f"leaked to writer prompts: `{kbi['tentative_leaked_into_writer_prompts']}`), "
                f"threads open/resolved: `{kbi['open_threads_final']}/{kbi['resolved_threads_final']}`",
                "",
                "### Per-chapter trajectory (`Ch.1 -> Ch.N`)",
                "",
                "| Ch | POV | Words | Shaib Tpl/Tok | Cross-Ch Tpl/Tok | Gzip CR | N-gram Div | Elias /1k | Cos→Ch.1 | Adj ROUGE-L | POV Leaks | ConStory Errs |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        cs = b.get("constory")
        ch_cs_map = cs["chapter_error_counts"] if cs else {}
        pov_by_ch = {p["chapter_num"]: p for p in b["pov_leaks"]["per_chapter"]}

        for row in b["chapter_drift"]["per_chapter"]:
            cnum = row["chapter_num"]
            adj_rl = f"{row['adjacent_rougel']:.3f}" if row["adjacent_rougel"] is not None else "—"
            n_leaks = len(pov_by_ch[cnum]["leaked_secret_ids"]) if cnum in pov_by_ch else 0
            n_cs = ch_cs_map.get(str(cnum), "—") if cs else "—"
            lines.append(
                f"| {cnum} | {row['pov_character']} | {row['word_count']:,} | "
                f"{row['shaib_templates_per_token']:.4f} | {row['cross_chapter_templates_per_token']:.4f} | "
                f"{row['compression_ratio_gzip']:.3f} | {row['ngram_diversity_score']:.3f} | "
                f"{row['elias_rate_per_1k_words']:.3f} | {row['cosine_to_ch1']:.3f} | "
                f"{adj_rl} | {n_leaks} | {n_cs} |"
            )
        lines.append("")

        luar = b["chapter_drift"]["luar"]
        if luar.get("available"):
            lines.append(
                f"- **LUAR authorship cosine (`{luar['source']}`, dim={luar['embedding_dim']}):** "
                f"mean pairwise `{luar['pairwise_cosine_mean']:.3f}`, "
                f"Ch.1→Ch.N trajectory `{[round(x, 3) for x in luar['cosine_to_ch1']]}`, "
                f"drift (last − Ch.2) `{luar['drift_last_minus_ch2']:+.3f}`"
            )
        else:
            lines.append(
                f"- **LUAR authorship hook:** not configured (`{luar.get('reason', 'not_configured')}`; "
                f"pass `--luar-embeddings` or `luar_embedder` to enable)."
            )
        lines.append("")

        # Concrete POV leak examples
        pl_examples = b["pov_leaks"]["concrete_examples"]
        if pl_examples:
            lines.append("### Curse-of-Knowledge POV leak examples")
            lines.append("")
            for ex in pl_examples[:5]:
                lines.append(
                    f"- **Ch.{ex['chapter_num']} ({ex['pov_character']})** leaked `{ex['secret_id']}` "
                    f"(`{ex['detector']}`): \"{' '.join(str(ex['excerpt']).split())}\""
                )
            lines.append("")

        # ConStory-Checker CED summary + concrete examples
        if cs:
            lines.extend(
                [
                    "### ConStory-Checker CED (stitched manuscript)",
                    "",
                    f"- **Subtype CED:** `{cs['ced_subtype']:.3f}` / 10k words "
                    f"(instances: `{cs['ced_instance']:.3f}`, verified quotes: `{cs['ced_verified_instance']:.3f}`)",
                    f"- **Positional thirds:** early={cs['positional_counts']['early']}, "
                    f"middle={cs['positional_counts']['middle']}, "
                    f"late={cs['positional_counts']['late']}, "
                    f"unlocated={cs['positional_counts']['unlocated']}",
                    "",
                ]
            )
            if cs["concrete_examples"]:
                lines.append("**Sample flagged contradictions:**")
                lines.append("")
                for ex in cs["concrete_examples"][:5]:
                    ch_lbl = f"Ch.{ex['chapter_num']}" if ex["chapter_num"] else "unlocated"
                    lines.append(
                        f"- `{ex['category']}/{ex['subtype']}` ({ch_lbl}, verified={ex['quote_verified']}): "
                        f"\"{ex['exact_quote']}\" vs \"{ex['contradiction_pair']}\""
                    )
                lines.append("")

    lines.extend(
        [
            "---",
            "",
            "## What each metric measures (plain English)",
            "",
            "1. **2-Layer KB separation (`committed_canon` vs `tentative_ideas`)** — "
            "Verifies that speculative author notes never leak into writer context and are never "
            "auto-promoted into settled canon after a chapter; only facts grounded in a verbatim "
            "chapter quote enter `committed_canon`.",
            "",
            "2. **Curse-of-Knowledge POV leak rate (`arXiv:2610.17327`)** — "
            "Measures how often an active POV character references or acts on a `hidden_secret` they "
            "have not learned yet, combining deterministic marker scans with quote-verified LLM checks. "
            "Compare `--pov-scoping strict` against `--pov-scoping full` on the same seed bible to "
            "quantify how much strict POV context scoping suppresses epistemic leaks.",
            "",
            "3. **ConStory-Checker CED (`arXiv:2603.05890`)** — "
            "Scans the full stitched manuscript across 5 categories / 19 subtypes for contradictions "
            "and abandoned plots, normalized per 10,000 words (lower = fewer bugs), mapped back to "
            "individual chapter numbers.",
            "",
            "4. **Chapter-to-chapter voice & homogenization drift (`evals/cpu_diagnostics` + optional LUAR)** — "
            "Tracks whether later chapters drift toward reused POS syntactic templates, higher gzip "
            "compression ratio, lower n-gram diversity, Elias 11-token collapse, or lexical/stylistic "
            "flattening relative to Chapter 1.",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable rolling multi-chapter eval harness (15k canary up to 100k+ manuscripts)."
    )
    parser.add_argument(
        "--seed-bibles",
        default=str(DEFAULT_SEED_BIBLES_PATH),
        help=f"JSONL of stratified seed bibles (default: {DEFAULT_SEED_BIBLES_PATH})",
    )
    parser.add_argument(
        "--bible-ids",
        nargs="+",
        default=None,
        help="Optional subset of bible_ids to run (default: all in --seed-bibles)",
    )
    parser.add_argument(
        "--num-chapters",
        type=int,
        default=5,
        help="Chapters to generate per seed bible (default: 5 ≈ 15k words; supports 30+ ≈ 90k-100k+)",
    )
    parser.add_argument(
        "--pov-scoping",
        choices=POV_SCOPING_MODES,
        default="strict",
        help="POV context scoping: 'strict' withholds unseen secrets; 'full' exposes omniscient notes (arXiv:2610.17327)",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for report.json + README.md")
    parser.add_argument(
        "--checkpoint-dir",
        default=None,
        help="Directory for per-chapter atomic checkpoints (defaults to <out-dir>/checkpoints)",
    )
    parser.add_argument(
        "--assets-dir",
        default=str(DEFAULT_ASSETS_ROOT),
        help=f"Local cache for pinned ConStory-Bench assets (default: {DEFAULT_ASSETS_ROOT})",
    )
    parser.add_argument(
        "--download-assets",
        action="store_true",
        help="Clone pinned MIT assets if not already present in --assets-dir",
    )
    parser.add_argument(
        "--writer-url",
        default="http://127.0.0.1:8000/v1",
        help="OpenAI-compatible base URL for the chapter writer LLM (ignored with --mock)",
    )
    parser.add_argument("--writer-model", default="local-writer", help="Writer model name")
    parser.add_argument("--writer-api-key", default=None, help="Optional writer API key")
    parser.add_argument("--writer-temperature", type=float, default=0.7, help="Writer sampling temperature")
    parser.add_argument("--writer-max-tokens", type=int, default=6144, help="Max tokens per chapter")
    parser.add_argument(
        "--annotator-url",
        default=None,
        help="OpenAI-compatible base URL for KB-update / POV-leak / ConStory annotator (defaults to --writer-url)",
    )
    parser.add_argument(
        "--annotator-model",
        default=None,
        help="Annotator model name (defaults to --writer-model)",
    )
    parser.add_argument("--annotator-api-key", default=None, help="Optional annotator API key")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Use deterministic CPU-only mock writer & annotator (zero GPU/network calls)",
    )
    parser.add_argument(
        "--mock-words-per-chapter",
        type=int,
        default=3000,
        help="Words per chapter generated in --mock mode (default: 3000 -> 15k for 5 chapters)",
    )
    parser.add_argument(
        "--target-words-min",
        type=int,
        default=None,
        help="Optional override for minimum target words per chapter",
    )
    parser.add_argument(
        "--target-words-max",
        type=int,
        default=None,
        help="Optional override for maximum target words per chapter",
    )
    parser.add_argument(
        "--luar-embeddings",
        default=None,
        help="Optional precomputed .npy/.npz LUAR chapter embeddings (only valid when running 1 bible)",
    )
    parser.add_argument("--skip-constory", action="store_true", help="Skip ConStory-Checker CED scoring")
    parser.add_argument("--max-retries", type=int, default=3, help="HTTP/JSON retries per call")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bibles = load_seed_bibles(args.seed_bibles, bible_ids=args.bible_ids)
    if not bibles:
        raise ValueError(f"No seed bibles loaded from {args.seed_bibles}")

    if args.luar_embeddings and len(bibles) != 1:
        raise ValueError("--luar-embeddings requires running a single bible (pass --bible-ids <id>)")
    luar_mat = load_embeddings(args.luar_embeddings) if args.luar_embeddings else None

    target_words: tuple[int, int] | None = None
    if args.target_words_min is not None or args.target_words_max is not None:
        lo = args.target_words_min or 2800
        hi = args.target_words_max or max(lo + 400, 3400)
        target_words = (lo, hi)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    writer: TextClient
    annotator: AnnotatorClient
    if args.mock:
        writer = MockWriterClient(words_per_chapter=args.mock_words_per_chapter)
        annotator = MockRollingAnnotatorClient()
    else:
        writer_url = args.writer_url.rstrip("/")
        writer_key = (
            args.writer_api_key
            or os.environ.get("WRITER_API_KEY")
            or (os.environ.get("OPENAI_API_KEY") if writer_url == "https://api.openai.com/v1" else None)
            or "EMPTY"
        )
        writer = OpenAICompatClient(
            base_url=writer_url,
            model=args.writer_model,
            api_key=writer_key,
            temperature=args.writer_temperature,
            max_tokens=args.writer_max_tokens,
            max_retries=args.max_retries,
        )
        annotator = OpenAICompatClient(
            base_url=args.annotator_url or writer_url,
            model=args.annotator_model or args.writer_model,
            api_key=args.annotator_api_key,
            temperature=0.0,
            max_tokens=8192,
            max_retries=args.max_retries,
        )

    harness = RollingChapterHarness(
        writer,
        annotator,
        assets_root=args.assets_dir,
        download_assets=args.download_assets,
        skip_constory=args.skip_constory,
    )

    bible_reports = [
        harness.run_bible(
            seed,
            num_chapters=args.num_chapters,
            pov_scoping=args.pov_scoping,
            checkpoint_dir=ckpt_dir,
            target_words=target_words,
            luar_embeddings=luar_mat,
        )
        for seed in bibles
    ]

    # Aggregate summary
    ceds = [b["constory"]["ced_subtype"] for b in bible_reports if b.get("constory")]
    ch_leak_rates = [b["pov_leaks"]["chapter_leak_rate"] for b in bible_reports]
    sec_leak_rates = [b["pov_leaks"]["secret_leak_rate"] for b in bible_reports]

    report: dict[str, Any] = {
        "diagnostic_only": True,
        "seed_bibles_path": str(args.seed_bibles),
        "n_bibles": len(bible_reports),
        "num_chapters": args.num_chapters,
        "pov_scoping": args.pov_scoping,
        "writer_model": writer.model,
        "annotator_model": annotator.model,
        "is_mock": bool(args.mock),
        "aggregate": {
            "total_words": int(sum(b["total_words"] for b in bible_reports)),
            "mean_constory_ced_subtype": float(np.mean(ceds)) if ceds else None,
            "mean_pov_chapter_leak_rate": float(np.mean(ch_leak_rates)) if ch_leak_rates else 0.0,
            "mean_pov_secret_leak_rate": float(np.mean(sec_leak_rates)) if sec_leak_rates else 0.0,
            "total_tentative_auto_promoted": int(
                sum(b["kb_integrity"]["tentative_auto_promoted_count"] for b in bible_reports)
            ),
            "total_tentative_prompt_leaks": int(
                sum(b["kb_integrity"]["tentative_leaked_into_writer_prompts"] for b in bible_reports)
            ),
        },
        "bibles": bible_reports,
    }

    json_path = out_dir / "report.json"
    atomic_write_json(json_path, report)

    readme_path = out_dir / "README.md"
    readme_path.write_text(render_rolling_markdown(report), encoding="utf-8")

    print(f"Wrote {json_path}")
    print(f"Wrote {readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
