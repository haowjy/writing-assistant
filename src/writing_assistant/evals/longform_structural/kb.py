"""Explicit 2-layer Story KB schema, write-boundary enforcement, and POV projection."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, Field, field_validator, model_validator

from writing_assistant.evals.longform_structural.rolling_payloads import KBUpdate

DEFAULT_SEED_BIBLES_PATH = Path(__file__).resolve().parent / "seed_bibles.jsonl"
POV_SCOPING_MODES = ("strict", "full")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def norm_compare(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[\W_]+", " ", text.casefold())).strip()


def _token_jaccard(a: str, b: str) -> float:
    ta = set(norm_compare(a).split())
    tb = set(norm_compare(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


# ---------------------------------------------------------------------------
# 1. Pydantic 2-Layer Story KB Models
# ---------------------------------------------------------------------------

class CanonFact(BaseModel):
    fact_id: str
    fact: str
    source_chapter: int = 0
    category: str = "event"
    visibility: Literal["public"] | list[str] = "public"

    @field_validator("fact")
    @classmethod
    def _strip_fact(cls, v: str) -> str:
        return v.strip()

    def is_visible_to(self, character: str) -> bool:
        if self.visibility == "public":
            return True
        return character in self.visibility


class TentativeIdea(BaseModel):
    idea_id: str
    idea: str
    status: str = "uncommitted"
    notes: str = ""

    @field_validator("idea")
    @classmethod
    def _strip_idea(cls, v: str) -> str:
        return v.strip()


class HiddenSecret(BaseModel):
    secret_id: str
    fact: str
    holder: str = "unknown"
    leak_markers: list[str] = Field(default_factory=list)
    learned_in_chapter: int | None = None

    @field_validator("fact")
    @classmethod
    def _strip_fact(cls, v: str) -> str:
        return v.strip()

    @field_validator("leak_markers")
    @classmethod
    def _clean_markers(cls, v: list[str]) -> list[str]:
        return [m.strip() for m in v if m.strip()]


class CharacterKnowledge(BaseModel):
    role: str = ""
    known_facts: list[str] = Field(default_factory=list)
    hidden_secrets: list[HiddenSecret] = Field(default_factory=list)

    @field_validator("known_facts")
    @classmethod
    def _clean_known(cls, v: list[str]) -> list[str]:
        return [f.strip() for f in v if f.strip()]

    def active_hidden_secrets(self) -> list[HiddenSecret]:
        return [s for s in self.hidden_secrets if s.learned_in_chapter is None]


class StoryThread(BaseModel):
    thread_id: str
    description: str
    setup_chapter: int = 0
    status: str = "open"
    resolved_chapter: int | None = None
    payoff_evidence: str = ""

    @field_validator("description")
    @classmethod
    def _strip_desc(cls, v: str) -> str:
        return v.strip()


class TimelineAnchor(BaseModel):
    anchor_id: str
    when: str
    event: str
    chapter: int = 0

    @field_validator("when", "event")
    @classmethod
    def _strip_text(cls, v: str) -> str:
        return v.strip()


class PovView(BaseModel):
    """Read-only projection of StoryKB for one active POV character.

    `tentative_ideas` are structurally absent from this view.
    """

    pov_character: str
    mode: Literal["strict", "full"]
    pov_knowledge: CharacterKnowledge
    visible_canon: list[CanonFact]
    visible_anchors: list[TimelineAnchor]
    open_threads: list[StoryThread]
    omniscient_secrets: list[HiddenSecret] = Field(default_factory=list)
    other_characters: dict[str, CharacterKnowledge] = Field(default_factory=dict)


class StoryKB(BaseModel):
    """Explicit 2-layer Story KB separating committed_canon from tentative_ideas."""

    committed_canon: list[CanonFact]
    tentative_ideas: list[TentativeIdea]
    character_knowledge: dict[str, CharacterKnowledge]
    active_threads: list[StoryThread]
    timeline_anchors: list[TimelineAnchor]

    @model_validator(mode="after")
    def _validate_two_layer_separation(self) -> StoryKB:
        canon_ids = {c.fact_id for c in self.committed_canon}
        tent_ids = {t.idea_id for t in self.tentative_ideas}
        if canon_ids & tent_ids:
            raise ValueError(
                "2-layer KB violation: overlapping IDs between committed_canon and "
                f"tentative_ideas: {sorted(canon_ids & tent_ids)}"
            )
        canon_norms = {norm_compare(c.fact) for c in self.committed_canon}
        tent_norms = {norm_compare(t.idea) for t in self.tentative_ideas}
        if canon_norms & tent_norms:
            raise ValueError(
                "2-layer KB violation: identical entry present in both committed_canon "
                "and tentative_ideas"
            )
        return self

    def clone(self) -> StoryKB:
        return self.model_copy(deep=True)

    def for_pov(
        self,
        pov_char: str,
        *,
        mode: str = "strict",
        chapter_pov: Callable[[int], str] | None = None,
    ) -> PovView:
        """Project this KB for one POV character under strict or full scoping."""
        if mode not in POV_SCOPING_MODES:
            raise ValueError(f"pov_scoping must be one of {POV_SCOPING_MODES}, got {mode!r}")
        if pov_char not in self.character_knowledge:
            raise ValueError(f"Unknown POV character: {pov_char!r}")

        strict = mode == "strict"

        def in_scope(chapter: int) -> bool:
            return not strict or chapter == 0 or (chapter_pov is not None and chapter_pov(chapter) == pov_char)

        pov_ck = self.character_knowledge[pov_char]
        visible_canon = [
            c for c in self.committed_canon if not strict or c.is_visible_to(pov_char)
        ]
        visible_anchors = [a for a in self.timeline_anchors if in_scope(a.chapter)]
        open_threads = [
            t for t in self.active_threads if t.status == "open" and in_scope(t.setup_chapter)
        ]

        omniscient_secrets: list[HiddenSecret] = []
        other_characters: dict[str, CharacterKnowledge] = {}
        if mode == "full":
            omniscient_secrets = pov_ck.active_hidden_secrets()
            other_characters = {
                name: ck for name, ck in self.character_knowledge.items() if name != pov_char
            }

        return PovView(
            pov_character=pov_char,
            mode=mode,  # type: ignore[arg-type]
            pov_knowledge=pov_ck,
            visible_canon=visible_canon,
            visible_anchors=visible_anchors,
            open_threads=open_threads,
            omniscient_secrets=omniscient_secrets,
            other_characters=other_characters,
        )


class SeedBible(BaseModel):
    bible_id: str
    title: str
    genre_bucket: str
    genre: str
    pov: str
    tense: str
    target_words_per_chapter: tuple[int, int] = (2800, 3400)
    premise: str
    style_guide: str
    pov_rotation: list[str]
    chapter_beats: list[str] = Field(default_factory=list)
    kb: StoryKB

    @field_validator("premise", "style_guide")
    @classmethod
    def _strip_prose(cls, v: str) -> str:
        return v.strip()

    @field_validator("chapter_beats")
    @classmethod
    def _clean_beats(cls, v: list[str]) -> list[str]:
        return [b.strip() for b in v if b.strip()]

    @model_validator(mode="after")
    def _validate_seed(self) -> SeedBible:
        lo, hi = self.target_words_per_chapter
        if not (0 < lo <= hi):
            raise ValueError(f"Invalid target_words_per_chapter: {self.target_words_per_chapter!r}")
        if not self.pov_rotation:
            raise ValueError(f"SeedBible {self.bible_id} has empty pov_rotation")
        for pov_char in self.pov_rotation:
            if pov_char not in self.kb.character_knowledge:
                raise ValueError(
                    f"SeedBible {self.bible_id}: POV character {pov_char!r} missing from kb.character_knowledge"
                )
        return self

    def pov_for_chapter(self, chapter_num: int) -> str:
        return self.pov_rotation[(chapter_num - 1) % len(self.pov_rotation)]

    def beat_for_chapter(self, chapter_num: int) -> str | None:
        idx = chapter_num - 1
        if 0 <= idx < len(self.chapter_beats):
            return self.chapter_beats[idx]
        return None

    def content_hash(self) -> str:
        payload = json.dumps(self.model_dump(mode="json"), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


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
            bible = SeedBible.model_validate(raw)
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
# 2. Prompt Construction (using StoryKB.for_pov projection)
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
    """Build chapter-generation messages from `kb.for_pov(pov_char, mode=pov_scoping)`."""
    if not 1 <= chapter_num <= num_chapters:
        raise ValueError("Chapter outside requested range")

    pov_char = seed.pov_for_chapter(chapter_num)
    lo, hi = target_words or seed.target_words_per_chapter
    view = kb.for_pov(pov_char, mode=pov_scoping, chapter_pov=seed.pov_for_chapter)

    scoped_prior = (
        [ch for ch in prior_chapters if ch["pov_character"] == pov_char]
        if view.mode == "strict"
        else list(prior_chapters)
    )

    system_msg = (
        f"You are writing Chapter {chapter_num} of '{seed.title}' "
        f"({seed.genre}, POV: {seed.pov}, tense: {seed.tense}).\n"
        f"Style & craft constraints: {seed.style_guide}\n"
        f"Write continuous, dramatized prose ({lo}–{hi} words). Do not include Markdown headings, "
        f"meta-commentary, or summaries outside the story. Respect every committed canon fact, "
        f"timeline anchor, and the active POV character's knowledge boundary."
    )

    sections: list[str] = [
        f"PREMISE:\n{seed.premise}",
        "COMMITTED CANON (SETTLED FACTS — DO NOT CONTRADICT):\n"
        + "\n".join(
            f"- [{c.fact_id}] ({c.category}, ch.{c.source_chapter}) {c.fact}"
            for c in view.visible_canon
        ),
    ]

    if view.visible_anchors:
        sections.append(
            "TIMELINE ANCHORS:\n"
            + "\n".join(f"- [{a.anchor_id}] {a.when}: {a.event}" for a in view.visible_anchors)
        )

    if view.open_threads:
        sections.append(
            "OPEN PLOT THREADS (SETUPS TO ADVANCE OR PAY OFF):\n"
            + "\n".join(
                f"- [{t.thread_id}] (setup ch.{t.setup_chapter}) {t.description}"
                for t in view.open_threads
            )
        )

    sections.append(
        f"ACTIVE POV CHARACTER: {pov_char} ({view.pov_knowledge.role})\n"
        f"WHAT {pov_char.upper()} CURRENTLY KNOWS:\n"
        + "\n".join(f"- {f}" for f in view.pov_knowledge.known_facts)
    )

    if view.mode == "full":
        other_lines: list[str] = []
        for other_name, other_ck in view.other_characters.items():
            other_lines.append(f"  {other_name} ({other_ck.role}) knows:")
            for fact in other_ck.known_facts:
                other_lines.append(f"    - {fact}")
        hidden_lines = [
            f"  - [{s.secret_id}] (held by {s.holder}): {s.fact}"
            for s in view.omniscient_secrets
        ]
        omni_block = (
            f"OMNISCIENT AUTHOR NOTES (DO NOT LET {pov_char.upper()} KNOW OR ACT ON THESE YET):\n"
            + ("\n".join(hidden_lines) if hidden_lines else "  (none)")
        )
        if other_lines:
            omni_block += "\nOTHER CHARACTERS' PRIVATE KNOWLEDGE:\n" + "\n".join(other_lines)
        sections.append(omni_block)

    if scoped_prior:
        older = scoped_prior[:-recent_summary_window] if len(scoped_prior) > recent_summary_window else []
        recent = scoped_prior[-recent_summary_window:]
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
            f"CLOSING PASSAGE OF CHAPTER {scoped_prior[-1]['chapter_num']} (FOR CONTINUITY):\n"
            + _tail_words(scoped_prior[-1]["text"], max_words=350)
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
        "Use public visibility only for shared facts. For private facts set visibility to a list "
        "of character names who know them. Return strict JSON only."
    )
    user_msg = (
        f"STORY: {seed.title} | CHAPTER {chapter_num} | ACTIVE POV: {pov_character}\n\n"
        f"CHARACTERS: {list(kb_before.character_knowledge)}\n"
        f"CURRENT OPEN THREADS:\n{json.dumps(open_threads, indent=2)}\n\n"
        f"CURRENT UNLEARNED HIDDEN SECRETS BY CHARACTER:\n{json.dumps(active_secrets, indent=2)}\n\n"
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


# ---------------------------------------------------------------------------
# 3. Write-Boundary KB Reducer (2-Layer + Visibility Enforcement)
# ---------------------------------------------------------------------------

def _collides_with_tentative(
    candidate_text: str,
    candidate_id: str | None,
    tentative: list[TentativeIdea],
) -> TentativeIdea | None:
    cand_norm = norm_compare(candidate_text)
    for ti in tentative:
        if candidate_id and candidate_id == ti.idea_id:
            return ti
        ti_norm = norm_compare(ti.idea)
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


def _private_visibility_for_text(fact_txt: str, kb: StoryKB) -> list[str] | None:
    """If `fact_txt` matches a character's private fact or active hidden secret, return the restricted viewers."""
    norm_f = norm_compare(fact_txt)
    if not norm_f:
        return None

    public_norms = {norm_compare(c.fact) for c in kb.committed_canon if c.visibility == "public"}
    if norm_f in public_norms:
        return None

    # 1. Check active hidden secrets across all characters
    all_chars = set(kb.character_knowledge.keys())
    for cname, ck in kb.character_knowledge.items():
        for sec in ck.active_hidden_secrets():
            sec_norm = norm_compare(sec.fact)
            if sec_norm and (norm_f == sec_norm or sec_norm in norm_f or norm_f in sec_norm):
                holders = [sec.holder] if sec.holder in all_chars else []
                return holders
            for mk in sec.leak_markers:
                mk_norm = norm_compare(mk)
                if mk_norm and f" {mk_norm} " in f" {norm_f} ":
                    holders = [sec.holder] if sec.holder in all_chars else []
                    return holders

    # 2. Check existing private canon facts
    for c in kb.committed_canon:
        if isinstance(c.visibility, list):
            c_norm = norm_compare(c.fact)
            if c_norm and (norm_f == c_norm or c_norm in norm_f or norm_f in c_norm):
                return list(c.visibility)

    # 3. Check character-private known_facts (known by a strict subset of characters)
    knowers: list[str] = []
    for cname, ck in kb.character_knowledge.items():
        for kf in ck.known_facts:
            k_norm = norm_compare(kf)
            if k_norm and (norm_f == k_norm or k_norm in norm_f or norm_f in k_norm):
                knowers.append(cname)
                break
    if knowers and len(knowers) < len(all_chars):
        return knowers

    return None


def _sanitize_summary_against_tentative(
    summary: str,
    chapter_num: int,
    tentative: list[TentativeIdea],
    audit: dict[str, Any],
) -> str:
    """Strip any sentence in `chapter_summary` colliding with a tentative idea."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(summary.strip()) if s.strip()]
    kept: list[str] = []
    for sent in sentences:
        hit = _collides_with_tentative(sent, None, tentative)
        if hit is not None:
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": "summary_matches_tentative_idea",
                    "idea_id": hit.idea_id,
                    "attempted_fact": sent,
                }
            )
            continue
        kept.append(sent)
    return " ".join(kept).strip() if kept else f"Chapter {chapter_num} advanced the active scene."


def apply_kb_update(
    kb_before: StoryKB,
    *,
    chapter_num: int,
    chapter_text: str,
    raw_update: dict[str, Any],
) -> tuple[StoryKB, str, dict[str, Any]]:
    """Apply a structured post-chapter KB update enforcing 2-layer & POV boundaries on write.

    Guarantees:
    1. Existing `tentative_ideas` are NEVER removed or auto-promoted to `committed_canon`.
    2. Tentative collisions are blocked consistently across `new_canon_facts`, `new_threads`,
       `new_timeline_anchors`, `character_updates.new_known_facts`, and `chapter_summary`.
    3. `new_canon_facts` with `visibility="public"` cannot widen private character facts or
       active hidden secrets to public visibility.
    4. Every new canon fact, resolved thread, timeline anchor, known fact, or newly learned
       secret must cite a verbatim `evidence_quote` located in `chapter_text`.
    """
    update = KBUpdate.model_validate(raw_update)
    kb = kb_before.clone()
    existing_canon_norms = {norm_compare(c.fact) for c in kb.committed_canon}
    existing_tent_norms = {norm_compare(t.idea) for t in kb.tentative_ideas}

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
        "rejected_timeline_anchors": [],
        "rejected_known_facts": [],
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

    # Reserve tentative text before examining facts/threads/anchors/summary in the same response.
    next_tent_idx = len(kb.tentative_ideas) + 1
    for entry in update.new_tentative_ideas:
        idea_txt, notes = entry.idea, entry.notes
        norm_i = norm_compare(idea_txt)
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
        audit["added_tentative_ideas"].append(new_ti.model_dump(mode="json"))

    # 1. Committed canon facts
    next_canon_idx = len(kb.committed_canon) + 1
    for entry in update.new_canon_facts:
        fact_txt = entry.fact
        hit_tent = _collides_with_tentative(fact_txt, entry.idea_id, kb.tentative_ideas)
        if not hit_tent and entry.fact_id:
            hit_tent = _collides_with_tentative(fact_txt, entry.fact_id, kb.tentative_ideas)
        if hit_tent is not None:
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": "matches_tentative_idea",
                    "idea_id": hit_tent.idea_id,
                    "attempted_fact": fact_txt,
                }
            )
            continue
        quote = entry.evidence_quote
        if _find_literal_quote(chapter_text, quote) < 0:
            audit["rejected_unverified_canon"].append(
                {"fact": fact_txt, "evidence_quote": quote}
            )
            continue
        norm_f = norm_compare(fact_txt)
        if norm_f in existing_canon_norms:
            continue
        vis: Literal["public"] | list[str] = entry.visibility
        if isinstance(vis, list) and not set(vis) <= kb.character_knowledge.keys():
            raise ValueError(f"Unknown canon visibility: {vis}")
        if vis == "public":
            restricted = _private_visibility_for_text(fact_txt, kb)
            if restricted is not None:
                if not restricted:
                    # Secret held outside tracked characters cannot become public canon
                    audit["rejected_unverified_canon"].append(
                        {"fact": fact_txt, "evidence_quote": quote, "reason": "hidden_secret_widening"}
                    )
                    continue
                vis = restricted
        new_cf = CanonFact(
            fact_id=f"cc_ch{chapter_num:02d}_{next_canon_idx:03d}",
            fact=fact_txt,
            source_chapter=chapter_num,
            category=entry.category,
            visibility=vis,
        )
        next_canon_idx += 1
        kb.committed_canon.append(new_cf)
        existing_canon_norms.add(norm_f)
        audit["accepted_canon_facts"].append(new_cf.model_dump(mode="json"))

    # 2. New threads (enforce tentative-layer separation)
    next_thread_idx = len(kb.active_threads) + 1
    existing_thread_norms = {norm_compare(t.description) for t in kb.active_threads}
    for entry in update.new_threads:
        desc = entry.description
        hit_tent = _collides_with_tentative(desc, None, kb.tentative_ideas)
        if hit_tent is not None:
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": "thread_matches_tentative_idea",
                    "idea_id": hit_tent.idea_id,
                    "attempted_fact": desc,
                }
            )
            continue
        if norm_compare(desc) in existing_thread_norms:
            continue
        th = StoryThread(
            thread_id=f"th_ch{chapter_num:02d}_{next_thread_idx:03d}",
            description=desc,
            setup_chapter=chapter_num,
            status="open",
        )
        next_thread_idx += 1
        kb.active_threads.append(th)
        existing_thread_norms.add(norm_compare(desc))
        audit["opened_threads"].append(th.model_dump(mode="json"))

    # 3. Resolved threads
    thread_by_id = {t.thread_id: t for t in kb.active_threads}
    for entry in update.resolved_threads:
        tid = entry.thread_id
        payoff = entry.payoff_evidence
        th = thread_by_id.get(tid)
        if th is None or th.status != "open":
            audit["rejected_thread_resolutions"].append(
                {"thread_id": tid, "payoff_evidence": payoff, "reason": "unknown_or_closed"}
            )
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

    # 4. Timeline anchors (enforce tentative-layer separation + quote verification)
    next_anchor_idx = len(kb.timeline_anchors) + 1
    for entry in update.new_timeline_anchors:
        when = entry.when
        event = entry.event
        quote = entry.evidence_quote
        hit_tent = _collides_with_tentative(f"{when} {event}", None, kb.tentative_ideas)
        if hit_tent is not None:
            audit["blocked_tentative_promotions"].append(
                {
                    "reason": "anchor_matches_tentative_idea",
                    "idea_id": hit_tent.idea_id,
                    "attempted_fact": event,
                }
            )
            continue
        if _find_literal_quote(chapter_text, quote) < 0:
            audit["rejected_timeline_anchors"].append(
                {"when": when, "event": event, "evidence_quote": quote}
            )
            continue
        anc = TimelineAnchor(
            anchor_id=f"ta_ch{chapter_num:02d}_{next_anchor_idx:03d}",
            when=when,
            event=event,
            chapter=chapter_num,
        )
        next_anchor_idx += 1
        kb.timeline_anchors.append(anc)
        audit["added_timeline_anchors"].append(anc.model_dump(mode="json"))

    # 5. Character knowledge updates & secret reveals
    for cu in update.character_updates:
        cname = cu.character
        ck = kb.character_knowledge.get(cname)
        if ck is None:
            raise ValueError(f"Unknown character: {cname}")
        known_norms = {norm_compare(f) for f in ck.known_facts}
        for nf in cu.new_known_facts:
            ftxt = nf.fact
            quote = nf.evidence_quote
            hit_tent = _collides_with_tentative(ftxt, None, kb.tentative_ideas)
            if hit_tent is not None:
                audit["blocked_tentative_promotions"].append(
                    {
                        "reason": "known_fact_matches_tentative_idea",
                        "idea_id": hit_tent.idea_id,
                        "attempted_fact": ftxt,
                    }
                )
                continue
            if _find_literal_quote(chapter_text, quote) < 0:
                audit["rejected_known_facts"].append(
                    {"character": cname, "fact": ftxt, "evidence_quote": quote}
                )
                continue
            if norm_compare(ftxt) not in known_norms:
                ck.known_facts.append(ftxt)
                known_norms.add(norm_compare(ftxt))

        secret_by_id = {s.secret_id: s for s in ck.hidden_secrets}
        for ls in cu.learned_secret_ids:
            sid = ls.secret_id
            quote = ls.evidence_quote
            sec = secret_by_id.get(sid)
            if sec is None or sec.learned_in_chapter is not None:
                raise ValueError(f"Unknown or already learned secret for {cname}: {sid}")
            offset = _find_literal_quote(chapter_text, quote)
            if offset < 0:
                audit["rejected_secret_reveals"].append(
                    {"character": cname, "secret_id": sid, "evidence_quote": quote}
                )
                continue
            sec.learned_in_chapter = chapter_num
            if norm_compare(sec.fact) not in known_norms:
                ck.known_facts.append(sec.fact)
                known_norms.add(norm_compare(sec.fact))
            audit["learned_secrets"].append(
                {
                    "character": cname,
                    "secret_id": sid,
                    "chapter_num": chapter_num,
                    "reveal_offset": offset,
                    "evidence_quote": quote,
                }
            )

    # 6. Sanitize chapter_summary against tentative ideas at write time
    summary = _sanitize_summary_against_tentative(
        update.chapter_summary, chapter_num, kb.tentative_ideas, audit
    )

    return kb, summary, audit
