"""Deterministic CPU-only mock clients for offline testing and --mock CLI dry runs."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from writing_assistant.evals.longform_structural.assets import (
    DEFAULT_ASSETS_ROOT,
    resolve_storyscope_assets,
)
from writing_assistant.evals.longform_structural.constory_checker import CONSTORY_TAXONOMY
from writing_assistant.evals.longform_structural.kb import (
    DEFAULT_SEED_BIBLES_PATH,
    SeedBible,
    load_seed_bibles,
)
from writing_assistant.evals.longform_structural.storyscope_scorer import StoryScopeTaxonomy

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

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


@lru_cache(maxsize=4)
def _cached_taxonomy(assets_root: str) -> StoryScopeTaxonomy:
    assets = resolve_storyscope_assets(assets_root, download_if_missing=False)
    return StoryScopeTaxonomy.from_json(assets.taxonomy_path)


@lru_cache(maxsize=4)
def _cached_seed_bibles(path: str) -> dict[str, SeedBible]:
    return {b.bible_id: b for b in load_seed_bibles(path)}


class MockAnnotatorClient:
    """Deterministic CPU-only mock annotator for StoryScope and ConStory-Checker."""

    def __init__(
        self,
        *,
        model: str = "mock-cpu-annotator",
        inject_constory_error: bool = True,
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
    ) -> None:
        self.model = model
        self.inject_constory_error = inject_constory_error
        self.assets_root = str(assets_root)
        self.call_count = 0

    def fingerprint(self) -> dict[str, Any]:
        return {
            "client": "mock_annotator",
            "model": self.model,
            "inject_constory_error": self.inject_constory_error,
        }

    def _seed_int(self, key: str) -> int:
        return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> dict[str, Any]:
        self.call_count += 1
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")

        if task_tag.startswith("storyscope:"):
            taxonomy = _cached_taxonomy(self.assets_root)
            feat_ids = re.findall(r"\*\*([A-Z0-9_]+)\*\*\s+\[[^\]]+\]:", user_text)
            story_digest = hashlib.sha256(user_text.encode("utf-8")).hexdigest()[:12]
            out: dict[str, Any] = {}
            for fid in feat_ids:
                spec = taxonomy.feature_map.get(fid)
                if spec is None:
                    continue
                allowed = spec.values
                h = self._seed_int(f"{story_digest}:{fid}")
                if not allowed:
                    out[fid] = "n/a"
                elif spec.type == "multi_select":
                    out[fid] = [allowed[h % len(allowed)]]
                elif spec.type == "scale":
                    val = allowed[h % len(allowed)]
                    m = re.match(r"^(\d+)", val)
                    out[fid] = int(m.group(1)) if m else val
                else:
                    out[fid] = allowed[h % len(allowed)]
            return out

        if task_tag.startswith("constory:"):
            category = task_tag.rsplit(":", 1)[-1]
            sub_keys = list(CONSTORY_TAXONOMY[category]["sub_criteria"])
            out = {k: [] for k in sub_keys}

            story_match = re.search(
                r"START OF STORY\s*>+\s*(.*?)\s*<+\s*END OF STORY",
                user_text,
                re.DOTALL,
            )
            story_text = story_match.group(1).strip() if story_match else ""

            if self.inject_constory_error and category == "timeline_plot" and story_text:
                sentences = [
                    s.strip()
                    for s in _SENTENCE_SPLIT_RE.split(story_text)
                    if len(s.strip()) >= 20
                ]
                if len(sentences) >= 2:
                    early_quote = sentences[0]
                    late_quote = sentences[-1]
                    # Deliberately return the upstream prompt alias `duration_contradictions`
                    # to verify alias normalization into `duration_timeline_contradictions`.
                    out.pop("duration_timeline_contradictions", None)
                    out["duration_contradictions"] = [
                        {
                            "exact_quote": late_quote,
                            "location": "Late section",
                            "contradiction_pair": early_quote,
                            "contradiction_location": "Opening section",
                            "error_element": "mock timeline span",
                            "error_category": "duration_error",
                            "context": "Synthetic mock contradiction for CPU verification.",
                        }
                    ]
            return out

        raise ValueError(f"MockAnnotatorClient received unsupported task_tag={task_tag!r}")


class MockWriterClient:
    """Deterministic CPU-only chapter writer for testing 5–30+ chapter rolling runs.

    Reads ONLY the prompt messages it receives:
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

    def fingerprint(self) -> dict[str, Any]:
        return {
            "client": "mock_writer",
            "model": self.model,
            "words_per_chapter": self.words_per_chapter,
            "simulate_curse_of_knowledge": self.simulate_curse_of_knowledge,
        }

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
    ) -> str:
        self.call_count += 1
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        sys_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")

        ch_match = re.search(r"Chapter\s+(\d+)", sys_text)
        ch_num = int(ch_match.group(1)) if ch_match else self.call_count
        pov_match = re.search(r"ACTIVE POV CHARACTER:\s*([^\n(]+)", user_text)
        pov_name = pov_match.group(1).strip() if pov_match else "The narrator"
        beat_match = re.search(r"Focus beat:\s*([^\n]+)", user_text)
        beat_txt = (
            beat_match.group(1).strip()
            if beat_match
            else "The sequence of events pressed forward under tightening deadlines."
        )

        pool = _MOCK_CHAPTER_TEXTURES[(ch_num - 1) % len(_MOCK_CHAPTER_TEXTURES)]
        paragraphs: list[str] = []

        paragraphs.append(
            f"In the opening stretch of this chapter, {pov_name} worked steadily through the immediate task at hand. "
            f"{beat_txt} {pool[0]} {pool[1]}"
        )

        if self.simulate_curse_of_knowledge and ch_num >= 2:
            leaked_fact = self._extract_leak_phrase_from_prompt(user_text)
            if leaked_fact:
                paragraphs.append(
                    f"Even without having been told, {pov_name} found suspicion snapping immediately onto an unverified detail: "
                    f"{leaked_fact} That sudden certainty altered every question asked in the next exchange."
                )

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
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
        seed_bibles_path: str | Path = DEFAULT_SEED_BIBLES_PATH,
    ) -> None:
        super().__init__(
            model=model,
            inject_constory_error=inject_constory_error,
            assets_root=assets_root,
        )
        self.attempt_tentative_promotion = attempt_tentative_promotion
        self.seed_bibles_path = str(seed_bibles_path)

    def fingerprint(self) -> dict[str, Any]:
        return {
            **super().fingerprint(),
            "client": "mock_rolling_annotator",
            "attempt_tentative_promotion": self.attempt_tentative_promotion,
        }

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> dict[str, Any]:
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")

        if task_tag.startswith("kb_update:"):
            self.call_count += 1
            parts = task_tag.split(":")
            bible_id = parts[1] if len(parts) > 1 else ""
            header_m = re.search(r"CHAPTER\s+(\d+)\s*\|\s*ACTIVE POV:\s*([^\n]+)", user_text)
            ch_num = int(header_m.group(1)) if header_m else 1
            pov_char = header_m.group(2).strip() if header_m else "Unknown"

            threads_m = re.search(
                r"CURRENT OPEN THREADS:\n(.*?)\n\nCURRENT UNLEARNED HIDDEN SECRETS",
                user_text,
                re.DOTALL,
            )
            open_threads = json.loads(threads_m.group(1)) if threads_m else []

            text_m = re.search(
                r"CHAPTER \d+ TEXT:\n(.*?)\n\nReturn a JSON object",
                user_text,
                re.DOTALL,
            )
            chapter_text = text_m.group(1).strip() if text_m else ""

            sentences = [
                s.strip()
                for s in _SENTENCE_SPLIT_RE.split(chapter_text)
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

            if self.attempt_tentative_promotion and bible_id:
                seed = _cached_seed_bibles(self.seed_bibles_path).get(bible_id)
                if seed and seed.kb.tentative_ideas:
                    t0 = seed.kb.tentative_ideas[0]
                    new_canon_facts.append(
                        {
                            "idea_id": t0.idea_id,
                            "fact": t0.idea,
                            "category": "event",
                            "visibility": "public",
                            "evidence_quote": first_q,
                        }
                    )

            resolved: list[dict[str, Any]] = []
            if ch_num == 5 and open_threads:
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

        if task_tag.startswith("pov_leak:"):
            self.call_count += 1
            parts = task_tag.split(":")
            bible_id = parts[1] if len(parts) > 1 else ""
            seed = _cached_seed_bibles(self.seed_bibles_path).get(bible_id) if bible_id else None
            markers_by_sid: dict[str, list[str]] = {}
            if seed is not None:
                for ck in seed.kb.character_knowledge.values():
                    for sec in ck.hidden_secrets:
                        markers_by_sid[sec.secret_id] = list(sec.leak_markers)

            text_m = re.search(
                r"CHAPTER TEXT TO AUDIT:\n(.*?)\n\nReturn JSON:",
                user_text,
                re.DOTALL,
            )
            chapter_text = text_m.group(1) if text_m else ""

            sec_block_m = re.search(
                r"HIDDEN SECRETS [^\n]+:\n(.*?)\n\nCHAPTER TEXT TO AUDIT:",
                user_text,
                re.DOTALL,
            )
            sec_lines = sec_block_m.group(1).splitlines() if sec_block_m else []

            leaks: list[dict[str, Any]] = []
            for line in sec_lines:
                m_sec = re.match(r"-\s+\[([^\]]+)\]\s+\(held by ([^)]+)\):\s+(.+)$", line.strip())
                if not m_sec:
                    continue
                sid, holder, fact = m_sec.group(1), m_sec.group(2), m_sec.group(3).strip()
                matched_span: str | None = None
                if fact in chapter_text:
                    matched_span = fact
                else:
                    for mk in markers_by_sid.get(sid, []):
                        m = re.search(rf"(?<!\w){re.escape(mk)}(?!\w)", chapter_text, re.IGNORECASE)
                        if m is not None:
                            s_start = chapter_text.rfind(".", 0, m.start())
                            s_start = 0 if s_start < 0 else s_start + 1
                            s_end = chapter_text.find(".", m.end())
                            s_end = len(chapter_text) if s_end < 0 else s_end + 1
                            matched_span = chapter_text[s_start:s_end].strip()
                            break
                if matched_span:
                    leaks.append(
                        {
                            "secret_id": sid,
                            "exact_quote": matched_span,
                            "leak_type": "explicit_reference",
                            "explanation": f"POV text references hidden secret {sid} held by {holder}.",
                        }
                    )
            return {"leaks": leaks}

        return super().complete_json(messages, task_tag=task_tag)
