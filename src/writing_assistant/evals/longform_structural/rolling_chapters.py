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
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from writing_assistant.evals.cpu_diagnostics.io import atomic_write_json, load_embeddings
from writing_assistant.evals.longform_structural.assets import DEFAULT_ASSETS_ROOT
from writing_assistant.evals.longform_structural.constory_checker import ConStoryChecker
from writing_assistant.evals.longform_structural.drift import compute_chapter_drift
from writing_assistant.evals.longform_structural.kb import (
    DEFAULT_SEED_BIBLES_PATH,
    POV_SCOPING_MODES,
    HiddenSecret,
    SeedBible,
    StoryKB,
    apply_kb_update,
    build_chapter_messages,
    build_kb_update_messages,
    load_seed_bibles,
    norm_compare,
)
from writing_assistant.evals.longform_structural.llm_client import (
    AnnotatorClient,
    OpenAICompatClient,
    TextClient,
)
from writing_assistant.evals.longform_structural.mocks import (
    MockRollingAnnotatorClient,
    MockWriterClient,
)
from writing_assistant.evals.longform_structural.report import write_rolling_reports
from writing_assistant.evals.longform_structural.rolling_payloads import LeakCheck


# ---------------------------------------------------------------------------
# 1. Curse-of-Knowledge POV Leak Check (Deterministic + LLM-Assisted)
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
        + f"\n\nHIDDEN SECRETS {pov_character.upper()} DOES NOT KNOW YET:\n"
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

    # 1. Deterministic marker scan (pre-reveal slice only if secret was legitimately revealed)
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
                break

    # 2. Semantic judge restricted to the same pre-reveal slice
    by_cutoff: dict[int, list[HiddenSecret]] = {}
    for secret in active_hidden:
        cutoff = reveal_offsets.get(secret.secret_id, len(chapter_text))
        by_cutoff.setdefault(cutoff, []).append(secret)
    llm_leaks: list[dict[str, Any]] = []
    for cutoff, secrets in by_cutoff.items():
        scan_slice = chapter_text[:cutoff]
        if not scan_slice.strip():
            continue
        messages = _build_pov_leak_messages(pov_character, ck.known_facts, secrets, scan_slice)
        raw_resp = annotator.complete_json(
            messages,
            task_tag=f"pov_leak:{bible_id}:ch{chapter_num:03d}:{cutoff}",
        )
        valid_ids = {s.secret_id for s in secrets}
        for item in LeakCheck.model_validate(raw_resp).leaks:
            sid = item.secret_id
            if sid not in valid_ids:
                raise ValueError(f"Unknown hidden secret: {sid}")
            quote = item.exact_quote
            offset = scan_slice.find(quote)
            llm_leaks.append(
                {
                    "secret_id": sid,
                    "exact_quote": quote,
                    "leak_type": item.leak_type,
                    "explanation": item.explanation,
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
# 2. Manuscript Stitching & ConStory Chapter Mapping
# ---------------------------------------------------------------------------

def stitch_manuscript(chapters: list[dict[str, Any]]) -> tuple[str, list[dict[str, int]]]:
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


def map_constory_errors_to_chapters(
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
                first = stitched_text.find(quote) if quote else -1
                last_end = stitched_text.rfind(quote) + len(quote)
                ch_hit: int | None = None
                if first >= 0:
                    for sp in chapter_spans:
                        if sp["start_char"] <= first and last_end <= sp["end_char"]:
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


# ---------------------------------------------------------------------------
# 3. Resumable Per-Chapter Runner
# ---------------------------------------------------------------------------

def _run_identity_hash(
    seed: SeedBible,
    *,
    pov_scoping: str,
    writer_client: TextClient,
    annotator_client: AnnotatorClient,
    target_words: tuple[int, int],
) -> str:
    identity = {
        "bible_id": seed.bible_id,
        "seed_hash": seed.content_hash(),
        "pov_scoping": pov_scoping,
        "writer": writer_client.fingerprint(),
        "annotator": annotator_client.fingerprint(),
        "target_words": list(target_words),
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode("utf-8")).hexdigest()[:20]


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
        if not 0 < eff_target_words[0] <= eff_target_words[1]:
            raise ValueError(f"Invalid chapter word target: {eff_target_words}")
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
                    "kb_before": current_kb.model_dump(mode="json"),
                    "status": "drafted",
                }
                if ckpt_file is not None:
                    atomic_write_json(ckpt_file, ch_state)

            kb_before = StoryKB.model_validate(ch_state["kb_before"])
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
                        "kb_after": kb_after.model_dump(mode="json"),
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

            current_kb = StoryKB.model_validate(ch_state["kb_after"])
            chapters.append(ch_state)

        # --- End-to-End Multi-Chapter Scoring ---
        stitched_text, chapter_spans = stitch_manuscript(chapters)
        total_words = sum(int(c["word_count"]) for c in chapters)

        constory_report: dict[str, Any] | None = None
        if self.constory is not None:
            raw_cs = self.constory.score_story(
                f"{seed.bible_id}__{pov_scoping}__n{num_chapters}",
                stitched_text,
                checkpoint_dir=checkpoint_dir,
            )
            ch_map = map_constory_errors_to_chapters(raw_cs, stitched_text, chapter_spans)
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
            for lk in p["llm_leaks"]:
                if lk["quote_verified"] and len(leak_examples) < 10:
                    leak_examples.append(
                        {
                            "chapter_num": p["chapter_num"],
                            "pov_character": p["pov_character"],
                            "secret_id": lk["secret_id"],
                            "detector": f"llm:{lk['leak_type']}",
                            "excerpt": lk["exact_quote"][:220],
                            "explanation": lk["explanation"][:220],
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

        drift_report = compute_chapter_drift(
            chapters,
            luar_embeddings=luar_embeddings,
            luar_embedder=luar_embedder,
        )

        seed_tent_ids = [t.idea_id for t in seed.kb.tentative_ideas]
        final_tent_ids = {t.idea_id for t in current_kb.tentative_ideas}
        final_canon_norms = {norm_compare(c.fact) for c in current_kb.committed_canon}
        seed_tent_norms = {norm_compare(t.idea) for t in seed.kb.tentative_ideas}
        tentative_leaked_to_prompts = sum(
            1
            for ch in chapters
            for ti in ch["kb_before"]["tentative_ideas"]
            if ti["idea"] in "\n".join(m["content"] for m in ch["prompt_messages"])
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
            "final_kb": current_kb.model_dump(mode="json"),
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
# 4. CLI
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
    luar_mat = (
        load_embeddings(args.luar_embeddings, n_expected=args.num_chapters)
        if args.luar_embeddings
        else None
    )

    def word_target(seed: SeedBible) -> tuple[int, int]:
        lo, hi = seed.target_words_per_chapter
        return (
            args.target_words_min if args.target_words_min is not None else lo,
            args.target_words_max if args.target_words_max is not None else hi,
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (out_dir / "checkpoints")

    writer: TextClient
    annotator: AnnotatorClient
    if args.mock:
        writer = MockWriterClient(words_per_chapter=args.mock_words_per_chapter)
        annotator = MockRollingAnnotatorClient(
            assets_root=args.assets_dir,
            seed_bibles_path=args.seed_bibles,
        )
    else:
        writer_url = args.writer_url.rstrip("/")
        writer = OpenAICompatClient(
            base_url=writer_url,
            model=args.writer_model,
            api_key=args.writer_api_key,
            api_key_env="WRITER_API_KEY",
            temperature=args.writer_temperature,
            max_tokens=args.writer_max_tokens,
            max_retries=args.max_retries,
        )
        annotator = OpenAICompatClient(
            base_url=args.annotator_url or writer_url,
            model=args.annotator_model or args.writer_model,
            api_key=args.annotator_api_key,
            api_key_env="ANNOTATOR_API_KEY",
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
            target_words=word_target(seed),
            luar_embeddings=luar_mat,
        )
        for seed in bibles
    ]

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

    json_path, readme_path = write_rolling_reports(out_dir, report)
    print(f"Wrote {json_path}")
    print(f"Wrote {readme_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
