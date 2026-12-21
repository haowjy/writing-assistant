"""ConStory-Checker (CED) wrapper for long-form narrative consistency evaluation.

Held-out evaluation diagnostic only — never wire ConStory CED as a GRPO reward.

Primary references:
- Li et al. (ACL 2026 Findings), "Lost in Stories: Consistency Bugs in Long Story
  Generation by LLMs", arXiv:2603.05890 (5 categories, 19 subtypes, CED & GRR).
- MIT repository: https://github.com/Picrew/ConStory-Bench
  pinned at commit 3f4195adda94d977ad9bd56f58ec51eaf1a1cd93.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from evals.longform_structural.assets import DEFAULT_ASSETS_ROOT, resolve_constory_assets
from evals.longform_structural.llm_client import AnnotatorClient

# Exact 5 categories and 19 subtypes from Picrew/ConStory-Bench (`constory/judge.py`)
CONSTORY_TAXONOMY: dict[str, dict[str, Any]] = {
    "characterization": {
        "name": "Character Consistency",
        "prompt_file": "characterization.md",
        "sub_criteria": [
            "memory_contradictions",
            "knowledge_contradictions",
            "skill_power_fluctuations",
            "forgotten_abilities",
        ],
    },
    "factual_detail": {
        "name": "Factual & Detail Consistency",
        "prompt_file": "factual_detail.md",
        "sub_criteria": [
            "appearance_mismatches",
            "nomenclature_confusions",
            "quantitative_mismatches",
        ],
    },
    "narrative_style": {
        "name": "Narrative & Style",
        "prompt_file": "narrative_style.md",
        "sub_criteria": [
            "perspective_confusions",
            "tone_inconsistencies",
            "style_shifts",
        ],
    },
    "timeline_plot": {
        "name": "Timeline & Plot Logic",
        "prompt_file": "timeline_plot.md",
        "sub_criteria": [
            "absolute_time_contradictions",
            "duration_timeline_contradictions",
            "simultaneity_contradictions",
            "causeless_effects",
            "causal_logic_violations",
            "abandoned_plot_elements",
        ],
    },
    "world_building": {
        "name": "World-building & Setting",
        "prompt_file": "world_building.md",
        "sub_criteria": [
            "core_rules_violations",
            "social_norms_violations",
            "geographical_contradictions",
        ],
    },
}

# Aliases observed in upstream ConStory-Bench prompts vs judge.py (notably
# prompts/timeline_plot.md outputs `"duration_contradictions"` while
# judge.py expects `"duration_timeline_contradictions"`).
SUBTYPE_ALIASES: dict[str, str] = {
    "duration_contradictions": "duration_timeline_contradictions",
    "skill_fluctuations": "skill_power_fluctuations",
}

_REQUIRED_SPAN_FIELDS = (
    "exact_quote",
    "location",
    "contradiction_pair",
    "contradiction_location",
    "error_element",
    "error_category",
    "context",
)


def _split_chatml_prompt(template_text: str) -> tuple[str, str]:
    """Convert ConStory-Bench `<|im_start|>system` / `<|im_start|>user` template into messages."""
    sys_match = re.search(
        r"<\|im_start\|>system\s*(.*?)\s*<\|im_end\|>", template_text, re.DOTALL
    )
    user_match = re.search(
        r"<\|im_start\|>user\s*(.*?)(?:<\|im_end\|>|\Z)", template_text, re.DOTALL
    )
    if sys_match and user_match:
        return sys_match.group(1).strip(), user_match.group(1).strip()
    return (
        "You are a meticulous narrative inconsistency detector for long-form fiction. "
        "Return strict JSON only.",
        template_text.strip(),
    )


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _locate_quote(story_text: str, quote: str) -> tuple[bool, float | None]:
    """Check whether `quote` appears in `story_text` and return (verified, relative_pos)."""
    q = quote.strip()
    if not q or not story_text:
        return False, None

    idx = story_text.find(q)
    if idx != -1:
        return True, idx / max(1, len(story_text))

    idx_ci = story_text.lower().find(q.lower())
    if idx_ci != -1:
        return True, idx_ci / max(1, len(story_text))

    # Whitespace-normalized fallback
    norm_story = _normalize_ws(story_text)
    norm_q = _normalize_ws(q)
    if norm_q and len(norm_q) >= 8:
        idx_norm = norm_story.find(norm_q)
        if idx_norm != -1:
            return True, idx_norm / max(1, len(norm_story))

    return False, None


def _positional_third(rel_pos: float | None) -> str:
    if rel_pos is None:
        return "unlocated"
    if rel_pos < 1.0 / 3.0:
        return "early"
    if rel_pos < 2.0 / 3.0:
        return "middle"
    return "late"


def _as_clean_str(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, list):
        return " ".join(str(x).strip() for x in val if x is not None and str(x).strip())
    return str(val).strip()


def _normalize_category_payload(
    raw_payload: dict[str, Any],
    sub_criteria: list[str],
    story_text: str,
) -> dict[str, list[dict[str, Any]]]:
    """Normalize LLM response into canonical subtype keys with verified span metadata."""
    # Map raw keys (normalized + aliased) -> canonical subtype
    canonical_set = set(sub_criteria)
    grouped: dict[str, list[dict[str, Any]]] = {sc: [] for sc in sub_criteria}

    for raw_k, raw_v in raw_payload.items():
        norm_k = re.sub(r"[^a-z0-9]+", "_", str(raw_k).strip().lower()).strip("_")
        mapped_k = SUBTYPE_ALIASES.get(norm_k, norm_k)
        if mapped_k not in canonical_set:
            continue
        if not isinstance(raw_v, list):
            continue
        for entry in raw_v:
            if not isinstance(entry, dict):
                continue
            quote = _as_clean_str(entry.get("exact_quote"))
            if not quote:
                continue
            verified, rel_pos = _locate_quote(story_text, quote)
            clean_item = {field: _as_clean_str(entry.get(field)) for field in _REQUIRED_SPAN_FIELDS}
            clean_item["quote_verified"] = verified
            clean_item["relative_position"] = rel_pos
            clean_item["positional_third"] = _positional_third(rel_pos)
            grouped[mapped_k].append(clean_item)

    return grouped


def _safe_filename(story_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", story_id).strip("_") or "story"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class ConStoryChecker:
    """Resumable wrapper for MIT ConStory-Checker (5 categories, 19 subtypes, CED)."""

    def __init__(
        self,
        client: AnnotatorClient,
        *,
        assets_root: str | Path = DEFAULT_ASSETS_ROOT,
        download_assets: bool = False,
    ) -> None:
        self.client = client
        self.assets = resolve_constory_assets(assets_root, download_if_missing=download_assets)
        self.templates: dict[str, tuple[str, str]] = {}
        for cat, cfg in CONSTORY_TAXONOMY.items():
            p = self.assets.prompts_dir / cfg["prompt_file"]
            if not p.exists():
                raise FileNotFoundError(f"Missing ConStory prompt template: {p}")
            self.templates[cat] = _split_chatml_prompt(p.read_text(encoding="utf-8"))

    def build_category_messages(self, category: str, story_text: str) -> list[dict[str, str]]:
        sys_tpl, user_tpl = self.templates[category]
        query = f"{CONSTORY_TAXONOMY[category]['name']} Analysis"
        user_msg = user_tpl.replace("{{ Content }}", story_text).replace("{{ Query }}", query)
        return [
            {"role": "system", "content": sys_tpl},
            {"role": "user", "content": user_msg},
        ]

    def score_story(
        self,
        story_id: str,
        story_text: str,
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Run all 5 ConStory consistency categories on one story with per-category resume."""
        ckpt_path = (
            Path(checkpoint_dir) / "constory" / f"{_safe_filename(story_id)}.json"
            if checkpoint_dir is not None
            else None
        )

        word_count = len(story_text.split())
        state: dict[str, Any] = {
            "story_id": story_id,
            "annotator_model": self.client.model,
            "word_count": word_count,
            "completed_categories": [],
            "categories": {},
            "status": "in_progress",
        }
        if ckpt_path is not None and ckpt_path.exists():
            loaded = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if loaded.get("story_id") == story_id:
                state = loaded

        done_cats = set(state.get("completed_categories", []))
        categories_data: dict[str, dict[str, list[dict[str, Any]]]] = dict(
            state.get("categories", {})
        )

        for cat, cfg in CONSTORY_TAXONOMY.items():
            if cat in done_cats:
                continue
            messages = self.build_category_messages(cat, story_text)
            raw_resp = self.client.complete_json(
                messages,
                task_tag=f"constory:{story_id}:{cat}",
                expected_schema={
                    "kind": "constory_category",
                    "category": cat,
                    "sub_criteria": cfg["sub_criteria"],
                    "story_text": story_text,
                },
            )
            categories_data[cat] = _normalize_category_payload(
                raw_resp, cfg["sub_criteria"], story_text
            )
            done_cats.add(cat)
            state["completed_categories"] = sorted(done_cats)
            state["categories"] = categories_data
            if ckpt_path is not None:
                _atomic_write_json(ckpt_path, state)

        # Compute CED metrics (official subtype-level matching constory/metrics.py + instance-level)
        denom_10k = max(word_count / 10_000.0, 1e-9)
        subtype_errors_total = 0
        instance_errors_total = 0
        verified_instance_errors_total = 0
        category_ced_subtype: dict[str, float] = {}
        category_ced_instance: dict[str, float] = {}
        positional_counts = {"early": 0, "middle": 0, "late": 0, "unlocated": 0}

        for cat, cfg in CONSTORY_TAXONOMY.items():
            cat_sub_err = 0
            cat_inst_err = 0
            sub_map = categories_data.get(cat, {})
            for sc in cfg["sub_criteria"]:
                items = sub_map.get(sc, [])
                if items:
                    cat_sub_err += 1
                    cat_inst_err += len(items)
                    for item in items:
                        if item.get("quote_verified"):
                            verified_instance_errors_total += 1
                        bucket = item.get("positional_third", "unlocated")
                        positional_counts[bucket] = positional_counts.get(bucket, 0) + 1
            subtype_errors_total += cat_sub_err
            instance_errors_total += cat_inst_err
            category_ced_subtype[cat] = (cat_sub_err / denom_10k) if word_count > 0 else 0.0
            category_ced_instance[cat] = (cat_inst_err / denom_10k) if word_count > 0 else 0.0

        state.update(
            {
                "status": "completed",
                "subtype_error_count": subtype_errors_total,
                "instance_error_count": instance_errors_total,
                "verified_instance_error_count": verified_instance_errors_total,
                "ced_subtype": (subtype_errors_total / denom_10k) if word_count > 0 else 0.0,
                "ced_instance": (instance_errors_total / denom_10k) if word_count > 0 else 0.0,
                "ced_verified_instance": (
                    (verified_instance_errors_total / denom_10k) if word_count > 0 else 0.0
                ),
                "category_ced_subtype": category_ced_subtype,
                "category_ced_instance": category_ced_instance,
                "positional_counts": positional_counts,
            }
        )
        if ckpt_path is not None:
            _atomic_write_json(ckpt_path, state)
        return state

    def score_batch(
        self,
        stories: list[dict[str, str]],
        *,
        checkpoint_dir: str | Path | None = None,
    ) -> dict[str, Any]:
        """Score a batch of `{"story_id": ..., "text": ...}` stories and aggregate CED."""
        per_story = [
            self.score_story(item["story_id"], item["text"], checkpoint_dir=checkpoint_dir)
            for item in stories
        ]
        ced_sub = [float(s["ced_subtype"]) for s in per_story]
        ced_inst = [float(s["ced_instance"]) for s in per_story]
        ced_ver = [float(s["ced_verified_instance"]) for s in per_story]
        words = [float(s["word_count"]) for s in per_story]

        total_words = sum(words)
        denom_10k = max(total_words / 10_000.0, 1e-9)

        # Corpus-weighted category densities (matching constory/metrics.py)
        cat_ced_subtype: dict[str, float] = {}
        cat_ced_instance: dict[str, float] = {}
        for cat in CONSTORY_TAXONOMY:
            sub_hits = sum(
                1
                for s in per_story
                for sc_items in s["categories"].get(cat, {}).values()
                if sc_items
            )
            inst_hits = sum(
                len(sc_items)
                for s in per_story
                for sc_items in s["categories"].get(cat, {}).values()
            )
            cat_ced_subtype[cat] = (sub_hits / denom_10k) if total_words > 0 else 0.0
            cat_ced_instance[cat] = (inst_hits / denom_10k) if total_words > 0 else 0.0

        pos_totals = {"early": 0, "middle": 0, "late": 0, "unlocated": 0}
        for s in per_story:
            for k in pos_totals:
                pos_totals[k] += int(s["positional_counts"].get(k, 0))

        return {
            "diagnostic_only": True,
            "annotator_model": self.client.model,
            "n_stories": len(per_story),
            "mean_word_count": float(np.mean(words)) if words else 0.0,
            "ced_subtype_mean": float(np.mean(ced_sub)) if ced_sub else 0.0,
            "ced_subtype_median": float(np.median(ced_sub)) if ced_sub else 0.0,
            "ced_instance_mean": float(np.mean(ced_inst)) if ced_inst else 0.0,
            "ced_verified_instance_mean": float(np.mean(ced_ver)) if ced_ver else 0.0,
            "category_ced_subtype": cat_ced_subtype,
            "category_ced_instance": cat_ced_instance,
            "positional_totals": pos_totals,
            "stories": per_story,
        }
