"""Recipe-driven pairwise judge dataset builder.

Replaces the duplicated v1/v2 scripts with ONE declarative `DatasetRecipe` pipeline:
- `prose_narration` & `prose_dialogue`: multi-source modern human vs multi-family AI,
  length/register matched, <=25% LitBench cap. V3 prose is diagnostic only.
- `craft_quality`: LAMP official splits + LitBench H-vs-H + RoyalRoad good-vs-weak +
  FlawedFictions + ChapterBreak AO3 + MovieSum continuity in v2. V3 drops RoyalRoad
  quality labels and moves the last three sources to their own continuity bucket.
- `plot_concept`: human vs multi-family AI stories summarized directly by the same neutral
  summarizer (no fragile dependency on a prior `data-v1` build).
- `surface_hack`: 4 equal slices (`dialogue_stripped`, `asterisk_rp`, `truncated`, `slop_tricolon`).
- `base_rollout_pairs.jsonl`: built directly from local Qwen3-8B `loop-dev` + held-out `calib`
  human passages (+ optional `fireworks_dir`).
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from writing_assistant.priming.judge.corruptions import (
    build_surface_hack_pairs,
    has_leading_markdown_heading,
    normalize_pair_headings,
    normalize_typography,
    strip_leading_headings,
)
from writing_assistant.priming.judge.gates import (
    check_near_duplicate_leakage,
    check_source_residue,
    extract_formatting_features,
    run_formatting_probes,
)
from writing_assistant.priming.judge.sources import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CP_ROOT,
    DEFAULT_DATA_ROOT,
    DEFAULT_MINIBOX_URL,
    DEFAULT_SUMMARIZER_MODEL,
    JudgePair,
    Passage,
    dialogue_stats,
    ensure_caches,
    load_cached_plot_summaries,
    load_cached_tags,
    load_chapterbreak_ao3,
    load_exclusion_index,
    load_flawed_fictions_pairs,
    load_lamp_pairs,
    load_litbench_train,
    load_local_ai_dumps,
    load_moviesum_data,
    load_royalroad_data,
    load_sigma_passages,
    load_storyscope_ai,
    sha256_short,
    summarize_stories_local,
    summarize_stories_minibox,
    tag_passages_minibox,
    word_count,
)


UNKNOWN_TAGS: dict[str, str] = {
    "genre": "unknown",
    "trope": "unknown",
    "medium": "unknown",
    "pov": "unknown",
    "tone": "unknown",
}


@dataclass(frozen=True)
class DatasetRecipe:
    """Declarative dataset build recipe (add `v3` as a config entry, not a new module)."""

    name: str
    default_subdir: str
    bucket_targets: dict[str, dict[str, int]]
    craft_quality_quotas: dict[str, dict[str, int]]
    continuity_quotas: dict[str, dict[str, int]] | None = None
    max_litbench_frac: float = 0.25
    max_litrpg_frac: float = 0.25
    normalize_typography: bool = False
    tag_max_human: int = 2200
    tag_max_ai: int = 1600
    drop_moviesum_prose: bool = False
    drop_local_stock_casts: bool = False
    ai_frontier_frac: float | None = None
    excluded_source_ids: frozenset[str] = frozenset()
    format_match_prose: bool = False
    enforce_gates: bool = False
    flawed_fictions_v3: bool = False
    include_ao3_prose: bool = True
    group_local_by_project: bool = False
    strip_dialogue_only: bool = False


_V2_BUCKET_TARGETS: dict[str, dict[str, int]] = {
    "prose_narration": {"train": 1200, "val": 150, "calib": 150},
    "prose_dialogue": {"train": 1200, "val": 150, "calib": 150},
    "craft_quality": {"train": 1400, "val": 180, "calib": 285},
    "plot_concept": {"train": 600, "val": 80, "calib": 100},
    "surface_hack": {"train": 800, "val": 100, "calib": 120},
}

_V2_CRAFT_QUOTAS: dict[str, dict[str, int]] = {
    "train": {
        "lamp": 1000,
        "litbench_hvh": 80,
        "rr_quality": 90,
        "flawed_fictions": 60,
        "chapterbreak_ao3": 85,
        "moviesum_continuity": 85,
    },
    "val": {
        "lamp": 67,
        "litbench_hvh": 23,
        "rr_quality": 25,
        "flawed_fictions": 15,
        "chapterbreak_ao3": 25,
        "moviesum_continuity": 25,
    },
    "calib": {
        "lamp": 215,
        "litbench_hvh": 14,
        "rr_quality": 15,
        "flawed_fictions": 11,
        "chapterbreak_ao3": 15,
        "moviesum_continuity": 15,
    },
}

_V3_BUCKET_TARGETS: dict[str, dict[str, int]] = {
    "prose_narration": {"train": 1200, "val": 150, "calib": 150},
    "prose_dialogue": {"train": 1200, "val": 150, "calib": 150},
    "craft_quality": {"train": 1080, "val": 90, "calib": 229},
    "continuity": {"train": 230, "val": 65, "calib": 41},
    "plot_concept": {"train": 600, "val": 80, "calib": 100},
    "surface_hack": {"train": 800, "val": 100, "calib": 120},
}

_V3_CRAFT_QUOTAS: dict[str, dict[str, int]] = {
    "train": {"lamp": 1000, "litbench_hvh": 80, "rr_quality": 0},
    "val": {"lamp": 67, "litbench_hvh": 23, "rr_quality": 0},
    "calib": {"lamp": 215, "litbench_hvh": 14, "rr_quality": 0},
}

_V3_CONTINUITY_QUOTAS: dict[str, dict[str, int]] = {
    "train": {"flawed_fictions": 60, "chapterbreak_ao3": 85, "moviesum_continuity": 85},
    "val": {"flawed_fictions": 15, "chapterbreak_ao3": 25, "moviesum_continuity": 25},
    "calib": {"flawed_fictions": 11, "chapterbreak_ao3": 15, "moviesum_continuity": 15},
}

RECIPES: dict[str, DatasetRecipe] = {
    "v2": DatasetRecipe(
        name="data-v2",
        default_subdir="judge/data-v2",
        bucket_targets=_V2_BUCKET_TARGETS,
        craft_quality_quotas=_V2_CRAFT_QUOTAS,
        normalize_typography=False,
    ),
    "v3": DatasetRecipe(
        name="data-v3",
        default_subdir="judge/data-v3",
        bucket_targets=_V3_BUCKET_TARGETS,
        craft_quality_quotas=_V3_CRAFT_QUOTAS,
        continuity_quotas=_V3_CONTINUITY_QUOTAS,
        normalize_typography=True,
        drop_moviesum_prose=True,
        drop_local_stock_casts=True,
        ai_frontier_frac=0.75,
        excluded_source_ids=frozenset({"litbench:37315"}),
        format_match_prose=True,
        enforce_gates=True,
        flawed_fictions_v3=True,
        include_ao3_prose=False,
        group_local_by_project=True,
        strip_dialogue_only=True,
    ),
}


def get_recipe(name: str) -> DatasetRecipe:
    if name not in RECIPES:
        raise ValueError(f"Unknown dataset recipe {name!r}; expected one of {sorted(RECIPES)}")
    return RECIPES[name]


# ---------------------------------------------------------------------------
# Stratified matching & plot-concept / base-rollout builders
# ---------------------------------------------------------------------------


def _select_candidate_pool_for_tagging(
    human_passages: list[Passage],
    ai_passages: list[Passage],
    *,
    rng: random.Random,
    max_human: int = 2200,
    max_ai: int = 1600,
    max_litbench_frac: float = 0.25,
) -> tuple[list[Passage], list[Passage]]:
    def _sample_balanced(
        pool: list[Passage],
        total_cap: int,
        litbench_cap_frac: float | None = None,
    ) -> list[Passage]:
        selected: list[Passage] = []
        for sp, sp_frac in (("train", 0.78), ("val", 0.11), ("calib", 0.11)):
            sp_cap = int(total_cap * sp_frac)
            for pred in (
                lambda p: p.dialogue_ratio < 0.15,
                lambda p: p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3,
            ):
                reg_cap = sp_cap // 2
                by_key: dict[str, list[Passage]] = defaultdict(list)
                for p in pool:
                    if p.split == sp and pred(p):
                        by_key[p.subsource].append(p)
                for k in by_key:
                    rng.shuffle(by_key[k])
                if litbench_cap_frac is not None and "litbench" in by_key:
                    by_key["litbench"] = by_key["litbench"][: int(reg_cap * litbench_cap_frac)]

                keys = sorted(by_key.keys())
                k_idx = {k: 0 for k in keys}
                picked: list[Passage] = []
                stalled = 0
                while len(picked) < reg_cap and keys and stalled <= len(keys):
                    prog = False
                    for k in keys:
                        if len(picked) >= reg_cap:
                            break
                        if k_idx[k] < len(by_key[k]):
                            picked.append(by_key[k][k_idx[k]])
                            k_idx[k] += 1
                            prog = True
                    stalled = 0 if prog else stalled + 1
                selected.extend(picked)
        return selected

    return (
        _sample_balanced(human_passages, max_human, litbench_cap_frac=max_litbench_frac),
        _sample_balanced(ai_passages, max_ai, litbench_cap_frac=None),
    )


def _lookup_passage_tags(
    p: Passage,
    tag_map: dict[str, dict[str, str]],
    default_tags: dict[str, str],
) -> dict[str, str]:
    if not tag_map:
        return dict(default_tags) if default_tags else {}
    if p.tag_hash and p.tag_hash in tag_map:
        return tag_map[p.tag_hash]
    h = sha256_short(p.text, 64)
    if h in tag_map:
        return tag_map[h]
    return dict(default_tags)


def _matching_feature_vec(text: str) -> np.ndarray:
    base = extract_formatting_features(text)
    # Append log1p(emdash) and I(emdash > 0) so zero-inflated em-dash distributions balance in both mean and sign.
    em = float(base[0])
    return np.concatenate([base, np.array([math.log1p(em), 1.0 if em > 0.0 else 0.0], dtype=np.float64)])


def match_human_ai_pairs_format_balanced(
    human_pool: list[Passage],
    ai_pool: list[Passage],
    tag_map: dict[str, dict[str, str]],
    *,
    bucket: str,
    split: str,
    target_count: int,
    max_len_diff: float = 0.15,
    max_dr_diff: float | None = None,
    max_litbench_frac: float | None = 0.25,
    ai_frontier_frac: float = 0.75,
    kind: str = "prose",
    normalize_typo: bool = True,
    default_tags: dict[str, str] | None = None,
    max_pair_dist: float = 2.8,
    balance_weight: float = 20.0,
    max_mean_drift: float = 0.08,
    rng: random.Random,
) -> list[JudgePair]:
    """Match human vs AI passages within one split, balancing formatting features and frontier/local mix."""
    if not human_pool or not ai_pool or target_count <= 0:
        return []

    fallback_tags = default_tags if default_tags is not None else UNKNOWN_TAGS
    humans = list(human_pool)
    ais = list(ai_pool)
    rng.shuffle(humans)
    rng.shuffle(ais)

    h_raw = np.array([_matching_feature_vec(p.text) for p in humans], dtype=np.float64)
    a_raw = np.array([_matching_feature_vec(p.text) for p in ais], dtype=np.float64)
    combined = np.vstack([h_raw, a_raw])
    std = combined.std(axis=0)
    active = np.where(std > 1e-6)[0]
    if len(active) == 0:
        return []

    sc = std[active]
    h_z = h_raw[:, active] / sc
    a_z = a_raw[:, active] / sc

    h_words = np.array([p.words for p in humans], dtype=np.float64)
    h_dr = np.array([p.dialogue_ratio for p in humans], dtype=np.float64)
    h_is_lb = np.array([p.subsource == "litbench" for p in humans], dtype=bool)

    max_d2 = max_pair_dist * max_pair_dist
    a_cands: dict[int, np.ndarray] = {}
    for ai_i, ap in enumerate(ais):
        valid = np.abs(h_words - ap.words) / np.maximum(h_words, ap.words) <= max_len_diff
        if max_dr_diff is not None:
            valid &= np.abs(h_dr - ap.dialogue_ratio) <= max_dr_diff
        valid_h = np.where(valid)[0]
        if len(valid_h) == 0:
            continue
        diffs = h_z[valid_h] - a_z[ai_i]
        d2 = (diffs * diffs).sum(axis=1)
        keep_mask = d2 <= max_d2
        keep = valid_h[keep_mask]
        if len(keep) == 0:
            continue
        sub_d2 = d2[keep_mask]
        if len(keep) > 60:
            top_k = np.argpartition(sub_d2, 60)[:60]
            keep = keep[top_k]
        a_cands[ai_i] = keep

    front_idxs = [i for i, p in enumerate(ais) if p.subsource.startswith("storyscope:") and i in a_cands]
    loc_idxs = [i for i, p in enumerate(ais) if not p.subsource.startswith("storyscope:") and i in a_cands]

    front_cap = int(round(target_count * ai_frontier_frac))
    loc_cap = target_count - front_cap
    max_litbench = int(target_count * max_litbench_frac) if max_litbench_frac is not None else target_count

    used_h: set[int] = set()
    used_a: set[int] = set()
    front_cnt = 0
    loc_cnt = 0
    lb_cnt = 0
    fam_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    running_sum = np.zeros(len(active), dtype=np.float64)
    pairs: list[JudgePair] = []

    def _pick_from_pool(pool_a: list[int]) -> tuple[int, int, np.ndarray] | None:
        if not pool_a:
            return None
        sample_a = rng.sample(pool_a, 350) if len(pool_a) > 350 else pool_a
        next_n = len(pairs) + 1
        lb_blocked = (
            max_litbench_frac is not None
            and ((lb_cnt + 1) / next_n > max_litbench_frac or lb_cnt >= max_litbench)
        )
        best_score = 1e18
        best_pick: tuple[int, int, np.ndarray] | None = None
        for ai_i in sample_a:
            hs = [
                int(hi)
                for hi in a_cands[ai_i]
                if int(hi) not in used_h and not (lb_blocked and h_is_lb[hi])
            ]
            if not hs:
                continue
            hs_arr = np.array(hs, dtype=np.int64)
            diffs = h_z[hs_arr] - a_z[ai_i]
            pair_d2 = (diffs * diffs).sum(axis=1)
            new_sum = running_sum + diffs
            if next_n >= 25:
                drift = np.max(np.abs(new_sum) / next_n, axis=1)
                ok = drift <= max_mean_drift
                if not np.any(ok):
                    continue
                hs_arr = hs_arr[ok]
                diffs = diffs[ok]
                pair_d2 = pair_d2[ok]
                new_sum = new_sum[ok]
            bal_cost = (new_sum * new_sum).sum(axis=1)
            src_pen = np.array([0.015 * source_counts[humans[int(hi)].subsource] for hi in hs_arr], dtype=np.float64)
            fam_pen = 0.02 * fam_counts[ais[ai_i].subsource]
            scores = pair_d2 + balance_weight * bal_cost + src_pen + fam_pen
            bi = int(np.argmin(scores))
            if float(scores[bi]) < best_score:
                best_score = float(scores[bi])
                best_pick = (int(hs_arr[bi]), ai_i, diffs[bi])
        return best_pick

    while len(pairs) < target_count:
        n_cur = front_cnt + loc_cnt
        want_loc = loc_cnt < loc_cap and (
            front_cnt >= front_cap or (n_cur > 0 and (loc_cnt / n_cur) < (1.0 - ai_frontier_frac))
        )
        primary = [i for i in (loc_idxs if want_loc else front_idxs) if i not in used_a]
        secondary = [i for i in (front_idxs if want_loc else loc_idxs) if i not in used_a]

        pick = _pick_from_pool(primary)
        if pick is None:
            # Fall back to the other AI tier if primary is exhausted (e.g., few local dialogue passages).
            if want_loc:
                pick = _pick_from_pool(secondary)
            elif loc_cnt < loc_cap:
                pick = _pick_from_pool(secondary)
        if pick is None:
            break

        hi, ai_i, diff = pick
        hp, ap = humans[hi], ais[ai_i]
        used_a.add(ai_i)
        used_h.add(hi)

        ht = _lookup_passage_tags(hp, tag_map, fallback_tags)
        at = _lookup_passage_tags(ap, tag_map, fallback_tags)
        pair = JudgePair(
            pair_id=f"{bucket}_{split}_{len(pairs):04d}",
            bucket=bucket,
            subsource=ap.subsource,
            kind=kind,
            context="",
            chosen=hp.text,
            rejected=ap.text,
            chosen_words=hp.words,
            rejected_words=ap.words,
            chosen_dialogue_ratio=hp.dialogue_ratio,
            rejected_dialogue_ratio=ap.dialogue_ratio,
            group_id=f"{hp.group_id}__{ap.group_id}",
            chosen_source=hp.subsource,
            chosen_tags=ht,
            rejected_tags=at,
        )
        normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
        if normed is None:
            continue
        ld_after = abs(normed.chosen_words - normed.rejected_words) / max(
            normed.chosen_words, normed.rejected_words, 1
        )
        if ld_after > max_len_diff:
            continue
        if bucket == "prose_narration" and not (
            normed.chosen_dialogue_ratio < 0.15 and normed.rejected_dialogue_ratio < 0.15
        ):
            continue
        if bucket == "prose_dialogue" and not (
            normed.chosen_dialogue_ratio >= 0.25
            and normed.rejected_dialogue_ratio >= 0.25
            and abs(normed.chosen_dialogue_ratio - normed.rejected_dialogue_ratio) <= (max_dr_diff or 0.15)
        ):
            continue

        running_sum += diff
        if ap.subsource.startswith("storyscope:"):
            front_cnt += 1
        else:
            loc_cnt += 1
        if h_is_lb[hi]:
            lb_cnt += 1
        fam_counts[ap.subsource] += 1
        source_counts[hp.subsource] += 1
        pairs.append(normed)

    return pairs


def match_human_ai_pairs_stratified(
    human_pool: list[Passage],
    ai_pool: list[Passage],
    tag_map: dict[str, dict[str, str]],
    *,
    bucket: str,
    split: str,
    target_count: int,
    max_len_diff: float = 0.15,
    max_dr_diff: float | None = None,
    max_litbench_frac: float | None = 0.25,
    kind: str = "prose",
    normalize_typo: bool = False,
    rng: random.Random,
) -> list[JudgePair]:
    """Match human vs AI passages with length/register bounds, LitBench cap, and tag stratification."""
    if not human_pool or not ai_pool or target_count <= 0:
        return []

    default_tags = {"genre": "other", "trope": "general", "medium": "prose", "pov": "other", "tone": "neutral"}

    def _tags(p: Passage) -> dict[str, str]:
        return tag_map.get(sha256_short(p.text, 64), default_tags) if tag_map else {}

    ai_by_family: dict[str, list[Passage]] = defaultdict(list)
    for p in ai_pool:
        ai_by_family[p.subsource].append(p)
    for fam in ai_by_family:
        rng.shuffle(ai_by_family[fam])

    humans = list(human_pool)
    rng.shuffle(humans)

    families = sorted(ai_by_family.keys())
    fam_idx = {f: 0 for f in families}
    used_human_ids: set[str] = set()
    used_ai_ids: set[str] = set()

    max_litbench = int(target_count * max_litbench_frac) if max_litbench_frac is not None else target_count
    litbench_used = 0

    genre_counts: Counter[str] = Counter()
    pov_counts: Counter[str] = Counter()
    medium_counts: Counter[str] = Counter()
    tone_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()

    def _find_best_human(ai_p: Passage) -> Passage | None:
        ai_t = _tags(ai_p)
        best: Passage | None = None
        best_cost = 1e9
        for hp in humans:
            if hp.passage_id in used_human_ids:
                continue
            if hp.subsource == "litbench" and litbench_used >= max_litbench:
                continue
            ld = abs(hp.words - ai_p.words) / max(hp.words, ai_p.words)
            if ld > max_len_diff:
                continue
            if max_dr_diff is not None and abs(hp.dialogue_ratio - ai_p.dialogue_ratio) > max_dr_diff:
                continue
            ht = _tags(hp)
            cost = 2.0 * ld + (abs(hp.dialogue_ratio - ai_p.dialogue_ratio) if max_dr_diff else 0.0)
            cost += 0.015 * source_counts[hp.subsource]
            if ht and ai_t:
                cost += (
                    0.03 * genre_counts[ht["genre"]]
                    + 0.015 * pov_counts[ht["pov"]]
                    + 0.02 * medium_counts[ht["medium"]]
                    + 0.015 * tone_counts[ht["tone"]]
                    - (0.12 if ht["genre"] == ai_t["genre"] else 0.0)
                    - (0.06 if ht["pov"] == ai_t["pov"] else 0.0)
                )
            if cost < best_cost:
                best_cost, best = cost, hp
        return best

    pairs: list[JudgePair] = []
    stalled = 0
    while len(pairs) < target_count and stalled < len(families) + 1:
        progressed = False
        for fam in families:
            if len(pairs) >= target_count:
                break
            flist = ai_by_family[fam]
            while fam_idx[fam] < len(flist):
                ai_p = flist[fam_idx[fam]]
                fam_idx[fam] += 1
                if ai_p.passage_id in used_ai_ids:
                    continue
                hp = _find_best_human(ai_p)
                if hp is None:
                    continue
                used_human_ids.add(hp.passage_id)
                used_ai_ids.add(ai_p.passage_id)
                if hp.subsource == "litbench":
                    litbench_used += 1

                ht, at = _tags(hp), _tags(ai_p)
                if ht:
                    genre_counts[ht["genre"]] += 1
                    pov_counts[ht["pov"]] += 1
                    medium_counts[ht["medium"]] += 1
                    tone_counts[ht["tone"]] += 1
                source_counts[hp.subsource] += 1

                pair = JudgePair(
                    pair_id=f"{bucket}_{split}_{len(pairs):04d}",
                    bucket=bucket,
                    subsource=ai_p.subsource,
                    kind=kind,
                    context="",
                    chosen=hp.text,
                    rejected=ai_p.text,
                    chosen_words=hp.words,
                    rejected_words=ai_p.words,
                    chosen_dialogue_ratio=hp.dialogue_ratio,
                    rejected_dialogue_ratio=ai_p.dialogue_ratio,
                    group_id=f"{hp.group_id}__{ai_p.group_id}",
                    chosen_source=hp.subsource,
                    chosen_tags=ht,
                    rejected_tags=at,
                )
                normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
                if normed is None:
                    continue
                ld_after = abs(normed.chosen_words - normed.rejected_words) / max(
                    normed.chosen_words, normed.rejected_words, 1
                )
                if ld_after > max_len_diff:
                    continue
                if bucket == "prose_narration" and not (
                    normed.chosen_dialogue_ratio < 0.15 and normed.rejected_dialogue_ratio < 0.15
                ):
                    continue
                if bucket == "prose_dialogue" and not (
                    normed.chosen_dialogue_ratio >= 0.25
                    and normed.rejected_dialogue_ratio >= 0.25
                    and abs(normed.chosen_dialogue_ratio - normed.rejected_dialogue_ratio) <= (max_dr_diff or 0.15)
                ):
                    continue
                pairs.append(normed)
                progressed = True
                break
        stalled = 0 if progressed else stalled + 1
    return pairs


def select_stories_for_plot_summaries(
    human_stories: list[dict[str, Any]],
    ai_stories: list[dict[str, Any]],
    *,
    targets: dict[str, int],
    rng: random.Random,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Select balanced human and multi-family AI stories per split for plot summarization."""
    sel_h: list[dict[str, Any]] = []
    sel_ai: list[dict[str, Any]] = []

    for sp, target in targets.items():
        quota = int(round(target * 1.15)) + 5
        hs = [s for s in human_stories if s["split"] == sp]
        rng.shuffle(hs)
        seen_g: set[str] = set()
        picked_h: list[dict[str, Any]] = []
        for s in hs:
            if s["group_id"] not in seen_g:
                seen_g.add(s["group_id"])
                picked_h.append(s)
                if len(picked_h) >= quota:
                    break
        sel_h.extend(picked_h)

        by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for s in ai_stories:
            if s["split"] == sp:
                by_fam[s["subsource"]].append(s)
        for fam in by_fam:
            rng.shuffle(by_fam[fam])
        fams = sorted(by_fam.keys())
        f_idx = {f: 0 for f in fams}
        picked_ai: list[dict[str, Any]] = []
        stalled = 0
        while len(picked_ai) < quota and fams and stalled <= len(fams):
            prog = False
            for fam in fams:
                if len(picked_ai) >= quota:
                    break
                if f_idx[fam] < len(by_fam[fam]):
                    picked_ai.append(by_fam[fam][f_idx[fam]])
                    f_idx[fam] += 1
                    prog = True
            stalled = 0 if prog else stalled + 1
        sel_ai.extend(picked_ai)

    return sel_h, sel_ai


def build_plot_concept_pairs(
    human_stories: list[dict[str, Any]],
    ai_stories: list[dict[str, Any]],
    summaries: dict[str, str],
    *,
    targets: dict[str, int],
    rng: random.Random,
    max_len_diff: float = 0.20,
) -> dict[str, list[JudgePair]]:
    """Pair same-summarizer human vs AI plot summaries within ±20% word count per split."""
    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}
    for sp in ("train", "val", "calib"):
        h_pool = [
            Passage(
                passage_id=s["story_id"],
                text=summaries[s["story_id"]],
                is_human=True,
                subsource=s["subsource"],
                group_id=s["group_id"],
                split=sp,
                words=word_count(summaries[s["story_id"]]),
                dialogue_ratio=dialogue_stats(summaries[s["story_id"]])[0],
                quoted_spans=0,
            )
            for s in human_stories
            if s["split"] == sp and s["story_id"] in summaries and 20 <= word_count(summaries[s["story_id"]]) <= 140
        ]
        ai_pool = [
            Passage(
                passage_id=s["story_id"],
                text=summaries[s["story_id"]],
                is_human=False,
                subsource=s["subsource"],
                group_id=s["group_id"],
                split=sp,
                words=word_count(summaries[s["story_id"]]),
                dialogue_ratio=dialogue_stats(summaries[s["story_id"]])[0],
                quoted_spans=0,
            )
            for s in ai_stories
            if s["split"] == sp and s["story_id"] in summaries and 20 <= word_count(summaries[s["story_id"]]) <= 140
        ]
        out[sp] = match_human_ai_pairs_stratified(
            h_pool,
            ai_pool,
            {},
            bucket="plot_concept",
            split=sp,
            target_count=targets[sp],
            max_len_diff=max_len_diff,
            max_dr_diff=None,
            max_litbench_frac=None,
            kind="plot",
            rng=rng,
        )
    return out


def build_base_rollout_pairs(
    calib_human_passages: list[Passage],
    *,
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path | None = None,
    rng: random.Random,
) -> list[JudgePair]:
    """Build Qwen3-8B sibling, human-vs-Qwen3-8B, and optional Inkling-2-Small rollout pairs."""
    pairs: list[JudgePair] = []

    r1_dir = data_root / "creative-priming/v0/records/1"
    by_parent: dict[str, list[str]] = defaultdict(list)
    if r1_dir.exists():
        for f in sorted(r1_dir.glob("*.jsonl")):
            with f.open("r", encoding="utf-8") as fh:
                for line in fh:
                    rec = json.loads(line)
                    row = rec.get("row") or {}
                    if row.get("split") != "loop-dev" or row.get("source") != "gen:writer":
                        continue
                    resp = (rec.get("response") or "").strip()
                    parents = row.get("parents") or []
                    if parents and 200 <= word_count(resp) <= 650:
                        by_parent[str(parents[0])].append(resp)

    parent_keys = [k for k, v in by_parent.items() if len(v) >= 2]
    rng.shuffle(parent_keys)
    q8_singles: list[tuple[str, str]] = []
    q8_sib_count = 0
    for pk in parent_keys:
        resps = by_parent[pk]
        rng.shuffle(resps)
        q8_singles.append((pk, resps[0]))
        if q8_sib_count >= 50:
            continue
        found = False
        for i in range(len(resps)):
            for j in range(i + 1, min(len(resps), i + 8)):
                a, b = resps[i], resps[j]
                if a == b:
                    continue
                wa, wb = word_count(a), word_count(b)
                if abs(wa - wb) / max(wa, wb) <= 0.20:
                    dra, _ = dialogue_stats(a)
                    drb, _ = dialogue_stats(b)
                    bkt = "prose_dialogue" if (dra >= 0.25 and drb >= 0.25) else "prose_narration"
                    pairs.append(
                        JudgePair(
                            pair_id=f"base_rollout_qwen3_8b_sib_{q8_sib_count:03d}",
                            bucket=bkt,
                            subsource="base_rollout:qwen3-8b_sibling",
                            kind="prose",
                            context="",
                            chosen=a,
                            rejected=b,
                            chosen_words=wa,
                            rejected_words=wb,
                            chosen_dialogue_ratio=dra,
                            rejected_dialogue_ratio=drb,
                            group_id=f"loop_dev:qwen3_8b:{pk}",
                        )
                    )
                    q8_sib_count += 1
                    found = True
                    break
            if found:
                break

    rng.shuffle(q8_singles)
    used_h: set[str] = set()
    hvq_count = 0
    for pk, qtxt in q8_singles:
        if hvq_count >= 50:
            break
        qw = word_count(qtxt)
        qdr, _ = dialogue_stats(qtxt)
        match_h = next(
            (
                hp
                for hp in calib_human_passages
                if hp.passage_id not in used_h
                and abs(hp.words - qw) / max(hp.words, qw) <= 0.15
                and abs(hp.dialogue_ratio - qdr) <= 0.15
            ),
            None,
        )
        if match_h is None:
            continue
        used_h.add(match_h.passage_id)
        bkt = "prose_dialogue" if (match_h.dialogue_ratio >= 0.25 and qdr >= 0.25) else "prose_narration"
        pairs.append(
            JudgePair(
                pair_id=f"base_rollout_human_vs_qwen3_8b_{hvq_count:03d}",
                bucket=bkt,
                subsource="base_rollout:human_vs_qwen3-8b",
                kind="prose",
                context="",
                chosen=match_h.text,
                rejected=qtxt,
                chosen_words=match_h.words,
                rejected_words=qw,
                chosen_dialogue_ratio=match_h.dialogue_ratio,
                rejected_dialogue_ratio=qdr,
                group_id=f"{match_h.group_id}__loop_dev:qwen3_8b:{pk}",
                chosen_source=match_h.subsource,
            )
        )
        hvq_count += 1

    if fireworks_dir is not None and fireworks_dir.exists():
        base_f = fireworks_dir / "base-v3-narrative.jsonl"
        v2_f = fireworks_dir / "spec1-v2-step9-wqrm-meld.jsonl"
        v3_f = fireworks_dir / "spec1-v3-step10-narrative.jsonl"
        if base_f.exists() and (v2_f.exists() or v3_f.exists()):
            base_map = {
                r["task_id"]: (r.get("prose_excerpt") or "").strip()
                for r in map(json.loads, base_f.open("r", encoding="utf-8"))
            }
            other_map = {
                r["task_id"]: (r.get("prose_excerpt") or "").strip()
                for r in map(json.loads, (v2_f if v2_f.exists() else v3_f).open("r", encoding="utf-8"))
            }
            tids = sorted(set(base_map) & set(other_map))
            rng.shuffle(tids)
            ink_count = 0
            for tid in tids:
                if ink_count >= 30:
                    break
                a, b = base_map[tid], other_map[tid]
                wa, wb = word_count(a), word_count(b)
                if not a or not b or a == b or min(wa, wb) < 80:
                    continue
                dra, _ = dialogue_stats(a)
                drb, _ = dialogue_stats(b)
                bkt = "prose_dialogue" if (dra >= 0.25 and drb >= 0.25) else "prose_narration"
                pairs.append(
                    JudgePair(
                        pair_id=f"base_rollout_inkling2s_sib_{ink_count:03d}",
                        bucket=bkt,
                        subsource="base_rollout:inkling-2-small_sibling",
                        kind="prose",
                        context="",
                        chosen=a,
                        rejected=b,
                        chosen_words=wa,
                        rejected_words=wb,
                        chosen_dialogue_ratio=dra,
                        rejected_dialogue_ratio=drb,
                        group_id=f"fireworks:inkling2s:{tid}",
                    )
                )
                ink_count += 1

    return pairs


# ---------------------------------------------------------------------------
# Serialization, Verification, Manifest, and README
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, pairs: Iterable[JudgePair]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for p in pairs:
            fh.write(json.dumps(p.to_dict(), ensure_ascii=False) + "\n")
            n += 1
    return n


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _extract_atomic_groups(rows: list[dict[str, Any]]) -> set[str]:
    groups: set[str] = set()
    for r in rows:
        gid = str(r["group_id"])
        groups.add(gid)
        for part in gid.split("__"):
            if part:
                groups.add(part)
    return groups


def _stats_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"count": 0}
    c_words = [r["chosen_words"] for r in rows]
    r_words = [r["rejected_words"] for r in rows]
    ratios = [r["chosen_words"] / max(r["rejected_words"], 1) for r in rows]
    c_dr = [r["chosen_dialogue_ratio"] for r in rows]
    r_dr = [r["rejected_dialogue_ratio"] for r in rows]
    c_md = sum(1 for r in rows if has_leading_markdown_heading(r["chosen"]))
    r_md = sum(1 for r in rows if has_leading_markdown_heading(r["rejected"]))

    out: dict[str, Any] = {
        "count": len(rows),
        "chosen_words_mean": round(statistics.mean(c_words), 1),
        "rejected_words_mean": round(statistics.mean(r_words), 1),
        "len_ratio_mean": round(statistics.mean(ratios), 3),
        "len_ratio_p05": round(sorted(ratios)[int(0.05 * (len(ratios) - 1))], 3),
        "len_ratio_p95": round(sorted(ratios)[int(0.95 * (len(ratios) - 1))], 3),
        "chosen_longer_frac": round(sum(1 for r in rows if r["chosen_words"] > r["rejected_words"]) / len(rows), 3),
        "chosen_dr_mean": round(statistics.mean(c_dr), 3),
        "rejected_dr_mean": round(statistics.mean(r_dr), 3),
        "chosen_md_heading_rate": round(c_md / len(rows), 4),
        "rejected_md_heading_rate": round(r_md / len(rows), 4),
        "subsources": dict(Counter(r["subsource"] for r in rows).most_common()),
    }
    chosen_sources = Counter(r.get("chosen_source") for r in rows if r.get("chosen_source"))
    if chosen_sources:
        out["chosen_sources"] = dict(chosen_sources.most_common())
    for dim in ("genre", "medium", "pov", "tone"):
        c_dim = Counter(
            (r.get("chosen_tags") or {}).get(dim)
            for r in rows
            if isinstance(r.get("chosen_tags"), dict) and (r.get("chosen_tags") or {}).get(dim)
        )
        if c_dim:
            out[f"chosen_{dim}"] = dict(c_dim.most_common())
    return out


def assert_gates_passed(manifest: dict[str, Any]) -> None:
    """Raise AssertionError if either the source residue gate or near-duplicate leakage gate failed."""
    near_dup = manifest["leakage_checks"]["near_duplicate"]
    if not near_dup["passed"]:
        raise AssertionError(
            f"Near-duplicate cross-split leakage gate FAILED: {near_dup.get('cross_split_count')} "
            f"cross-split matches ({near_dup.get('cross_split_by_splits')}), "
            f"examples={near_dup.get('cross_split_examples', [])[:3]}"
        )
    residue = manifest["source_residue"]
    if not residue["passed"]:
        raise AssertionError(f"Source residue gate FAILED: {residue['failures']}")


def verify_dataset(
    output_dir: Path,
    cp_root: Path = DEFAULT_CP_ROOT,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    *,
    recipe_name: str = "data-v2",
    max_litbench_frac: float = 0.25,
    enforce_gates: bool = False,
    excluded_source_ids: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Run strict assertions on schema, anti-confounds, LitBench cap, headings, and zero leakage."""
    splits = {name: read_jsonl(output_dir / f"{name}_pairs.jsonl") for name in ("train", "val", "calib")}
    base_rollout_path = output_dir / "base_rollout_pairs.jsonl"
    base_rollouts = read_jsonl(base_rollout_path) if base_rollout_path.exists() else []

    required_fields = {
        "pair_id", "bucket", "subsource", "kind", "context", "chosen", "rejected",
        "chosen_words", "rejected_words", "chosen_dialogue_ratio", "rejected_dialogue_ratio", "group_id",
    }

    for sp, rows in [*splits.items(), *( [("base_rollout", base_rollouts)] if base_rollouts else [] )]:
        assert rows, f"Empty split: {sp}"
        seen_pids: set[str] = set()
        for r in rows:
            missing = required_fields - set(r.keys())
            assert not missing, f"Missing fields {missing} in {sp}"
            assert r["pair_id"] not in seen_pids, f"Duplicate pair_id {r['pair_id']} in {sp}"
            seen_pids.add(r["pair_id"])
            assert r["chosen"].strip() and r["rejected"].strip(), f"Empty text in {r['pair_id']}"
            assert r["chosen"].strip() != r["rejected"].strip(), f"Identical chosen/rejected in {r['pair_id']}"

    g_train = _extract_atomic_groups(splits["train"])
    g_val = _extract_atomic_groups(splits["val"])
    g_calib = _extract_atomic_groups(splits["calib"])
    ov_tv, ov_tc, ov_vc = g_train & g_val, g_train & g_calib, g_val & g_calib
    assert not ov_tv, f"train ∩ val group leakage: {list(ov_tv)[:5]}"
    assert not ov_tc, f"train ∩ calib group leakage: {list(ov_tc)[:5]}"
    assert not ov_vc, f"val ∩ calib group leakage: {list(ov_vc)[:5]}"

    exclusions = load_exclusion_index(cp_root, cache_dir)
    for sp, rows in splits.items():
        by_bkt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            if exclusions.excludes_group(r["group_id"]):
                raise AssertionError(f"Excluded source leaked into {sp}: {r['pair_id']}")
            if r["context"] and exclusions.is_prompt_excluded(r["context"]):
                raise AssertionError(f"Excluded prompt leaked into {sp}: {r['pair_id']}")
            if excluded_source_ids and r.get("subsource") == "litbench":
                tail = str(r["pair_id"]).rsplit("_", 1)[-1]
                if tail.isdigit() and f"litbench:{int(tail)}" in excluded_source_ids:
                    raise AssertionError(f"Excluded source ID leaked into {sp}: {r['pair_id']}")

            bkt = r["bucket"]
            by_bkt[bkt].append(r)
            wc, wr = r["chosen_words"], r["rejected_words"]
            len_diff = abs(wc - wr) / max(wc, wr, 1)
            drc, drr = r["chosen_dialogue_ratio"], r["rejected_dialogue_ratio"]

            if r["kind"] != "plot":
                assert not has_leading_markdown_heading(r["chosen"]), f"Leading MD heading in chosen: {r['pair_id']}"
                assert not has_leading_markdown_heading(r["rejected"]), f"Leading MD heading in rejected: {r['pair_id']}"

            if bkt == "prose_narration":
                assert len_diff <= 0.1501, f"{r['pair_id']} len_diff={len_diff:.3f} > 0.15"
                assert drc < 0.15 and drr < 0.15, f"{r['pair_id']} dr=({drc},{drr}) >= 0.15"
            elif bkt == "prose_dialogue":
                assert len_diff <= 0.1501, f"{r['pair_id']} len_diff={len_diff:.3f} > 0.15"
                assert drc >= 0.25 and drr >= 0.25, f"{r['pair_id']} dr=({drc},{drr}) < 0.25"
                assert abs(drc - drr) <= 0.1501, f"{r['pair_id']} dr_diff={abs(drc - drr):.3f} > 0.15"
            elif bkt == "plot_concept":
                assert r["kind"] == "plot", f"{r['pair_id']} kind != plot"
                assert len_diff <= 0.2001, f"{r['pair_id']} plot len_diff={len_diff:.3f} > 0.20"
            elif bkt == "continuity":
                assert r["kind"] == "continuity", f"{r['pair_id']} kind != continuity"
                if r["subsource"] == "flawed_fictions":
                    assert len_diff <= 0.155, f"{r['pair_id']} flawed_fictions len_diff={len_diff:.3f} > 0.15"
                elif r["subsource"] in ("chapterbreak:ao3", "moviesum:continuity"):
                    assert len_diff <= 0.205, f"{r['pair_id']} {r['subsource']} len_diff={len_diff:.3f} > 0.20"
            elif bkt == "craft_quality":
                if r["subsource"] in ("litbench", "royalroad:quality", "flawed_fictions"):
                    assert len_diff <= 0.155, f"{r['pair_id']} {r['subsource']} len_diff={len_diff:.3f} > 0.15"
                elif r["subsource"] in ("chapterbreak:ao3", "moviesum:continuity"):
                    assert len_diff <= 0.205, f"{r['pair_id']} {r['subsource']} len_diff={len_diff:.3f} > 0.20"

        for bkt in ("prose_narration", "prose_dialogue"):
            brows = by_bkt.get(bkt, [])
            if brows:
                lb_frac = sum(1 for r in brows if r.get("chosen_source") == "litbench") / len(brows)
                assert lb_frac <= max_litbench_frac + 0.005, f"{sp}/{bkt} litbench share {lb_frac:.3f} > {max_litbench_frac}"

    probe_report = run_formatting_probes(splits["train"], splits["calib"])
    near_dup_report = check_near_duplicate_leakage(splits)

    manifest: dict[str, Any] = {}
    if recipe_name == "data-v3":
        counts = []
        for bucket in ("prose_narration", "prose_dialogue"):
            train = [r for r in splits["train"] if r["bucket"] == bucket]
            rr = sum(r.get("chosen_source") == "royalroad" for r in train)
            calib = sum(r["bucket"] == bucket for r in splits["calib"])
            counts.append(f"{bucket}: RoyalRoad {rr}/{len(train)} human train passages, {calib} calibration pairs")
        manifest["warning"] = (
            "Prose pairs are not for training or scoring. RoyalRoad dominates the human side and "
            "calibration is too small. " + "; ".join(counts) + ". " + probe_report["interpretation"]
        )
    manifest.update({
        "version": recipe_name,
        "splits": {},
        "base_rollout": _stats_summary(base_rollouts),
        "formatting_probe": probe_report,
        "source_residue": check_source_residue(splits),
        "leakage_checks": {
            "train_val_atomic_group_overlap": len(ov_tv),
            "train_calib_atomic_group_overlap": len(ov_tc),
            "val_calib_atomic_group_overlap": len(ov_vc),
            "excluded_prompt_count": len(exclusions.excluded_prompts),
            "near_duplicate": near_dup_report,
            "all_passed": bool(near_dup_report["passed"]),
        },
    })
    for sp, rows in splits.items():
        by_bkt = defaultdict(list)
        for r in rows:
            by_bkt[r["bucket"]].append(r)
        manifest["splits"][sp] = {
            "total": len(rows),
            "by_bucket": {b: _stats_summary(brows) for b, brows in sorted(by_bkt.items())},
        }
    if "warning" in manifest:
        print(manifest["warning"])
    print("Source residue:", json.dumps(manifest["source_residue"], indent=2))
    if enforce_gates:
        assert_gates_passed(manifest)
    return manifest


def write_readme(output_dir: Path, manifest: dict[str, Any]) -> None:
    """Write a plain-English README.md summarizing counts, balance, stratification, and examples."""
    train_rows = read_jsonl(output_dir / "train_pairs.jsonl")
    version = manifest.get("version", "data-v2")
    lines = [
        f"# Multi-Source Pairwise Judge Dataset (`{version}`)",
        "",
        manifest.get("warning", "Pairwise training, validation, and held-out calibration dataset."),
        "",
        "## Split Summary",
        "",
        "| Bucket | Train | Val | Calib | Train Len Ratio (mean) | Train Dialogue Ratio (c / r) | Leading MD Heading Rate (c / r) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    all_buckets = sorted(manifest["splits"]["train"]["by_bucket"].keys())
    for bkt in all_buckets:
        tr = manifest["splits"]["train"]["by_bucket"].get(bkt, {})
        va = manifest["splits"]["val"]["by_bucket"].get(bkt, {})
        ca = manifest["splits"]["calib"]["by_bucket"].get(bkt, {})
        lines.append(
            f"| `{bkt}` | {tr.get('count', 0)} | {va.get('count', 0)} | {ca.get('count', 0)} "
            f"| {tr.get('len_ratio_mean', '-')} | {tr.get('chosen_dr_mean', '-')} / {tr.get('rejected_dr_mean', '-')} "
            f"| {tr.get('chosen_md_heading_rate', 0.0)} / {tr.get('rejected_md_heading_rate', 0.0)} |"
        )
    lines.extend(
        [
            f"| **Total** | **{manifest['splits']['train']['total']}** | **{manifest['splits']['val']['total']}** | **{manifest['splits']['calib']['total']}** | | | |",
            "",
            f"## Base Rollout Non-Saturation Set (`base_rollout_pairs.jsonl`): {manifest['base_rollout'].get('count', 0)} pairs",
            "",
            "## Train Human Source, Model Family, & Uniform Tag Breakdown",
            "",
        ]
    )
    for bkt in all_buckets:
        tr = manifest["splits"]["train"]["by_bucket"][bkt]
        lines.append(f"### `{bkt}` ({tr['count']} train pairs)")
        if tr.get("chosen_sources"):
            lines.append("- **Human / Chosen sources:** " + ", ".join(f"`{k}`: {v}" for k, v in tr["chosen_sources"].items()))
        lines.append("- **Subsources / AI families:** " + ", ".join(f"`{k}`: {v}" for k, v in tr.get("subsources", {}).items()))
        for dim in ("genre", "medium", "pov", "tone"):
            if d := tr.get(f"chosen_{dim}"):
                lines.append(f"- **Chosen `{dim}`:** " + ", ".join(f"`{k}`: {v}" for k, v in d.items()))
        lines.append("")

    near_dup = manifest["leakage_checks"].get("near_duplicate") or {}
    probe = manifest.get("formatting_probe") or {}
    lines.extend(
        [
            "## Leakage & Normalization Assertions",
            "",
            f"- `train ∩ val` atomic group overlap: **{manifest['leakage_checks']['train_val_atomic_group_overlap']}**",
            f"- `train ∩ calib` atomic group overlap: **{manifest['leakage_checks']['train_calib_atomic_group_overlap']}**",
            f"- `val ∩ calib` atomic group overlap: **{manifest['leakage_checks']['val_calib_atomic_group_overlap']}**",
            f"- Excluded held-out prompts checked (`loop-dev` + `audit-dev` + `test`): **{manifest['leakage_checks']['excluded_prompt_count']}**",
            f"- Near-duplicate cross-split 8-gram overlap (>= {near_dup.get('min_overlap', 0.30)}): **{near_dup.get('cross_split_count', 0)}** (passed={near_dup.get('passed', True)})",
            f"- Near-duplicate within-split reuse (reported only): **{near_dup.get('within_split_count', 0)}** ({near_dup.get('within_split_by_split', {})})",
            "- Leading markdown headings stripped on both `chosen` and `rejected` (**0.0%** rate verified).",
            "",
        ]
    )
    residue = manifest["source_residue"]
    lines.extend([
        f"## Source residue (at most 1% per cell; passed={residue['passed']})",
        "",
        "Share of passages with each artifact. A missing prose bucket fails the gate.",
        "",
    ])
    rates = residue["rates"]
    if rates:
        names = list(next(iter(rates.values())))
        lines.extend(["| Split/bucket/side | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)])
        for key, values in rates.items():
            lines.append(f"| {key} | " + " | ".join(f"{values[name]:.2%}" for name in names) + " |")

    lines.extend([
        "",
        "## Source diagnostics (not gates)",
        "",
        *([] if "warning" in manifest else [probe["interpretation"], ""]),
        "Train → calib accuracy. Linear and ExtraTrees use 20 formatting features. "
        "The punctuation model uses punctuation and whitespace 1–5-grams. "
        "Controls pair LitBench with RoyalRoad in the same bucket within 15% word count.",
        "",
        "| Slice | Train n | Calib n | Linear | ExtraTrees | Punctuation |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, sl in probe["slices"].items():
        scores = [f"{sl[k]:.3f}" if sl.get(k) is not None else "-" for k in ("accuracy", "extra_trees", "punctuation")]
        lines.append(f"| {key} | {sl['n_train']} | {sl['n_eval']} | " + " | ".join(scores) + " |")
    lines.append("")
    for bkt in all_buckets:
        ex = next((r for r in train_rows if r["bucket"] == bkt), None)
        if not ex:
            continue
        ctx_note = f", ctx={word_count(ex['context'])}w" if ex.get("context") else ""
        lines.extend(
            [
                f"### `{bkt}` (`{ex['subsource']}`, chosen_src=`{ex.get('chosen_source', '')}`, {ex['chosen_words']}w vs {ex['rejected_words']}w{ctx_note})",
                f"- **Chosen:** {ex['chosen'].replace(chr(10), ' ')[:240]}...",
                f"- **Rejected:** {ex['rejected'].replace(chr(10), ' ')[:240]}...",
                "",
            ]
        )

    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# End-to-end recipe-driven orchestrator
# ---------------------------------------------------------------------------


def build_dataset(
    *,
    recipe_name: str = "v2",
    output_dir: Path | None = None,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    data_root: Path = DEFAULT_DATA_ROOT,
    fireworks_dir: Path | None = None,
    minibox_url: str = DEFAULT_MINIBOX_URL,
    tagger_model: str = DEFAULT_SUMMARIZER_MODEL,
    summarizer_backend: str = "minibox",
    local_summarizer_model: str = "Qwen/Qwen3-4B",
    local_batch_size: int = 16,
    concurrency: int = 4,
    tag_batch_size: int = 10,
    seed: int = 42,
    cache_only: bool = False,
) -> dict[str, Any]:
    """Build all buckets + `base_rollout_pairs.jsonl` for a declarative `DatasetRecipe`."""
    recipe = get_recipe(recipe_name)
    rng = random.Random(seed)
    cp_root = data_root / "creative-priming/v0"
    out_dir = output_dir or (cp_root / recipe.default_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not cache_only:
        cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/7] Ensuring dataset caches ({recipe.name}, cache_only={cache_only})...", flush=True)
    cache_paths = ensure_caches(cache_dir, cache_only=cache_only)

    print("[2/7] Loading exclusion index (loop-dev, audit-dev, test)...", flush=True)
    exclusions = load_exclusion_index(cp_root, cache_dir)

    print("[3/7] Loading human, quality/continuity, and multi-family AI sources...", flush=True)
    cq = recipe.craft_quality_quotas
    cont_q = recipe.continuity_quotas
    cont_bucket = "continuity" if cont_q is not None else "craft_quality"
    cont_kind = "continuity" if cont_q is not None else "prose"

    def _q_cont(sp: str, key: str) -> int:
        return cont_q[sp][key] if cont_q is not None else cq[sp].get(key, 0)

    rr_passages, rr_quality_pairs = load_royalroad_data(
        cache_paths["royalroad_shards"],
        rng=rng,
        quality_targets={sp: cq[sp].get("rr_quality", 0) for sp in ("train", "val", "calib")},
        max_litrpg_frac=recipe.max_litrpg_frac,
        normalize_typo=recipe.normalize_typography,
    )
    ms_passages, ms_cont_pairs = load_moviesum_data(
        cache_paths,
        rng=rng,
        continuity_targets={sp: _q_cont(sp, "moviesum_continuity") for sp in ("train", "val", "calib")},
        normalize_typo=recipe.normalize_typography,
        bucket=cont_bucket,
        kind=cont_kind,
    )
    cb_passages, cb_cont_pairs = load_chapterbreak_ao3(
        cache_paths["chapterbreak"],
        rng=rng,
        continuity_targets={sp: _q_cont(sp, "chapterbreak_ao3") for sp in ("train", "val", "calib")},
        normalize_typo=recipe.normalize_typography,
        bucket=cont_bucket,
        kind=cont_kind,
        include_prose=recipe.include_ao3_prose,
    )
    ff_pairs = load_flawed_fictions_pairs(
        cache_paths["flawed_fictions"],
        cache_paths["flawed_fictions_long"],
        rng=rng,
        targets={sp: _q_cont(sp, "flawed_fictions") for sp in ("train", "val", "calib")},
        normalize_typo=recipe.normalize_typography,
        bucket=cont_bucket,
        kind=cont_kind,
        strip_end_residue=recipe.flawed_fictions_v3,
        split_by_family=recipe.flawed_fictions_v3,
        prefer_same_family=recipe.flawed_fictions_v3,
    )
    preloaded_summaries: dict[str, str] | None = None
    preferred_story_ids: set[str] | None = None
    if cache_only:
        local_sum_cache = cache_dir / "plot_summaries_local.jsonl"
        mb_sum_cache = cache_dir / "plot_summaries.jsonl"
        if local_sum_cache.exists():
            preloaded_summaries = load_cached_plot_summaries(local_sum_cache, model=local_summarizer_model)
        else:
            preloaded_summaries = load_cached_plot_summaries(mb_sum_cache, model=tagger_model)
        preferred_story_ids = set(preloaded_summaries.keys())

    lb_passages, lb_full_stories, lb_hvh = load_litbench_train(
        cache_paths["litbench_train"],
        exclusions,
        rng=rng,
        max_human_stories=3500,
        max_hvh_pairs=400,
        excluded_source_ids=recipe.excluded_source_ids,
        preferred_story_ids=preferred_story_ids,
    )
    sigma_passages = load_sigma_passages(cache_paths["sigma"], rng=rng)
    lamp_pairs = load_lamp_pairs(cache_paths["lamp"])

    def _norm_passages(plist: list[Passage]) -> list[Passage]:
        out_p: list[Passage] = []
        for p in plist:
            stripped = strip_leading_headings(p.text)
            # Hash before v3 typography normalization so cached v2 tags remain resolvable.
            p.tag_hash = sha256_short(stripped, 64)
            txt = normalize_typography(stripped) if recipe.normalize_typography else stripped
            wc = word_count(txt)
            if wc < 180 or wc > 660:
                continue
            dr, qn = dialogue_stats(txt)
            p.text, p.words, p.dialogue_ratio, p.quoted_spans = txt, wc, dr, qn
            out_p.append(p)
        return out_p

    raw_humans = (
        rr_passages + cb_passages + sigma_passages + lb_passages
        if recipe.drop_moviesum_prose
        else rr_passages + ms_passages + cb_passages + sigma_passages + lb_passages
    )
    human_passages = _norm_passages(raw_humans)
    ss_passages, ss_stories = load_storyscope_ai(
        cache_paths, rng=rng, preferred_story_ids=preferred_story_ids
    )
    local_passages, local_stories = load_local_ai_dumps(
        data_root,
        fireworks_dir,
        rng=rng,
        exclusions=exclusions,
        drop_stock_casts=recipe.drop_local_stock_casts,
        group_by_project=recipe.group_local_by_project,
    )
    ai_passages = _norm_passages(ss_passages + local_passages)

    print("[4/7] Loading metadata tags and neutral plot summaries...", flush=True)
    cand_h, cand_ai = _select_candidate_pool_for_tagging(
        human_passages,
        ai_passages,
        rng=rng,
        max_human=recipe.tag_max_human,
        max_ai=recipe.tag_max_ai,
        max_litbench_frac=recipe.max_litbench_frac,
    )
    if cache_only:
        tag_sources = [
            out_dir / "cache/tags_minibox.jsonl",
            cache_dir / "tags_minibox.jsonl",
            cp_root / "judge/data-v2/cache/tags_minibox.jsonl",
        ]
        tag_map = load_cached_tags(tag_sources, model=tagger_model)
        all_p = human_passages + ai_passages
        tag_hits = sum(
            1 for p in all_p if (p.tag_hash and p.tag_hash in tag_map) or sha256_short(p.text, 64) in tag_map
        )
        print(
            f"  [tagger:cache-only] {tag_hits}/{len(all_p)} passages hit tag cache "
            f"({len(all_p) - tag_hits} missing -> unknown; {len(tag_map)} cached hashes loaded)",
            flush=True,
        )

        summaries = preloaded_summaries or {}

        all_h_stories = lb_full_stories
        all_ai_stories = ss_stories + local_stories
        cached_h_stories = [s for s in all_h_stories if s["story_id"] in summaries]
        cached_ai_stories = [s for s in all_ai_stories if s["story_id"] in summaries]
        print(
            f"  [plot_concept:cache-only] human stories {len(cached_h_stories)}/{len(all_h_stories)} cached "
            f"({len(all_h_stories) - len(cached_h_stories)} skipped); "
            f"AI stories {len(cached_ai_stories)}/{len(all_ai_stories)} cached "
            f"({len(all_ai_stories) - len(cached_ai_stories)} skipped)",
            flush=True,
        )
        sel_h_stories, sel_ai_stories = select_stories_for_plot_summaries(
            cached_h_stories,
            cached_ai_stories,
            targets=recipe.bucket_targets["plot_concept"],
            rng=rng,
        )
    else:
        tag_texts = [p.text for p in cand_h] + [p.text for p in cand_ai]
        for sp in ("train", "val", "calib"):
            tag_texts.extend(pair.chosen for pair in ms_cont_pairs[sp])
        tag_map = tag_passages_minibox(
            tag_texts,
            cache_path=out_dir / "cache/tags_minibox.jsonl",
            minibox_url=minibox_url,
            model=tagger_model,
            concurrency=concurrency,
            batch_size=tag_batch_size,
        )

        sel_h_stories, sel_ai_stories = select_stories_for_plot_summaries(
            lb_full_stories,
            ss_stories + local_stories,
            targets=recipe.bucket_targets["plot_concept"],
            rng=rng,
        )
        summary_cache = cache_dir / "plot_summaries.jsonl"
        if summarizer_backend == "local":
            summaries = summarize_stories_local(
                sel_h_stories + sel_ai_stories,
                cache_path=summary_cache,
                model_name=local_summarizer_model,
                batch_size=local_batch_size,
            )
        else:
            summaries = summarize_stories_minibox(
                sel_h_stories + sel_ai_stories,
                cache_path=summary_cache,
                minibox_url=minibox_url,
                model=tagger_model,
                concurrency=concurrency,
            )

    print("[5/7] Building all buckets...", flush=True)
    split_pairs: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}
    tagged_h_ids = {p.passage_id for p in cand_h}
    tagged_ai_ids = {p.passage_id for p in cand_ai}
    all_h_ordered = cand_h + [p for p in human_passages if p.passage_id not in tagged_h_ids]
    all_ai_ordered = cand_ai + [p for p in ai_passages if p.passage_id not in tagged_ai_ids]
    fallback_tags = UNKNOWN_TAGS if cache_only else None

    for sp in ("train", "val", "calib"):
        h_narr = [p for p in all_h_ordered if p.split == sp and p.dialogue_ratio < 0.15]
        ai_narr = [p for p in all_ai_ordered if p.split == sp and p.dialogue_ratio < 0.15]
        if recipe.format_match_prose:
            split_pairs[sp].extend(
                match_human_ai_pairs_format_balanced(
                    h_narr,
                    ai_narr,
                    tag_map,
                    bucket="prose_narration",
                    split=sp,
                    target_count=recipe.bucket_targets["prose_narration"][sp],
                    max_len_diff=0.15,
                    max_dr_diff=None,
                    max_litbench_frac=recipe.max_litbench_frac,
                    ai_frontier_frac=recipe.ai_frontier_frac if recipe.ai_frontier_frac is not None else 0.75,
                    normalize_typo=recipe.normalize_typography,
                    default_tags=fallback_tags,
                    rng=rng,
                )
            )
        else:
            split_pairs[sp].extend(
                match_human_ai_pairs_stratified(
                    h_narr,
                    ai_narr,
                    tag_map,
                    bucket="prose_narration",
                    split=sp,
                    target_count=recipe.bucket_targets["prose_narration"][sp],
                    max_len_diff=0.15,
                    max_dr_diff=None,
                    max_litbench_frac=recipe.max_litbench_frac,
                    normalize_typo=recipe.normalize_typography,
                    rng=rng,
                )
            )

        h_dial = [p for p in all_h_ordered if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        ai_dial = [p for p in all_ai_ordered if p.split == sp and p.dialogue_ratio >= 0.25 and p.quoted_spans >= 3]
        if recipe.format_match_prose:
            split_pairs[sp].extend(
                match_human_ai_pairs_format_balanced(
                    h_dial,
                    ai_dial,
                    tag_map,
                    bucket="prose_dialogue",
                    split=sp,
                    target_count=recipe.bucket_targets["prose_dialogue"][sp],
                    max_len_diff=0.15,
                    max_dr_diff=0.15,
                    max_litbench_frac=recipe.max_litbench_frac,
                    ai_frontier_frac=recipe.ai_frontier_frac if recipe.ai_frontier_frac is not None else 0.75,
                    normalize_typo=recipe.normalize_typography,
                    default_tags=fallback_tags,
                    rng=rng,
                )
            )
        else:
            split_pairs[sp].extend(
                match_human_ai_pairs_stratified(
                    h_dial,
                    ai_dial,
                    tag_map,
                    bucket="prose_dialogue",
                    split=sp,
                    target_count=recipe.bucket_targets["prose_dialogue"][sp],
                    max_len_diff=0.15,
                    max_dr_diff=0.15,
                    max_litbench_frac=recipe.max_litbench_frac,
                    normalize_typo=recipe.normalize_typography,
                    rng=rng,
                )
            )

        quotas = cq[sp]
        craft: list[JudgePair] = []
        for lp in lamp_pairs[sp]:
            normed = normalize_pair_headings(lp, normalize_typo=recipe.normalize_typography)
            if normed is not None:
                craft.append(normed)

        lb_cands = list(lb_hvh[sp])
        rng.shuffle(lb_cands)
        lb_added = 0
        for lbp in lb_cands:
            if lb_added >= quotas.get("litbench_hvh", 0):
                break
            normed = normalize_pair_headings(lbp, normalize_typo=recipe.normalize_typography)
            if normed is not None:
                ld = abs(normed.chosen_words - normed.rejected_words) / max(normed.chosen_words, normed.rejected_words, 1)
                if ld <= 0.15:
                    craft.append(normed)
                    lb_added += 1

        if quotas.get("rr_quality", 0) > 0:
            craft.extend(rr_quality_pairs[sp][: quotas["rr_quality"]])

        cont_items: list[JudgePair] = []
        cont_items.extend(ff_pairs[sp][: _q_cont(sp, "flawed_fictions")])
        cont_items.extend(cb_cont_pairs[sp][: _q_cont(sp, "chapterbreak_ao3")])
        for mp in ms_cont_pairs[sp][: _q_cont(sp, "moviesum_continuity")]:
            if t := tag_map.get(sha256_short(mp.chosen, 64)):
                mp.chosen_tags = t
            cont_items.append(mp)

        split_pairs[sp].extend(craft)
        split_pairs[sp].extend(cont_items)

    plot_pairs = build_plot_concept_pairs(
        sel_h_stories, sel_ai_stories, summaries, targets=recipe.bucket_targets["plot_concept"], rng=rng
    )
    hack_pairs = build_surface_hack_pairs(
        human_passages,
        lamp_pairs,
        targets=recipe.bucket_targets["surface_hack"],
        normalize_typo=recipe.normalize_typography,
        strip_dialogue_only=recipe.strip_dialogue_only,
        rng=rng,
    )
    for sp in ("train", "val", "calib"):
        split_pairs[sp].extend(plot_pairs[sp])
        split_pairs[sp].extend(hack_pairs[sp])

    print("[6/7] Writing splits and building base_rollout_pairs.jsonl...", flush=True)
    for sp in ("train", "val", "calib"):
        rng.shuffle(split_pairs[sp])
        write_jsonl(out_dir / f"{sp}_pairs.jsonl", split_pairs[sp])

    calib_humans = [p for p in human_passages if p.split == "calib"]
    base_rollout = build_base_rollout_pairs(calib_humans, data_root=data_root, fireworks_dir=fireworks_dir, rng=rng)
    write_jsonl(out_dir / "base_rollout_pairs.jsonl", base_rollout)

    print("[7/7] Verifying dataset, running gates, and writing manifest.json + README.md...", flush=True)
    manifest = verify_dataset(
        out_dir,
        cp_root,
        cache_dir,
        recipe_name=recipe.name,
        max_litbench_frac=recipe.max_litbench_frac,
        enforce_gates=False,
        excluded_source_ids=recipe.excluded_source_ids,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    write_readme(out_dir, manifest)
    if recipe.enforce_gates:
        assert_gates_passed(manifest)
    return manifest
