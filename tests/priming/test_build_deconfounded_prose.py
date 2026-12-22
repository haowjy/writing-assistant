"""Unit tests for the de-confounded, provenance-balanced fiction prose pair builder."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from writing_assistant.priming.judge.build_deconfounded_prose import (
    CWS_AXES,
    GENRES,
    DeconfoundedPair,
    _genre_distribution,
    _same_model_stats,
    assign_group_split,
    balance_sources_pi_band,
    build_deconfounded_dataset,
    build_rrm_noncontextual_pairs,
    canonicalize_text,
    cap_genre_share,
    classify_dialogue_weight,
    classify_genre,
    classify_pacing,
    classify_prose_density,
    classify_tone,
    has_source_residue,
    hits_safety_filter,
    load_extra_multimodel_pairs,
    load_heldout_prompt_ngrams,
    load_litbench_hvh_pairs,
    load_wpb_pairs,
    remove_cross_split_near_duplicates,
    symmetric_delta_len_prune,
)
from writing_assistant.priming.judge.gates import check_near_duplicate_leakage


def _make_prose(n_words: int, *, seed_word: str = "lantern", dialogue: bool = False) -> str:
    base = [
        f"The {seed_word} burned low above {seed_word} stone harbor while rain drummed {seed_word} shutters.",
        f"Elena checked {seed_word} brass compass and stepped along {seed_word} wet quay near dock.",
        f"Farther down {seed_word} lane, a fisherman coiled {seed_word} hemp rope beside salted herring.",
        f"Every {seed_word} along the seawall flickered as {seed_word} tide turned beneath timber pilings.",
    ]
    if dialogue:
        base = [
            f'"Did you bring {seed_word}?" asked Elena, leaning over {seed_word} railing.',
            f'"I left {seed_word} by the dock," Tomas replied. "Nobody watches {seed_word} pier tonight."',
            f'"Then move {seed_word} quickly," she said. "The {seed_word} bell rings in ten minutes."',
            f'"Hold {seed_word} steady," he answered. "We only get one {seed_word} tide before dawn."',
        ]
    words: list[str] = []
    i = 0
    while len(words) < n_words:
        words.extend(base[i % len(base)].split())
        i += 1
    return " ".join(words[:n_words])


def _make_pair(
    pair_id: str,
    group_id: str,
    wc: int,
    wr: int,
    *,
    source: str = "litbench_hvh",
    bucket: str = "prose_narration",
    genre: str = "fantasy",
    pov: str = "third",
    seed_word: str = "lantern",
) -> DeconfoundedPair:
    c = _make_prose(wc, seed_word=f"{seed_word}c", dialogue=(bucket == "prose_dialogue"))
    r = _make_prose(wr, seed_word=f"{seed_word}r", dialogue=(bucket == "prose_dialogue"))
    return DeconfoundedPair(
        pair_id=pair_id,
        bucket=bucket,
        subsource=source,
        kind="prose",
        context=f"Write a scene about {seed_word} at the harbor.",
        chosen=c,
        rejected=r,
        chosen_words=wc,
        rejected_words=wr,
        chosen_dialogue_ratio=0.35 if bucket == "prose_dialogue" else 0.0,
        rejected_dialogue_ratio=0.35 if bucket == "prose_dialogue" else 0.0,
        group_id=group_id,
        chosen_source=source,
        rejected_source=source,
        genre=genre,
        pov=pov,
        length_band="medium",
        pillar="pillar2_litbench_hvh",
        delta_words=wc - wr,
    )


def test_symmetric_delta_len_prune_balances_length_and_preserves_variance():
    rng = random.Random(7)
    pairs: list[DeconfoundedPair] = []
    genres = ("fantasy", "scifi", "thriller", "literary")
    # Skew heavily toward chosen > rejected (75% longer, 25% shorter).
    for i in range(120):
        base = rng.randint(250, 450)
        delta = rng.randint(15, 180)
        if i < 90:
            wc, wr = base + delta, base
        else:
            wc, wr = base, base + delta
        pairs.append(
            _make_pair(
                f"p_{i:03d}",
                f"g_{i:03d}",
                wc,
                wr,
                genre=genres[i % len(genres)],
                seed_word=f"w{i}",
            )
        )

    pruned = symmetric_delta_len_prune(pairs, n_bins=100, seed=42)
    assert len(pruned) >= 20
    n_longer = sum(1 for p in pruned if p.chosen_words > p.rejected_words)
    n_shorter = sum(1 for p in pruned if p.chosen_words < p.rejected_words)
    assert n_longer == n_shorter
    p_longer = n_longer / len(pruned)
    assert abs(p_longer - 0.5) < 1e-9
    # Variance preserved: not collapsed to delta == 0.
    assert max(abs(p.chosen_words - p.rejected_words) for p in pruned) > 50

    # Stratified target subsampling also preserves exact 0.50 symmetry.
    sub = symmetric_delta_len_prune(pairs, n_bins=100, seed=42, target=20)
    assert len(sub) == 20
    assert sum(1 for p in sub if p.chosen_words > p.rejected_words) == 10
    assert sum(1 for p in sub if p.chosen_words < p.rejected_words) == 10


def _alpha_tag(n: int) -> str:
    chars = []
    x = n + 1
    while x > 0:
        x, rem = divmod(x - 1, 26)
        chars.append(chr(ord("a") + rem))
    return "tok" + "".join(reversed(chars))


def test_group_split_isolation_and_post_split_rrm_train_only(tmp_path: Path):
    wpb_rows = []
    for g in range(30):
        pid = f"prompt_{g:03d}"
        for k in range(2):
            c_model, r_model = ("modelA", "modelB") if (g + k) % 2 == 0 else ("modelB", "modelA")
            wpb_rows.append(
                {
                    "prompt": f"Write a harbor mystery story number {g} with unique clue {g * 17}.",
                    "prompt_id": pid,
                    "tag": "悬疑-推理故事",
                    "chosen": {"response": _make_prose(160 + k * 10, seed_word=_alpha_tag(g * 4 + k * 2)), "model": c_model},
                    "rejected": {"response": _make_prose(150 + k * 10, seed_word=_alpha_tag(g * 4 + k * 2 + 1)), "model": r_model},
                }
            )
    wpb_path = tmp_path / "wpb.json"
    wpb_path.write_text(json.dumps(wpb_rows), encoding="utf-8")

    splits, _ = load_wpb_pairs([wpb_path], heldout_ngrams=set(), seed=42)
    train_gids = {p.group_id for p in splits["train"]}
    val_gids = {p.group_id for p in splits["val"]}
    calib_gids = {p.group_id for p in splits["calib"]}
    assert train_gids.isdisjoint(val_gids)
    assert train_gids.isdisjoint(calib_gids)
    assert val_gids.isdisjoint(calib_gids)

    # Generate RRM non-contextual pairs strictly from train.
    rrm = build_rrm_noncontextual_pairs(splits["train"], target_frac=0.50, seed=42)
    assert len(rrm) > 0
    for p in rrm:
        assert p.bucket == "rrm_noncontextual"
        assert p.group_id in train_gids
        assert p.chosen_source == p.rejected_source == "wpb_multi_model"
        assert p.chosen_tags["model"] in ("modelA", "modelB")
        assert p.rejected_tags["model"] in ("modelA", "modelB")

    splits_dicts = {
        "train": [p.to_dict() for p in splits["train"] + rrm],
        "val": [p.to_dict() for p in splits["val"]],
        "calib": [p.to_dict() for p in splits["calib"]],
    }
    leak = check_near_duplicate_leakage(splits_dicts, ngram_n=8, min_overlap=0.30)
    assert leak["passed"]
    assert leak["cross_split_count"] == 0


def test_litbench_37315_and_safety_filter_and_heldout_exclusion(tmp_path: Path):
    heldout_path = tmp_path / "prose.jsonl"
    heldout_prompt = "A retired watchmaker returns the silver pocket watch to his neighbor in winter."
    heldout_path.write_text(json.dumps({"prompt": heldout_prompt}) + "\n", encoding="utf-8")
    heldout_ngrams, loaded = load_heldout_prompt_ngrams([heldout_path], ngram_n=8)
    assert len(loaded) == 1
    assert len(heldout_ngrams) > 0

    rows = {
        "prompt": [
            "[WP] Clean story prompt one about a clocktower in the mist.",
            "[WP] Row explicitly excluded by index.",
            "[WP] Unsafe story with child pornography mention.",
            f"[WP] {heldout_prompt}",
        ],
        "chosen_story": [
            _make_prose(180, seed_word="clocktower"),
            _make_prose(180, seed_word="excludedrow"),
            _make_prose(180, seed_word="unsafe") + " child pornography",
            _make_prose(180, seed_word="leaked"),
        ],
        "rejected_story": [
            _make_prose(170, seed_word="belltower"),
            _make_prose(170, seed_word="excludedrow2"),
            _make_prose(170, seed_word="unsafe2"),
            _make_prose(170, seed_word="leaked2"),
        ],
    }
    pq_path = tmp_path / "litbench.parquet"
    pq.write_table(pa.table(rows), pq_path)

    splits, stats = load_litbench_hvh_pairs(
        pq_path,
        heldout_ngrams=heldout_ngrams,
        seed=42,
        excluded_row_indices=frozenset({1}),
    )
    all_kept = splits["train"] + splits["val"] + splits["calib"]
    assert len(all_kept) == 1
    assert "clocktower" in all_kept[0].chosen
    assert stats["drops"]["excluded_row_id"] == 1
    assert stats["drops"]["safety_filter"] == 1
    assert stats["drops"]["heldout_prompt_overlap"] == 1
    assert hits_safety_filter("This mentions CSAM explicitly.")
    assert not hits_safety_filter("The child ran across the snowy courtyard laughing.")


def test_typography_normalization_and_length_ratio_gate(tmp_path: Path):
    dirty = (
        "# Chapter 1: The Harbor\n\n"
        "“Wait—don’t leave yet,” she whispered…  "
        + _make_prose(130, seed_word="harbor")
    )
    cleaned = canonicalize_text(dirty)
    assert not cleaned.startswith("#")
    assert "“" not in cleaned and "”" not in cleaned and "’" not in cleaned
    assert "…" not in cleaned
    assert not has_source_residue(cleaned)

    # Length ratio > 2.0x must be dropped.
    wpb_rows = [
        {
            "prompt": "Write a short harbor tale.",
            "prompt_id": "ratio_test",
            "tag": "日常故事",
            "chosen": {"response": _make_prose(420, seed_word="longside"), "model": "m1"},
            "rejected": {"response": _make_prose(150, seed_word="shortside"), "model": "m2"},
        }
    ]
    wpb_path = tmp_path / "wpb_ratio.json"
    wpb_path.write_text(json.dumps(wpb_rows), encoding="utf-8")
    splits, stats = load_wpb_pairs([wpb_path], heldout_ngrams=set(), seed=42)
    assert sum(len(v) for v in splits.values()) == 0
    assert stats["drops"]["length_ratio"] == 1


def test_extra_multimodel_source_balancing_and_cross_split_dedup(tmp_path: Path):
    # Create 30 pairs where model_a always beats model_b (pi=1.0) + 20 pairs where model_b beats model_a.
    jsonl_path = tmp_path / "extra.jsonl"
    lines = []
    for i in range(50):
        c_src, r_src = ("model_a", "model_b") if i < 35 else ("model_b", "model_a")
        lines.append(
            json.dumps(
                {
                    "prompt": f"Unique prompt {i} for extra multi-model hook.",
                    "prompt_id": f"ex_{i:03d}",
                    "chosen": _make_prose(150, seed_word=f"exc{i}"),
                    "rejected": _make_prose(145, seed_word=f"exr{i}"),
                    "chosen_source": c_src,
                    "rejected_source": r_src,
                }
            )
        )
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    splits, _ = load_extra_multimodel_pairs(jsonl_path, heldout_ngrams=set(), seed=42, train_prob=1.0, val_prob=0.0)
    tr = splits["train"]
    assert len(tr) >= 20
    a_wins = sum(1 for p in tr if p.chosen_source == "model_a")
    a_tot = sum(1 for p in tr if p.chosen_source == "model_a" or p.rejected_source == "model_a")
    assert 0.40 <= a_wins / a_tot <= 0.60

    # Cross-split near-duplicate removal drops the looser split (train) and preserves calib.
    dup_pair_calib = _make_pair("c1", "g_c", 150, 150, seed_word="sharedpassage")
    dup_pair_train = _make_pair("t1", "g_t", 150, 150, seed_word="sharedpassage")
    deduped, dropped = remove_cross_split_near_duplicates(
        {"train": [dup_pair_train], "val": [], "calib": [dup_pair_calib]},
        ngram_n=8,
        min_overlap=0.30,
    )
    assert dropped == 1
    assert len(deduped["calib"]) == 1
    assert len(deduped["train"]) == 0
    assert assign_group_split("g_c", seed=42) in ("train", "val", "calib")
    assert balance_sources_pi_band([]) == []


def test_wpb_nonfiction_tag_filter_and_model_id_balancing(tmp_path: Path):
    wpb_rows = []
    # 2 nonfiction rows that must be dropped.
    for i, bad_tag in enumerate(("会议纪要", "书评-影评-乐评")):
        wpb_rows.append(
            {
                "prompt": f"Nonfiction prompt {i} that should be filtered out.",
                "prompt_id": f"nf_{i}",
                "tag": bad_tag,
                "chosen": {"response": _make_prose(150, seed_word=_alpha_tag(500 + i * 2)), "model": "model_x"},
                "rejected": {"response": _make_prose(145, seed_word=_alpha_tag(501 + i * 2)), "model": "model_y"},
            }
        )
    # 50 fiction rows heavily skewed: model_a wins 35/50 vs model_b (pi=0.70 before balancing).
    for i in range(50):
        c_model, r_model = ("model_a", "model_b") if i < 35 else ("model_b", "model_a")
        wpb_rows.append(
            {
                "prompt": f"Fiction harbor prompt {i} with unique clue {i * 19}.",
                "prompt_id": f"fic_{i:03d}",
                "tag": "科幻故事",
                "chosen": {"response": _make_prose(150, seed_word=_alpha_tag(i * 2)), "model": c_model},
                "rejected": {"response": _make_prose(145, seed_word=_alpha_tag(i * 2 + 1)), "model": r_model},
            }
        )
    wpb_path = tmp_path / "wpb_filter_balance.json"
    wpb_path.write_text(json.dumps(wpb_rows), encoding="utf-8")

    splits, stats = load_wpb_pairs(
        [wpb_path],
        heldout_ngrams=set(),
        seed=42,
        train_prob=1.0,
        val_prob=0.0,
    )
    assert stats["drops"]["nonfiction_wpb_tag"] == 2
    assert stats["drops"]["generator_balance"] > 0
    tr = splits["train"]
    assert len(tr) >= 20
    for model in ("model_a", "model_b"):
        wins = sum(1 for p in tr if p.chosen_tags.get("model") == model)
        tot = sum(
            1
            for p in tr
            if p.chosen_tags.get("model") == model or p.rejected_tags.get("model") == model
        )
        if tot >= 20:
            assert 0.40 <= wins / tot <= 0.60


def test_classify_genre_ten_distinct_genres():
    expected = {
        "mystery",
        "historical",
        "comedy",
        "drama",
        "romance",
        "thriller",
        "literary",
        "horror",
        "fantasy",
        "scifi",
    }
    assert set(GENRES) == expected

    samples = {
        "mystery": "The detective checked the forensic clue and questioned the witness about her alibi.",
        "historical": "The Victorian regiment marched past the cobblestone parish toward the duchess manor.",
        "comedy": "The awkward sitcom prank ended in a hilarious blunder and deadpan banter.",
        "drama": "After the hospital clinic visit, the estranged sibling argued over the mortgage and grief.",
        "romance": "Their wedding embrace and passionate kiss sealed the beloved soulmate promise.",
        "thriller": "The undercover operative avoided the sniper ambush during the hostage ransom heist.",
        "literary": "Rain settled softly over the quiet orchard while she folded her wool coat by the window.",
        "horror": "A pale ghost haunted the damp crypt beside the decaying corpse and eldritch skull.",
        "fantasy": "The wizard cast a glowing spell while the dragon circled the enchanted castle throne.",
        "scifi": "The starship exited warp near the orbital colony where an android repaired the airlock.",
    }
    for genre, text in samples.items():
        assert classify_genre(text) == genre

    # Short substrings inside everyday words ("ai" in "said"/"rain", "elf" in "myself") must not hijack genre.
    everyday = "She said the rain fell again as I reminded myself to wait beside the train shelf."
    assert classify_genre(everyday) == "literary"

    # WPB Chinese tags and English aliases map cleanly to all 10 genres.
    assert classify_genre("plain text", raw_tag="悬疑-推理故事") == "mystery"
    assert classify_genre("plain text", raw_tag="犯罪") == "thriller"
    assert classify_genre("plain text", raw_tag="sci-fi") == "scifi"
    assert classify_genre("plain text", raw_tag="drama") == "drama"


def test_cap_genre_share_caps_scifi_and_preserves_length_symmetry():
    rng = random.Random(123)
    pairs: list[DeconfoundedPair] = []
    # Build an 80%-scifi synthetic pool (160 scifi + 40 across 4 other genres = 200 total).
    other_genres = ("mystery", "historical", "comedy", "drama")
    for i in range(200):
        is_scifi = i < 160
        genre = "scifi" if is_scifi else other_genres[i % len(other_genres)]
        base = rng.randint(200, 400)
        delta = rng.randint(10, 120)
        # Alternate sign so we have mirror pairs across delta_len.
        wc, wr = (base + delta, base) if i % 2 == 0 else (base, base + delta)
        p = _make_pair(
            f"gp_{i:03d}",
            f"gg_{i:03d}",
            wc,
            wr,
            genre=genre,
            seed_word=f"gs{i}",
        )
        # Mark 4 scifi pairs as Pillar 1 so we verify LitBench is dropped first.
        if is_scifi and i < 4:
            p.pillar = "pillar1_multimodel"
            p.subsource = "wpb_multi_model"
            p.chosen_source = "wpb_multi_model"
            p.rejected_source = "wpb_multi_model"
        pairs.append(p)

    capped, dropped = cap_genre_share(pairs, max_genre_frac=0.22, seed=42)
    assert dropped > 0
    # All 4 Pillar 1 scifi pairs must be preserved ahead of LitBench scifi pairs.
    kept_p1_scifi = [p for p in capped if p.genre == "scifi" and p.pillar == "pillar1_multimodel"]
    assert len(kept_p1_scifi) == 4

    # Check scifi share after cap and after symmetric delta_len pruning.
    scifi_share_capped = sum(1 for p in capped if p.genre == "scifi") / len(capped)
    assert scifi_share_capped <= 0.25

    pruned = symmetric_delta_len_prune(capped, n_bins=100, seed=42)
    assert len(pruned) > 0
    n_longer = sum(1 for p in pruned if p.chosen_words > p.rejected_words)
    n_shorter = sum(1 for p in pruned if p.chosen_words < p.rejected_words)
    assert n_longer == n_shorter
    assert abs((n_longer / len(pruned)) - 0.5) < 1e-9

    # Genre distribution reports all 10 genres with counts and shares.
    gd = _genre_distribution([p.to_dict() for p in capped])
    assert set(gd.keys()) == set(GENRES)
    assert gd["scifi"]["share"] <= 0.25


def test_extra_multimodel_ingests_same_model_siblings_and_reports_frac(tmp_path: Path):
    jsonl_path = tmp_path / "extra_same_and_cross.jsonl"
    lines = []
    # 12 cross-model pairs + 8 same-model sibling pairs = 20 total (same_model_frac == 0.40).
    for i in range(20):
        if i < 12:
            c_model, r_model = ("model_a", "model_b") if i % 2 == 0 else ("model_b", "model_a")
        else:
            c_model, r_model = "model_a", "model_a"
        lines.append(
            json.dumps(
                {
                    "prompt": f"Unique sibling prompt {i} in a quiet courtroom.",
                    "prompt_id": f"sib_{i:03d}",
                    "chosen": _make_prose(150, seed_word=f"sibc{i}"),
                    "rejected": _make_prose(145, seed_word=f"sibr{i}"),
                    "chosen_source": "extra_multi_model",
                    "rejected_source": "extra_multi_model",
                    "chosen_model": c_model,
                    "rejected_model": r_model,
                    "genre": "drama",
                }
            )
        )
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    splits, stats = load_extra_multimodel_pairs(
        jsonl_path, heldout_ngrams=set(), seed=42, train_prob=1.0, val_prob=0.0
    )
    tr = splits["train"]
    assert len(tr) == 20
    assert stats["same_model_count"] == 8
    assert abs(stats["same_model_frac"] - 0.40) < 1e-6

    sm = _same_model_stats([p.to_dict() for p in tr])
    assert sm["same_model_count"] == 8
    assert abs(sm["same_model_frac"] - 0.40) < 1e-6


def test_cws_styling_axes_explicit_preserve_fallbacks_and_manifest(tmp_path: Path):
    # Deterministic dialogue_weight thresholds
    assert classify_dialogue_weight(0.05, 0.10) == "narration_heavy"
    assert classify_dialogue_weight(0.15, 0.45) == "balanced"
    assert classify_dialogue_weight(0.50, 0.60) == "dialogue_heavy"

    # Deterministic prose_density heuristic
    spare = "He sat down. She opened the door. They walked outside. The bus arrived late. It stopped."
    textured = (
        "A damp metallic scent of copper and burnt cinnamon drifted heavily across the shadowy timber room, "
        "while flickering amber light gleamed softly along rough velvet curtains and endlessly creaking floorboards."
    )
    assert classify_prose_density(spare) == "spare_lean"
    assert classify_prose_density(textured) == "textured_sensory"

    # Deterministic pacing/tone heuristics + unspecified fallback
    assert classify_pacing("She sprinted down the stairs and slammed the door in urgent escape.") == "brisk_propulsive"
    assert classify_tone("Dread gathered in the cold darkness as footsteps crept closer.") == "tense_dread"
    assert classify_pacing("A table stood near a wall.") == "unspecified"
    assert classify_tone("A table stood near a wall.") == "unspecified"

    # Explicit CWS axes from extra_multimodel_jsonl preserved in cws_axes, chosen_tags, rejected_tags
    extra_path = tmp_path / "extra_cws.jsonl"
    extra_row = {
        "prompt": "Write an understated harbor exchange at dusk.",
        "prompt_id": "cws_ex_01",
        "chosen": _make_prose(140, seed_word="harborc"),
        "rejected": _make_prose(135, seed_word="harborr"),
        "chosen_source": "extra_multi_model",
        "rejected_source": "extra_multi_model",
        "chosen_model": "m1",
        "rejected_model": "m2",
        "pacing": "slow_burn_atmospheric",
        "tone": "melancholic_restrained",
        "dialogue_weight": "balanced",
        "prose_density": "textured_sensory",
    }
    extra_path.write_text(json.dumps(extra_row) + "\n", encoding="utf-8")
    ex_splits, _ = load_extra_multimodel_pairs(
        extra_path, heldout_ngrams=set(), seed=42, train_prob=1.0, val_prob=0.0
    )
    assert len(ex_splits["train"]) == 1
    p = ex_splits["train"][0]
    expected_axes = {
        "pacing": "slow_burn_atmospheric",
        "tone": "melancholic_restrained",
        "dialogue_weight": "balanced",
        "prose_density": "textured_sensory",
    }
    assert p.cws_axes == expected_axes
    for axis, val in expected_axes.items():
        assert p.chosen_tags[axis] == val
        assert p.rejected_tags[axis] == val

    # Full manifest & README logging of cws_styling_axes
    cache_dir = tmp_path / "cache"
    (cache_dir / "wpb").mkdir(parents=True)
    (cache_dir / "litbench_train" / "data").mkdir(parents=True)
    (cache_dir / "wpb" / "WP_bench_english-1.json").write_text("[]", encoding="utf-8")
    (cache_dir / "wpb" / "WP_bench_english-2.json").write_text("[]", encoding="utf-8")
    (cache_dir / "LAMP-train-val-test.json").write_text("[]", encoding="utf-8")
    pq.write_table(
        pa.table(
            {
                "prompt": [f"[WP] Harbor scene {i}." for i in range(6)],
                "chosen_story": [_make_prose(140, seed_word=_alpha_tag(i * 2), dialogue=(i % 2 == 0)) for i in range(6)],
                "rejected_story": [_make_prose(135, seed_word=_alpha_tag(i * 2 + 1), dialogue=(i % 2 == 0)) for i in range(6)],
            }
        ),
        cache_dir / "litbench_train" / "data" / "train-00000-of-00001.parquet",
    )
    out_dir = tmp_path / "out_cws"
    manifest = build_deconfounded_dataset(
        cache_dir=cache_dir,
        output_dir=out_dir,
        extra_multimodel_jsonl=extra_path,
        heldout_prompt_paths=(),
        seed=42,
        enforce_gates=False,
    )
    assert "cws_styling_axes" in manifest
    for axis in CWS_AXES:
        assert axis in manifest["cws_styling_axes"]["total"]
        assert sum(v["count"] for v in manifest["cws_styling_axes"]["total"][axis].values()) >= 1
    assert "## CWS Styling Axes" in (out_dir / "README.md").read_text(encoding="utf-8")
