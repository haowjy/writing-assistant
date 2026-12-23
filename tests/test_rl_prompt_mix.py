"""Unit tests for the Balanced OOD-Transfer RL Prompt Mix builder (`build_rl_mix.py`)."""

from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from writing_assistant.evals.prompts_v2.build_rl_mix import (
    GateViolationError,
    HeldoutIndex,
    _build_cowrite_turn_pool,
    build_rl_mix,
    check_no_duplicates,
    check_no_elias_11,
    check_no_heldout_leakage,
    check_no_taxonomy_tags,
    check_no_word_limits,
    classify_genre,
    clean_cascade_prompt,
    run_all_gates,
    sample_stratified_batch,
)


def _row(prompt: str, prompt_id: str = "p1", task_type: str = "fresh_draft") -> dict:
    return {"prompt_id": prompt_id, "task_type": task_type, "prompt": prompt}


# ---------------------------------------------------------------------------
# Gate 1: Zero explicit writer word limits
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_prompt",
    [
        "Write a scene of 600 to 900 words about a train station.",
        "Write a standalone scene (at least 800 words) set in a harbor.",
        "Keep the draft about 1,350 words and stay in close third person.",
        "Finish the chapter under 500 words.",
        "Write a maximum of 300 words for this opening.",
        "Draft a minimum of 200 words focusing on subtext.",
        "Aim for 400-600 words in first person.",
    ],
)
def test_gate_word_limits_rejects_explicit_counts(bad_prompt: str) -> None:
    res = check_no_word_limits([_row(bad_prompt)])
    assert not res["passed"]
    assert res["violation_count"] == 1


def test_gate_word_limits_accepts_natural_task_shapes() -> None:
    res = check_no_word_limits(
        [
            _row("Write a single grounded scene about two siblings arguing over a deed."),
            _row("Write the opening of a chapter in first person, past tense."),
        ]
    )
    assert res["passed"]
    assert res["violation_count"] == 0


# ---------------------------------------------------------------------------
# Gate 2: Zero Elias-11 prompt contamination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "token",
    [
        "lighthouse",
        "Mara",
        "Elias",
        "Elara",
        "keeper",
        "baker",
        "mayor",
        "clockmaker",
        "fisherman",
        "librarian",
        "conductor",
    ],
)
def test_gate_elias_11_rejects_every_token(token: str) -> None:
    res = check_no_elias_11([_row(f"A quiet {token} opens the shutters before dawn.")])
    assert not res["passed"]
    assert res["violation_count"] == 1


def test_gate_elias_11_passes_clean_text() -> None:
    res = check_no_elias_11([_row("A retired surveyor maps the salt marsh before the storm.")])
    assert res["passed"]


# ---------------------------------------------------------------------------
# Gate 3: Zero held-out leakage (8-gram overlap >= 0.25)
# ---------------------------------------------------------------------------


def test_gate_heldout_leakage_catches_overlap_and_passes_disjoint() -> None:
    heldout_text = (
        "A man returns the key to his late neighbour's allotment and finds the committee "
        "has already given the plot to a teenager who has no idea what the plants are."
    )
    idx = HeldoutIndex.from_texts([("heldout:prose:v2_literary_01", heldout_text)], n=8)

    leaked = _row(
        "Premise: A man returns the key to his late neighbour's allotment and finds the committee "
        "has already given the plot to a teenager who has no idea what the plants are.",
        prompt_id="leaked_1",
    )
    clean = _row(
        "A retired customs clerk discovers an unmarked crate of brass astrolabes in a flooded basement.",
        prompt_id="clean_1",
    )

    bad_res = check_no_heldout_leakage([leaked, clean], idx, threshold=0.25)
    assert not bad_res["passed"]
    assert bad_res["violation_count"] == 1
    assert bad_res["sample_violations"][0]["prompt_id"] == "leaked_1"

    assert not check_no_heldout_leakage([{**clean, "files": {"a": heldout_text}}], idx)["passed"]
    good_res = check_no_heldout_leakage([clean], idx, threshold=0.25)
    assert good_res["passed"]
    assert good_res["violation_count"] == 0


# ---------------------------------------------------------------------------
# Gate 4: Zero raw taxonomy tag leaks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["Blend polti: Revolt into the scene.", "Use motif: flooded stair.", "Avoid trope: chosen one.", "Revolt (polti); city bells (motif)."])
def test_gate_taxonomy_tags_rejects_raw_tags(bad: str) -> None:
    res = check_no_taxonomy_tags([_row(bad)])
    assert not res["passed"]


def test_clean_cascade_prompt_strips_word_limits_and_taxonomy() -> None:
    dirty = (
        "Write a standalone scene (at least 800 words) blending Revolt (polti); "
        "polti: Ambition; motif: broken seal; trope: reluctant heir. "
        "Roughly 600 to 900 words, and keep the dialogue sharp—the revised draft must be at least 377 words."
    )
    cleaned = clean_cascade_prompt(dirty)
    assert check_no_word_limits([_row(cleaned)])["passed"], cleaned
    assert check_no_taxonomy_tags([_row(cleaned)])["passed"], cleaned


# ---------------------------------------------------------------------------
# Gate 5: Zero duplicate prompts & strict failure
# ---------------------------------------------------------------------------


def test_gate_duplicates_and_strict_raise() -> None:
    rows = [
        _row("A courier waits by the ferry dock in the rain.", "p1"),
        _row("  a courier   waits by the ferry dock in the rain. ", "p2"),
    ]
    res = check_no_duplicates(rows)
    assert not res["passed"]
    assert res["violation_count"] == 1

    empty_idx = HeldoutIndex.from_texts([])
    with pytest.raises(GateViolationError):
        run_all_gates(rows, empty_idx, strict=True)


# ---------------------------------------------------------------------------
# Stratified batch sampler
# ---------------------------------------------------------------------------


def test_sample_stratified_batch_hits_40_25_20_15_and_is_deterministic() -> None:
    rows = (
        [_row(f"fresh {i}", f"f{i}", "fresh_draft") for i in range(80)]
        + [_row(f"cont {i}", f"c{i}", "continue_scene") for i in range(50)]
        + [_row(f"edit {i}", f"e{i}", "edit_draft") for i in range(40)]
        + [_row(f"cowrite {i}", f"w{i}", "cowrite_turn") for i in range(30)]
    )
    b1 = sample_stratified_batch(rows, 20, random.Random(7))
    b2 = sample_stratified_batch(rows, 20, random.Random(7))
    assert [r["prompt_id"] for r in b1] == [r["prompt_id"] for r in b2]
    assert len({r["prompt_id"] for r in b1}) == 20
    assert Counter(r["task_type"] for r in b1) == {
        "fresh_draft": 8,
        "continue_scene": 5,
        "edit_draft": 4,
        "cowrite_turn": 3,
    }


# ---------------------------------------------------------------------------
# End-to-end deterministic build & template variety on synthetic fixture
# ---------------------------------------------------------------------------


def test_build_rl_mix_end_to_end_deterministic_and_template_variety(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    (cache_dir / "litbench_train" / "data").mkdir(parents=True)
    (cache_dir / "wpb").mkdir(parents=True)
    cascade_dir = tmp_path / "cascade"
    cascade_dir.mkdir(parents=True)

    # Synthetic LitBench train parquet
    lb_prompts = [
        f"[WP] On station {i}, an archivist discovers a shipping manifest signed twenty years before the hull was welded."
        for i in range(30)
    ]
    lb_stories = [
        (
            f"Paragraph one of story {i} opens on the cold jetty where I checked the rope knots twice before dawn. "
            + " ".join(f"detail{i}_{j}" for j in range(170))
            + ".\n\n"
            + "Paragraph two continues the patrol through the fog. "
            + " ".join(f"more{i}_{j}" for j in range(120))
            + "."
        )
        for i in range(30)
    ]
    table = pa.table(
        {
            "prompt": lb_prompts,
            "chosen_story": lb_stories,
            "chosen_upvotes": [50] * 30,
        }
    )
    pq.write_table(table, cache_dir / "litbench_train" / "data" / "train-00000-of-00001.parquet")

    # Synthetic WPB
    wpb = [
        {
            "prompt_id": f"wpb_{i}",
            "tag": "科幻故事",
            "prompt": f"Write a grounded orbital salvage story about mechanic {i} repairing an old transponder.",
        }
        for i in range(6)
    ]
    (cache_dir / "wpb" / "WP_bench_english-1.json").write_text(json.dumps(wpb), encoding="utf-8")

    # Synthetic LAMP train (with a distinct sentinel in postedit that must NEVER appear in prompts)
    lamp = [
        {
            "id": f"lamp_{i}",
            "data-split": "train",
            "type": "Literary Fiction",
            "instruction": f"Describe a tense family dinner #{i} where nobody mentions the sold orchard.",
            "preedit": f"Original rough draft {i}: Silas sat by the window watching the crimson flames flicker.",
            "postedit": f"GOLD_POSTEDIT_SENTINEL_{i} must never appear in any writer prompt.",
            "fine_grained_edits": [{"categorization": "Unnecessary Exposition"}],
        }
        for i in range(20)
    ]
    (cache_dir / "LAMP-train-val-test.json").write_text(json.dumps(lamp), encoding="utf-8")

    # Synthetic train_pairs.jsonl
    tp_path = tmp_path / "train_pairs.jsonl"
    tp_rows = [
        {
            "pair_id": f"tp_{i}",
            "kind": "prose",
            "chosen": (
                f"He paused at the iron gate of yard {i} and checked his pocket watch. "
                + " ".join(f"word{i}_{j}" for j in range(180))
                + ".\n\n"
                + " ".join(f"tail{i}_{j}" for j in range(90))
                + "."
            ),
        }
        for i in range(12)
    ]
    tp_path.write_text("\n".join(json.dumps(r) for r in tp_rows) + "\n", encoding="utf-8")

    # Synthetic fireworks-cascade (including dirty word limits & taxonomy tags to verify cleaning)
    (cascade_dir / "cascade_roleplay.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": f"rp_{i}",
                    "kind": "roleplay",
                    "world": f"w_{i}",
                    "prompt": f'I lean against the stone rail #{i} and fold my ledger shut. "You are late."',
                }
            )
            for i in range(4)
        )
        + "\n",
        encoding="utf-8",
    )
    (cascade_dir / "cascade_advance_scene.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "task_id": f"adv_{i}",
                    "kind": "advance_scene",
                    "world": f"w_{i}",
                    "prompt": f"Continue chapter {i} (at least 800 words) using polti: Rivalry after the ferry docks.",
                }
            )
            for i in range(10)
        )
        + "\n",
        encoding="utf-8",
    )

    with closing(sqlite3.connect(tmp_path / "w_0.db")) as db:
        db.execute("CREATE TABLE canon (text TEXT)")
        db.execute("INSERT INTO canon VALUES ('Voss was here.')")
        db.commit()

    for i in range(1, 6):
        (tmp_path / f"heldout{i}.jsonl").touch()
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    rows1, manifest1 = build_rl_mix(
        target_total=40,
        seed=42,
        output_dir=out1,
        cache_dir=cache_dir,
        train_pairs_path=tp_path,
        cascade_dir=cascade_dir,
        worlds_dir=tmp_path,
        heldout_prose=tmp_path / "heldout1.jsonl",
        heldout_cowriter=tmp_path / "heldout2.jsonl",
        heldout_longform=tmp_path / "heldout3.jsonl",
        heldout_pairs=(tmp_path / "heldout4.jsonl", tmp_path / "heldout5.jsonl"),
    )
    rows2, manifest2 = build_rl_mix(
        target_total=40,
        seed=42,
        output_dir=out2,
        cache_dir=cache_dir,
        train_pairs_path=tp_path,
        cascade_dir=cascade_dir,
        worlds_dir=tmp_path,
        heldout_prose=tmp_path / "heldout1.jsonl",
        heldout_cowriter=tmp_path / "heldout2.jsonl",
        heldout_longform=tmp_path / "heldout3.jsonl",
        heldout_pairs=(tmp_path / "heldout4.jsonl", tmp_path / "heldout5.jsonl"),
    )

    assert len(rows1) == 40
    assert manifest1["gates"]["all_passed"] is True
    assert (out1 / "rl_mix_v1.jsonl").read_text(encoding="utf-8") == (out2 / "rl_mix_v1.jsonl").read_text(encoding="utf-8")
    assert manifest1 == manifest2
    assert manifest1["cowrite_world_scrub"]["dropped_world_db"] >= 1
    assert manifest1["cowrite_world_scrub"]["kept"] == 6
    assert (out1 / "README.md").is_file()

    # Exact 40/25/20/15 task mix
    assert Counter(r["task_type"] for r in rows1) == {
        "fresh_draft": 16,
        "continue_scene": 10,
        "edit_draft": 8,
        "cowrite_turn": 6,
    }

    # >= 3 distinct surface templates per task type
    for task_type, templates in manifest1["templates_per_task"].items():
        assert len(templates) >= 3, (task_type, templates)

    # Gold postedit NEVER leaks into edit_draft prompts
    cws_axes = ("pacing", "tone", "dialogue_weight", "prose_density")
    for r in rows1:
        assert "GOLD_POSTEDIT_SENTINEL" not in r["prompt"]
        if r["task_type"] == "edit_draft":
            assert "Silas sat by the window watching the crimson flames flicker." in r["prompt"]
        assert isinstance(r["has_workspace_files"], bool)
        assert isinstance(r["requires_workspace"], bool)
        for axis in cws_axes:
            assert r.get(axis), (r["prompt_id"], axis)

    # CWS styling axes are logged in manifest.json and README.md
    assert set(manifest1["cws_styling_axes"].keys()) == set(cws_axes)
    for axis in cws_axes:
        assert sum(v["count"] for v in manifest1["cws_styling_axes"][axis].values()) == len(rows1)
    assert "## CWS Styling Axes" in (out1 / "README.md").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# Workspace flags, files preservation, and notes-only filtering
# ---------------------------------------------------------------------------


def test_cowrite_scrubs_prompts_story_files_and_world_databases(tmp_path: Path) -> None:
    for world, text in [("cast", "Ysolde"), ("phrase", "A TESTAMENT  to"), ("clean", "ash and ember")]:
        with closing(sqlite3.connect(tmp_path / f"{world}.db")) as db:
            db.execute("CREATE TABLE notes (path TEXT, text TEXT)")
            db.execute("INSERT INTO notes VALUES ('research/article.md', 'The crimson tapestry.')")
            db.execute("CREATE TABLE canon (id INTEGER, detail TEXT)")
            db.execute("INSERT INTO canon VALUES (1, ?)", (text,))
            db.commit()

    candidates = [
        ("prompt_name", "Cassian", {}),
        ("prompt_phrase", "UNSPOKEN", {}),
        ("file_name", "", {"manuscript/01.md": "Maya spoke."}),
        ("file_phrase", "", {"notes.md": "Lights flickered."}),
        ("file_elias", "", {"kb/home.md": "The lighthouse."}),
        ("cast", "", {}),
        ("phrase", "", {}),
        ("clean", "Emberly", {"research/web.md": "Mara in crimson.", "kb/home.md": "An ember."}),
    ]
    rows = [
        {
            "source_id": world,
            "source_file": "cascade.jsonl",
            "kind": "advance_scene",
            "world": world,
            "prompt": f"Write the next scene after the train arrives at station {i}. {extra}",
            "files": files,
        }
        for i, (world, extra, files) in enumerate(candidates)
    ]
    idx = HeldoutIndex.from_texts([])
    pool, stats = _build_cowrite_turn_pool(rows, 10, idx, random.Random(0), worlds_dir=tmp_path)
    assert [r["source_id"] for r in pool] == ["clean"]
    assert stats == {"target": 10, "dropped_prompt": 2, "dropped_files": 3, "dropped_world_db": 2, "kept": 1}
    assert not (tmp_path / "file_name.db").exists()
    dirty = [{**pool[0], "metadata": {"world": "cast"}}]
    with pytest.raises(GateViolationError, match="no_cowrite_slop"):
        run_all_gates(dirty, idx, worlds_dir=tmp_path)


def test_cowrite_turn_filters_notes_only_and_orphan_file_refs() -> None:
    empty_idx = HeldoutIndex.from_texts([])
    cascade_rows = [
        {
            "source_file": "cascade_advance_scene.jsonl",
            "source_id": "notes_only_1",
            "kind": "advance_scene",
            "world": "w1",
            "prompt": (
                "I want the chain written down as rules, not atmosphere. Make it a new note "
                "next to the relay map and link it from the station note and the map."
            ),
            "files": {"20-places/23-the-relay-map.md": "# Relay map"},
        },
        {
            "source_file": "cascade_build_world.jsonl",
            "source_id": "build_world_1",
            "kind": "build_world",
            "world": "w2",
            "prompt": "Draft a short guide to how the harbor tollbooth operates on market days.",
            "files": {"kb/harbor.md": "# Harbor"},
        },
        {
            "source_file": "cascade_advance_scene.jsonl",
            "source_id": "orphan_1",
            "kind": "advance_scene",
            "world": "w3",
            "prompt": "Continue the scene in `manuscript/01-scene.md` using the stakes from `kb/brief.md`.",
            "files": None,
        },
        {
            "source_file": "cascade_advance_scene.jsonl",
            "source_id": "mounted_1",
            "kind": "advance_scene",
            "world": "w4",
            "prompt": "Continue the scene in `manuscript/01-scene.md` using the stakes from `kb/brief.md`.",
            "files": {"manuscript/01-scene.md": "Rain hit the slate.", "kb/brief.md": "# Brief"},
        },
        {
            "source_file": "cascade_roleplay.jsonl",
            "source_id": "rp_1",
            "kind": "roleplay",
            "world": "w5",
            "prompt": 'I lean against the iron rail and fold my ledger shut. "You are late."',
            "files": None,
        },
    ]

    out, _ = _build_cowrite_turn_pool(cascade_rows, 10, empty_idx, random.Random(0), worlds_dir=None)
    by_id = {r["source_id"]: r for r in out}
    assert set(by_id.keys()) == {"mounted_1", "rp_1"}

    assert by_id["mounted_1"]["has_workspace_files"] is True
    assert by_id["mounted_1"]["requires_workspace"] is True
    assert by_id["mounted_1"]["files"] == {"manuscript/01-scene.md": "Rain hit the slate.", "kb/brief.md": "# Brief"}

    assert by_id["rp_1"]["has_workspace_files"] is False
    assert by_id["rp_1"]["requires_workspace"] is False
    assert "files" not in by_id["rp_1"]


# ---------------------------------------------------------------------------
# Genre classifier defaults to general and recognizes expanded cues
# ---------------------------------------------------------------------------


def test_classify_genre_defaults_to_general_and_matches_expanded_cues() -> None:
    assert classify_genre("A person sits on a bench eating a pear and watching traffic go by.") == "general"
    assert classify_genre("Her ex-husband returns to the wedding venue with a new bride.") == "romance"
    assert classify_genre("In the winter of 1924, a speakeasy pianist hides a revolver.") == "historical"
    assert classify_genre("An undercover mole leaves a dead drop at the safehouse.") == "thriller"
    assert classify_genre("Two estranged siblings meet after their mother's funeral to divide the orchard.") == "literary"


def test_cascade_uses_task_tags_and_split_before_wrapping(tmp_path: Path) -> None:
    from writing_assistant.evals.prompts_v2.build_rl_mix import _load_cascade_rows
    prompt = "Before we write day two, I want the notes to stop guessing."
    rows = [
        dict(task_id="notes", prompt=prompt, task=json.dumps({"payload": {"tags": ["notes"]}})),
        dict(task_id="heldout", split="val", prompt=prompt),
        dict(task_id="craft", prompt="Build a sharper craft section in `research/story-opening-notes.md`."),
        dict(task_id="distill", kind="repair_story", prompt=prompt, task={"payload": {"tags": ["distill"]}}),
        dict(task_id="draft", split="train", prompt="Continue the story from where the ferry docks."),
    ]
    for name in ("cascade_repair_story", "specialist_prose_v3_train"):
        (tmp_path / f"{name}.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    pool, _ = _build_cowrite_turn_pool(
        _load_cascade_rows(tmp_path), 10, HeldoutIndex.from_texts([]), random.Random(0), worlds_dir=tmp_path
    )
    assert [r["source_id"] for r in pool] == ["draft"]
