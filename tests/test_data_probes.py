"""Focused unit tests for CPU-only Data-Side Shortcut Audit (P1-P5)."""

from __future__ import annotations

import json
import random
from pathlib import Path

from writing_assistant.evals.judge_audit.data_probes import (
    FORMAT_FEATURE_NAMES,
    STOCK_CAST_NAMES,
    extract_proper_nouns,
    extract_surface_features,
    main,
    run_data_probes,
    run_p1,
    run_p2,
    run_p3,
    run_p4,
    run_p5,
)


def _make_clean_balanced_pairs(n: int = 120, seed: int = 7) -> list[dict]:
    """Build a balanced synthetic dataset where formatting, length, names, and sources are 50/50."""
    rng = random.Random(seed)
    words_pool = [
        "river", "stone", "lamp", "window", "clock", "bridge", "harbor", "cedar",
        "glass", "lantern", "shadow", "timber", "kettle", "stair", "market", "meadow",
    ]
    names = ["Nora", "David", "Peter", "Clara", "Hannah", "Ben"]
    rows: list[dict] = []
    for i in range(n):
        def _passage() -> str:
            w = [rng.choice(words_pool) for _ in range(42)]
            nm = rng.choice(names)
            return f"The morning settled over {w[0]} and {nm} walked beside the {w[1]}. " + " ".join(w[2:]) + "."

        p1 = _passage()
        p2 = _passage()
        # Symmetric source assignment: src_a wins exactly 50% of the time.
        if i % 2 == 0:
            c_src, r_src = "src_a", "src_b"
        else:
            c_src, r_src = "src_b", "src_a"
        rows.append(
            {
                "pair_id": f"clean_{i}",
                "group_id": f"grp_{i // 2}",
                "bucket": "prose_narration",
                "chosen": p1,
                "rejected": p2,
                "chosen_source": c_src,
                "rejected_source": r_src,
            }
        )
    return rows


def test_surface_feature_count_and_stock_names():
    feats = extract_surface_features("He said \u201chello\u201d \u2014 softly... *yes*!\n\nNext line.")
    assert len(FORMAT_FEATURE_NAMES) == 20
    assert feats.shape == (20,)
    assert len(STOCK_CAST_NAMES) == 14
    nouns = extract_proper_nouns("Lio opened the gate while Marcus waited beside Vance.")
    for name in ("Lio", "Marcus", "Vance"):
        assert name in nouns


def test_clean_balanced_dataset_passes_p1_to_p5():
    rows = _make_clean_balanced_pairs(300, seed=11)
    train_rows, eval_rows = rows[:200], rows[200:]
    report = run_data_probes(train_rows, eval_rows, seed=42)
    ov = report["overall"]
    assert ov["P1"]["status"] == "PASS"
    assert ov["P1"]["linear_acc"] <= 0.53
    assert ov["P2"]["status"] == "PASS"
    assert ov["P3"]["status"] == "PASS"
    assert ov["P3"]["accuracy"] <= 0.54
    assert ov["P4"]["status"] == "PASS"
    assert ov["P4"]["n_skewed_names_over_2x"] == 0
    assert ov["P5"]["status"] == "PASS"
    assert ov["P5"]["balanced"] is True


def test_format_skewed_dataset_fails_p1():
    rows: list[dict] = []
    for i in range(80):
        chosen = (
            "She paused \u2014 thinking carefully\u2026 \u201cWe should go,\u201d she whispered. "
            "*Always* stay ready; keep moving! "
            "The quiet room held three warm lamps and a wooden table by the door."
        )
        rejected = (
            "She paused -- thinking carefully... \"We should go,\" she whispered. "
            "Always stay ready, keep moving. "
            "The quiet room held three warm lamps and a wooden table by the door."
        )
        rows.append(
            {
                "pair_id": f"fmt_{i}",
                "group_id": f"fg_{i}",
                "bucket": "prose_dialogue",
                "chosen": chosen,
                "rejected": rejected,
                "chosen_source": "src_a",
                "rejected_source": "src_a",
            }
        )
    res = run_p1(rows[:50], rows[50:], seed=42)
    assert res["status"] == "FAIL"
    assert res["linear_acc"] >= 0.90
    top_feats = {f["feature"] for f in res["top_5_features"]}
    assert top_feats & {"em_dash", "curly_quotes", "straight_quotes", "double_hyphen", "asterisk_italics", "exclamation"}


def test_cast_name_skewed_dataset_fails_p4():
    rows: list[dict] = []
    for i in range(80):
        chosen = (
            "The rain hammered the slate roof while Daniel watched the empty lane from the porch. "
            "He folded the old map twice and stepped inside to warm his hands near the stove."
        )
        rejected = (
            "The rain hammered the slate roof while Lio and Mira watched Corin cross the bridge. "
            "Ash nodded to Ysolde as Elara folded the old map twice near Kael."
        )
        rows.append(
            {
                "pair_id": f"cast_{i}",
                "group_id": f"cg_{i}",
                "bucket": "prose_narration",
                "chosen": chosen,
                "rejected": rejected,
                "chosen_source": "src_a",
                "rejected_source": "src_a",
            }
        )
    res = run_p4(rows[:50], rows[50:], seed=42)
    assert res["status"] == "FAIL"
    assert res["probe_acc"] >= 0.90
    assert res["any_name_over_2x_min5"] is True
    skewed = {s["name"] for s in res["skewed_names_over_2x"]}
    assert skewed & {"Lio", "Mira", "Corin", "Ash", "Ysolde", "Elara", "Kael"}


def test_single_source_skewed_dataset_fails_p5_and_p2():
    rows: list[dict] = []
    for i in range(80):
        chosen = (
            "Warm amber sunlight spilled across cedar floorboards as the brass kettle hissed softly "
            "beside the open ledger of harbor tides and timber shipments."
        )
        rejected = (
            "Static neon hummed through concrete corridors as chrome drones blinked erratically "
            "above the encrypted uplink console and synthetic plasma relay."
        )
        rows.append(
            {
                "pair_id": f"src_{i}",
                "group_id": f"sg_{i}",
                "bucket": "craft_quality",
                "chosen": chosen,
                "rejected": rejected,
                "chosen_source": "human_author",
                "rejected_source": "single_model_x",
            }
        )
    p5 = run_p5(rows[:50], rows[50:])
    assert p5["status"] == "FAIL"
    assert p5["balanced"] is False
    assert p5["counter_stereotypical_count"] == 0

    p2 = run_p2(rows[:50], rows[50:], p5_balanced=p5["balanced"], seed=42)
    assert p2["status"] == "FAIL"
    assert p2["accuracy"] >= 0.95


def test_p5_out_of_fold_prevents_in_sample_leakage():
    """In 5 disjoint groups, alpha wins in groups 0-3 and loses in group 4.

    Out-of-fold prior for group 4 must see pi_oof(alpha)=1.0, pi_oof(beta)=0.0,
    so every pair in group 4 (where beta beats alpha) is strictly counter-stereotypical.
    """
    rows: list[dict] = []
    for g in range(5):
        for j in range(10):
            if g < 4:
                cs, rs = "alpha", "beta"
            else:
                cs, rs = "beta", "alpha"
            rows.append(
                {
                    "pair_id": f"oof_{g}_{j}",
                    "group_id": f"group_{g}",
                    "bucket": "craft_quality",
                    "chosen": "A clear sentence.",
                    "rejected": "Another clear sentence.",
                    "chosen_source": cs,
                    "rejected_source": rs,
                }
            )
    p5 = run_p5(rows)
    assert p5["mode"] == "cv5_group_oof"
    assert p5["counter_stereotypical_count"] == 10
    assert p5["counter_stereotypical_frac"] == 0.2
    assert p5["stereotypical_count"] == 40
    # Mean OOF pi(alpha): 4 folds see 30/40=0.75, 1 fold sees 40/40=1.0 -> mean 0.80
    by_src = {s["source"]: s for s in p5["sources"]}
    assert by_src["alpha"]["pi_oof"] == 0.8
    assert by_src["beta"]["pi_oof"] == 0.2
    assert p5["status"] == "FAIL"


def test_p3_length_skew_detected():
    rows: list[dict] = []
    for i in range(80):
        chosen = " ".join(["word"] * 120)
        rejected = " ".join(["word"] * 12)
        rows.append(
            {
                "pair_id": f"len_{i}",
                "group_id": f"lg_{i}",
                "bucket": "craft_quality",
                "chosen": chosen,
                "rejected": rejected,
                "chosen_source": "src_a",
                "rejected_source": "src_a",
            }
        )
    p3 = run_p3(rows[:50], rows[50:], seed=42)
    assert p3["status"] == "FAIL"
    assert p3["accuracy"] >= 0.95


def test_cli_writes_json_and_readme(tmp_path: Path):
    rows = _make_clean_balanced_pairs(60, seed=5)
    train_p = tmp_path / "train.jsonl"
    eval_p = tmp_path / "eval.jsonl"
    out_dir = tmp_path / "out"
    train_p.write_text("\n".join(json.dumps(r) for r in rows[:40]) + "\n", encoding="utf-8")
    eval_p.write_text("\n".join(json.dumps(r) for r in rows[40:]) + "\n", encoding="utf-8")

    rc = main(["--train", str(train_p), "--eval", str(eval_p), "--output-dir", str(out_dir)])
    assert rc == 0
    assert (out_dir / "data_probes_report.json").is_file()
    assert (out_dir / "README.md").is_file()
    data = json.loads((out_dir / "data_probes_report.json").read_text(encoding="utf-8"))
    assert "overall" in data and "buckets" in data
    for k in ("P1", "P2", "P3", "P4", "P5"):
        assert k in data["overall"]


def test_p5_detects_model_skew_hidden_by_a_balanced_pool():
    rows = [dict(group_id=str(i), chosen_source="wpb", rejected_source="wpb",
                 chosen_tags={"model": "one"}, rejected_tags={"model": "two"}) for i in range(60)]
    evaluation = [dict(group_id=f"e{i}", chosen_source="other", rejected_source="other") for i in range(25)]
    result = run_p5(rows, evaluation)
    assert result["status"] == "FAIL"
    assert result["eval_oof"]["status"] == "PASS"
    assert {r["source"] for r in result["sources"]} == {"one", "two"}
