"""Fast CPU tests for Wave 3 Lane 2 real character-sheet + trajectory 4-way scale-up."""

from __future__ import annotations

from collections.abc import Sequence
import importlib.util
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

torch = pytest.importorskip("torch")

from writing_assistant.phase2.character_sheet import ALL_SLOT_NAMES
from writing_assistant.phase2.jepa_ablations import (
    hash_ngram_embed,
    load_ablation_trajectories,
)
from writing_assistant.phase2.lineage import DATASET_LINEAGE_REGISTRY, LineageViolationError
from writing_assistant.phase2.real_sheet_dataset import (
    REAL_CHARACTER_SOURCES,
    TextEmbedder,
    _fit_train_setting_clusters,
    _select_record_ids_for_source,
    anonymize_character_sheet,
    build_real_sheet_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_scaleup_cli():
    script_path = REPO_ROOT / "scripts" / "phase2" / "run_v5_real_scaleup.py"
    spec = importlib.util.spec_from_file_location("run_v5_real_scaleup", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _RecordingHashEmbedder(TextEmbedder):
    """Spy embedder that records every text string passed to Stage-0 embedding."""

    def __init__(self, d_0: int = 32) -> None:
        self.spec = f"recording-hash:{d_0}"
        self.dim = d_0
        self.seen_texts: list[str] = []

    def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
        self.seen_texts.extend(texts)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([hash_ngram_embed(t, self.dim) for t in texts], axis=0).astype(np.float32)


def _rec_id(source_id: str, record: str) -> str:
    return f"{DATASET_LINEAGE_REGISTRY[source_id].artifact_id}:{record}"


def _build_fixture_corpus(
    root: Path,
    *,
    include_b_noncommercial: bool = False,
    include_c_quarantine: bool = False,
) -> tuple[Path, Path, list[Path], dict[str, str]]:
    """Create a tiny real-format fixture directory (4 char sources + manifest + 2 traj shards)."""
    data_root = root / "multilingual-fiction"
    sentinels = {
        "lifechoice_choice": "SENTINEL_LC_CHOICE_NEVER_EMBED_991",
        "lifechoice_motivations": "SENTINEL_LC_MOTIVATION_NEVER_EMBED_992",
        "lifechoice_answer": "SENTINEL_LC_ANSWER_NEVER_EMBED_993",
        "arcane_target": "SENTINEL_ARCANE_GT_ACTION_NEVER_EMBED_994",
        "test_only_text": "SENTINEL_TEST_SPLIT_MUST_NEVER_LOAD_995",
        "excluded_eval_text": "SENTINEL_EXCLUDED_CLEAN_EVAL_996",
        "excluded_dev_text": "SENTINEL_EXCLUDED_CLEAN_DEV_997",
    }

    manifest_rows: list[dict[str, Any]] = []

    # Helper to add manifest row
    def _add_manifest(
        source_id: str,
        record: str,
        title: str,
        character: str,
        franchise_id: str,
        split: str,
        *,
        excluded: bool = False,
        license_tier: str | None = None,
    ) -> None:
        tier = license_tier or DATASET_LINEAGE_REGISTRY[source_id].license_tier
        manifest_rows.append(
            {
                "source_id": source_id,
                "source_record_id": _rec_id(source_id, record),
                "character_entity_id": f"char:{franchise_id}:{character}",
                "work_id": f"{source_id}:{title}",
                "franchise_component_id": franchise_id,
                "title": title,
                "character": character,
                "split": split,
                "excluded_from_clean_eval": excluded,
                "license_tier": tier,
            }
        )

    # 1. en/tvtropes-june2012 (2 chars per franchise across train, loop-dev, audit-dev, plus test & excluded)
    tv_dir = data_root / "en/tvtropes-june2012"
    tv_dir.mkdir(parents=True, exist_ok=True)
    tv_specs = [
        ("ClockworkEmpire", "train", "fr_tv_train_0", False, "steampunk empire city"),
        ("ClockworkRevolt", "train", "fr_tv_train_1", False, "industrial kingdom palace"),
        ("NeonHarbor", "loop-dev", "fr_tv_dev_0", False, "cyberpunk future megacity"),
        ("ExcludedDevWork", "loop-dev", "fr_tv_dev_excl", True, sentinels["excluded_dev_text"]),
        ("StarlightFleet", "audit-dev", "fr_tv_eval_0", False, "galaxy spaceship colony"),
        ("ExcludedWork", "audit-dev", "fr_tv_eval_excl", True, sentinels["excluded_eval_text"]),
        ("SecretTestWork", "test", "fr_tv_test_0", False, sentinels["test_only_text"]),
    ]
    for title, split, fid, excl, setting_phrase in tv_specs:
        body = (
            f"<body>"
            f"[[folder:Hero_{title}]]\n"
            f"Hero_{title} is a noble knight born in a {setting_phrase}. "
            f"She speaks in a blunt voice and always chooses to protect allies out of fierce loyalty and duty. "
            f"Deeply afraid of betrayal, her theme is redemption and justice. "
            f"[[spoiler:Secret late twist spoiler.]]\n"
            f"[[folder:Rival_{title}]]\n"
            f"Rival_{title} is a cynical merchant from the same {setting_phrase}. "
            f"He speaks with sarcastic tone and decides tactics carefully for ambition and power.\n"
            f"</body>"
        )
        (tv_dir / f"Characters.{title}@action=source").write_text(body, encoding="utf-8")
        _add_manifest("en/tvtropes-june2012", f"{title}:0", title, f"Hero_{title}", fid, split, excluded=excl)
        _add_manifest("en/tvtropes-june2012", f"{title}:1", title, f"Rival_{title}", fid, split, excluded=excl)

    # 2. en/lifechoice (with held_out sentinels that MUST stay isolated in EvalReference)
    lc_dir = data_root / "en/lifechoice"
    lc_dir.mkdir(parents=True, exist_ok=True)
    lc_specs = [
        ("LanternChronicle", "ElenaVance", "train", "fr_lc_train_0", "Victorian manor mystery"),
        ("LanternChronicle", "MarcusVance", "train", "fr_lc_train_0", "Victorian manor mystery"),
        ("SaltSeaVoyage", "CaptainOrin", "train", "fr_lc_train_1", "maritime kingdom ship"),
        ("SaltSeaVoyage", "QuartermasterLin", "train", "fr_lc_train_1", "maritime kingdom ship"),
        ("GlassAcademy", "MiraSol", "loop-dev", "fr_lc_dev_0", "magic wizard academy"),
        ("GlassAcademy", "DorianSol", "loop-dev", "fr_lc_dev_0", "magic wizard academy"),
        ("IronCitadel", "KaelenFrost", "audit-dev", "fr_lc_eval_0", "medieval dragon kingdom"),
        ("IronCitadel", "SeraFrost", "audit-dev", "fr_lc_eval_0", "medieval dragon kingdom"),
        ("HoldoutNovel", "TestHero", "test", "fr_lc_test_0", sentinels["test_only_text"]),
    ]
    lc_group = []
    for idx, (book, char_name, split, fid, setting_phrase) in enumerate(lc_specs):
        lc_group.append(
            {
                "book": book,
                "character_name": char_name,
                "input_text": (
                    f"In {book}, {char_name} grew up as an orphan scholar in a {setting_phrase}. "
                    f"{char_name} speaks quietly, refuses reckless bargains, and carries heavy guilt over lost honor."
                ),
                "Character's Choice": f"{sentinels['lifechoice_choice']}_{idx}",
                "Multiple Choice Question": {
                    "Motivations": f"{sentinels['lifechoice_motivations']}_{idx}",
                    "Correct Answer": f"{sentinels['lifechoice_answer']}_{idx}",
                },
            }
        )
        _add_manifest("en/lifechoice", f"0:{idx}", book, char_name, fid, split)
    (lc_dir / "data.json").write_text(json.dumps([lc_group]), encoding="utf-8")

    # 3. en/arcane (parquet under sft/)
    arc_sft = data_root / "en/arcane/sft"
    arc_sft.mkdir(parents=True, exist_ok=True)
    arc_specs = [
        ("AshenCrown", "LyraAsh", "train", "fr_arc_train_0", "medieval war palace"),
        ("AshenCrown", "BramAsh", "train", "fr_arc_train_0", "medieval war palace"),
        ("ObsidianGate", "TaliaGate", "loop-dev", "fr_arc_dev_0", "horror dungeon realm"),
        ("ObsidianGate", "NolanGate", "loop-dev", "fr_arc_dev_0", "horror dungeon realm"),
        ("VoidBeacon", "RheaVoid", "audit-dev", "fr_arc_eval_0", "sci-fi planet colony"),
        ("VoidBeacon", "CyrusVoid", "audit-dev", "fr_arc_eval_0", "sci-fi planet colony"),
    ]
    arc_table_rows = []
    for idx, (novel, char_name, split, fid, setting_phrase) in enumerate(arc_specs):
        arc_table_rows.append(
            {
                "source": novel,
                "meta_data": {
                    "novel": novel,
                    "character": char_name,
                    "phase_idx": 1,
                    "anchor_phase_idx": 1,
                    "scenario": f"{char_name} is a soldier in a {setting_phrase} facing an ambush.",
                    "question": f"How does {char_name} decide to act when allies are trapped?",
                    "gt_action": f"{sentinels['arcane_target']}_{idx}",
                },
            }
        )
        _add_manifest("en/arcane", f"sft:part0:{idx}", novel, char_name, fid, split)
    pq.write_table(pa.Table.from_pylist(arc_table_rows), arc_sft / "part0.parquet")

    # 4. zh/charactereval
    ce_dir = data_root / "zh/charactereval"
    ce_dir.mkdir(parents=True, exist_ok=True)
    ce_specs = [
        ("剑影江湖", "林清风", "train", "fr_ce_train_0", "武侠江湖门派"),
        ("剑影江湖", "沈暮雪", "train", "fr_ce_train_0", "武侠江湖门派"),
        ("星海长歌", "陆星河", "loop-dev", "fr_ce_dev_0", "科幻未来世界"),
        ("星海长歌", "苏晚舟", "loop-dev", "fr_ce_dev_0", "科幻未来世界"),
        ("云端书院", "顾明月", "audit-dev", "fr_ce_eval_0", "仙侠修仙时代"),
        ("云端书院", "谢长风", "audit-dev", "fr_ce_eval_0", "仙侠修仙时代"),
    ]
    profiles = {}
    test_data = []
    for idx, (novel, role, split, fid, setting_phrase) in enumerate(ce_specs):
        profiles[role] = {
            "性格": f"{role}性格沉稳冷静，内心执着于正义与责任。",
            "身份": f"出身{setting_phrase}的年轻弟子。",
        }
        test_data.append(
            {
                "id": f"ce_{idx}",
                "novel_name": novel,
                "role": role,
                "context": [f"{role}冷静说道：我们必须守住最后的防线。"],
            }
        )
        _add_manifest("zh/charactereval", f"ce_{idx}", novel, role, fid, split)
    (ce_dir / "character_profiles.json").write_text(
        json.dumps(profiles, ensure_ascii=False), encoding="utf-8"
    )
    (ce_dir / "test_data.jsonl").write_text(
        json.dumps(test_data, ensure_ascii=False), encoding="utf-8"
    )

    if include_b_noncommercial:
        _add_manifest(
            "en/moviesum",
            "train:0",
            "SomeMovie",
            "Lead",
            "fr_ms_0",
            "train",
            license_tier="B_noncommercial",
        )
    if include_c_quarantine:
        _add_manifest(
            "ja/pixiv-dic-202506",
            "0",
            "QuarantineTitle",
            "QuarantineChar",
            "fr_q_0",
            "train",
            license_tier="C_quarantine",
        )

    # Two trajectory shard JSONLs (dev + eval), registered in the frozen manifest for C1 reconciliation.
    shard0 = root / "shard_000.jsonl"
    shard1 = root / "shard_001.jsonl"
    for shard_idx, shard_path in enumerate((shard0, shard1)):
        lines = []
        for split, prefix in (("train", "dev"), ("loop-dev", "ev")):
            for i in range(4):
                rec_suffix = f"s{shard_idx}_{prefix}_{i}"
                sid = _rec_id("en/wikiplots", rec_suffix)
                fid = f"fr_traj_{prefix}_{shard_idx}_{i}"
                _add_manifest(
                    "en/wikiplots",
                    rec_suffix,
                    f"WikiPlot_{rec_suffix}",
                    f"Protagonist_{rec_suffix}",
                    fid,
                    split,
                )
                row = {
                    "story_id": sid,
                    "franchise_component_id": fid,
                    "source_id": "wikiplots",
                    "license_tier": "A_sharealike",
                    "split": split,
                    "trajectory": {
                        "story_id": sid,
                        "franchise_component_id": fid,
                        "source_id": "wikiplots",
                        "license_tier": "A_sharealike",
                        "beats": [
                            {"summary_only": f"Shard {shard_idx} {prefix} story {i} beat {b} advances plot."}
                            for b in range(5)
                        ],
                    },
                }
                lines.append(json.dumps(row))
        shard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest_path = root / "phase2_manifest_v1.parquet"
    pq.write_table(pa.Table.from_pylist(manifest_rows), manifest_path)

    return manifest_path, data_root, [shard0, shard1], sentinels


def test_eval_reference_isolation_and_anonymization(tmp_path: Path):
    manifest_path, data_root, shards, sentinels = _build_fixture_corpus(tmp_path)
    spy = _RecordingHashEmbedder(d_0=32)

    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder=spy,
        trajectories_paths=shards,
    )

    # 1. LifeChoice choices/motivations/answers & Arcane targets NEVER enter any AxisPayload or embedded text
    all_embedded_blob = "\n".join(spy.seen_texts)
    for key in ("lifechoice_choice", "lifechoice_motivations", "lifechoice_answer", "arcane_target"):
        assert sentinels[key] not in all_embedded_blob, f"Leaked {key} into embedded texts!"

    lc_bundles = [b for b in res.bundles if b.sheet.source_record_id.startswith("en/lifechoice@")]
    assert lc_bundles, "Expected en/lifechoice bundles"
    for b in lc_bundles:
        # EvalReference retains the held-out fields
        assert b.eval_ref is not None
        assert b.eval_ref.lifechoice_choice and sentinels["lifechoice_choice"] in b.eval_ref.lifechoice_choice
        assert b.eval_ref.lifechoice_answer and sentinels["lifechoice_answer"] in b.eval_ref.lifechoice_answer
        # AxisPayload contains NONE of the held-out strings
        for slot in ALL_SLOT_NAMES:
            axis = b.sheet.axes[slot]
            for key in ("lifechoice_choice", "lifechoice_motivations", "lifechoice_answer"):
                assert sentinels[key] not in axis.summary_text

    # Provenance fields populated with 100% disjoint cross-slot vectors/texts
    assert res.dataset.character_data_kind == "real"
    assert res.dataset.embedder_spec == spy.spec
    assert res.dataset.slot_provenance is not None
    assert res.dataset.slot_provenance["overall_cross_slot_non_duplicate_pct"] == pytest.approx(100.0)

    # 2. anonymize_character_sheet strips character display_name and work title
    assert "ElenaVance" not in all_embedded_blob
    assert "LanternChronicle" not in all_embedded_blob
    sample_anon = anonymize_character_sheet(
        lc_bundles[0], alias_map={"LanternChronicle": "Work A", "ElenaVance": "Person A"}
    )
    assert "display_name" not in sample_anon
    assert "work_id" not in sample_anon


def test_manifest_split_isolation_and_no_test_or_excluded_eval(tmp_path: Path):
    manifest_path, data_root, shards, sentinels = _build_fixture_corpus(tmp_path)
    spy = _RecordingHashEmbedder(d_0=32)

    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder=spy,
        trajectories_paths=shards,
    )
    ds = res.dataset

    # test split and excluded_from_clean_eval=True rows (BOTH loop-dev and audit-dev) never enter dataset or embeddings
    all_embedded_blob = "\n".join(spy.seen_texts)
    assert sentinels["test_only_text"] not in all_embedded_blob
    assert sentinels["excluded_eval_text"] not in all_embedded_blob
    assert sentinels["excluded_dev_text"] not in all_embedded_blob
    assert "fr_tv_test_0" not in ds.franchise_ids
    assert "fr_lc_test_0" not in ds.franchise_ids
    assert "fr_tv_dev_excl" not in ds.dev_franchise_ids
    assert "fr_tv_eval_excl" not in ds.eval_franchise_ids
    assert set(ds.splits) == {"train", "dev", "eval"}
    assert all(t.split in ("dev", "eval") for t in ds.trajectories)
    assert not any("test" in t.story_id for t in ds.trajectories)

    # Disjoint franchise_component_id across train / dev / eval
    tr_f = set(ds.train_franchise_ids)
    dev_f = set(ds.dev_franchise_ids)
    ev_f = set(ds.eval_franchise_ids)
    assert tr_f and dev_f and ev_f
    assert tr_f.isdisjoint(dev_f)
    assert tr_f.isdisjoint(ev_f)
    assert dev_f.isdisjoint(ev_f)
    assert ds.setting_query_e0.shape == (4, 32)
    assert set(int(x) for x in ds.setting_labels).issubset({0, 1, 2, 3})


def test_lineage_fail_closed_v5_open_and_quarantine(tmp_path: Path):
    # 1. v5-open rejects B_noncommercial in manifest
    b_dir = tmp_path / "b_noncomm"
    manifest_b, data_root_b, shards_b, _ = _build_fixture_corpus(
        b_dir, include_b_noncommercial=True
    )
    with pytest.raises(LineageViolationError):
        build_real_sheet_dataset(
            manifest_path=manifest_b,
            data_root=data_root_b,
            build_track="v5-open",
            embedder="hash",
            d_0=32,
            trajectories_paths=shards_b,
        )
    # Same B_noncommercial manifest succeeds on v5-research
    ok_res = build_real_sheet_dataset(
        manifest_path=manifest_b,
        data_root=data_root_b,
        build_track="v5-research",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards_b,
    )
    assert ok_res.dataset.build_track == "v5-research"

    # 2. C_quarantine ALWAYS raises LineageViolationError (both v5-open and v5-research)
    q_dir = tmp_path / "c_quarantine"
    manifest_q, data_root_q, shards_q, _ = _build_fixture_corpus(
        q_dir, include_c_quarantine=True
    )
    for track in ("v5-open", "v5-research"):
        with pytest.raises(LineageViolationError):
            build_real_sheet_dataset(
                manifest_path=manifest_q,
                data_root=data_root_q,
                build_track=track,  # type: ignore[arg-type]
                embedder="hash",
                d_0=32,
                trajectories_paths=shards_q,
            )

    # 3. C_quarantine trajectory shard also fails closed
    q_traj = tmp_path / "quarantine_traj.jsonl"
    q_traj.write_text(
        json.dumps(
            {
                "story_id": "pixiv:0",
                "franchise_component_id": "fr_pixiv_0",
                "source_id": "ja/pixiv-dic-202506",
                "license_tier": "C_quarantine",
                "split": "loop-dev",
                "beats": [{"summary_only": f"Beat {i}"} for i in range(4)],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LineageViolationError):
        load_ablation_trajectories(
            [q_traj],
            d_0=32,
            embedder=_RecordingHashEmbedder(d_0=32),
            build_track="v5-research",
        )


def test_real_scaleup_cli_end_to_end_4_way_fail_closed_and_resume(tmp_path: Path):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cli = _load_scaleup_cli()

    base_argv = [
        "--manifest", str(manifest_path),
        "--data-root", str(data_root),
        "--trajectories", str(shards[0]), str(shards[1]),
        "--out", str(out_dir),
        "--build-track", "v5-open",
        "--embedder", "hash",
        "--d0", "32",
        "--epochs", "2",
        "--dynamics-epochs", "2",
        "--batch-size", "4",
        "--min-eligible-negatives", "5",
        "--seed", "42",
        "--device", "cpu",
        "--cache-dir", str(cache_dir),
    ]

    # Fail-closed: --embedder hash without --allow-synthetic-smoke MUST raise ValueError
    with pytest.raises(ValueError, match="hash_ngram_embed"):
        cli.main(base_argv)

    rc = cli.main([*base_argv, "--allow-synthetic-smoke"])
    assert rc == 0

    report_path = out_dir / "real_scaleup_report.json"
    summary_path = out_dir / "real_scaleup_summary.md"
    assert report_path.is_file()
    assert summary_path.is_file()
    assert (cache_dir / "embeddings_cache.npz").is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    # All 4 Wave 3 variants must run head-to-head
    expected_variants = [
        "lrc_2stream",
        "v5_slots_6",
        "v5_slots_11",
        "flat_512_tclewm",
    ]
    assert list(report["variants"].keys()) == expected_variants

    prov = report["input_provenance"]
    assert prov["character_data_kind"] == "real"
    assert prov["embedder"] == "hash:32"
    assert prov["allow_synthetic_smoke"] is True
    assert prov["dynamics_conditioning_mode"] == "beat_only"
    assert prov["fake_story_context_stuffing"] is False
    assert prov["slot_provenance"]["overall_cross_slot_non_duplicate_pct"] == pytest.approx(100.0)

    assert report["lineage"]["build_track"] == "v5-open"
    assert report["lineage"]["quarantine_checked"] is True
    assert report["lineage"]["num_trajectory_shards"] == 2
    assert set(report["lineage"]["character_sources"]) == set(REAL_CHARACTER_SOURCES)
    assert report["dataset_stats"]["total_characters"] > 0
    assert report["dataset_stats"]["total_trajectories"] == 16

    for vname in expected_variants:
        v = report["variants"][vname]
        assert v["budget_report"]["has_per_id_residual_table"] is False
        assert v["training"]["status"] == "ok"
        assert v["franchise_leakage_invariance"]["status"] == "ok"
        assert v["dynamics_forecast_lift"]["status"] == "ok"
        assert v["dynamics_forecast_lift"]["dynamics_conditioning_mode"] == "beat_only"
        assert v["dynamics_forecast_lift"]["fake_story_context_stuffing"] is False

    summary_md = summary_path.read_text(encoding="utf-8")
    for vname in expected_variants:
        assert vname in summary_md
    assert "## Input Provenance" in summary_md
    assert "## Lineage Receipt" in summary_md
    assert summary_md.index("## Input Provenance") < summary_md.index("## Lineage Receipt")
    assert "SMOKE TEST ONLY — NOT A VALID ARCHITECTURAL VERDICT" in summary_md
    assert "## Held-Out Character-Sheet Representation Eval" in summary_md
    assert "## Decoupled Beat-Only Dynamics Eval (story_context=None)" in summary_md
    for slot_name in ALL_SLOT_NAMES:
        assert f"`{slot_name}`" in summary_md
    assert "Real Character Counts" in summary_md

    # Verify --resume reloads cached embeddings & checkpoints cleanly
    rc_resume = cli.main([*base_argv, "--allow-synthetic-smoke", "--resume"])
    assert rc_resume == 0


def test_colab_notebook_valid_nbformat_with_drive_resume_and_cu_estimate():
    nb_path = REPO_ROOT / "notebooks" / "phase2_wave3_jepa_scaleup.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5
    all_src = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "2,669" in all_src
    assert "6–12 CU" in all_src or "6-12 CU" in all_src
    assert "drive.mount" in all_src
    assert "embeddings_cache.npz" in all_src
    assert "--resume" in all_src
    assert "run_v5_real_scaleup.py" in all_src
    for vname in ("lrc_2stream", "v5_slots_6", "v5_slots_11", "flat_512_tclewm"):
        assert vname in all_src
    assert "character_data_kind" in all_src
    assert "dynamics_conditioning_mode" in all_src
    assert "fake_story_context_stuffing" in all_src
    assert "shard_*/accepted.jsonl" in all_src
    assert "*accepted*.jsonl" in all_src
    assert '.glob("*.jsonl")' not in all_src
    # Cell 4 must run fail-closed real mode (never pass --allow-synthetic-smoke in cmd)
    cell4_src = "".join(nb["cells"][4].get("source", []))
    assert "--allow-synthetic-smoke" not in cell4_src
    # Cell 5 must assert positive hf: embedder, allow_synthetic_smoke is False, and >=95% non-dup
    cell5_src = "".join(nb["cells"][5].get("source", []))
    assert 'startswith("hf:")' in cell5_src
    assert 'prov["allow_synthetic_smoke"] is False' in cell5_src
    assert 'overall_cross_slot_non_duplicate_pct' in cell5_src


def test_c1_manifest_reconciliation_rejects_stale_test_and_conflicting_trajectories_and_filters_excluded(
    tmp_path: Path,
):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "base")

    # 1. Stale trajectory missing from manifest -> ValueError
    stale_shard = tmp_path / "stale.jsonl"
    stale_row = {
        "story_id": _rec_id("en/wikiplots", "never_in_manifest"),
        "franchise_component_id": "fr_stale_0",
        "source_id": "wikiplots",
        "license_tier": "A_sharealike",
        "split": "loop-dev",
        "beats": [{"summary_only": f"Stale beat {i}"} for i in range(4)],
    }
    stale_shard.write_text(shards[0].read_text(encoding="utf-8") + json.dumps(stale_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not found in frozen manifest"):
        build_real_sheet_dataset(
            manifest_path=manifest_path,
            data_root=data_root,
            build_track="v5-open",
            embedder="hash",
            d_0=32,
            trajectories_paths=[stale_shard],
        )

    # 2. Trajectory whose story_id maps to 'test' in manifest -> ValueError even if shard claims loop-dev
    test_manifest_sid = _rec_id("en/tvtropes-june2012", "SecretTestWork:0")
    test_shard = tmp_path / "test_leak.jsonl"
    test_row = {
        "story_id": test_manifest_sid,
        "franchise_component_id": "fr_tv_test_0",
        "source_id": "wikiplots",
        "license_tier": "A_sharealike",
        "split": "loop-dev",
        "beats": [{"summary_only": f"Leaked test beat {i}"} for i in range(4)],
    }
    test_shard.write_text(shards[0].read_text(encoding="utf-8") + json.dumps(test_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="held-out 'test' split"):
        build_real_sheet_dataset(
            manifest_path=manifest_path,
            data_root=data_root,
            build_track="v5-open",
            embedder="hash",
            d_0=32,
            trajectories_paths=[test_shard],
        )

    # 3. Franchise conflict against manifest -> ValueError
    conflict_shard = tmp_path / "conflict.jsonl"
    first_row = json.loads(shards[0].read_text(encoding="utf-8").splitlines()[0])
    first_row["franchise_component_id"] = "fr_wrong_conflict"
    first_row["trajectory"]["franchise_component_id"] = "fr_wrong_conflict"
    conflict_shard.write_text(json.dumps(first_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="franchise_component_id conflict"):
        build_real_sheet_dataset(
            manifest_path=manifest_path,
            data_root=data_root,
            build_track="v5-open",
            embedder="hash",
            d_0=32,
            trajectories_paths=[conflict_shard, shards[1]],
        )

    # 4. H3: Trajectory whose manifest entry has excluded_from_clean_eval=True in loop-dev or audit-dev
    # is filtered out BEFORE embedding.
    excl_dev_sid = _rec_id("en/tvtropes-june2012", "ExcludedDevWork:0")
    excl_eval_sid = _rec_id("en/tvtropes-june2012", "ExcludedWork:0")
    excl_shard = tmp_path / "with_excluded.jsonl"
    excl_rows = [
        {
            "story_id": excl_dev_sid,
            "franchise_component_id": "fr_tv_dev_excl",
            "source_id": "wikiplots",
            "license_tier": "A_sharealike",
            "split": "loop-dev",
            "beats": [{"summary_only": f"EXCLUDED_TRAJ_DEV_SENTINEL_{i}"} for i in range(4)],
        },
        {
            "story_id": excl_eval_sid,
            "franchise_component_id": "fr_tv_eval_excl",
            "source_id": "wikiplots",
            "license_tier": "A_sharealike",
            "split": "audit-dev",
            "beats": [{"summary_only": f"EXCLUDED_TRAJ_EVAL_SENTINEL_{i}"} for i in range(4)],
        },
    ]
    excl_shard.write_text(
        shards[0].read_text(encoding="utf-8") + "\n".join(json.dumps(r) for r in excl_rows) + "\n",
        encoding="utf-8",
    )
    spy = _RecordingHashEmbedder(d_0=32)
    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder=spy,
        trajectories_paths=[excl_shard],
    )
    loaded_sids = {t.story_id for t in res.dataset.trajectories}
    assert excl_dev_sid not in loaded_sids
    assert excl_eval_sid not in loaded_sids
    blob = "\n".join(spy.seen_texts)
    assert "EXCLUDED_TRAJ_DEV_SENTINEL" not in blob
    assert "EXCLUDED_TRAJ_EVAL_SENTINEL" not in blob


def test_h4_changed_text_invalidates_embedding_cache_and_resume_checkpoints(tmp_path: Path):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cli = _load_scaleup_cli()

    common_args = [
        "--manifest", str(manifest_path),
        "--data-root", str(data_root),
        "--trajectories", str(shards[0]), str(shards[1]),
        "--out", str(out_dir),
        "--build-track", "v5-open",
        "--embedder", "hash",
        "--d0", "32",
        "--epochs", "1",
        "--dynamics-epochs", "1",
        "--batch-size", "4",
        "--min-eligible-negatives", "5",
        "--seed", "42",
        "--device", "cpu",
        "--cache-dir", str(cache_dir),
        "--allow-synthetic-smoke",
    ]
    assert cli.main(common_args) == 0
    rep1 = json.loads((out_dir / "real_scaleup_report.json").read_text(encoding="utf-8"))
    sig1 = rep1["lineage"]["input_content_sha256"]

    # Stamp a sentinel field into the checkpoint JSON so we can detect whether --resume reused it.
    ckpt_json = cache_dir / "checkpoints" / "variant_v5_slots_6.json"
    saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
    saved["result"]["_resume_sentinel"] = "STALE_CHECKPOINT"
    ckpt_json.write_text(json.dumps(saved), encoding="utf-8")

    # Mutate character text on disk WITHOUT changing manifest.parquet or source_record_ids.
    tv_file = data_root / "en/tvtropes-june2012" / "Characters.ClockworkEmpire@action=source"
    tv_file.write_text(
        tv_file.read_text(encoding="utf-8").replace("steampunk empire city", "arctic crystal citadel"),
        encoding="utf-8",
    )

    assert cli.main([*common_args, "--resume"]) == 0
    rep2 = json.loads((out_dir / "real_scaleup_report.json").read_text(encoding="utf-8"))
    assert rep2["lineage"]["input_content_sha256"] != sig1
    # Stale checkpoint MUST have been invalidated and rebuilt (sentinel gone).
    assert "_resume_sentinel" not in rep2["variants"]["v5_slots_6"]


def test_h5_corrupt_npz_zero_byte_pt_and_truncated_json_trigger_clean_rebuild(tmp_path: Path):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    cli = _load_scaleup_cli()

    common_args = [
        "--manifest", str(manifest_path),
        "--data-root", str(data_root),
        "--trajectories", str(shards[0]), str(shards[1]),
        "--out", str(out_dir),
        "--build-track", "v5-open",
        "--embedder", "hash",
        "--d0", "32",
        "--epochs", "1",
        "--dynamics-epochs", "1",
        "--batch-size", "4",
        "--min-eligible-negatives", "5",
        "--seed", "42",
        "--device", "cpu",
        "--cache-dir", str(cache_dir),
        "--allow-synthetic-smoke",
    ]
    assert cli.main(common_args) == 0

    # Corrupt NPZ cache, zero-byte lrc_2stream.pt, and truncate variant_v5_slots_6.json
    (cache_dir / "embeddings_cache.npz").write_bytes(b"not-a-valid-npz-archive")
    lrc_pt = cache_dir / "checkpoints" / "lrc_2stream.pt"
    lrc_pt.write_bytes(b"")
    v5_json = cache_dir / "checkpoints" / "variant_v5_slots_6.json"
    v5_json.write_text("{truncated json", encoding="utf-8")

    # --resume MUST cleanly rebuild the corrupt NPZ and both corrupt variant checkpoints.
    assert cli.main([*common_args, "--resume"]) == 0
    assert lrc_pt.stat().st_size > 0
    state = torch.load(lrc_pt, map_location="cpu", weights_only=False)
    assert isinstance(state, dict) and len(state) > 0
    rebuilt_v5 = json.loads(v5_json.read_text(encoding="utf-8"))
    assert isinstance(rebuilt_v5["result"], dict)
    with np.load(cache_dir / "embeddings_cache.npz", allow_pickle=False) as cached:
        assert "e0" in cached and "cache_key" in cached


def test_m7_kmeans_fits_strictly_on_train_unaffected_by_negating_dev():
    rng = np.random.default_rng(7)
    # Deliberately test len(train) < K (2 train rows, 4 clusters) + 6 dev rows + 4 eval rows
    n_rows = 12
    d_0 = 16
    e0 = rng.normal(size=(n_rows, len(ALL_SLOT_NAMES), d_0)).astype(np.float32)
    valid = np.ones((n_rows, len(ALL_SLOT_NAMES)), dtype=bool)
    splits = ["train"] * 2 + ["dev"] * 6 + ["eval"] * 4

    labels_a, centroids_a = _fit_train_setting_clusters(e0, valid, splits, num_clusters=4, seed=42)

    # Negate all dev rows — MUST NOT affect train-only centroids or train/eval labels!
    e0_dev_neg = e0.copy()
    e0_dev_neg[2:8] *= -1.0
    labels_b, centroids_b = _fit_train_setting_clusters(e0_dev_neg, valid, splits, num_clusters=4, seed=42)

    assert np.array_equal(centroids_a, centroids_b)
    assert np.array_equal(labels_a[:2], labels_b[:2])
    assert np.array_equal(labels_a[8:], labels_b[8:])


def test_blocker1_round_robin_franchises_and_non_empty_arcane_retention(tmp_path: Path):
    # 1. Round-robin prevents a mega-franchise from swallowing train, while eval keeps 1-NN pairs.
    rows: list[dict[str, Any]] = []
    # Mega-franchise with 50 train rows + 10 small franchises with 2 train rows each
    for i in range(50):
        rows.append({"source_record_id": f"mega_{i:02d}", "franchise_component_id": "fr_mega", "_mapped_split": "train"})
    for f in range(10):
        for c in range(2):
            rows.append({"source_record_id": f"small_{f}_{c}", "franchise_component_id": f"fr_small_{f:02d}", "_mapped_split": "train"})
    # Eval: 3 multi-char franchises (2 chars each) + 10 singletons
    for f in range(3):
        for c in range(2):
            rows.append({"source_record_id": f"ev_m_{f}_{c}", "franchise_component_id": f"fr_ev_m_{f}", "_mapped_split": "eval"})
    for f in range(10):
        rows.append({"source_record_id": f"ev_s_{f}", "franchise_component_id": f"fr_ev_s_{f}", "_mapped_split": "eval"})
    # Dev: 4 franchises with 2 chars each
    for f in range(4):
        for c in range(2):
            rows.append({"source_record_id": f"dev_{f}_{c}", "franchise_component_id": f"fr_dev_{f}", "_mapped_split": "dev"})

    keep = _select_record_ids_for_source(rows, max_chars=24)
    train_kept = [r for r in rows if r["_mapped_split"] == "train" and r["source_record_id"] in keep]
    train_frs = {r["franchise_component_id"] for r in train_kept}
    mega_kept = sum(1 for r in train_kept if r["franchise_component_id"] == "fr_mega")
    assert len(train_frs) >= 6, f"Expected diverse franchises in train, got {train_frs}"
    assert mega_kept <= 4, f"Mega-franchise swallowed train: {mega_kept}/{len(train_kept)}"

    eval_kept = [r for r in rows if r["_mapped_split"] == "eval" and r["source_record_id"] in keep]
    eval_fr_counts: dict[str, int] = {}
    for r in eval_kept:
        fid = r["franchise_component_id"]
        eval_fr_counts[fid] = eval_fr_counts.get(fid, 0) + 1
    assert any(cnt >= 2 for cnt in eval_fr_counts.values()), "Eval must preserve multi-char franchises for 1-NN"

    # 2. en/arcane with 40 empty-evidence dpo rows + 6 valid sft rows under max_chars_per_source=6
    # MUST skip empty rows BEFORE subsampling so en/arcane retains all 6 valid rows (never 0!).
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "arcane_empty")
    arc_dpo = data_root / "en/arcane/dpo"
    arc_dpo.mkdir(parents=True, exist_ok=True)
    dpo_rows = []
    extra_manifest_rows = []
    for i in range(40):
        dpo_rows.append(
            {
                "source": "MegaEmptyNovel",
                "metadata": {
                    "novel": "MegaEmptyNovel",
                    "character": f"EmptyChar_{i}",
                    "rejected_phase_idx": 1,
                    "anchor_phase_idx": 1,
                    "scenario": "",
                    "question": "",
                },
            }
        )
        extra_manifest_rows.append(
            {
                "source_id": "en/arcane",
                "source_record_id": _rec_id("en/arcane", f"dpo:part0:{i}"),
                "character_entity_id": f"char:fr_arc_empty:{i}",
                "work_id": "en/arcane:MegaEmptyNovel",
                "franchise_component_id": "fr_arc_empty_mega",
                "title": "MegaEmptyNovel",
                "character": f"EmptyChar_{i}",
                "split": "train",
                "excluded_from_clean_eval": False,
                "license_tier": DATASET_LINEAGE_REGISTRY["en/arcane"].license_tier,
            }
        )
    pq.write_table(pa.Table.from_pylist(dpo_rows), arc_dpo / "part0.parquet")
    existing_rows = pq.read_table(manifest_path).to_pylist()
    pq.write_table(pa.Table.from_pylist(existing_rows + extra_manifest_rows), manifest_path)

    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        max_chars_per_source=6,
        trajectories_paths=shards,
    )
    assert "en/arcane" in res.counts_by_source_split
    assert res.counts_by_source_split["en/arcane"]["total"] == 6


def test_c1_l11_producer_to_consumer_shard0_and_bulk_without_formal_eval(tmp_path: Path, monkeypatch):
    from writing_assistant.phase2 import trajectory_extractor as ex

    text = "A hero crosses the misty border and discovers an ancient secret. " * 8

    def wiki_reader(_path):
        for i in range(65):
            yield dict(record=i, title=f"wiki-{i}", plot=text)

    monkeypatch.setattr(
        ex,
        "SOURCES",
        {"wikiplots": ("en/wikiplots", wiki_reader, "plot_summary")},
    )

    manifest_rows = []
    manifest_lookup: dict[str, tuple[str, str, bool]] = {}
    for i, row in enumerate(wiki_reader(None)):
        sid = ex.graph.source_record_id("en/wikiplots", row)
        fid = f"fr_wp_{i:03d}"
        if i < 2:
            split = "test"
            excluded = False
        elif i < 4:
            split = "audit-dev"
            excluded = False
        elif i < 16:
            split = "loop-dev"
            excluded = False
        else:
            split = "train"
            excluded = i in {60, 61}
        manifest_rows.append(
            {
                "source_record_id": sid,
                "franchise_component_id": fid,
                "split": split,
                "excluded_from_clean_eval": excluded,
            }
        )
        manifest_lookup[sid] = (fid, split, excluded)

    manifest_path = tmp_path / "manifest.parquet"
    pq.write_table(pa.Table.from_pylist(manifest_rows), manifest_path)

    # Producer builds shard_000 (pilot-dev / pilot-eval) and shard_001 (train / loop-dev)
    # strictly from manifest train/loop-dev (never touching formal audit-dev/test).
    shard0_stories = ex.build_shard_000(tmp_path, manifest_path)
    shard1_stories = ex.build_bulk_shard(1, tmp_path, manifest_path, per_source=20)
    assert len(shard0_stories) == 40
    assert len(shard1_stories) == 20

    def _write_accepted(path: Path, stories: list[ex.Story]) -> None:
        lines = []
        for s in stories:
            rec = s.receipt()
            rec["trajectory"] = {
                **s.metadata(),
                "beats": [
                    {"summary_only": f"{s.story_id} beat {b} unfolds."}
                    for b in range(4)
                ],
            }
            lines.append(json.dumps(rec))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    shard0_jsonl = tmp_path / "shard_000_accepted.jsonl"
    shard1_jsonl = tmp_path / "shard_001_accepted.jsonl"
    _write_accepted(shard0_jsonl, shard0_stories)
    _write_accepted(shard1_jsonl, shard1_stories)

    # Consumer loads real shard_000 + shard_001 with manifest_lookup seamlessly.
    trajs, meta = load_ablation_trajectories(
        [shard0_jsonl, shard1_jsonl],
        d_0=32,
        manifest_lookup=manifest_lookup,
    )
    assert meta["num_shards"] == 2
    dev_trajs = [t for t in trajs if t.split == "dev"]
    eval_trajs = [t for t in trajs if t.split == "eval"]
    assert dev_trajs and eval_trajs
    assert len(trajs) == 60

    # Zero formal audit-dev or test stories ever entered the loaded trajectories.
    for t in trajs:
        _, m_split, _ = manifest_lookup[t.story_id]
        assert m_split in {"train", "loop-dev"}

    # Disjoint franchise_component_ids between dev and eval.
    dev_fids = {t.franchise_component_id for t in dev_trajs}
    eval_fids = {t.franchise_component_id for t in eval_trajs}
    assert dev_fids.isdisjoint(eval_fids)

    # Excluded train rows remain in dev; excluded pilot-eval rows are filtered out of eval.
    loaded_ids = {t.story_id for t in dev_trajs}
    for i in (60, 61):
        sid = ex.graph.source_record_id("en/wikiplots", {"record": i, "title": f"wiki-{i}"})
        if any(s.story_id == sid for s in shard1_stories):
            assert sid in loaded_ids

    excl_pilot_row = json.loads(shard0_jsonl.read_text(encoding="utf-8").splitlines()[0])
    excl_sid = ex.graph.source_record_id("en/wikiplots", {"record": 60, "title": "wiki-60"})
    excl_pilot_row["story_id"] = excl_sid
    excl_pilot_row["franchise_component_id"] = "fr_wp_060"
    excl_pilot_row["split"] = "pilot-eval"
    excl_pilot_row["trajectory"]["story_id"] = excl_sid
    excl_pilot_row["trajectory"]["franchise_component_id"] = "fr_wp_060"
    excl_pilot_jsonl = tmp_path / "shard_000_with_excl_eval.jsonl"
    excl_pilot_jsonl.write_text(
        shard0_jsonl.read_text(encoding="utf-8") + json.dumps(excl_pilot_row) + "\n",
        encoding="utf-8",
    )
    trajs_excl, _ = load_ablation_trajectories(
        [excl_pilot_jsonl],
        d_0=32,
        manifest_lookup=manifest_lookup,
    )
    assert excl_sid not in {t.story_id for t in trajs_excl}

    # Pilot shard row claiming pilot-eval against manifest audit-dev is rejected.
    bad_audit_sid = ex.graph.source_record_id("en/wikiplots", {"record": 2, "title": "wiki-2"})
    bad_row = json.loads(shard0_jsonl.read_text(encoding="utf-8").splitlines()[0])
    bad_row["story_id"] = bad_audit_sid
    bad_row["franchise_component_id"] = "fr_wp_002"
    bad_row["split"] = "pilot-eval"
    bad_row["trajectory"]["story_id"] = bad_audit_sid
    bad_row["trajectory"]["franchise_component_id"] = "fr_wp_002"
    bad_jsonl = tmp_path / "bad_pilot_audit.jsonl"
    bad_jsonl.write_text(
        shard0_jsonl.read_text(encoding="utf-8") + json.dumps(bad_row) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="pilot split conflict"):
        load_ablation_trajectories([bad_jsonl], d_0=32, manifest_lookup=manifest_lookup)


def test_h5_weights_sha256_mismatch_triggers_rebuild(tmp_path: Path):
    import hashlib

    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    cache1 = tmp_path / "cache1"
    cache2 = tmp_path / "cache2"
    cli = _load_scaleup_cli()

    base_args = [
        "--manifest", str(manifest_path),
        "--data-root", str(data_root),
        "--trajectories", str(shards[0]), str(shards[1]),
        "--build-track", "v5-open",
        "--embedder", "hash",
        "--d0", "32",
        "--epochs", "1",
        "--dynamics-epochs", "1",
        "--batch-size", "4",
        "--min-eligible-negatives", "5",
        "--device", "cpu",
        "--allow-synthetic-smoke",
    ]

    # Run 1 (seed 42)
    assert cli.main([*base_args, "--seed", "42", "--out", str(out1), "--cache-dir", str(cache1)]) == 0
    # Run 2 (seed 99) -> distinct weights
    assert cli.main([*base_args, "--seed", "99", "--out", str(out2), "--cache-dir", str(cache2)]) == 0

    pt1 = cache1 / "checkpoints" / "lrc_2stream.pt"
    pt2 = cache2 / "checkpoints" / "lrc_2stream.pt"
    json1 = cache1 / "checkpoints" / "variant_lrc_2stream.json"

    saved1 = json.loads(json1.read_text(encoding="utf-8"))
    sha1 = hashlib.sha256(pt1.read_bytes()).hexdigest()
    sha2 = hashlib.sha256(pt2.read_bytes()).hexdigest()
    assert saved1["weights_sha256"] == sha1
    assert sha1 != sha2

    # Stamp sentinel into run 1's JSON receipt and overwrite run 1's .pt with run 2's weights
    # WITHOUT updating run 1's JSON receipt (reproducing p25433's exact probe).
    saved1["result"]["_stale_receipt_sentinel"] = "RUN1_STALE_SCORE"
    json1.write_text(json.dumps(saved1), encoding="utf-8")
    pt1.write_bytes(pt2.read_bytes())

    # Resume run 1: digest mismatch MUST trigger rebuild instead of returning run 1's sentinel score!
    assert cli.main(
        [*base_args, "--seed", "42", "--out", str(out1), "--cache-dir", str(cache1), "--resume"]
    ) == 0

    rep_resumed = json.loads((out1 / "real_scaleup_report.json").read_text(encoding="utf-8"))
    assert "_stale_receipt_sentinel" not in rep_resumed["variants"]["lrc_2stream"]
    rebuilt_saved = json.loads(json1.read_text(encoding="utf-8"))
    assert rebuilt_saved["weights_sha256"] == hashlib.sha256(pt1.read_bytes()).hexdigest()
    assert rebuilt_saved["weights_sha256"] != sha2


def test_wave31_disjoint_11_slot_routing_populates_extended_slots_without_duplication(tmp_path: Path):
    from writing_assistant.phase2.real_sheet_dataset import _route_observed_text_to_all_slots

    rich_bio = (
        "Born into the medieval dynasty era with strict religious rituals and folklore. "
        "Her closest friend and sibling rival share an unbreakable bond as comrades. "
        "She wields master sword combat skills, alchemy talent, and blackmail leverage. "
        "The story carries a grim, tragic, bittersweet noir atmosphere. "
        "She serves as the catalyst protagonist entering her climactic turning point arc. "
        "She speaks quietly with blunt sarcasm. "
        "She always refuses reckless bargains and decides tactics carefully. "
        "Deeply anxious and lonely, she fears guilt and trauma. "
        "Her central theme is redemption, duty, and justice."
    )
    axes = _route_observed_text_to_all_slots(
        rich_bio,
        source_id="en/tvtropes-june2012",
        license_tier="A_sharealike",
    )
    observed_texts = [
        axes[slot].summary_text
        for slot in ALL_SLOT_NAMES
        if axes[slot].status == "observed"
    ]
    # Extended slots are populated from their respective cues
    for ext_slot in (
        "cultural_tradition_era",
        "relationships_bonds",
        "capabilities_leverage",
        "tone_register",
        "narrative_role_arc_stage",
    ):
        assert axes[ext_slot].status == "observed", f"Expected {ext_slot} to be observed"
    # Strictly disjoint: zero duplicate strings across slots
    assert len(observed_texts) == len(set(observed_texts))

    # Full dataset build yields 100% cross-slot non-duplicate rate across all 11 slots
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards,
    )
    prov = res.dataset.slot_provenance
    assert prov is not None
    assert prov["overall_cross_slot_non_duplicate_pct"] == pytest.approx(100.0)
    assert set(prov["per_slot"].keys()) == set(ALL_SLOT_NAMES)
    assert set(res.slot_coverage.keys()) == set(ALL_SLOT_NAMES)


def test_h2_corrupt_zero_or_nan_embedding_cache_rebuilds_and_invalid_fresh_embedder_fails(
    tmp_path: Path,
):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    cache_path = tmp_path / "embeddings_cache.npz"

    res1 = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards,
        cache_path=cache_path,
    )
    assert cache_path.is_file()

    # Poison the cached NPZ with a zero observed vector while keeping cache_key identical.
    with np.load(cache_path, allow_pickle=False) as cached:
        bad_e0 = cached["e0"].copy()
        saved_key = cached["cache_key"]
    first_obs = tuple(int(x) for x in np.argwhere(res1.dataset.valid_mask)[0])
    bad_e0[first_obs[0], first_obs[1]] = 0.0
    np.savez_compressed(cache_path, e0=bad_e0, cache_key=saved_key)

    # Loading with poisoned cache MUST detect invalid observed vector and rebuild cleanly.
    res2 = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards,
        cache_path=cache_path,
    )
    assert float(np.linalg.norm(res2.dataset.e0[first_obs[0], first_obs[1]])) > 1e-8

    # Fresh embedder returning NaN/zero vectors MUST raise ValueError and NEVER write cache.
    class _ZeroEmbedder(TextEmbedder):
        spec = "hf:broken-zero"
        dim = 16

        def embed_batch(self, texts: Sequence[str]) -> np.ndarray:
            return np.zeros((len(texts), self.dim), dtype=np.float32)

    fresh_cache = tmp_path / "should_not_exist.npz"
    with pytest.raises(ValueError, match="zero/near-zero"):
        build_real_sheet_dataset(
            manifest_path=manifest_path,
            data_root=data_root,
            build_track="v5-open",
            embedder=_ZeroEmbedder(),
            trajectories_paths=shards,
            cache_path=fresh_cache,
        )
    assert not fresh_cache.exists()


def test_h5_real_dataset_filters_extended_only_characters_with_zero_core_slots(tmp_path: Path):
    from writing_assistant.phase2.character_sheet import CORE_SLOT_NAMES

    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    # Add a tvtropes character whose text ONLY matches extended slots (relationships_bonds & tone_register).
    tv_dir = data_root / "en/tvtropes-june2012"
    ext_only_body = (
        "<body>"
        "[[folder:ExtOnlyChar]]\n"
        "Her closest friend and sibling rival share a bittersweet noir atmosphere.\n"
        "</body>"
    )
    (tv_dir / "Characters.ExtOnlyWork@action=source").write_text(ext_only_body, encoding="utf-8")
    existing = pq.read_table(manifest_path).to_pylist()
    existing.append(
        {
            "source_id": "en/tvtropes-june2012",
            "source_record_id": _rec_id("en/tvtropes-june2012", "ExtOnlyWork:0"),
            "character_entity_id": "char:fr_ext_only:0",
            "work_id": "en/tvtropes-june2012:ExtOnlyWork",
            "franchise_component_id": "fr_ext_only_0",
            "title": "ExtOnlyWork",
            "character": "ExtOnlyChar",
            "split": "train",
            "excluded_from_clean_eval": False,
            "license_tier": DATASET_LINEAGE_REGISTRY["en/tvtropes-june2012"].license_tier,
        }
    )
    pq.write_table(pa.Table.from_pylist(existing), manifest_path)

    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards,
    )
    core_indices = [ALL_SLOT_NAMES.index(s) for s in CORE_SLOT_NAMES]
    assert all(bool(res.dataset.valid_mask[i, core_indices].any()) for i in range(len(res.bundles)))
    assert "fr_ext_only_0" not in res.dataset.franchise_ids


def test_m7_sentence_dedup_across_extra_slots_and_cjk_sentence_splitting():
    from writing_assistant.phase2.real_sheet_dataset import _route_observed_text_to_all_slots

    # 1. Cross-slot sentence overlap between extra_slots and free text is deduplicated at sentence level
    axes = _route_observed_text_to_all_slots(
        "She speaks with blunt sarcasm. She wields master sword combat skills.",
        source_id="en/tvtropes-june2012",
        license_tier="A_sharealike",
        extra_slots={
            "voice": ["She speaks with blunt sarcasm. She whispers warnings quietly."],
        },
    )
    assert "She speaks with blunt sarcasm." in axes["voice"].summary_text
    assert "She whispers warnings quietly." in axes["voice"].summary_text
    assert "She speaks with blunt sarcasm." not in axes["capabilities_leverage"].summary_text
    assert "She wields master sword combat skills." in axes["capabilities_leverage"].summary_text

    # 2. Adjacent Chinese sentences without spaces split cleanly across slots
    zh_axes = _route_observed_text_to_all_slots(
        "他性格冷酷敏感。她擅长剑法武功。两人是生死挚友。",
        source_id="zh/charactereval",
        license_tier="A_permissive",
    )
    assert zh_axes["psychology"].status == "observed"
    assert zh_axes["capabilities_leverage"].status == "observed"
    assert zh_axes["relationships_bonds"].status == "observed"
    assert "剑法" not in zh_axes["psychology"].summary_text
    assert "挚友" not in zh_axes["capabilities_leverage"].summary_text


def test_h6_cli_rejects_custom_non_hf_embedder_without_smoke_flag(tmp_path: Path):
    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    cli = _load_scaleup_cli()
    with pytest.raises(ValueError, match="allowed real semantic embedder"):
        cli.run_real_scaleup(
            manifest_path=manifest_path,
            data_root=data_root,
            trajectories_paths=shards,
            out_dir=tmp_path / "out",
            build_track="v5-open",
            embedder="recording-hash:32",
            allow_synthetic_smoke=False,
        )


def test_h5_real_dataset_filters_world_only_characters_without_non_world_core_slots(tmp_path: Path):
    from writing_assistant.phase2.jepa_ablations import NON_WORLD_CORE_SLOTS

    manifest_path, data_root, shards, _ = _build_fixture_corpus(tmp_path / "corpus")
    # Add a tvtropes character whose text ONLY matches world core slots (setting_genre & socioeconomic_background).
    tv_dir = data_root / "en/tvtropes-june2012"
    world_only_body = (
        "<body>"
        "[[folder:WorldOnlyChar]]\n"
        "A noble merchant raised in a steampunk empire palace.\n"
        "</body>"
    )
    (tv_dir / "Characters.WorldOnlyWork@action=source").write_text(world_only_body, encoding="utf-8")
    existing = pq.read_table(manifest_path).to_pylist()
    existing.append(
        {
            "source_id": "en/tvtropes-june2012",
            "source_record_id": _rec_id("en/tvtropes-june2012", "WorldOnlyWork:0"),
            "character_entity_id": "char:fr_world_only:0",
            "work_id": "en/tvtropes-june2012:WorldOnlyWork",
            "franchise_component_id": "fr_world_only_0",
            "title": "WorldOnlyWork",
            "character": "WorldOnlyChar",
            "split": "train",
            "excluded_from_clean_eval": False,
            "license_tier": DATASET_LINEAGE_REGISTRY["en/tvtropes-june2012"].license_tier,
        }
    )
    pq.write_table(pa.Table.from_pylist(existing), manifest_path)

    res = build_real_sheet_dataset(
        manifest_path=manifest_path,
        data_root=data_root,
        build_track="v5-open",
        embedder="hash",
        d_0=32,
        trajectories_paths=shards,
    )
    non_world_core_indices = [ALL_SLOT_NAMES.index(s) for s in NON_WORLD_CORE_SLOTS]
    assert all(
        bool(res.dataset.valid_mask[i, non_world_core_indices].any())
        for i in range(len(res.bundles))
    )
    assert "fr_world_only_0" not in res.dataset.franchise_ids


def test_m7_charactereval_deduplicates_unpunctuated_turn_matching_profile_field():
    from writing_assistant.phase2.real_sheet_dataset import (
        _extract_observed_payload,
        _route_observed_text_to_all_slots,
    )

    raw_row = {
        "title": "云端书院",
        "character": "顾明月",
        "profile": {
            "性格": "沉稳冷静不惊",
            "身份": "仙侠门派年轻弟子",
        },
        "context": [
            "沉稳冷静不惊",
            "我们必须守住最后防线",
        ],
    }
    payload = _extract_observed_payload("zh/charactereval", raw_row)
    assert payload is not None
    # Turns must stay separate in extra_slots["voice"] prior to deduplication
    assert payload.extra_slots["voice"] == ["沉稳冷静不惊", "我们必须守住最后防线"]

    axes = _route_observed_text_to_all_slots(
        payload.observed_text,
        source_id="zh/charactereval",
        license_tier="A_permissive",
        extra_slots=payload.extra_slots,
    )
    assert "沉稳冷静不惊" in axes["psychology"].summary_text
    assert "沉稳冷静不惊" not in axes["voice"].summary_text
    assert "我们必须守住最后防线" in axes["voice"].summary_text
