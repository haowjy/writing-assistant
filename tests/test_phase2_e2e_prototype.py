import importlib.util
import json
import sys
from pathlib import Path

import pytest


def _load_prototype_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "phase2" / "run_v5_e2e_prototype.py"
    spec = importlib.util.spec_from_file_location("run_v5_e2e_prototype", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_v5_e2e_prototype_synthetic(tmp_path: Path):
    import hashlib
    import numpy as np
    torch = pytest.importorskip("torch")
    from writing_assistant.phase2.slot_jepa_v5 import CharacterSheetJEPAV5
    from writing_assistant.priming.tags.jepa_metadata import validate_jepa_v2_metadata

    proto = _load_prototype_module()
    assert not hasattr(proto, "load_manifest_sheet_dataset")

    summary = proto.run_prototype(
        out_dir=tmp_path,
        d_0=64,
        num_characters=96,
        num_trajectories=40,
        epochs=6,
        dynamics_epochs=12,
        batch_size=16,
        lr=5e-4,
        dynamics_lr=3e-3,
        bootstrap_resamples=200,
        seed=42,
        device_name="cpu",
    )

    # C1: Mode explicitly labeled as synthetic_plumbing_check
    assert summary["mode"] == "synthetic_plumbing_check"
    assert summary["config"]["mode"] == "synthetic_plumbing_check"

    # Artifacts written cleanly
    summary_path = tmp_path / "prototype_summary.json"
    readme_path = tmp_path / "README.md"
    ckpt_path = tmp_path / "best_v5.pt"
    stage0_path = tmp_path / "stage0_vectors.npy"
    assert summary_path.is_file()
    readme_text = readme_path.read_text(encoding="utf-8")
    assert readme_path.is_file() and len(readme_text) > 200
    assert "synthetic_plumbing_check" in readme_text
    assert "asymmetric_diagnostic_not_parameter_matched" in readme_text
    assert ckpt_path.is_file()
    assert stage0_path.is_file()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["mode"] == "synthetic_plumbing_check"
    assert loaded_summary["checkpoint_v2_roundtrip"]["metadata_validation_passed"] is True

    # 1. Franchise/Setting Leakage Linear Probe (M4: asymmetric diagnostic + parameter counts)
    leak = summary["setting_leakage_probe"]
    assert leak["probe_type"] == "asymmetric_diagnostic_not_parameter_matched"
    assert leak["v5_slot_trainable_params"] > 0
    assert leak["v5_total_trainable_params"] > leak["v5_slot_trainable_params"]
    assert leak["flat512_trainable_params"] > 0
    assert 0.0 <= leak["v5_core_setting_probe_acc"] <= 1.0
    assert 0.0 <= leak["flat512_setting_probe_acc"] <= 1.0
    assert leak["v5_core_setting_probe_acc"] < leak["flat512_setting_probe_acc"]

    # 2. Counterfactual Slot-Swap Intervention Consistency
    swap = summary["counterfactual_slot_swap"]
    assert swap["core_preservation"] >= 0.9999
    assert swap["policy_preservation"] >= 0.9999
    assert swap["target_setting_acceptance"] > 0.5

    # 3. H4: Checkpoint schema_version=2 Round-Trip saved post-G4 + stage0_vectors.npy SHA-256 verified
    ckpt_info = summary["checkpoint_v2_roundtrip"]
    assert ckpt_info["saved_after_g4_dynamics"] is True
    assert ckpt_info["fresh_model_reload_passed"] is True
    assert ckpt_info["stage0_vectors_identity_verified"] is True
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["inference_metadata"]["schema_version"] == 2
    validate_jepa_v2_metadata(ckpt["inference_metadata"], ckpt["state_dict"])
    fresh = CharacterSheetJEPAV5(
        d_0=ckpt["inference_metadata"]["vector_identity"]["shape"][1],
        slot_names=tuple(ckpt["inference_metadata"]["slot_names"]),
    )
    fresh.load_state_dict(ckpt["state_dict"])
    stage0_arr = np.load(stage0_path)
    assert hashlib.sha256(np.ascontiguousarray(stage0_arr)).hexdigest() == (
        ckpt["inference_metadata"]["vector_identity"]["sha256"]
    )

    # 4. Macro / source-stratified early stopping + M4 param counts logged
    v5_tr = summary["v5_training"]
    assert v5_tr["trainable_params_slot_only"] == leak["v5_slot_trainable_params"]
    assert v5_tr["trainable_params_total"] == leak["v5_total_trainable_params"]
    assert v5_tr["early_stopping_criterion"] == "macro_unweighted_mean_across_sources"
    per_source = v5_tr["best_val_loss_by_source"]
    assert len(per_source) >= 2
    assert v5_tr["best_macro_val_loss"] == pytest.approx(
        sum(per_source.values()) / len(per_source), rel=1e-5
    )
    assert len(v5_tr["history"]) == v5_tr["epochs_run"]
    assert all("val_loss_by_source" in ep and "macro_val_loss" in ep for ep in v5_tr["history"])

    # 5. G4 Dynamics Smoke Evaluator produces valid bootstrap CIs and beats both controls
    g4 = summary["g4_dynamics_smoke"]
    assert "g4_gate_passed" not in g4
    assert g4["pool_scope"] == "same_source_deduplicated"
    assert g4["candidate_pool_size"] >= 50
    assert g4["skipped_queries"] == 0
    assert g4["min_observed_eligible_negatives"] >= 50
    for key in ("delta_vs_static_zt_nn", "delta_vs_shuffled_order"):
        ci = g4[key]
        assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]
    assert g4["beats_static_ci_gt_0"] is True
    assert g4["beats_shuffled_ci_gt_0"] is True
    assert g4["g4_smoke_diagnostic"]["passed"] is True
    assert g4["g4_smoke_diagnostic"]["is_promotion_gate"] is False


def test_load_accepted_trajectories_preserves_frozen_splits_and_rejects_overlap(tmp_path: Path):
    proto = _load_prototype_module()
    accepted = tmp_path / "accepted.jsonl"
    envelope_row = {
        "key": "k1",
        "story_id": "en/wikiplots:0",
        "franchise_component_id": "franchise:abc",
        "source_id": "wikiplots",
        "license_tier": "A_sharealike",
        "split": "pilot-dev",
        "arc_type": "StoryTrajectoryV1",
        "trajectory": {
            "story_id": "en/wikiplots:0",
            "franchise_component_id": "franchise:abc",
            "source_id": "wikiplots",
            "license_tier": "A_sharealike",
            "beats": [
                {"summary_only": "First beat summary."},
                {"summary_only": "Second beat summary."},
                {"summary_only": "Third beat summary."},
            ],
        },
    }
    flat_row = {
        "story_id": "en/wikiplots:1",
        "franchise_component_id": "franchise:def",
        "source_id": "wikiplots",
        "license_tier": "B_noncommercial",
        "split": "pilot-eval",
        "beats": [
            {"summary_only": "Alpha beat."},
            {"summary_only": "Beta beat."},
            {"summary_only": "Gamma beat."},
        ],
    }
    accepted.write_text(
        json.dumps(envelope_row) + "\n" + json.dumps(flat_row) + "\n",
        encoding="utf-8",
    )
    loaded = proto.load_accepted_trajectories(accepted, d_0=32)
    assert [(t.story_id, t.franchise_component_id, t.split, t.license_tier, t.beat_e0.shape) for t in loaded] == [
        ("en/wikiplots:0", "franchise:abc", "pilot-dev", "A_sharealike", (3, 32)),
        ("en/wikiplots:1", "franchise:def", "pilot-eval", "B_noncommercial", (3, 32)),
    ]

    # H2: _partition_pilot_franchises must NEVER reshuffle real extractor splits across seeds
    for seed in (0, 42, 999):
        dev, ev = proto._partition_pilot_franchises(loaded, seed=seed)
        assert [t.story_id for t in dev] == ["en/wikiplots:0"]
        assert [t.story_id for t in ev] == ["en/wikiplots:1"]

    # Missing split is rejected
    no_split = tmp_path / "no_split.jsonl"
    no_split.write_text(json.dumps({**flat_row, "split": None}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split"):
        proto.load_accepted_trajectories(no_split, d_0=32)

    # C_quarantine license_tier is rejected immediately
    quarantine = tmp_path / "quarantine.jsonl"
    quarantine.write_text(json.dumps({**flat_row, "license_tier": "C_quarantine"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="license_tier"):
        proto.load_accepted_trajectories(quarantine, d_0=32)

    # Missing/empty story_id or franchise_component_id is rejected
    for field in ("story_id", "franchise_component_id"):
        bad_id = tmp_path / f"bad_{field}.jsonl"
        bad_id.write_text(json.dumps({**flat_row, field: "   "}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=field):
            proto.load_accepted_trajectories(bad_id, d_0=32)

    # Envelope vs nested trajectory ID disagreement is rejected
    for field, bad_val in (
        ("story_id", "en/wikiplots:999"),
        ("franchise_component_id", "franchise:conflict"),
        ("license_tier", "A_permissive"),
    ):
        mismatch = tmp_path / f"mismatch_{field}.jsonl"
        bad_env = {**envelope_row, "trajectory": {**envelope_row["trajectory"], field: bad_val}}
        mismatch.write_text(json.dumps(bad_env) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="mismatch"):
            proto.load_accepted_trajectories(mismatch, d_0=32)

    # Duplicate story_id is rejected
    dup_path = tmp_path / "dup.jsonl"
    dup_path.write_text(json.dumps(flat_row) + "\n" + json.dumps(flat_row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate story_id"):
        proto.load_accepted_trajectories(dup_path, d_0=32)

    # Cross-split franchise_component_id overlap is rejected
    overlap_path = tmp_path / "overlap.jsonl"
    overlap_row = {**flat_row, "franchise_component_id": "franchise:abc", "split": "pilot-eval"}
    overlap_path.write_text(
        json.dumps(envelope_row) + "\n" + json.dumps(overlap_row) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap"):
        proto.load_accepted_trajectories(overlap_path, d_0=32)


def test_mixed_real_trajectories_propagates_license_tier_and_mode(tmp_path: Path):
    import hashlib
    torch = pytest.importorskip("torch")
    from writing_assistant.priming.tags.jepa_metadata import validate_jepa_v2_metadata

    proto = _load_prototype_module()
    accepted = tmp_path / "accepted.jsonl"
    rows = []
    for split, prefix in (("pilot-dev", "dev"), ("pilot-eval", "ev")):
        for i in range(4):
            rows.append({
                "story_id": f"moviesum:{prefix}_{i}",
                "franchise_component_id": f"fr_{prefix}_{i}",
                "source_id": "moviesum",
                "license_tier": "B_noncommercial",
                "split": split,
                "trajectory": {
                    "story_id": f"moviesum:{prefix}_{i}",
                    "franchise_component_id": f"fr_{prefix}_{i}",
                    "source_id": "moviesum",
                    "license_tier": "B_noncommercial",
                    "beats": [
                        {"summary_only": f"{prefix} story {i} beat {b} unfolds."}
                        for b in range(5)
                    ],
                },
            })
    accepted.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    expected_sha = hashlib.sha256(accepted.read_bytes()).hexdigest()

    out_dir = tmp_path / "out"
    summary = proto.run_prototype(
        out_dir=out_dir,
        d_0=64,
        num_characters=64,
        epochs=2,
        dynamics_epochs=2,
        batch_size=16,
        bootstrap_resamples=50,
        min_eligible_negatives=10,
        seed=42,
        device_name="cpu",
        trajectories_path=accepted,
    )
    assert summary["mode"] == "mixed_real_trajectories"
    assert summary["config"]["mode"] == "mixed_real_trajectories"
    assert summary["trajectory_sources"] == ["moviesum"]
    assert summary["trajectory_sha256"] == expected_sha

    ckpt = torch.load(out_dir / "best_v5.pt", map_location="cpu", weights_only=False)
    meta = ckpt["inference_metadata"]
    validate_jepa_v2_metadata(meta, ckpt["state_dict"])
    assert "B_noncommercial" in meta["license_tiers"]
    assert meta["trajectory_sources"] == ["moviesum"]
    assert meta["trajectory_sha256"] == expected_sha


def test_synthetic_g4_disjoint_templates_and_min_eligible_negatives():
    torch = pytest.importorskip("torch")
    from writing_assistant.phase2.slot_jepa_v5 import CharacterSheetJEPAV5

    proto = _load_prototype_module()
    trajs = proto.build_synthetic_trajectories(num_stories=40, d_0=64, seed=42)
    dev, ev = proto._partition_pilot_franchises(trajs, seed=42)
    dev_hashes = {beat.tobytes() for t in dev for beat in t.beat_e0}
    eval_hashes = {beat.tobytes() for t in ev for beat in t.beat_e0}
    assert dev_hashes.isdisjoint(eval_hashes), "Found byte-identical beat vectors between pilot-dev and pilot-eval"

    # H5: Insufficient eligible negatives (<50) must skip queries and fail the G4 smoke diagnostic
    tiny_trajs = proto.build_synthetic_trajectories(num_stories=8, d_0=64, seed=42)
    model = CharacterSheetJEPAV5(d_0=64)
    g4_tiny = proto.run_g4_dynamics_smoke(
        model,
        tiny_trajs,
        epochs=1,
        lr=1e-3,
        bootstrap_resamples=50,
        seed=42,
        device=torch.device("cpu"),
        min_eligible_negatives=50,
    )
    assert "g4_gate_passed" not in g4_tiny
    assert g4_tiny["skipped_queries"] > 0
    assert g4_tiny["g4_smoke_diagnostic"]["passed"] is False
    assert g4_tiny["g4_smoke_diagnostic"]["is_promotion_gate"] is False

    # #5: Cross-source negatives are excluded and duplicate beat hashes are deduplicated
    import numpy as np

    def _make_traj(sid, fr, src, split, texts):
        vecs = np.stack([proto.hash_ngram_embed(t, 64) for t in texts], axis=0).astype(np.float32)
        hashes = tuple(proto._beat_content_hash(t) for t in texts)
        return proto.TrajectoryRecord(sid, fr, vecs, split=split, source_id=src, beat_hashes=hashes)

    mixed = [
        _make_traj("d1", "fd1", "src_a", "pilot-dev", ["dev a0", "dev a1", "dev a2", "dev a3"]),
        _make_traj("d2", "fd2", "src_a", "pilot-dev", ["dev b0", "dev b1", "dev b2", "dev b3"]),
        # src_a eval has 1 story with 4 beats + 1 duplicate story with identical beats -> 0 unique other-story negatives!
        _make_traj("e1", "fe1", "src_a", "pilot-eval", ["ea0", "ea1", "ea2", "ea3"]),
        _make_traj("e2", "fe2", "src_a", "pilot-eval", ["ea0", "ea1", "ea2", "ea3"]),
        # src_b eval has 20 unique beats, which MUST NOT leak into src_a's negative pool
        _make_traj("e3", "fe3", "src_b", "pilot-eval", [f"eb_{k}" for k in range(20)]),
    ]
    g4_iso = proto.run_g4_dynamics_smoke(
        model, mixed, epochs=1, lr=1e-3, bootstrap_resamples=20, seed=42,
        device=torch.device("cpu"), min_eligible_negatives=5,
    )
    # Queries for e1/e2 in src_a have at most 1 unique eligible negative (after deduplication), so they must be skipped
    assert g4_iso["min_observed_eligible_negatives"] <= 1
    assert g4_iso["skipped_queries"] >= 4
