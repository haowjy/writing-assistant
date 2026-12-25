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
    torch = pytest.importorskip("torch")
    from writing_assistant.priming.tags.jepa_metadata import validate_jepa_v2_metadata

    proto = _load_prototype_module()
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

    # Artifacts written cleanly
    summary_path = tmp_path / "prototype_summary.json"
    readme_path = tmp_path / "README.md"
    ckpt_path = tmp_path / "best_v5.pt"
    assert summary_path.is_file()
    assert readme_path.is_file() and len(readme_path.read_text(encoding="utf-8")) > 200
    assert ckpt_path.is_file()
    loaded_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert loaded_summary["checkpoint_v2_roundtrip"]["metadata_validation_passed"] is True

    # 1. Franchise/Setting Leakage Linear Probe: v5 core leaks less than Flat 512d baseline
    leak = summary["setting_leakage_probe"]
    assert 0.0 <= leak["v5_core_setting_probe_acc"] <= 1.0
    assert 0.0 <= leak["flat512_setting_probe_acc"] <= 1.0
    assert leak["v5_core_setting_probe_acc"] < leak["flat512_setting_probe_acc"]

    # 2. Counterfactual Slot-Swap Intervention Consistency
    swap = summary["counterfactual_slot_swap"]
    assert swap["core_preservation"] >= 0.9999
    assert swap["policy_preservation"] >= 0.9999
    assert swap["target_setting_acceptance"] > 0.5

    # 3. Checkpoint schema_version=2 Round-Trip
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    assert ckpt["inference_metadata"]["schema_version"] == 2
    validate_jepa_v2_metadata(ckpt["inference_metadata"], ckpt["state_dict"])

    # 4. Macro / source-stratified early stopping logged per source
    v5_tr = summary["v5_training"]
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
    assert g4["candidate_pool_size"] >= 50
    for key in ("delta_vs_static_zt_nn", "delta_vs_shuffled_order"):
        ci = g4[key]
        assert ci["ci95_low"] <= ci["mean"] <= ci["ci95_high"]
    assert g4["beats_static_ci_gt_0"] is True
    assert g4["beats_shuffled_ci_gt_0"] is True
    assert g4["g4_gate_passed"] is True


def test_load_accepted_trajectories_reads_extractor_envelope(tmp_path: Path):
    proto = _load_prototype_module()
    accepted = tmp_path / "accepted.jsonl"
    envelope_row = {
        "key": "k1",
        "story_id": "en/wikiplots:0",
        "franchise_component_id": "franchise:abc",
        "arc_type": "StoryTrajectoryV1",
        "trajectory": {
            "story_id": "en/wikiplots:0",
            "franchise_component_id": "franchise:abc",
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
    assert [(t.story_id, t.franchise_component_id, t.beat_e0.shape) for t in loaded] == [
        ("en/wikiplots:0", "franchise:abc", (3, 32)),
        ("en/wikiplots:1", "franchise:def", (3, 32)),
    ]
