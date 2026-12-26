"""Fast CPU tests for Wave 2 Lane 2 head-to-head JEPA ablation harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")

from writing_assistant.phase2 import (
    CHECKPOINT_SCHEMA_VERSION,
    VARIANT_NAMES,
    AblationConfig,
    Flat512TCLeWMVariant,
    JEPAAblationModel,
    LRC2StreamVariant,
    MacroEarlyStopper,
    build_ablation_model,
    build_synthetic_ablation_dataset,
    compute_macro_source_metric,
    compute_slot_provenance,
    evaluate_ablation_decision,
    has_per_id_residual_table,
    is_real_semantic_embedder,
    load_ablation_trajectories,
    render_ablation_summary_md,
    run_ablation_suite,
)
from writing_assistant.phase2.character_sheet import ALL_SLOT_NAMES, CORE_SLOT_NAMES
from writing_assistant.phase2.jepa_ablations import (
    WORLD_SLOT_NAMES,
    _evaluate_heldout_representation,
    _reseed_dynamics_modules,
    _train_representation,
)
from writing_assistant.phase2.lineage import LineageViolationError


def _load_cli_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "phase2" / "run_v5_ablations.py"
    spec = importlib.util.spec_from_file_location("run_v5_ablations", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_four_variants_build_parameter_budget_no_residual_tables_and_forward_backward():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        param_counts: dict[str, int] = {}
        x = torch.randn(6, len(ALL_SLOT_NAMES), 64)
        valid = torch.ones(6, len(ALL_SLOT_NAMES), dtype=torch.bool)
        valid[:, ALL_SLOT_NAMES.index("tone_register")] = False
        masked = torch.zeros_like(valid)
        masked[:, ALL_SLOT_NAMES.index("socioeconomic_background")] = True
        target_axis = torch.randn(6, 64)
        beat_prefix = torch.randn(6, 4, 64)

        for name in VARIANT_NAMES:
            model = build_ablation_model(name, d_0=64)
            assert model.variant_name == name
            assert not has_per_id_residual_table(model), f"{name} must not have nn.Embedding tables"
            p_count = model.parameter_count()
            assert p_count > 0
            param_counts[name] = p_count

            enc = model.encode(x, valid)
            assert {"full", "world", "non_world"}.issubset(enc.keys())
            for tensor in (enc["full"], enc["world"], enc["non_world"]):
                assert tensor.shape[0] == 6 and torch.isfinite(tensor).all()

            atoms, weights = model.predict_next_beat(beat_prefix)
            assert atoms.shape == (6, 6, 512)
            assert weights.shape == (6, 6)
            assert torch.allclose(weights.sum(dim=-1), torch.ones(6), atol=1e-5)

            swapped = model.swap_axis(x, target_axis, valid_mask=valid)
            for k in ("pre_world", "post_world", "pre_non_world", "post_non_world", "swapped_full"):
                assert k in swapped and torch.isfinite(swapped[k]).all()

            loss = model.representation_step_loss(x, masked, valid)
            assert torch.isfinite(loss)
            loss.backward()
            grad_nonzero = any(
                p.grad is not None and p.grad.count_nonzero().item() > 0
                for p in model.parameters()
                if p.requires_grad
            )
            assert grad_nonzero, f"{name} had zero gradients on backward"

        # Matched parameter budget check: all 4 variants share the same backbone capacity
        ratio = max(param_counts.values()) / min(param_counts.values())
        assert ratio <= 1.25, f"Parameter budget mismatch across variants: {param_counts}"
    finally:
        torch.set_num_threads(threads)


def test_macro_source_stratified_early_stopping_equal_weight_on_90_10_skew():
    # 90 examples from dominant_src (loss 0.2) + 10 examples from minority_src (loss 2.0)
    # Weighted mean would be 0.38; unweighted macro mean MUST be (0.2 + 2.0) / 2 = 1.10
    scores_ep1 = [0.2] * 90 + [2.0] * 10
    sources = ["dominant_src"] * 90 + ["minority_src"] * 10
    macro1, by_src1 = compute_macro_source_metric(scores_ep1, sources)
    assert by_src1 == pytest.approx({"dominant_src": 0.2, "minority_src": 2.0})
    assert macro1 == pytest.approx(1.10)

    # Epoch 2: dominant improves slightly (0.2 -> 0.1), minority degrades (2.0 -> 2.3).
    # Weighted mean drops (0.38 -> 0.32), but macro mean worsens (1.10 -> 1.20), so MUST NOT improve!
    scores_ep2 = [0.1] * 90 + [2.3] * 10
    macro2, by_src2 = compute_macro_source_metric(scores_ep2, sources)
    assert macro2 == pytest.approx(1.20)

    dummy = torch.nn.Linear(4, 2)
    stopper = MacroEarlyStopper(patience=2)
    imp1, stop1 = stopper.step(1, by_src1, dummy)
    assert imp1 is True and stop1 is False
    imp2, stop2 = stopper.step(2, by_src2, dummy)
    assert imp2 is False and stop2 is False
    imp3, stop3 = stopper.step(3, by_src2, dummy)
    assert imp3 is False and stop3 is True
    assert stopper.best_epoch == 1


def test_flat_512_steering_fits_strictly_on_dev_never_eval():
    torch.manual_seed(0)
    model = Flat512TCLeWMVariant(d_0=32)
    dev_e0 = torch.randn(16, len(ALL_SLOT_NAMES), 32)
    dev_valid = torch.ones(16, len(ALL_SLOT_NAMES), dtype=torch.bool)
    dev_labels = torch.arange(16) % 4

    with pytest.raises(ValueError, match="strictly on 'dev'"):
        model.fit_steering_directions(dev_e0, dev_valid, dev_labels, split_name="eval")

    info = model.fit_steering_directions(dev_e0, dev_valid, dev_labels, split_name="dev")
    assert info["fitted_split"] == "dev"
    assert info["n_dev_samples"] == 16
    assert model.steering_fitted_split == "dev"
    centroids_before = {k: v.clone() for k, v in model._steering_centroids.items()}
    assert model._world_basis is not None
    basis_before = model._world_basis.clone()

    # Running encode/swap on eval tensors must never mutate dev-fitted steering directions
    eval_e0 = torch.randn(8, len(ALL_SLOT_NAMES), 32) * 5.0
    eval_valid = torch.ones(8, len(ALL_SLOT_NAMES), dtype=torch.bool)
    enc = model.encode(eval_e0, eval_valid)
    # Flat baseline must expose unprojected flat vector for leakage probe (no dev-label nullspace gaming)
    assert torch.equal(enc["non_world"], enc["full"])
    _ = model.swap_axis(eval_e0, torch.randn(8, 32), valid_mask=eval_valid)
    for k, prev in centroids_before.items():
        assert torch.equal(model._steering_centroids[k], prev)
    assert torch.equal(model._world_basis, basis_before)


def test_cli_synthetic_mode_end_to_end(tmp_path: Path):
    cli = _load_cli_module()
    out_dir = tmp_path / "ablation_out"
    rc = cli.main([
        "--mode", "synthetic",
        "--out", str(out_dir),
        "--d0", "32",
        "--num-characters", "48",
        "--num-trajectories", "24",
        "--epochs", "2",
        "--dynamics-epochs", "2",
        "--batch-size", "16",
        "--min-eligible-negatives", "5",
        "--seed", "42",
    ])
    assert rc == 0

    report_path = out_dir / "ablation_report.json"
    summary_path = out_dir / "ablation_summary.md"
    assert report_path.is_file()
    assert summary_path.is_file()

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["mode"] == "synthetic"
    assert report["lineage"]["build_track"] == "v5-open"
    assert report["lineage"]["quarantine_checked"] is True
    assert set(report["variants"].keys()) == set(VARIANT_NAMES)

    for vname in VARIANT_NAMES:
        v = report["variants"][vname]
        assert v["budget_report"]["parameter_count"] > 0
        assert v["budget_report"]["best_epoch"] >= 1
        assert v["budget_report"]["has_per_id_residual_table"] is False
        lk = v["franchise_leakage_invariance"]
        assert lk["status"] == "ok"
        assert 0.0 <= lk["probe_accuracy"] <= 1.0
        assert 0.0 <= lk["franchise_leakage_acc"] <= 1.0
        assert 0.0 <= lk["source_leakage_acc"] <= 1.0
        assert 0.0 <= lk["setting_leakage_acc"] <= 1.0
        assert lk["franchise_probe_target"] == "franchise_id"
        assert lk["n_eligible_franchise_queries"] > 0
        sw = v["counterfactual_swap_transfer"]
        assert "swap_transfer_score" in sw
        assert "wrong_target_control" in sw
        dy = v["dynamics_forecast_lift"]
        assert dy["status"] == "ok"
        assert dy["dynamics_update_steps"] > 0
        assert dy["eligible_queries"] > 0
        assert "energy_score_lift_vs_negatives" in dy
        assert "cosine_lift_vs_negatives" in dy

    assert "slot_model_justified" in report["decision"]
    assert "recommendation" in report["decision"]
    summary_md = summary_path.read_text(encoding="utf-8")
    for vname in VARIANT_NAMES:
        assert vname in summary_md


def _write_trajectories_jsonl(path: Path, license_tier: str) -> None:
    rows = []
    for split, prefix in (("pilot-dev", "dev"), ("pilot-eval", "ev")):
        for i in range(4):
            rows.append({
                "story_id": f"src:{prefix}_{i}",
                "franchise_component_id": f"fr_{prefix}_{i}",
                "source_id": "wikiplots",
                "license_tier": license_tier,
                "split": split,
                "trajectory": {
                    "story_id": f"src:{prefix}_{i}",
                    "franchise_component_id": f"fr_{prefix}_{i}",
                    "source_id": "wikiplots",
                    "license_tier": license_tier,
                    "beats": [
                        {"summary_only": f"{prefix} story {i} beat {b} unfolds cleanly."}
                        for b in range(5)
                    ],
                },
            })
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_trajectories_rejects_quarantine_and_propagates_lineage(tmp_path: Path):
    # 1. Fail-closed on C_quarantine
    quarantine_path = tmp_path / "quarantine.jsonl"
    _write_trajectories_jsonl(quarantine_path, "C_quarantine")
    with pytest.raises(LineageViolationError, match="C_quarantine"):
        load_ablation_trajectories(quarantine_path, d_0=32)

    # 2. B_noncommercial propagates v5-research into report
    research_path = tmp_path / "research.jsonl"
    _write_trajectories_jsonl(research_path, "B_noncommercial")
    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        variants=("v5_slots_6", "flat_512_tclewm"),
    )
    rep_research = run_ablation_suite(
        cfg, trajectories_path=research_path, allow_synthetic_smoke=True
    )
    assert rep_research["mode"] == "trajectories"
    assert rep_research["lineage"]["build_track"] == "v5-research"
    assert "B_noncommercial" in rep_research["lineage"]["license_tiers"]
    assert rep_research["lineage"]["trajectory_sha256"] is not None

    # 3. Tier A only propagates v5-open
    open_path = tmp_path / "open.jsonl"
    _write_trajectories_jsonl(open_path, "A_permissive")
    rep_open = run_ablation_suite(
        cfg, trajectories_path=open_path, allow_synthetic_smoke=True
    )
    assert rep_open["lineage"]["build_track"] == "v5-open"
    assert rep_open["lineage"]["license_tiers"] == ["A_permissive", "A_sharealike"]


def test_decision_rule_flags_baseline_when_slots_do_not_win():
    mock_results = {
        "v5_slots_11": {
            "counterfactual_swap_transfer": {"swap_transfer_score": 0.40},
            "franchise_leakage_invariance": {"probe_accuracy": 0.45},
        },
        "v5_slots_6": {
            "counterfactual_swap_transfer": {"swap_transfer_score": 0.42},
            "franchise_leakage_invariance": {"probe_accuracy": 0.40},
        },
        "lrc_2stream": {
            "counterfactual_swap_transfer": {"swap_transfer_score": 0.55},
            "franchise_leakage_invariance": {"probe_accuracy": 0.30},
        },
        "flat_512_tclewm": {
            "counterfactual_swap_transfer": {"swap_transfer_score": 0.35},
            "franchise_leakage_invariance": {"probe_accuracy": 0.50},
        },
    }
    verdict = evaluate_ablation_decision(mock_results)
    assert verdict["slot_model_justified"] is False
    assert verdict["winning_slot_variant"] is None
    assert verdict["winning_baseline_if_not_justified"] == "lrc_2stream"

    # When v5_slots_11 is dropped (Wave 3), recommendation lists only evaluated slot variants.
    wave3_mock = {k: v for k, v in mock_results.items() if k != "v5_slots_11"}
    verdict_w3 = evaluate_ablation_decision(wave3_mock)
    assert verdict_w3["slot_model_justified"] is False
    assert "v5_slots_6" in verdict_w3["recommendation"]
    assert "v5_slots_11" not in verdict_w3["recommendation"]


def test_c3_canonical_lineage_rejects_relabeled_quarantine_even_short_and_unknown_sources(tmp_path: Path):
    # 1. ja/pixiv-dic-202506 relabeled A_permissive with < 3 beats MUST still raise LineageViolationError
    relabelled_path = tmp_path / "pixiv_relabelled_short.jsonl"
    rows = [
        {
            "story_id": "pixiv:short_0",
            "franchise_component_id": "fr_pixiv_0",
            "source_id": "ja/pixiv-dic-202506",
            "license_tier": "A_permissive",
            "split": "pilot-dev",
            "trajectory": {
                "beats": [{"summary_only": "Only one beat should not bypass quarantine."}],
            },
        }
    ]
    relabelled_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    with pytest.raises(LineageViolationError, match="C_quarantine"):
        load_ablation_trajectories(relabelled_path, d_0=32)

    # 2. Unknown / unregistered source MUST be rejected fail-closed (never allowed as v5-open)
    unknown_path = tmp_path / "unknown_source.jsonl"
    unknown_rows = []
    for split, prefix in (("pilot-dev", "dev"), ("pilot-eval", "ev")):
        for i in range(2):
            unknown_rows.append({
                "story_id": f"mystery:{prefix}_{i}",
                "franchise_component_id": f"fr_{prefix}_{i}",
                "source_id": "unregistered/mystery-corpus",
                "license_tier": "A_permissive",
                "split": split,
                "trajectory": {
                    "beats": [{"summary_only": f"Beat {b} of {prefix} {i}."} for b in range(4)],
                },
            })
    unknown_path.write_text("\n".join(json.dumps(r) for r in unknown_rows) + "\n", encoding="utf-8")
    with pytest.raises(LineageViolationError, match="unregistered"):
        load_ablation_trajectories(unknown_path, d_0=32)


def test_h7_lrc_2stream_zero_sensitivity_in_free_residual_when_world_masked():
    torch.manual_seed(7)
    model = LRC2StreamVariant(d_0=32)
    model.eval()

    x1 = torch.randn(4, len(ALL_SLOT_NAMES), 32)
    x2 = x1.clone()
    world_indices = [ALL_SLOT_NAMES.index(s) for s in WORLD_SLOT_NAMES]
    x2[:, world_indices] = torch.randn(4, len(world_indices), 32) * 10.0 + 5.0
    valid = torch.ones(4, len(ALL_SLOT_NAMES), dtype=torch.bool)

    with torch.no_grad():
        enc1 = model.encode(x1, valid, mask_world=True)
        enc2 = model.encode(x2, valid, mask_world=True)
        core_diff = (enc1["character_core"] - enc2["character_core"]).norm().item()
        res_diff = (enc1["free_residual"] - enc2["free_residual"]).norm().item()
        assert core_diff == 0.0, f"Expected exact 0.0 core diff, got {core_diff}"
        assert res_diff == 0.0, f"Expected exact 0.0 free_residual diff, got {res_diff}"

        # Also verify the predicted world token under world-masking has exact 0.0 sensitivity to x[:, world]
        mask = torch.zeros((4, 3), dtype=torch.bool)
        mask[:, 1] = True
        _, p_world_1, _ = model._predict_streams(
            enc1["character_core"], enc1["world_context"], enc1["free_residual"], mask
        )
        _, p_world_2, _ = model._predict_streams(
            enc2["character_core"], enc2["world_context"], enc2["free_residual"], mask
        )
        pred_diff = (p_world_1 - p_world_2).norm().item()
        assert pred_diff == 0.0, f"Expected exact 0.0 p_world diff when world masked, got {pred_diff}"


def test_m8_reversing_trajectory_input_order_gives_identical_energy_score_lift(tmp_path: Path):
    fwd_path = tmp_path / "fwd.jsonl"
    rev_path = tmp_path / "rev.jsonl"

    rows = []
    for split, prefix in (("pilot-dev", "dev"), ("pilot-eval", "ev")):
        for i in range(6):
            rows.append({
                "story_id": f"src:{prefix}_{i:02d}",
                "franchise_component_id": f"fr_{prefix}_{i:02d}",
                "source_id": "wikiplots",
                "license_tier": "A_sharealike",
                "split": split,
                "trajectory": {
                    "beats": [
                        {"summary_only": f"{prefix} arc {i} scene {b} with distinct detail {i * 11 + b}."}
                        for b in range(5)
                    ],
                },
            })
    fwd_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    rev_path.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")

    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        epochs=1,
        dynamics_epochs=2,
        batch_size=4,
        min_eligible_negatives=5,
        seed=13,
        variants=("v5_slots_6",),
    )
    rep_fwd = run_ablation_suite(cfg, trajectories_path=fwd_path, allow_synthetic_smoke=True)
    rep_rev = run_ablation_suite(cfg, trajectories_path=rev_path, allow_synthetic_smoke=True)
    dy_fwd = rep_fwd["variants"]["v5_slots_6"]["dynamics_forecast_lift"]
    dy_rev = rep_rev["variants"]["v5_slots_6"]["dynamics_forecast_lift"]
    assert dy_fwd["status"] == "ok" and dy_rev["status"] == "ok"
    assert dy_fwd["energy_score_lift_vs_negatives"] == pytest.approx(
        dy_rev["energy_score_lift_vs_negatives"], abs=1e-6
    )
    assert dy_fwd["cosine_lift_vs_negatives"] == pytest.approx(
        dy_rev["cosine_lift_vs_negatives"], abs=1e-6
    )


def test_m9_zero_eligible_queries_marks_dynamics_unavailable_not_zero():
    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        num_trajectories=12,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=9999,
        seed=42,
        variants=("v5_slots_6", "flat_512_tclewm"),
    )
    report = run_ablation_suite(cfg, allow_synthetic_smoke=True)
    for vname in cfg.variants:
        dy = report["variants"][vname]["dynamics_forecast_lift"]
        assert dy["status"] == "unavailable"
        assert dy["unavailable_reason"] is not None
        assert dy["eligible_queries"] == 0
        assert dy["skipped_queries"] > 0
        assert dy["energy_score"] is None
        assert dy["energy_score_lift_vs_negatives"] is None
        assert dy["cosine_lift_vs_negatives"] is None
        assert dy["recall_at_10"] is None
    assert set(report["decision"]["dynamics_unavailable_variants"]) == set(cfg.variants)
    assert report["decision"]["warnings"]
    md = render_ablation_summary_md(report)
    assert "N/A" in md


def test_h5_dataset_preserves_disjoint_franchise_ids_for_eval_nn_probe():
    ds = build_synthetic_ablation_dataset(num_characters=48, num_trajectories=12, d_0=32, seed=42)
    assert len(ds.franchise_ids) == 48
    assert ds.train_franchise_ids and ds.dev_franchise_ids and ds.eval_franchise_ids
    assert set(ds.train_franchise_ids).isdisjoint(ds.dev_franchise_ids)
    assert set(ds.train_franchise_ids).isdisjoint(ds.eval_franchise_ids)
    assert set(ds.dev_franchise_ids).isdisjoint(ds.eval_franchise_ids)
    assert len(ds.train_franchise_ids) + len(ds.dev_franchise_ids) + len(ds.eval_franchise_ids) == 48


def test_m9_zero_representation_update_steps_withholds_verdict_and_warns():
    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        num_trajectories=12,
        epochs=2,
        dynamics_epochs=1,
        batch_size=3,  # < min batch size (4) => zero representation update steps
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6", "flat_512_tclewm"),
    )
    report = run_ablation_suite(cfg, allow_synthetic_smoke=True)
    for vname in cfg.variants:
        v = report["variants"][vname]
        assert v["training"]["status"] == "unavailable"
        assert v["training"]["representation_update_steps"] == 0
        assert v["training"]["best_epoch"] is None
        assert v["budget_report"]["best_epoch"] is None
        assert v["budget_report"]["representation_update_steps"] == 0
        assert v["counterfactual_swap_transfer"]["status"] == "unavailable"
        assert v["counterfactual_swap_transfer"]["swap_transfer_score"] is None
        assert v["franchise_leakage_invariance"]["status"] == "unavailable"
        assert v["franchise_leakage_invariance"]["franchise_leakage_acc"] is None

    decision = report["decision"]
    assert decision["verdict"] == "unavailable"
    assert decision["recommended_variant"] is None
    assert decision["slot_model_justified"] is None
    assert set(decision["representation_unavailable_variants"]) == set(cfg.variants)
    assert decision["warnings"]
    md = render_ablation_summary_md(report)
    assert "N/A" in md
    assert "unavailable" in md


def test_h5_zero_eligible_franchise_queries_withholds_verdict_and_warns():
    cfg = AblationConfig(
        d_0=32,
        num_characters=16,
        num_trajectories=12,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        seed=42,
    )
    report = run_ablation_suite(cfg, allow_synthetic_smoke=True)
    for vname in cfg.variants:
        v = report["variants"][vname]
        assert v["training"]["representation_update_steps"] >= 1
        lk = v["franchise_leakage_invariance"]
        assert lk["n_eligible_franchise_queries"] == 0
        assert lk["status"] == "unavailable"
        assert lk["unavailable_reason"] == "zero_eligible_eval_franchise_queries"
        assert lk["franchise_leakage_acc"] is None
        assert lk["probe_accuracy"] is None
        assert lk["franchise_chance_accuracy"] is None
        assert lk["excess_over_chance"] is None

    decision = report["decision"]
    assert decision["verdict"] == "unavailable"
    assert decision["recommended_variant"] is None
    assert decision["slot_model_justified"] is None
    assert set(decision["representation_unavailable_variants"]) == set(cfg.variants)
    assert any("zero eligible eval franchise queries" in w for w in decision["warnings"])
    md = render_ablation_summary_md(report)
    assert "N/A" in md
    assert "unavailable" in md


def test_wave31_no_fake_story_context_stuffing_and_decoupled_beat_only_dynamics():
    assert not hasattr(JEPAAblationModel, "_build_story_context_sheet")
    assert not hasattr(JEPAAblationModel, "encode_story_context_rep")
    assert not hasattr(JEPAAblationModel, "encode_story_context_control")
    for name in VARIANT_NAMES:
        model = build_ablation_model(name, d_0=32)
        assert not hasattr(model, "_build_story_context_sheet")
        assert not hasattr(model, "rep_to_ctrl")
        prefix = torch.randn(4, 3, 32)
        atoms, weights = model.predict_next_beat(prefix)
        assert atoms.shape == (4, 6, 512)
        assert weights.shape == (4, 6)

    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        num_trajectories=16,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6", "lrc_2stream"),
    )
    report = run_ablation_suite(cfg, allow_synthetic_smoke=True)
    prov = report["input_provenance"]
    assert prov["dynamics_conditioning_mode"] == "beat_only"
    assert prov["fake_story_context_stuffing"] is False
    for vname in cfg.variants:
        dy = report["variants"][vname]["dynamics_forecast_lift"]
        assert dy["dynamics_conditioning_mode"] == "beat_only"
        assert dy["fake_story_context_stuffing"] is False


def test_wave31_fail_closed_provenance_guards_on_synthetic_hash_and_duplicate_slots():
    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        num_trajectories=16,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6",),
    )

    # 1. dataset=None fails closed when allow_synthetic_smoke=False (default)
    with pytest.raises(ValueError, match="dataset is None"):
        run_ablation_suite(cfg)

    # 2. Synthetic character dataset fails closed when allow_synthetic_smoke=False
    synth_ds = build_synthetic_ablation_dataset(num_characters=48, num_trajectories=16, d_0=32, seed=42)
    with pytest.raises(ValueError, match="character_data_kind"):
        run_ablation_suite(cfg, dataset=synth_ds)

    # 3. Real character dataset with hash embedder fails closed when allow_synthetic_smoke=False
    synth_ds.character_data_kind = "real"
    synth_ds.embedder_spec = "hash:32"
    with pytest.raises(ValueError, match="hash_ngram_embed"):
        run_ablation_suite(cfg, dataset=synth_ds)

    # 4. Real character dataset + real embedder spec, but duplicated cross-slot vectors -> fails closed
    dup_e0 = synth_ds.e0.copy()
    for j in range(1, dup_e0.shape[1]):
        dup_e0[:, j] = dup_e0[:, 0]
    synth_ds.e0 = dup_e0
    synth_ds.valid_mask[:] = True
    synth_ds.embedder_spec = "hf:BAAI/bge-m3"
    synth_ds.slot_provenance = compute_slot_provenance(synth_ds.e0, synth_ds.valid_mask)
    assert synth_ds.slot_provenance["overall_cross_slot_non_duplicate_pct"] < 95.0
    with pytest.raises(ValueError, match="overall_cross_slot_non_duplicate_pct"):
        run_ablation_suite(cfg, dataset=synth_ds)


def test_h1_h2_recomputes_live_vector_provenance_and_rejects_zero_nan_inf_or_empty_text():
    import numpy as np

    cfg = AblationConfig(
        d_0=32,
        num_characters=24,
        num_trajectories=12,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6",),
    )

    # H1: Tamper live vectors to be cross-slot duplicates while leaving cached slot_provenance at 100%
    ds_tampered = build_synthetic_ablation_dataset(num_characters=24, num_trajectories=12, d_0=32, seed=42)
    ds_tampered.character_data_kind = "real"
    ds_tampered.embedder_spec = "hf:BAAI/bge-m3"
    assert ds_tampered.slot_provenance is not None
    assert ds_tampered.slot_provenance["overall_cross_slot_non_duplicate_pct"] == pytest.approx(100.0)
    for j in range(1, ds_tampered.e0.shape[1]):
        ds_tampered.e0[:, j] = ds_tampered.e0[:, 0]
    ds_tampered.valid_mask[:] = True
    # Cached provenance still claims 100%, but suite MUST recompute live vector provenance and fail closed.
    with pytest.raises(ValueError, match="overall_cross_slot_non_duplicate_pct"):
        run_ablation_suite(cfg, dataset=ds_tampered)

    # H1: Non-finite cached overall_cross_slot_non_duplicate_pct fails closed
    ds_nan_prov = build_synthetic_ablation_dataset(num_characters=24, num_trajectories=12, d_0=32, seed=42)
    ds_nan_prov.character_data_kind = "real"
    ds_nan_prov.embedder_spec = "hf:BAAI/bge-m3"
    assert ds_nan_prov.slot_provenance is not None
    ds_nan_prov.slot_provenance["overall_cross_slot_non_duplicate_pct"] = float("nan")
    with pytest.raises(ValueError, match="overall_cross_slot_non_duplicate_pct"):
        run_ablation_suite(cfg, dataset=ds_nan_prov)

    # H2: Zero, NaN, and Inf observed vectors are flagged and never counted as distinct/non-duplicate
    e0 = np.random.default_rng(0).normal(size=(4, len(ALL_SLOT_NAMES), 16)).astype(np.float32)
    valid = np.ones((4, len(ALL_SLOT_NAMES)), dtype=bool)
    e0[0, 0] = 0.0
    e0[1, 1, 0] = np.nan
    e0[2, 2, 0] = np.inf
    slot_texts = [{s: f"char_{i}_slot_{s}" for s in ALL_SLOT_NAMES} for i in range(4)]
    slot_texts[3][ALL_SLOT_NAMES[0]] = "   "  # empty observed text

    prov = compute_slot_provenance(e0, valid, slot_texts=slot_texts)
    assert prov["invalid_observed_vector_count"] == 3
    assert prov["empty_observed_text_count"] == 1
    assert prov["overall_cross_slot_non_duplicate_pct"] < 100.0
    # Empty text must not be counted as unique
    assert prov["per_slot"][ALL_SLOT_NAMES[0]]["unique_text_count"] == 3

    # Fail-closed on zero/NaN observed vectors in run_ablation_suite
    ds_zero = build_synthetic_ablation_dataset(num_characters=24, num_trajectories=12, d_0=32, seed=42)
    ds_zero.character_data_kind = "real"
    ds_zero.embedder_spec = "hf:BAAI/bge-m3"
    ds_zero.e0[0, 0] = 0.0
    ds_zero.valid_mask[0, 0] = True
    with pytest.raises(ValueError, match="invalid_observed_vector_count"):
        run_ablation_suite(cfg, dataset=ds_zero)


def test_h3_fail_closed_suite_resume_rejects_unsigned_and_stale_schema_checkpoints(tmp_path: Path):
    cfg = AblationConfig(
        d_0=32,
        num_characters=48,
        num_trajectories=16,
        epochs=1,
        dynamics_epochs=1,
        batch_size=8,
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6",),
    )
    ds = build_synthetic_ablation_dataset(num_characters=48, num_trajectories=16, d_0=32, seed=42)
    ckpt_dir = tmp_path / "ckpts"

    # Initial run writes schema-versioned, signature-bound checkpoint even when caller passes run_signature=None
    rep1 = run_ablation_suite(
        cfg, dataset=ds, checkpoint_dir=ckpt_dir, resume=True, allow_synthetic_smoke=True
    )
    assert rep1["variants"]["v5_slots_6"]["training"]["status"] == "ok"

    ckpt_json = ckpt_dir / "variant_v5_slots_6.json"
    saved = json.loads(ckpt_json.read_text(encoding="utf-8"))
    assert saved["checkpoint_schema_version"] == CHECKPOINT_SCHEMA_VERSION
    assert isinstance(saved["run_signature"], str) and len(saved["run_signature"]) == 64

    # 1. Legacy unsigned checkpoint (missing checkpoint_schema_version + run_signature=None) MUST NOT match!
    legacy = dict(saved)
    legacy.pop("checkpoint_schema_version", None)
    legacy["run_signature"] = None
    legacy["result"] = dict(saved["result"])
    legacy["result"]["_stale_sentinel"] = "LEGACY_UNSIGNED"
    ckpt_json.write_text(json.dumps(legacy), encoding="utf-8")

    rep2 = run_ablation_suite(
        cfg, dataset=ds, checkpoint_dir=ckpt_dir, resume=True, allow_synthetic_smoke=True
    )
    assert "_stale_sentinel" not in rep2["variants"]["v5_slots_6"]

    # 2. Stale checkpoint with fake_story_context_stuffing=True MUST NOT match even with matching signature
    saved2 = json.loads(ckpt_json.read_text(encoding="utf-8"))
    saved2["result"]["_stale_sentinel"] = "STALE_DYNAMICS"
    saved2["result"]["dynamics_forecast_lift"]["fake_story_context_stuffing"] = True
    ckpt_json.write_text(json.dumps(saved2), encoding="utf-8")

    rep3 = run_ablation_suite(
        cfg, dataset=ds, checkpoint_dir=ckpt_dir, resume=True, allow_synthetic_smoke=True
    )
    assert "_stale_sentinel" not in rep3["variants"]["v5_slots_6"]


def test_h4_parameter_parity_at_d0_64_and_1024_and_independent_dynamics_seeding():
    for d_0 in (64, 1024):
        param_counts: dict[str, int] = {}
        dyn_counts: set[int] = set()
        for name in VARIANT_NAMES:
            model = build_ablation_model(name, d_0=d_0)
            bd = model.parameter_breakdown()
            param_counts[name] = bd["parameter_count"]
            dyn_counts.add(bd["dynamics_params"])
        ratio = max(param_counts.values()) / min(param_counts.values())
        assert ratio <= 1.25, f"d_0={d_0} param ratio {ratio:.4f} > 1.25: {param_counts}"
        assert len(dyn_counts) == 1, f"d_0={d_0} dynamics_params mismatch: {dyn_counts}"

    # Verify independent deterministic seeding makes all 4 variants start with identical beat-head weights
    ref_state = None
    for name in VARIANT_NAMES:
        torch.manual_seed(42)
        model = build_ablation_model(name, d_0=64)
        _reseed_dynamics_modules(model, 10_042)
        dyn_sd = [
            {k: v.detach().cpu().clone() for k, v in mod.state_dict().items()}
            for mod in model._dynamics_modules()
        ]
        if ref_state is None:
            ref_state = dyn_sd
        else:
            for d1, d2 in zip(ref_state, dyn_sd, strict=True):
                assert d1.keys() == d2.keys()
                for k in d1:
                    assert torch.equal(d1[k], d2[k]), f"Dynamics weight mismatch on {name}.{k}"


def test_h5_extended_only_rows_no_nan_loss_and_zero_vector_excluded_from_leakage():
    # 1. All-core-False batch (extended-only rows) in v5_slots_6 must not produce NaN loss
    model = build_ablation_model("v5_slots_6", d_0=32)
    x = torch.randn(6, len(ALL_SLOT_NAMES), 32)
    valid = torch.zeros(6, len(ALL_SLOT_NAMES), dtype=torch.bool)
    core_set = set(CORE_SLOT_NAMES)
    for j, slot in enumerate(ALL_SLOT_NAMES):
        if slot not in core_set:
            valid[:, j] = True
    masked = torch.zeros_like(valid)

    loss = model.representation_step_loss(x, masked, valid)
    assert torch.isfinite(loss), f"Expected finite loss on empty core mask, got {loss}"
    eval_losses = model.eval_representation_loss_per_example(x, masked, valid)
    assert torch.isfinite(eval_losses).all()

    # 2. Non-finite loss in _train_representation must not increment representation_update_steps
    ds = build_synthetic_ablation_dataset(num_characters=24, num_trajectories=12, d_0=32, seed=42)
    ds.e0[:] = float("nan")
    cfg = AblationConfig(
        d_0=32,
        num_characters=24,
        epochs=1,
        dynamics_epochs=1,
        batch_size=8,
        seed=42,
        variants=("v5_slots_6",),
    )
    train_info = _train_representation(model, ds, cfg, torch.device("cpu"), seed_offset=0)
    assert train_info["representation_update_steps"] == 0
    assert train_info["status"] == "unavailable"

    # 3. Zero-norm non_world rows (extended-only eval rows in v5_slots_6) excluded from 1-NN leakage probe
    ds_ext = build_synthetic_ablation_dataset(num_characters=48, num_trajectories=12, d_0=32, seed=42)
    eval_indices = [i for i, sp in enumerate(ds_ext.splits) if sp == "eval"]
    for j, slot in enumerate(ALL_SLOT_NAMES):
        if slot in core_set:
            ds_ext.valid_mask[eval_indices, j] = False
    model_clean = build_ablation_model("v5_slots_6", d_0=32)
    _, leakage = _evaluate_heldout_representation(model_clean, ds_ext, torch.device("cpu"))
    assert leakage["status"] == "unavailable"
    assert leakage["n_eligible_franchise_queries"] == 0
    assert leakage["franchise_leakage_acc"] is None


def test_h6_positive_real_embedder_allowlist():
    assert is_real_semantic_embedder("hf:BAAI/bge-m3") is True
    assert is_real_semantic_embedder("hf:intfloat/multilingual-e5-large") is True
    assert is_real_semantic_embedder("hf:") is False
    assert is_real_semantic_embedder("hf:   ") is False
    assert is_real_semantic_embedder("hash") is False
    assert is_real_semantic_embedder("hash:32") is False
    assert is_real_semantic_embedder("recording-hash:32") is False

    cfg = AblationConfig(
        d_0=32,
        num_characters=24,
        num_trajectories=12,
        epochs=1,
        dynamics_epochs=1,
        min_eligible_negatives=5,
        seed=42,
        variants=("v5_slots_6",),
    )
    ds = build_synthetic_ablation_dataset(num_characters=24, num_trajectories=12, d_0=32, seed=42)
    ds.character_data_kind = "real"
    ds.embedder_spec = "recording-hash:32"
    with pytest.raises(ValueError, match="allowed real semantic embedder"):
        run_ablation_suite(cfg, dataset=ds)
