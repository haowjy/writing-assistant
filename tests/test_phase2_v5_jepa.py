import json
from dataclasses import fields, replace
from typing import get_args

import numpy as np
import pytest

from writing_assistant.phase2.character_sheet import (
    ALL_SLOT_NAMES, CORE_SLOT_NAMES, EXTENDED_SLOT_NAMES, SLOT_NAMES, AxisPayload,
    CharacterRecordBundle, CharacterSheetV5, ConflictingWant, EvalReference, SupervisionTarget,
    serialize_model_input, stage0_texts,
)
from writing_assistant.phase2.core4_compiler import MiniPOMDPLedger, compile_character_sheet_to_actor
from writing_assistant.phase2.lineage import EligibleLicenseTier
from writing_assistant.priming.tags.jepa_metadata import (
    V2_CORE_SLOTS, V2_EXTENDED_SLOTS, V2_TIERS,
    inference_metadata_v2, validate_jepa_metadata, validate_jepa_v2_metadata,
)


def sheet(name="Nara"):
    tier = "A_permissive"
    axes = {
        k: AxisPayload(k, "observed", ("Harbor",), f"{name} of Harbor: {k}", (), name, tier)
        for k in SLOT_NAMES
    }
    axes["psychology"] = replace(
        axes["psychology"], offscreen_preoccupation="day-token",
        conflicting_wants=(ConflictingWant("win", "concede", "ナラ fears Harbor", "night-token"),),
    )
    axes["theme"] = replace(axes["theme"], summary_text=f"{name}-theme-token")
    return CharacterSheetV5(
        name, f"id-{name}", "book-id", "Harbor", "chapter_2", name, "en", "ja", tier, axes,
    )


def test_no_eval_answer_leakage():
    bundle = CharacterRecordBundle(sheet(), SupervisionTarget(), EvalReference())

    def payload(record, anonymous):
        data = serialize_model_input(record, anonymize=anonymous,
                                     alias_map={"Harbor": "Place", "ナラ": "Person A"})
        return json.dumps([data, stage0_texts(data)], ensure_ascii=False).encode()

    for anonymous in (False, True):
        original = payload(bundle, anonymous)
        assert (b"Nara" in original) != anonymous
        if anonymous:
            for key in ("display_name", "Harbor", "ナラ"):
                assert key.encode() not in original
        for field in fields(EvalReference):
            value = {"arcane_gt_typicality": 0.5, "arcane_is_counterfactual": True}.get(field.name, "gold")
            changed = replace(bundle.eval_ref, **{field.name: value})
            assert payload(replace(bundle, eval_ref=changed), anonymous) == original
        assert payload(replace(bundle, target=SupervisionTarget(canonical_phase_delta="gold")),
                       anonymous) == original
    with pytest.raises(ValueError):
        replace(bundle.sheet, axes={})


def test_pomdp_compiler_isolation():
    base = sheet()
    extended_axes = {
        **base.axes,
        "relationships_bonds": AxisPayload(
            "relationships_bonds", "observed", (), "Nara owes bonds-token", (), "Nara", "A_permissive",
        ),
        "capabilities_leverage": AxisPayload(
            "capabilities_leverage", "inferred", (), "Nara wields leverage-token", (), "Nara", "A_permissive",
        ),
        "narrative_role_arc_stage": AxisPayload(
            "narrative_role_arc_stage", "observed", (), "arc-stage-token", (), "Nara", "A_permissive",
        ),
        "cultural_tradition_era": AxisPayload(
            "cultural_tradition_era", "observed", (), "tradition-era-token", (), "Nara", "A_permissive",
        ),
        "tone_register": AxisPayload(
            "tone_register", "inferred", (), "tone-register-token", (), "Nara", "A_permissive",
        ),
    }
    full_sheet = replace(base, axes=extended_axes)
    a = compile_character_sheet_to_actor(
        full_sheet, actor_id="a", location_id="inn", anonymize_alias="Guest",
        secret_backstory_facts=["vault-token"], scene_private_goals=["goal-token"],
        public_setting_rules=["public-token"], future_arc_notes="future-token",
    )
    b = compile_character_sheet_to_actor(sheet("Ben"), actor_id="b", location_id="inn")
    ledger = MiniPOMDPLedger([a, b])
    ledger.deliver_initial_facts()
    assert all(f.secret and f.initial_holders == ["a"] for f in a.private_facts)
    assert [o["summary"] for o in ledger.characters["b"].delivered_observations] == ["public-token"]
    assert "public-token" in ledger.render_prompt("b")
    for token in ("goal-token", "vault-token"):
        assert token in ledger.render_prompt("a")
        assert token not in ledger.render_prompt("b")
    for token in ("Guest owes bonds-token", "Guest wields leverage-token"):
        assert token in a.character_state.profile_brief
        assert token in ledger.render_prompt("a")
        assert token not in ledger.render_prompt("b")
    assert "win / concede" in ledger.render_prompt("a")
    assert "Nara" not in ledger.render_prompt("a")
    for token in (
        "Nara-theme-token", "day-token", "night-token", "future-token",
        "arc-stage-token", "tradition-era-token", "tone-register-token",
    ):
        assert token in str(a.author_only_notes)
        assert token not in a.character_state.profile_brief
        assert token not in str([f.to_dict() for f in ledger.facts.values()])
        for actor in ("a", "b"):
            assert token not in ledger.render_prompt(actor)
            assert token not in str(ledger.characters[actor].to_dict())
    assert b.author_only_notes["narrative_role_arc_stage"] == ""
    assert b.author_only_notes["cultural_tradition_era"] == ""
    assert b.author_only_notes["tone_register"] == ""


@pytest.fixture
def model():
    torch = pytest.importorskip("torch")
    from writing_assistant.phase2.slot_jepa_v5 import CharacterSheetJEPAV5

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            yield CharacterSheetJEPAV5(d_0=64)
    finally:
        torch.set_num_threads(threads)


def test_jepa_v2_metadata_roundtrip_and_v1_preserved(model):
    metadata = inference_metadata_v2(
        model, SLOT_NAMES, {}, np.zeros((12, 64), dtype=np.float16), "cache.npy",
        license_tiers=["A_permissive"], manifest_sha256="ab" * 32,
    )
    state = model.state_dict()
    validate_jepa_v2_metadata(json.loads(json.dumps(metadata)), state)
    with pytest.raises(ValueError, match="schema"):
        validate_jepa_metadata(metadata, state, [], {})
    for key, value in [
        ("schema_version", 1), ("slot_names", []), ("slot_names", ["unknown_slot"]),
        ("slot_names", ["psychology", "psychology"]), ("slot_names", list(ALL_SLOT_NAMES)),
        ("slot_dim", 64),
        ("beat_dim", 256), ("modality_schema", []), ("license_tiers", ["C_quarantine"]),
        ("manifest_sha256", "oops"), ("predictor_arch", dict(metadata["predictor_arch"], heads=4)),
        ("vector_identity", dict(metadata["vector_identity"], shape=[12, 32])),
    ]:
        with pytest.raises(ValueError):
            validate_jepa_v2_metadata({**metadata, key: value}, state)
    for key in ("predictor.layers.2.linear1.weight", "f_axis_ema.theme.0.weight", "f_beat.2.weight"):
        with pytest.raises(ValueError, match=key):
            validate_jepa_v2_metadata(metadata, {**state, key: state[key][:1]})


def test_extended_11_slot_sheet_and_jepa_v5_roundtrip():
    torch = pytest.importorskip("torch")
    from writing_assistant.phase2.slot_jepa_v5 import CharacterSheetJEPAV5

    assert SLOT_NAMES == CORE_SLOT_NAMES
    assert len(ALL_SLOT_NAMES) == 11
    assert ALL_SLOT_NAMES == CORE_SLOT_NAMES + EXTENDED_SLOT_NAMES
    assert V2_CORE_SLOTS == CORE_SLOT_NAMES
    assert V2_EXTENDED_SLOTS == EXTENDED_SLOT_NAMES
    assert V2_TIERS == get_args(EligibleLicenseTier)

    # 6-slot sheet auto-fills omitted extended slots strictly as status="unavailable".
    core_only = sheet()
    assert tuple(core_only.axes.keys()) == ALL_SLOT_NAMES
    for slot in EXTENDED_SLOT_NAMES:
        assert core_only.axes[slot].status == "unavailable"
        assert core_only.axes[slot].summary_text == ""

    with pytest.raises(ValueError, match="Unavailable"):
        AxisPayload("tone_register", "unavailable", (), "cannot-hallucinate", (), "src", "A_permissive")

    # 11-slot model forward, loss masking on unavailable slots, swap_setting, and metadata v2 round-trip.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(7)
            model11 = CharacterSheetJEPAV5(d_0=64, slot_names=ALL_SLOT_NAMES)
            x = torch.randn(4, len(ALL_SLOT_NAMES), 64, requires_grad=True)
            valid = torch.ones(4, len(ALL_SLOT_NAMES), dtype=torch.bool)
            unavailable_idx = ALL_SLOT_NAMES.index("tone_register")
            valid[:, unavailable_idx] = False
            masked = torch.zeros_like(valid)
            masked[:, ALL_SLOT_NAMES.index("relationships_bonds")] = True
            masked[:, unavailable_idx] = True
            loss = model11.slot_loss(x, masked, valid)
            loss.backward()
            assert torch.isfinite(loss)
            assert x.grad[:, unavailable_idx].count_nonzero() == 0
            assert x.grad[:, ALL_SLOT_NAMES.index("psychology")].count_nonzero() > 0

            with torch.no_grad():
                new_setting = torch.randn(4, 64)
                swapped = model11.swap_setting(x.detach(), new_setting, valid_mask=valid)
                assert tuple(swapped.keys()) == ALL_SLOT_NAMES
                assert swapped["socioeconomic_background"].shape == (4, 128)
                assert torch.equal(swapped["tone_register"], torch.zeros(4, 128))
                assert swapped["relationships_bonds"].norm(dim=-1).allclose(torch.ones(4))

            meta11 = inference_metadata_v2(
                model11, ALL_SLOT_NAMES, {}, np.zeros((12, 64), dtype=np.float16), "cache.npy",
                license_tiers=["A_permissive"], manifest_sha256="cd" * 32,
            )
            validate_jepa_v2_metadata(json.loads(json.dumps(meta11)), model11.state_dict())

            # Subset/reordered slots (including subsets without "psychology") also round-trip cleanly.
            subset = ("setting_genre", "cultural_tradition_era", "tone_register")
            model_sub = CharacterSheetJEPAV5(d_0=64, slot_names=subset)
            meta_sub = inference_metadata_v2(
                model_sub, subset, {}, np.zeros((12, 64), dtype=np.float16), "cache.npy",
                license_tiers=["A_permissive"], manifest_sha256="ef" * 32,
            )
            validate_jepa_v2_metadata(json.loads(json.dumps(meta_sub)), model_sub.state_dict())
    finally:
        torch.set_num_threads(threads)


def test_slot_jepa_v5_independence_swap_and_losses(model):
    import torch
    from writing_assistant.phase2.slot_jepa_v5 import (
        csls_retrieve, energy_score_loss, orthogonality_penalty, polar_reg_loss,
        setting_leakage_probe, tc_sigreg_loss,
    )

    x = torch.randn(4, 6, 64, requires_grad=True)
    changed = x.detach().clone()
    changed[:, -1] = torch.randn(4, 64)
    original = model.encode_axes(x)
    assert torch.equal(original[:, :-1], model.encode_axes(changed)[:, :-1])
    valid = torch.ones(4, 6, dtype=torch.bool)
    valid[:, 2] = False
    masked = torch.zeros_like(valid)
    masked[:, 2:4] = True
    loss = model.slot_loss(x, masked, valid)
    loss.backward()
    assert x.grad[:, 2].count_nonzero() == 0
    assert x.grad[:, 0].count_nonzero() > 0
    assert not model.encode_axes(x, ema=True).requires_grad
    with torch.no_grad():
        model.f_axis_ema["theme"][0].weight.add_(1)
        model.update_ema(decay=0)
        assert torch.equal(model.encode_axes(x), model.encode_axes(x, ema=True))
        first = model.swap_setting(x, x[:, -1])
        swapped = model.swap_setting(x, changed[:, -1])
        for k in ("psychology", "decision_policy", "voice", "theme"):
            assert torch.equal(first[k], swapped[k])
        bg = "socioeconomic_background"
        assert swapped[bg].shape == (4, 128)
        bank = model.encode_concept_bank(bg, torch.randn(12, 64))
        scores, indices = csls_retrieve(swapped[bg], bank)
        assert scores.shape == indices.shape == (4, 10)
        assert not torch.allclose(scores, csls_retrieve(first[bg], bank).values)
        assert 0 <= setting_leakage_probe(original[:2, :2], torch.arange(2),
                                          original[2:, :2], torch.arange(2)) <= 1

    summaries = torch.randn(4, 5, 64, requires_grad=True)
    beats = model.f_beat(summaries)
    prefix, target = beats[:, :-1], beats[:, -1]
    atoms, weights = model.dynamics(prefix)
    assert atoms.shape == (4, 6, 512)
    assert torch.allclose(weights.sum(-1), torch.ones(4))
    plan = model.dynamics(prefix, control=torch.randn(4, 512))
    losses = [
        energy_score_loss(atoms, weights, target),
        energy_score_loss(*plan, target),
        model.dynamics.causal_loss(prefix, target, torch.eye(4), torch.ones(4)),
        polar_reg_loss(model.f_axis["psychology"].raw(x[:, 0])),
        tc_sigreg_loss(beats),
        orthogonality_penalty(original[:, :2], original[:, -1]),
    ]
    assert torch.isfinite(torch.stack(losses)).all()
    sum(losses).backward()
    for tensor in (summaries, x, model.dynamics.router.weight, model.dynamics.atoms.weight):
        assert tensor.grad.isfinite().all() and tensor.grad.count_nonzero() > 0
