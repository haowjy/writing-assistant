"""Tests for Stage B JEPA-to-Explanation Decoder: decoder_eval.py gates and Colab notebook."""

from __future__ import annotations

import ast
from contextlib import nullcontext
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from writing_assistant.priming.tags.decoder_eval import (
    MidpointEvalThresholds,
    MidpointPair,
    evaluate_bridge_check,
    evaluate_midpoint_decodings,
    evaluate_not_mush,
    evaluate_not_parroting,
    evaluate_not_snapping,
    format_midpoint_eval_markdown,
    format_mush_rubric_prompt,
    rouge_l_f1,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks/stage_b_jepa_decoder.ipynb"


def _unit(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_gate1_not_parroting_flags_copies_and_imbalance() -> None:
    e_a = _unit([1.0, 0.0, 0.0, 0.0])
    e_b = _unit([0.0, 1.0, 0.0, 0.0])
    desc_a = "A sworn knight conceals a lethal blood oath from the royal court."
    desc_b = "An automated clockwork archive rewrites public history overnight."

    # Exact lexical copy of A -> fails ROUGE-L & sim
    g1_copy = evaluate_not_parroting(desc_a, e_a, desc_a, desc_b, e_a, e_b)
    assert g1_copy["passed"] is False
    assert g1_copy["is_parroting"] is True
    assert "high_side_sim" in g1_copy["reasons"]
    assert "high_side_rouge" in g1_copy["reasons"]
    assert "one_sided_imbalance" in g1_copy["reasons"]

    # One-sided semantic imbalance (mostly A, barely B) -> fails imbalance even with fresh wording
    e_skewed = _unit([0.85, 0.15, 0.50, 0.0])
    g1_skew = evaluate_not_parroting(
        "A loyal bodyguard hides a secret vow inside an ancient palace.",
        e_skewed,
        desc_a,
        desc_b,
        e_a,
        e_b,
    )
    assert g1_skew["passed"] is False
    assert "one_sided_imbalance" in g1_skew["reasons"]

    # Balanced midpoint synthesis -> passes Gate 1
    e_mid = _unit([0.65, 0.65, 0.39, 0.0])
    g1_ok = evaluate_not_parroting(
        "An oathbound archivist alters mechanical records to protect a forbidden lineage from exposure.",
        e_mid,
        desc_a,
        desc_b,
        e_a,
        e_b,
    )
    assert g1_ok["passed"] is True
    assert g1_ok["is_parroting"] is False
    assert g1_ok["reasons"] == []
    assert rouge_l_f1(desc_a, desc_a) == pytest.approx(1.0)


def test_gate2_not_snapping_flags_label_and_nn_snaps() -> None:
    cat_tags = ["Main/HeroicSacrifice", "Main/TimeLoop", "Main/SecretIdentity"]
    cat_terms = ["Heroic Sacrifice", "Time Loop", "Secret Identity"]
    cat_descs = {
        "Main/HeroicSacrifice": "A protagonist dies willingly to save allies during the climax.",
        "Main/TimeLoop": "Characters relive the same interval repeatedly until they alter a hidden cause.",
        "Main/SecretIdentity": "A public figure conceals an alter ego from friends and rivals alike.",
    }
    cat_embs = np.stack([
        _unit([1.0, 0.0, 0.0, 0.0]),
        _unit([0.0, 1.0, 0.0, 0.0]),
        _unit([0.0, 0.0, 1.0, 0.0]),
    ])

    # Exact tag label snap
    g2_label = evaluate_not_snapping(
        "Heroic Sacrifice",
        _unit([0.5, 0.5, 0.5, 0.5]),
        cat_tags,
        cat_embs,
        catalog_terms=cat_terms,
        catalog_descriptions=cat_descs,
    )
    assert g2_label["passed"] is False
    assert g2_label["exact_label_match"] is True
    assert "exact_catalog_label" in g2_label["reasons"]

    # High cosine NN snap
    g2_nn = evaluate_not_snapping(
        "Reliving Tuesday over and over to break a temporal curse.",
        _unit([0.05, 0.99, 0.05, 0.0]),
        cat_tags,
        cat_embs,
        catalog_terms=cat_terms,
        catalog_descriptions=cat_descs,
    )
    assert g2_nn["passed"] is False
    assert g2_nn["nn_tag"] == "Main/TimeLoop"
    assert "catalog_nn_sim" in g2_nn["reasons"]

    # Novel bridge sitting in the empty void -> passes Gate 2
    g2_void = evaluate_not_snapping(
        "A masked courier trades fragments of tomorrow to keep an undercover guild alive.",
        _unit([0.45, 0.45, 0.45, 0.62]),
        cat_tags,
        cat_embs,
        catalog_terms=cat_terms,
        catalog_descriptions=cat_descs,
    )
    assert g2_void["passed"] is True
    assert g2_void["snapped"] is False


def test_empty_vectors_do_not_retrieve_and_ties_rank_last():
    cat = np.eye(2)
    assert evaluate_not_snapping("Main/TimeLoop", np.zeros(2), ["Main/TimeLoop"], cat[:1])["snapped"]
    for decoded, bridge in ((np.zeros(2), cat[0]), (cat[0], np.zeros(2))):
        result = evaluate_bridge_check("text", decoded, bridge, distractor_embeddings=cat)
        assert not result["passed"] and result["bridge_mrr"] == 0
    result = evaluate_bridge_check("text", cat[0], cat[0], distractor_embeddings=cat)
    assert result["bridge_rank"] == 2


def test_gate3_not_mush_flags_fillers_and_passes_concrete_mechanism() -> None:
    # Vague filler mush
    g3_filler = evaluate_not_mush(
        "This concept is a blend of both themes with similar elements across the story.",
        sim_a=0.55,
        sim_b=0.52,
    )
    assert g3_filler["passed"] is False
    assert "vague_filler_template" in g3_filler["reasons"]

    # Too short / empty
    g3_short = evaluate_not_mush("Dark mystery.", sim_a=0.5, sim_b=0.5)
    assert g3_short["passed"] is False
    assert "too_short" in g3_short["reasons"]

    # Weak dual engagement (ignored side B)
    g3_weak = evaluate_not_mush(
        "An exile builds a forged ledger to smuggle refugees across a fortified border.",
        sim_a=0.60,
        sim_b=0.10,
    )
    assert g3_weak["passed"] is False
    assert "weak_dual_engagement" in g3_weak["reasons"]

    # Concrete dual mechanism -> passes Gate 3
    g3_ok = evaluate_not_mush(
        "An undercover archivist erases lethal guild oaths from mechanical ledgers before dawn.",
        sim_a=0.56,
        sim_b=0.54,
    )
    assert g3_ok["passed"] is True
    assert g3_ok["is_mush"] is False

    # Rubric prompt renders cleanly
    pair = MidpointPair(
        tag_a="Main/A",
        tag_b="Main/B",
        desc_a="Desc A",
        desc_b="Desc B",
        z_a=_unit([1.0, 0.0]),
        z_b=_unit([0.0, 1.0]),
        q_mid=_unit([1.0, 1.0]),
    )
    rubric = format_mush_rubric_prompt(pair, "Concrete bridge explanation.")
    assert "Main/A" in rubric and "Main/B" in rubric and "concrete_mechanism" in rubric


def test_gate4_bridge_check_and_full_midpoint_evaluation_report() -> None:
    # 6-dim synthetic semantic space
    e_a = _unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    e_b = _unit([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    e_c = _unit([0.55, 0.55, 0.62, 0.0, 0.0, 0.0])  # Held-out bridge C
    distractors = np.stack([
        _unit([0.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
        _unit([0.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        _unit([0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        _unit([0.2, -0.3, 0.1, 0.8, 0.4, 0.2]),
    ])

    # Good decoded midpoint aligns with bridge C -> rank 1, recall@1 = True
    e_good = _unit([0.52, 0.52, 0.67, 0.05, 0.0, 0.0])
    g4_good = evaluate_bridge_check(
        "An oathbound archivist alters mechanical records to shield a forbidden lineage.",
        e_good,
        e_c,
        distractor_embeddings=distractors,
        bridge_desc="A secret record keeper protects an outlawed bloodline through forged archives.",
        recall_ks=(1, 3, 5),
        thresholds=MidpointEvalThresholds(bridge_recall_k=2),
    )
    assert g4_good["passed"] is True
    assert g4_good["bridge_rank"] == 1
    assert g4_good["recall_at_k"]["1"] is True
    assert g4_good["bridge_mrr"] == pytest.approx(1.0)

    # Misaligned vector closer to distractors -> fails Gate 4
    e_bad = _unit([0.0, 0.0, 0.0, 0.7, 0.7, 0.1])
    g4_bad = evaluate_bridge_check(
        "Unrelated filler text.",
        e_bad,
        e_c,
        distractor_embeddings=distractors,
        thresholds=MidpointEvalThresholds(bridge_recall_k=1),
    )
    assert g4_bad["passed"] is False
    assert g4_bad["bridge_rank"] > 1

    # Full batch evaluation + Markdown rendering
    cat_tags = ["Main/A", "Main/B", "Main/C", "Main/D1", "Main/D2", "Main/D3"]
    cat_embs = np.stack([e_a, e_b, e_c, distractors[0], distractors[1], distractors[2]])
    pairs = [
        MidpointPair(
            tag_a="Main/A",
            tag_b="Main/B",
            desc_a="A sworn knight conceals a lethal blood oath from the royal court.",
            desc_b="An automated clockwork archive rewrites public history overnight.",
            z_a=e_a,
            z_b=e_b,
            q_mid=_unit([0.7, 0.7, 0.1, 0.0, 0.0, 0.0]),
            bridge_tag="Main/C",
            bridge_desc="A secret record keeper protects an outlawed bloodline through forged archives.",
        ),
        MidpointPair(
            tag_a="Main/A",
            tag_b="Main/B",
            desc_a="A sworn knight conceals a lethal blood oath from the royal court.",
            desc_b="An automated clockwork archive rewrites public history overnight.",
            z_a=e_a,
            z_b=e_b,
            q_mid=_unit([0.7, 0.7, 0.1, 0.0, 0.0, 0.0]),
            bridge_tag="Main/C",
            bridge_desc="A secret record keeper protects an outlawed bloodline through forged archives.",
        ),
    ]
    decoded_texts = [
        "An undercover archivist rewrites mechanical ledgers to shield a secret bloodline from royal prosecution.",
        "A blend of both themes.",
    ]
    decoded_embs = np.stack([e_good, e_a])

    # The batch scorer must remove C from the snap pool and A/B/C from distractors.
    summary = evaluate_midpoint_decodings(
        pairs,
        decoded_texts,
        decoded_embs,
        catalog_tag_ids=cat_tags,
        catalog_embeddings=cat_embs,
        bridge_embeddings=[e_c, e_c],
        thresholds=MidpointEvalThresholds(bridge_recall_k=2),
    )
    assert summary["examples"][0]["gate4_bridge_check"]["pool_size"] == 4
    assert summary["n_pairs"] == 2
    assert summary["gates"]["gate1_not_parroting"]["pass_rate"] == pytest.approx(0.5)
    assert summary["gates"]["gate2_not_snapping"]["snap_rate"] == pytest.approx(0.5)
    assert summary["gates"]["gate3_not_mush"]["mush_rate"] == pytest.approx(0.5)
    assert summary["gates"]["gate4_bridge_check"]["n_bridge_pairs"] == 2
    assert summary["all_gates_pass_rate"] == pytest.approx(0.5)

    md = format_midpoint_eval_markdown(summary)
    assert "1. Not Parroting" in md
    assert "2. Not Snapping" in md
    assert "3. Not Mush" in md
    assert "4. Bridge Check" in md
    assert "Main/A" in md


def test_stage_b_notebook_nbformat_ast_and_config() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    assert len({c["id"] for c in nb["cells"]}) == len(nb["cells"])
    assert nb["cells"][0]["cell_type"] == "markdown"

    code_cells = _code_cells(nb)
    module = REPO_ROOT / "src/writing_assistant/priming/tags/decoder_eval.py"
    assert code_cells[1].split("\n", 1)[1] == module.read_text(), "Run scripts/priming/sync_decoder_eval.py"
    for idx, src in enumerate(code_cells, start=2):
        ast.parse(src, filename=f"stage_b_jepa_decoder.ipynb#cell{idx}")

    config_cell = code_cells[0]
    for token in (
        "RUN_NAME",
        "stage_b_jepa_decoder_v3_qwen3_4b",
        "JEPA_CHECKPOINT_PATH",
        "t2_jepa_v3_tvtropes_inductive/best.pt",
        "BUNDLE_PATH",
        "track2_tvtropes_v3_bundle.tar.gz",
        "BASE_LLM",
        "Qwen/Qwen3-4B",
        "EVAL_EMBED_MODEL",
        "Qwen/Qwen3-Embedding-4B",
        "NUM_SOFT_TOKENS",
        "INJECT_LAYER",
        "KL_WEIGHT",
        "MIXUP_FRAC",
        "REPETITION_PENALTY",
        "NO_REPEAT_NGRAM_SIZE",
        "MAX_VAL_SAMPLES",
        "LOG_EVERY_STEPS",
        "PREVIEW_SAMPLES_PER_EPOCH",
        "CHECKPOINT_EVERY_STEPS",
        "RESUMABLE_DRIVE_DIR",
        "MAX_WALL_MINUTES",
        "1.94",
        "5.37",
    ):
        assert token in config_cell, f"Config cell missing expected token: {token}"


def _build_synthetic_stage_b_fixture(root: Path, *, ckpt_style: str = "v3") -> tuple[Path, Path]:
    """Create a synthetic train-only mini-bundle directory and a v2 or v3 JEPA checkpoint."""
    import torch

    data_dir = root / "mini_bundle"
    train_dir = data_dir / "matrix/train"
    train_dir.mkdir(parents=True, exist_ok=True)

    # Poison root vocab.json and loop-dev to prove Stage B never reads them
    (data_dir / "vocab.json").write_text("{POISON — MUST NEVER BE READ", encoding="utf-8")
    dev_dir = data_dir / "matrix/loop-dev"
    dev_dir.mkdir(parents=True, exist_ok=True)
    (dev_dir / "00000.jsonl.gz").write_bytes(b"CORRUPT_LOOP_DEV_MUST_NOT_BE_READ")

    n_tags = 24
    jepa_dim = 16
    desc_dim = 12
    rng = np.random.default_rng(42)

    adjectives = ["hidden", "clockwork", "forbidden", "exiled", "fractured", "gilded"]
    actors = ["archivist", "smuggler", "oracle", "cartographer", "sentinel", "alchemist"]
    actions = ["rewrites", "guards", "forges", "trades", "conceals", "shatters"]
    objects = ["blood oaths", "city maps", "royal decrees", "temporal ledgers", "guild treaties", "memory vaults"]

    tags = [f"Main/Concept{i:03d}" for i in range(n_tags)]
    train_vocab = {}
    descriptions = {}
    for i, tag in enumerate(tags):
        train_vocab[tag] = {"term": f"Concept {i:03d}", "train_support": n_tags - i + 3}
        descriptions[tag] = (
            f"A {adjectives[i % len(adjectives)]} {actors[(i // 2) % len(actors)]} "
            f"{actions[(i // 3) % len(actions)]} {objects[(i // 4) % len(objects)]} "
            f"to alter faction loyalties during crisis {i}."
        )

    (data_dir / "train_vocab.json").write_text(json.dumps(train_vocab, indent=2), encoding="utf-8")
    (data_dir / "descriptions.json").write_text(
        json.dumps({"max_words": 40, "descriptions": descriptions}, indent=2),
        encoding="utf-8",
    )

    # Co-occurring train baskets so held-out bridges have real co-occurring (A, B) neighbors
    with gzip.open(train_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for w in range(30):
            base = (w * 3) % n_tags
            basket = [tags[(base + k) % n_tags] for k in range(6)]
            f.write(json.dumps({"work": f"W{w}", "group": f"g{w}", "split": "train", "tags": basket}) + "\n")

    with gzip.open(train_dir / "00001.jsonl.gz", "wt") as f:
        f.write(json.dumps({"split": "train", "tags": tags}) + "\n")

    ckpt_path = root / f"jepa_{ckpt_style}_best.pt"
    from torch import nn

    v3 = ckpt_style == "v3"
    rows = tags[::-1] if v3 else tags
    vector_ids = tags[::-1] if v3 else tags[::-2]
    (data_dir / "ids.json").write_text(json.dumps(vector_ids))
    vectors = rng.standard_normal((len(vector_ids) + 1, desc_dim)).astype(np.float32)
    vectors[0] = 0
    np.save(data_dir / "vectors.npy", vectors)
    torch.manual_seed(42)
    table = nn.Module()
    if v3:
        table.id_residual = nn.Embedding(n_tags + 1, jepa_dim, padding_idx=0)
        table.residual_scale = nn.Parameter(torch.tensor(0.5))
        table.desc_proj = nn.Sequential(
            nn.Linear(desc_dim, jepa_dim), nn.GELU(), nn.Linear(jepa_dim, jepa_dim), nn.LayerNorm(jepa_dim)
        )
        expected = table.residual_scale * table.id_residual.weight[1:]
    else:
        table.id_emb = nn.Embedding(n_tags + 1, jepa_dim, padding_idx=0)
        table.desc_scale = nn.Parameter(torch.tensor(0.35))
        table.desc_proj = nn.Sequential(nn.Linear(desc_dim, jepa_dim, bias=False), nn.LayerNorm(jepa_dim))
        expected = table.id_emb.weight[1:].clone()
    for i, tag in enumerate(vector_ids, 1):
        expected[rows.index(tag)] += (1 if v3 else table.desc_scale) * table.desc_proj(
            torch.from_numpy(_unit(vectors[i]))
        )
    np.save(root / "expected.npy", nn.functional.normalize(expected).detach().numpy())
    model_sd = table.state_dict(prefix="tag_emb.")

    torch.save({"model": model_sd, "epoch": 10}, ckpt_path)
    return data_dir, ckpt_path


@pytest.mark.parametrize("inject_layer", [0, 1])
def test_stage_b_notebook_end_to_end_cpu_resume_and_gates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    inject_layer: int,
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    ckpt_style = "v3" if inject_layer == 0 else "v2"
    data_dir, jepa_ckpt = _build_synthetic_stage_b_fixture(tmp_path / f"fix_{inject_layer}", ckpt_style=ckpt_style)
    drive_root = tmp_path / f"drive_{inject_layer}"
    if ckpt_style == "v3":
        # Exercise v3 Stage 0 cache auto-discovery when vectors.npy is not in DATA_ROOT
        cache_dir = drive_root / "cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_npy = cache_dir / "desc_embeddings_Qwen_Qwen3-Embedding-4B_synth.npy"
        (data_dir / "vectors.npy").rename(cache_npy)
        cache_npy.with_suffix(".ids.json").write_text(
            (data_dir / "ids.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        other = cache_dir / "desc_embeddings_Qwen_Qwen3-Embedding-4B_other.npy"
        other.touch()
        other.with_suffix(".ids.json").write_text('["other"]')
    run_dir = tmp_path / f"run_{inject_layer}"
    code_cells = _code_cells(_load_notebook())
    # Test default KL_WEIGHT=0.0 on v3 (inject_layer=0) and explicit KL_WEIGHT=0.2 on v2 (inject_layer=1)
    test_kl_weight: float | None = None if inject_layer == 0 else 0.2

    def _run_notebook(max_epochs: int, kl_weight: float | None = test_kl_weight) -> tuple[dict, dict[str, torch.Tensor]]:
        monkeypatch.setenv("SB_DRIVE_ROOT", str(drive_root))
        monkeypatch.setenv("SB_LOCAL_DATA_DIR", str(data_dir))
        monkeypatch.setenv("SB_JEPA_CHECKPOINT_PATH", str(jepa_ckpt))
        monkeypatch.delenv("SB_JEPA_DESC_VECTORS_PATH", raising=False)
        monkeypatch.delenv("SB_EVAL_EMBED_MODEL", raising=False)
        monkeypatch.setenv("SB_RESUMABLE_DRIVE_DIR", str(run_dir))
        monkeypatch.setenv("SB_RUN_NAME", f"test_stage_b_l{inject_layer}")
        monkeypatch.setenv("SB_BASE_LLM", "tiny-test")
        monkeypatch.setenv("SB_NUM_SOFT_TOKENS", "4")
        monkeypatch.setenv("SB_INJECT_LAYER", str(inject_layer))
        monkeypatch.setenv("SB_PROJECTOR_HIDDEN_DIM", "32")
        if kl_weight is None:
            monkeypatch.delenv("SB_KL_WEIGHT", raising=False)
        else:
            monkeypatch.setenv("SB_KL_WEIGHT", str(kl_weight))
        monkeypatch.setenv("SB_MIXUP_FRAC", "0.25")
        monkeypatch.setenv("SB_MAX_TARGET_TOKENS", "24")
        monkeypatch.setenv("SB_DECODE_MAX_NEW_TOKENS", "16")
        monkeypatch.setenv("SB_MAX_VAL_SAMPLES", "3")
        monkeypatch.setenv("SB_LOG_EVERY_STEPS", "2")
        monkeypatch.setenv("SB_NUM_VAL_MIDPOINTS", "4")
        monkeypatch.setenv("SB_NUM_STEER_EXAMPLES", "2")
        monkeypatch.setenv("SB_BATCH_SIZE", "8")
        monkeypatch.setenv("SB_MAX_EPOCHS", str(max_epochs))
        monkeypatch.setenv("SB_PATIENCE", "5")
        monkeypatch.setenv("SB_LR", "1e-2")
        monkeypatch.setenv("SB_MAX_WALL_MINUTES", "10")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        ns: dict = {}
        llm_before: dict[str, torch.Tensor] = {}
        for idx, src in enumerate(code_cells, start=2):
            exec(compile(src, f"stage_b_jepa_decoder.ipynb#cell{idx}", "exec"), ns)
            if "Cell 5:" in src:
                llm_before = {k: v.detach().clone() for k, v in ns["LLM"].state_dict().items()}
        return ns, llm_before

    # Phase 1: fresh run (epoch 1)
    ns1, llm_before_1 = _run_notebook(max_epochs=1)
    out1 = capsys.readouterr().out
    assert "ep 001 | step 2/" in out1 and "eta=" in out1
    assert f"[preview ep 001 | single] {ns1['VAL_SINGLE_RECORDS'][0]['tag']} ->" in out1
    assert (
        f"[preview ep 001 | midpoint] {ns1['HELD_OUT_MIDPOINTS'][0]['tag_a']} + "
        f"{ns1['HELD_OUT_MIDPOINTS'][0]['tag_b']} ->"
    ) in out1
    np.testing.assert_allclose(ns1["Z_TAGS"], np.load(jepa_ckpt.parent / "expected.npy"), atol=1e-6)
    trained = {tag for rec in ns1["TRAIN_RECORDS"] for tag in rec["tag"].split("+")}
    for mp in ns1["HELD_OUT_MIDPOINTS"]:
        assert trained.isdisjoint({mp["tag_a"], mp["tag_b"], mp["bridge_tag"]})
    assert ns1["JEPA_CKPT_VERSION"] == ("v3-inductive" if ckpt_style == "v3" else "v2-transductive")
    if ckpt_style == "v3":
        assert ns1["RESOLVED_DESC_VECTORS_PATH"].name.startswith("desc_embeddings_Qwen_Qwen3-Embedding-4B_")
    assert ns1["CONFIG"]["EVAL_EMBED_MODEL"] == "llm-centered"
    assert len(ns1["VAL_NLL_RECORDS"]) == min(3, len(ns1["VAL_SINGLE_RECORDS"]))
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    assert (run_dir / "metrics.jsonl").is_file()

    # Mixup targets must never use the old boilerplate prefix and must vary sentence starters
    assert len(ns1["TRAIN_MIXUP_RECORDS"]) > 0
    for rec in ns1["TRAIN_MIXUP_RECORDS"]:
        assert "a dramatic situation where" not in rec["target_text"].casefold()
    if len(ns1["TRAIN_MIXUP_RECORDS"]) >= 3:
        starters = {" ".join(rec["target_text"].split()[:3]).casefold() for rec in ns1["TRAIN_MIXUP_RECORDS"]}
        assert len(starters) > 1, "Mixup targets collapsed to a single 3-word starter"

    # Frozen LLM weights MUST be bitwise unchanged after training
    for k, before_t in llm_before_1.items():
        after_t = ns1["LLM"].state_dict()[k]
        assert torch.allclose(before_t, after_t), f"Frozen LLM param {k} changed during training!"

    # Check KL loss behavior (0.0 by default on v3; > 0.0 when explicitly enabled on v2)
    m1 = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [m["epoch"] for m in m1] == [1]
    assert np.isfinite(m1[0]["train_nll"])
    if test_kl_weight is None:
        assert ns1["CONFIG"]["KL_WEIGHT"] == pytest.approx(0.0)
        assert m1[0]["train_kl"] == pytest.approx(0.0)
    else:
        assert m1[0]["train_kl"] > 0.0

    # Pre-tokenized collation must not re-run TOKENIZER.encode
    assert all("s_tensor" in rec and "tgt_tensor" in rec for rec in ns1["TRAIN_RECORDS"])
    orig_encode = ns1["TOKENIZER"].encode
    def _forbid_encode(*args, **kwargs):
        raise AssertionError("collate_stage_b_batch should use pre-tokenized tensors, not call TOKENIZER.encode")
    monkeypatch.setattr(ns1["TOKENIZER"], "encode", _forbid_encode)
    records = [ns1["TRAIN_RECORDS"][0], ns1["TRAIN_RECORDS"][-1]]
    batch = ns1["collate_stage_b_batch"](records)
    monkeypatch.setattr(ns1["TOKENIZER"], "encode", orig_encode)

    # Compare student and optional teacher spans to the original text, including EOS.
    roles = ["student"]
    if test_kl_weight:
        assert batch["teacher_spans"][0][0] != batch["teacher_spans"][1][0]
        roles.append("teacher")
    targets = [
        orig_encode(rec["target_text"], add_special_tokens=False)[:23] + [ns1["TOKENIZER"].eos_token_id]
        for rec in records
    ]
    assert batch["flat_targets"].tolist() == targets[0] + targets[1]
    for i, target in enumerate(targets):
        for role in roles:
            start, length = batch[f"{role}_spans"][i]
            assert batch[f"{role}_ids"][i, start + 1:start + 1 + length].tolist() == target

    # Compare cached Qwen generation (without penalties) against greedy full-prefix recomputation.
    model, projector = ns1["LLM"], ns1["PROJECTOR"]
    z = ns1["TRAIN_RECORDS"][0]["z"]
    ids = torch.tensor([ns1["MASKED_PROMPT_IDS"]])
    prompt_len = ids.size(1)
    # A random tiny model may emit EOS immediately. Force four steps for this comparison.
    monkeypatch.setattr(ns1["TOKENIZER"], "eos_token_id", model.config.vocab_size)
    with torch.no_grad():
        for _ in range(4):
            with ns1["soft_prompt_inputs"](model, projector, torch.from_numpy(_unit(z))[None], ids) as inputs:
                token = model(**inputs, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)
            ids = torch.cat([ids, token], dim=1)
            if token.item() == ns1["TOKENIZER"].eos_token_id:
                break
    assert ids.size(1) > prompt_len + 1
    expected = ns1["TOKENIZER"].decode(ids[0, prompt_len:].tolist())
    assert (
        ns1["decode_jepa_vector"](
            model, projector, z, max_new_tokens=4, repetition_penalty=1.0, no_repeat_ngram_size=0
        )
        == expected
    )

    # Verify repetition_penalty > 1.0 and no_repeat_ngram_size prevent repeating n-gram loops
    tok_a, tok_b = 5, 6
    orig_lm_head = model.lm_head.weight.detach().clone()
    with torch.no_grad():
        # Bias two normal word tokens to loop while keeping special tokens below normal vocab
        model.lm_head.weight.zero_()
        model.lm_head.weight[:4] = -10.0
        for idx_t in range(4, min(14, model.lm_head.weight.shape[0])):
            model.lm_head.weight[idx_t] = 0.5 - 0.01 * idx_t
        model.lm_head.weight[tok_a] = 1.0
        model.lm_head.weight[tok_b] = 0.99
    try:
        unpenalized = ns1["decode_jepa_vector"](
            model, projector, z, max_new_tokens=8, repetition_penalty=1.0, no_repeat_ngram_size=0
        )
        penalized = ns1["decode_jepa_vector"](
            model, projector, z, max_new_tokens=8, repetition_penalty=1.25, no_repeat_ngram_size=2
        )
    finally:
        with torch.no_grad():
            model.lm_head.weight.copy_(orig_lm_head)
    unpen_toks = unpenalized.split()
    pen_toks = penalized.split()
    assert len(set(unpen_toks)) <= 2, f"Expected looping without penalties, got: {unpenalized!r}"
    pen_bigrams = list(zip(pen_toks, pen_toks[1:]))
    assert len(pen_bigrams) == len(set(pen_bigrams)), f"Repeated bigram leaked despite no_repeat_ngram_size=2: {penalized!r}"

    proj_after_ep1 = {k: v.detach().clone() for k, v in ns1["PROJECTOR"].state_dict().items()}

    # Simulate mid-publish interrupt before Phase 2 resume
    (run_dir / "latest.pt.tmp").write_bytes(b"partial")
    (run_dir / "metrics.jsonl").write_text("{", encoding="utf-8")
    (run_dir / "best.pt").unlink()

    # Phase 2: resume cleanly for epoch 2
    ns2, llm_before_2 = _run_notebook(max_epochs=2)
    assert ns2["start_epoch"] == 2
    assert (run_dir / "best.pt").is_file()

    # Frozen LLM weights still unchanged after epoch 2
    for k, before_t in llm_before_2.items():
        assert torch.allclose(before_t, ns2["LLM"].state_dict()[k])

    # Projector weights updated between epoch 1 and epoch 2
    proj_changed = any(
        not torch.allclose(proj_after_ep1[k], ns2["PROJECTOR"].state_dict()[k])
        for k in proj_after_ep1
    )
    assert proj_changed, "Projector weights did not update during resumed epoch 2!"

    m2 = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [m["epoch"] for m in m2] == [1, 2]

    # Verify summary.json and README.md emit all 4 midpoint gates, eval embedding metadata & before/after tables
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "stage-b-decoder-v1"
    assert summary["inject_layer"] == inject_layer
    assert summary["kl_weight"] == pytest.approx(0.0 if test_kl_weight is None else test_kl_weight)
    assert summary["eval_embed_model"] == "llm-centered"
    assert np.isfinite(summary["catalog_mean_pairwise_cos"])
    assert summary["catalog_mean_pairwise_cos"] < 0.5
    assert summary["counts"]["val_nll_samples"] == min(3, summary["counts"]["val_single"])
    gates = summary["midpoint_eval"]["gates"]
    assert set(gates.keys()) == {
        "gate1_not_parroting",
        "gate2_not_snapping",
        "gate3_not_mush",
        "gate4_bridge_check",
    }
    assert gates["gate4_bridge_check"]["n_bridge_pairs"] > 0
    assert len(summary["single_tag_examples"]) > 0
    assert len(summary["steering_examples"]) > 0

    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "llm-centered" in readme
    assert "catalog_mean_pairwise_cos" in readme
    assert "1. Not Parroting" in readme
    assert "2. Not Snapping" in readme
    assert "3. Not Mush" in readme
    assert "4. Bridge Check" in readme
    assert "Before vs. After: Nearest Tag Snap vs. Decoded Midpoint Explanation" in readme
    assert "Concept Arithmetic Steering" in readme

    if ckpt_style == "v3":
        # Run the HF evaluation branch offline with a tiny model and known last-token outputs.
        import transformers
        from types import SimpleNamespace

        class Encoder:
            config = SimpleNamespace(hidden_size=ns2["PRECOMPUTED_DESC_EMBS"].shape[1])

            def to(self, device):
                return self

            def eval(self):
                pass

            def __call__(self, input_ids, **kwargs):
                states = torch.full((*input_ids.shape, self.config.hidden_size), 3.0)
                states[:, -1, 1:] = 0
                return SimpleNamespace(last_hidden_state=states)

        embedded = []

        def tokenizer(name, padding_side):
            assert padding_side == "left"

            def encode(texts, **kwargs):
                embedded.extend(texts)
                ids = torch.tensor([[0, 1]] * len(texts))
                return transformers.BatchEncoding({"input_ids": ids, "attention_mask": ids})

            encode.pad_token = "pad"
            return encode

        monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
        monkeypatch.setattr(transformers.AutoModel, "from_pretrained", lambda *a, **kw: Encoder())
        for org in ("Qwen", "Other"):
            embedded.clear()
            ns2["CONFIG"]["EVAL_EMBED_MODEL"] = f"{org}/Qwen3-Embedding-4B"
            exec(code_cells[-1], ns2)
            reuse = org == "Qwen"
            assert ns2["SUMMARY"]["eval_embed_reused_cache"] is reuse
            assert embedded == ([] if reuse else ns2["CATALOG_TEXTS"]) + ns2["MIDPOINT_DECODED_TEXTS"]
            assert np.all(ns2["DECODED_MIDPOINT_EMBS"][:, 0] == 1)

    # Same dimensions and file names must not permit resuming on different latents.
    vec_path = (
        drive_root / "cache/desc_embeddings_Qwen_Qwen3-Embedding-4B_synth.npy"
        if ckpt_style == "v3"
        else data_dir / "vectors.npy"
    )
    vectors = np.load(vec_path)
    vectors[1] *= -1
    np.save(vec_path, vectors)
    with pytest.raises(ValueError, match="Training data or settings changed"):
        _run_notebook(max_epochs=3)


@pytest.mark.parametrize("budget_stop", [False, True])
def test_stage_b_mid_epoch_checkpoint_and_exact_resume(
    budget_stop: bool,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    data_dir, jepa_ckpt = _build_synthetic_stage_b_fixture(tmp_path / "fix_mid", ckpt_style="v2")
    drive_root = tmp_path / "drive_mid"
    run_dir = tmp_path / "run_mid"
    code_cells = _code_cells(_load_notebook())

    def _set_env() -> None:
        monkeypatch.setenv("SB_DRIVE_ROOT", str(drive_root))
        monkeypatch.setenv("SB_LOCAL_DATA_DIR", str(data_dir))
        monkeypatch.setenv("SB_JEPA_CHECKPOINT_PATH", str(jepa_ckpt))
        monkeypatch.delenv("SB_JEPA_DESC_VECTORS_PATH", raising=False)
        monkeypatch.delenv("SB_EVAL_EMBED_MODEL", raising=False)
        monkeypatch.setenv("SB_RESUMABLE_DRIVE_DIR", str(run_dir))
        monkeypatch.setenv("SB_RUN_NAME", "test_stage_b_mid_resume")
        monkeypatch.setenv("SB_BASE_LLM", "tiny-test")
        monkeypatch.setenv("SB_NUM_SOFT_TOKENS", "4")
        monkeypatch.setenv("SB_INJECT_LAYER", "0")
        monkeypatch.setenv("SB_PROJECTOR_HIDDEN_DIM", "32")
        monkeypatch.setenv("SB_KL_WEIGHT", "0.0")
        monkeypatch.setenv("SB_MIXUP_FRAC", "0.25")
        monkeypatch.setenv("SB_MAX_TARGET_TOKENS", "24")
        monkeypatch.setenv("SB_DECODE_MAX_NEW_TOKENS", "12")
        monkeypatch.setenv("SB_MAX_VAL_SAMPLES", "2")
        monkeypatch.setenv("SB_LOG_EVERY_STEPS", "1")
        monkeypatch.setenv("SB_PREVIEW_SAMPLES_PER_EPOCH", "1")
        monkeypatch.setenv("SB_CHECKPOINT_EVERY_STEPS", "1")
        monkeypatch.setenv("SB_NUM_VAL_MIDPOINTS", "2")
        monkeypatch.setenv("SB_NUM_STEER_EXAMPLES", "1")
        monkeypatch.setenv("SB_BATCH_SIZE", "4")
        monkeypatch.setenv("SB_MAX_EPOCHS", "1")
        monkeypatch.setenv("SB_PATIENCE", "5")
        monkeypatch.setenv("SB_LR", "1e-2")
        monkeypatch.setenv("SB_MAX_WALL_MINUTES", "10")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    _set_env()
    seen_before: list[list[str]] = []
    nll_before: list[float] = []
    ns1: dict = {}
    if budget_stop:
        monkeypatch.setenv("SB_CHECKPOINT_EVERY_STEPS", "0")
    with nullcontext() if budget_stop else pytest.raises(RuntimeError, match="simulated crash"):
        for idx, src in enumerate(code_cells, start=2):
            exec(compile(src, f"stage_b_jepa_decoder.ipynb#cell{idx}", "exec"), ns1)
            if "Cell 6:" in src:
                orig_collate = ns1["collate_stage_b_batch"]
                orig_loss = ns1["compute_stage_b_loss"]

                def _tracking_collate(recs, _orig=orig_collate):
                    if ns1.get("PROJECTOR") is None or ns1["PROJECTOR"].training:
                        seen_before.append([r["tag"] for r in recs])
                    return _orig(recs)

                def _crashing_loss(llm, projector, batch, _orig=orig_loss):
                    if budget_stop:
                        ns1["wall_budget_sec"] = 0
                    elif len(nll_before) == 1:
                        raise RuntimeError("simulated crash")
                    loss, nll_v, kl_v = _orig(llm, projector, batch)
                    nll_before.append(float(nll_v))
                    return loss, nll_v, kl_v

                ns1["collate_stage_b_batch"] = _tracking_collate
                ns1["compute_stage_b_loss"] = _crashing_loss

    if budget_stop:
        assert ns1["SUMMARY"]["stopped_reason"] == "wall_clock_budget_mid_epoch"
        assert ns1["SUMMARY"]["best_val_loss"] is None
        assert ns1["SUMMARY"]["evaluated_steps_in_partial_epoch"] == 1
    latest_path = run_dir / "latest.pt"
    assert latest_path.is_file()
    assert not (run_dir / "best.pt").exists(), "Mid-epoch checkpoint must not publish best.pt"
    mid_ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
    assert mid_ckpt["epoch"] == 0
    assert mid_ckpt["in_progress_epoch"] == 1
    assert mid_ckpt["next_batch_idx"] == 1
    assert mid_ckpt["running_steps"] == 1
    assert mid_ckpt["running_train_nll_sum"] == pytest.approx(nll_before[0])

    # Clear captured output before resume
    capsys.readouterr()
    _set_env()
    if budget_stop:
        monkeypatch.delenv("SB_BATCH_SIZE")
    seen_after: list[list[str]] = []
    nll_after: list[float] = []
    ns2: dict = {}
    for idx, src in enumerate(code_cells, start=2):
        exec(compile(src, f"stage_b_jepa_decoder.ipynb#cell{idx}", "exec"), ns2)
        if "Cell 6:" in src:
            orig_collate2 = ns2["collate_stage_b_batch"]
            orig_loss2 = ns2["compute_stage_b_loss"]

            def _tracking_collate2(recs, _orig=orig_collate2):
                if ns2.get("PROJECTOR") is None or ns2["PROJECTOR"].training:
                    seen_after.append([r["tag"] for r in recs])
                return _orig(recs)

            def _tracking_loss2(llm, projector, batch, _orig=orig_loss2):
                loss, nll_v, kl_v = _orig(llm, projector, batch)
                if projector.training:
                    nll_after.append(float(nll_v))
                return loss, nll_v, kl_v

            ns2["collate_stage_b_batch"] = _tracking_collate2
            ns2["compute_stage_b_loss"] = _tracking_loss2

    out2 = capsys.readouterr().out
    assert "Resumed mid-epoch from" in out2 and "next_batch_idx=1" in out2

    # Zero duplicate batches and exact coverage of the deterministic epoch permutation
    epoch_rng = np.random.default_rng(ns2["CONFIG"]["SEED"] + 1000 * 1)
    expected_order = epoch_rng.permutation(len(ns2["TRAIN_RECORDS"])).tolist()
    expected_batches = [
        [ns2["TRAIN_RECORDS"][i]["tag"] for i in expected_order[s : s + 4]]
        for s in range(0, len(expected_order), 4)
    ]
    assert seen_before[:1] == expected_batches[:1]
    assert seen_after == expected_batches[1:]

    # Completed epoch clears in-progress resume fields and records accumulated train_nll
    final_ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
    assert final_ckpt["epoch"] == 1
    assert final_ckpt["in_progress_epoch"] is None
    assert final_ckpt["next_batch_idx"] == 0
    assert (run_dir / "best.pt").is_file()

    metrics = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [m["epoch"] for m in metrics] == [1]
    expected_train_nll = sum(nll_before + nll_after) / len(expected_batches)
    assert metrics[0]["train_nll"] == pytest.approx(expected_train_nll, rel=1e-5)


def test_synthetic_midpoints_training_split_and_fingerprint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("torch")
    data, checkpoint = _build_synthetic_stage_b_fixture(tmp_path)
    monkeypatch.setenv("SB_BASE_LLM", "tiny-test")
    monkeypatch.setenv("SB_LOCAL_DATA_DIR", str(data))
    monkeypatch.setenv("SB_DRIVE_ROOT", str(tmp_path))
    monkeypatch.setenv("SB_JEPA_CHECKPOINT_PATH", str(checkpoint))
    monkeypatch.setenv("SB_MAX_TRAIN_SAMPLES", "8")
    monkeypatch.delenv("SB_SYNTHETIC_MIDPOINTS_PATH", raising=False)
    ns: dict = {}
    cells = _code_cells(_load_notebook())
    for cell in cells:
        exec(cell, ns)
        if "Cell 4:" in cell:
            break

    a, b = [r["tag"] for r in ns["TRAIN_SINGLE_RECORDS"][:2]]
    path = tmp_path / "rows.jsonl"
    ns["CONFIG"]["SYNTHETIC_MIDPOINTS_PATH"] = str(path)
    row = dict(tag_a=a, tag_b=b, alpha=0.4, text="A unified mechanism.")
    excluded = set(ns["RANKED_TAGS"]) - {r["tag"] for r in ns["TRAIN_SINGLE_RECORDS"]}
    lines = [json.dumps(row)] + [json.dumps(dict(row, tag_b=t)) for t in excluded | {"unknown"}]
    path.write_text("\n".join(lines))
    exec(cell, ns)
    assert [r["target_text"] for r in ns["TRAIN_MIXUP_RECORDS"]] == [row["text"]]
    fingerprint = ns["DATA_FINGERPRINT"]
    exec(cell, ns)
    assert ns["DATA_FINGERPRINT"] == fingerprint
    path.write_text(json.dumps(dict(row, text="Changed.")))
    exec(cell, ns)
    assert ns["DATA_FINGERPRINT"] != fingerprint

    for bad in ({"alpha": float("nan")}, {"alpha": -1}, {"alpha": 2}, {"text": " "}, {"tag_b": a}, {}):
        path.write_text(lines[0] + "\n" + (json.dumps(row | bad) if bad else "{"))
        with pytest.raises(ValueError, match="rows.jsonl:2:"):
            exec(cell, ns)
