"""Tests for the Track 2 Colab GPU notebook and its bundle packer."""

from __future__ import annotations

import ast
import gzip
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks/track2_jepa.ipynb"
PACKER_SCRIPT = REPO_ROOT / "scripts/priming/pack_track2_colab_bundle.py"


def _load_notebook() -> dict:
    return json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _build_synthetic_track2_fixture(root: Path, n_tags: int = 40, n_train_groups: int = 24, n_dev_groups: int = 12) -> None:
    """Create a tiny but schema-faithful Track 2 protocol-fix directory."""
    tv = root / "tvtropes/20000"
    train_dir = tv / "matrix/train"
    dev_dir = tv / "matrix/loop-dev"
    vec_dir = tv / "l3ae-description-16384-vectors"
    desc_dir = tv / "description-input-16384"
    panel_dir = root / "idea-panel"
    for d in (train_dir, dev_dir, vec_dir, desc_dir, panel_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(17)
    tags = [f"Main/Trope{i:03d}" for i in range(n_tags)]

    # Build train rows with clustered tag co-occurrence so learning has real signal
    train_rows = []
    support = {t: 0 for t in tags}
    for g_idx in range(n_train_groups):
        cluster = g_idx % 4
        base = cluster * (n_tags // 4)
        pool = tags[base : base + (n_tags // 4)] + tags[:4]
        chosen = sorted(set(rng.choice(pool, size=min(8, len(pool)), replace=False).tolist()))
        for t in chosen:
            support[t] += 1
        train_rows.append({
            "work": f"Series/TrainWork{g_idx:03d}",
            "group": f"tvtropes:family:train{g_idx:03d}",
            "split": "train",
            "tags": chosen,
        })

    # Ensure every tag has at least support 1 in train
    for i, t in enumerate(tags):
        if support[t] == 0:
            train_rows[i % len(train_rows)]["tags"] = sorted(set(train_rows[i % len(train_rows)]["tags"] + [t]))
            support[t] += 1

    with gzip.open(train_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row) + "\n")

    train_vocab = {
        t: {"term": t.split("/", 1)[1], "train_support": int(support[t]), "rarity": "common"}
        for t in sorted(tags)
    }
    (train_dir / "vocab.json").write_text(json.dumps(train_vocab), encoding="utf-8")

    # Build loop-dev rows (plus 1 unseen tag)
    dev_rows = []
    for g_idx in range(n_dev_groups):
        cluster = g_idx % 4
        base = cluster * (n_tags // 4)
        pool = tags[base : base + (n_tags // 4)] + tags[:4]
        chosen = sorted(set(rng.choice(pool, size=min(7, len(pool)), replace=False).tolist()))
        if g_idx == 0:
            chosen = sorted(chosen + ["Main/UnseenTrope999"])
        dev_rows.append({
            "work": f"Series/DevWork{g_idx:03d}",
            "group": f"tvtropes:family:dev{g_idx:03d}",
            "split": "loop-dev",
            "tags": chosen,
        })

    with gzip.open(dev_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in dev_rows:
            f.write(json.dumps(row) + "\n")

    dev_vocab = dict(train_vocab)
    dev_vocab["Main/UnseenTrope999"] = {"term": "Unseen Trope 999", "train_support": 0, "rarity": "unseen"}
    (dev_dir / "vocab.json").write_text(json.dumps(dev_vocab), encoding="utf-8")

    # Description vectors (row 0 = zeros, rows 1..n_vec = normalized random vectors)
    n_vec = n_tags - 4
    ranked = [t for t, _ in sorted(train_vocab.items(), key=lambda kv: (-kv[1]["train_support"], kv[0]))]
    vec_ids = ranked[:n_vec]
    vecs = np.zeros((n_vec + 1, 16), dtype=np.float32)
    raw = rng.standard_normal((n_vec, 16)).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=1, keepdims=True) + 1e-8
    vecs[1:] = raw
    np.save(vec_dir / "vectors.npy", vecs)
    (vec_dir / "config.json").write_text(json.dumps({"task": "text-matching", "max_length": 128}), encoding="utf-8")
    np.savez(
        tv / "sample.npz",
        ids=np.array(ranked),
        support=np.array([train_vocab[t]["train_support"] for t in ranked], dtype=np.int64),
    )

    (desc_dir / "tvtropes.json").write_text(
        json.dumps({"counts": {"requested": n_vec}, "descriptions": {t: f"Description for {t}" for t in vec_ids}}),
        encoding="utf-8",
    )

    # Tiny idea-panel fixture
    panel_tags = ranked[:12]
    ids_map = {str(i + 1): t for i, t in enumerate(panel_tags)}
    values_map = {
        t: [1.0 / float(np.sqrt(max(1, train_vocab[t]["train_support"]))), 0.0, 0.0, 0.0]
        for t in panel_tags
    }
    design = {
        "arms": ["ease8192", "ease16384", "description"],
        "settings": {"ease8192": "a", "ease16384": "b", "description": "c"},
        "sample": {
            "census": {"size": 6, "tags": panel_tags[:6]},
            "tail/disagree": {"size": 12, "tags": panel_tags[6:12]},
        },
        "values": values_map,
        "ids": ids_map,
    }
    (panel_dir / "design.json").write_text(json.dumps(design), encoding="utf-8")
    label_lines = ["id\tterm\tlabel"]
    for i, t in enumerate(panel_tags, start=1):
        lbl = "idea" if i % 3 != 0 else ("not-idea" if i % 6 == 0 else "unclear")
        label_lines.append(f"{i}\t{train_vocab[t]['term']}\t{lbl}")
    (panel_dir / "labels.tsv").write_text("\n".join(label_lines) + "\n", encoding="utf-8")
    (panel_dir / "result.json").write_text(json.dumps({"labelling": {"idea": 8, "not-idea": 2, "unclear": 2}}), encoding="utf-8")
    (panel_dir / "README.md").write_text("# Synthetic idea panel\n", encoding="utf-8")


def test_notebook_nbformat_ast_and_config() -> None:
    assert NOTEBOOK_PATH.is_file(), f"Missing notebook: {NOTEBOOK_PATH}"
    nb = _load_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    assert len({c["id"] for c in nb["cells"]}) == 7
    assert nb["cells"][0]["cell_type"] == "markdown"

    code_cells = _code_cells(nb)
    assert len(code_cells) == 6
    for idx, src in enumerate(code_cells, start=2):
        ast.parse(src, filename=f"track2_jepa.ipynb#cell{idx}")

    config_cell = code_cells[0]
    for token in (
        "MAX_WALL_MINUTES",
        "DRIVE_ROOT",
        "USE_DESC_INIT",
        "USE_SIGREG_VICREG",
        "CU_RATES_PER_HOUR",
        "1.94",
        "8.88",
        "10.05",
        "18.05",
    ):
        assert token in config_cell, f"Config cell missing expected token: {token}"


def test_bundle_packer_dry_run_and_pack(tmp_path: Path) -> None:
    fixture = tmp_path / "protocol-fix"
    _build_synthetic_track2_fixture(fixture)
    out_tar = tmp_path / "out/track2_tvtropes_bundle.tar.gz"

    dry = subprocess.run(
        [sys.executable, str(PACKER_SCRIPT), "--source-dir", str(fixture), "--out", str(out_tar), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[DRY RUN]" in dry.stdout
    assert "gwscli drive create_file" in dry.stdout
    assert "ids.json" in dry.stdout
    assert not out_tar.exists()

    real = subprocess.run(
        [sys.executable, str(PACKER_SCRIPT), "--source-dir", str(fixture), "--out", str(out_tar)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PACKED]" in real.stdout
    assert out_tar.is_file()

    with tarfile.open(out_tar, mode="r:gz") as tf:
        names = set(tf.getnames())
        assert "manifest.json" in names
        assert "tvtropes/20000/l3ae-description-16384-vectors/ids.json" in names
        assert "idea-panel/labels.tsv" in names
        manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
        assert manifest["file_count"] == len(manifest["files"])
        assert manifest["total_bytes"] > 0


def test_notebook_end_to_end_interrupt_resume_and_eval(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    fixture = tmp_path / "protocol-fix"
    _build_synthetic_track2_fixture(fixture)
    run_dir = tmp_path / "drive-run"

    code_cells = _code_cells(_load_notebook())

    def _run_notebook_cells(max_epochs: int) -> dict:
        monkeypatch.setenv("LOCAL_DATA_DIR", str(fixture))
        monkeypatch.setenv("T2_RUN_DIR", str(run_dir))
        monkeypatch.setenv("T2_RUN_NAME", "test_jepa_synth")
        monkeypatch.setenv("T2_MAX_EPOCHS", str(max_epochs))
        monkeypatch.setenv("T2_PATIENCE", "5")
        monkeypatch.setenv("T2_BATCH_SIZE", "8")
        monkeypatch.setenv("T2_EMBED_DIM", "32")
        monkeypatch.setenv("T2_NUM_HEADS", "4")
        monkeypatch.setenv("T2_NUM_NEGATIVES", "16")
        monkeypatch.setenv("T2_MAX_WALL_MINUTES", "10")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        ns: dict = {}
        for idx, src in enumerate(code_cells, start=2):
            exec(compile(src, f"track2_jepa.ipynb#cell{idx}", "exec"), ns)
        return ns

    # Phase 1: run 1 epoch and simulate disconnect/interrupt
    _run_notebook_cells(max_epochs=1)
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()
    metrics_1 = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert [m["epoch"] for m in metrics_1] == [1]
    assert np.isfinite(metrics_1[0]["vicreg_loss"])
    assert metrics_1[0]["train_q_norm"] > 0.1

    # Disconnect after latest.pt commits but before the other writes finish.
    (run_dir / "latest.pt.tmp").write_bytes(b"incomplete")
    (run_dir / "metrics.jsonl").write_text("{")
    (run_dir / "best.pt").unlink()

    # Phase 2: resume from latest.pt and train epoch 2 -> final eval
    ns2 = _run_notebook_cells(max_epochs=2)
    assert ns2["start_epoch"] == 2
    metrics_2 = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    assert [m["epoch"] for m in metrics_2] == [1, 2]
    assert np.isfinite(metrics_2[1]["loss"])
    assert np.isfinite(metrics_2[1]["vicreg_loss"])
    assert metrics_2[1]["train_q_norm"] > 0.1
    assert metrics_2[1]["train_eff_rank"] > 1.0

    # Verify Cell 7 summary.json and README.md outputs
    summary_path = run_dir / "summary.json"
    readme_path = run_dir / "README.md"
    assert summary_path.is_file()
    assert readme_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["run_name"] == "test_jepa_synth"
    assert summary["evaluated_epoch"] in (1, 2)
    assert set(summary["loop_dev"]["recall"].keys()) == {"5", "10", "20"}
    assert set(summary["loop_dev"]["recall"]["10"].keys()) == {"seen", "head", "mid", "rare"}
    assert summary["loop_dev"]["diagnostics"]["mean_query_norm"] > 0.1
    assert summary["loop_dev"]["diagnostics"]["effective_rank"] > 1.0
    assert len(summary["loop_dev"]["examples"]) == 10
    assert "portable_idea" in summary["idea_panel"]
    assert "non_idea" in summary["idea_panel"]

    readme = readme_path.read_text(encoding="utf-8")
    assert "EASE 8,192" in readme
    assert "Description L³AE" in readme
    assert "10 Concrete Top-10 Prediction Examples" in readme

    assert (run_dir / "best.pt").is_file()
    for example in summary["loop_dev"]["examples"]:
        assert not set(example["visible"]).intersection(example["top10"])

    # Same schedule as the resumed run (epoch 1 always uses the initial LR).
    resumed = torch.load(run_dir / "latest.pt", weights_only=False)
    run_dir = tmp_path / "continuous"
    _run_notebook_cells(max_epochs=2)
    continuous = torch.load(run_dir / "latest.pt", weights_only=False)
    for key, tensor in continuous["model"].items():
        assert torch.equal(resumed["model"][key], tensor), key
    assert torch.equal(resumed["rng_torch"], continuous["rng_torch"])

    # A nearly exhausted catalog must not return masked-out visible candidates.
    tags = ns2["RANKED_TAGS"]
    result = ns2["evaluate_examples"](
        ns2["MODEL"],
        [{"group": "g", "work": "w", "visible": tags[:-1], "masked": tags[-1:]}],
        ns2["TAG_TO_IDX"], ns2["IDX_TO_TAG"], ns2["BAND_OF"],
        ns2["TAG_INV_SQRT_SUPPORT"], ns2["DEVICE"], collect_examples=1,
    )
    assert result["examples"][0]["top10"] == tags[-1:]


@pytest.mark.parametrize("legacy", [False, True])
def test_packers_verify_consumed_splits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, legacy: bool):
    import hashlib
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from scripts.priming.pack_track2_colab_bundle import collect_bundle_entries
    from scripts.priming.pack_track2_v3_bundle import pack_v3_bundle

    _build_synthetic_track2_fixture(tmp_path)
    matrix = tmp_path / "tvtropes/20000/matrix"

    def pack():
        if legacy:
            return collect_bundle_entries(tmp_path)
        return pack_v3_bundle(matrix, tmp_path / "bundle.tar.gz", dry_run=True)

    orphan = matrix / "train/99999.jsonl.counts.json"
    orphan.write_text("{}")
    with pytest.raises(FileNotFoundError, match="99999"):
        pack()
    orphan.unlink()
    (matrix / "descriptions.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="receipt.json"):
        pack()
    files = {
        str(path.relative_to(matrix)): {"bytes": path.stat().st_size,
                                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for split in ("train", "loop-dev") for path in (matrix / split).iterdir()
    }
    held = matrix / "audit-dev/00000.jsonl.gz"
    held.parent.mkdir()
    held.touch()
    files["audit-dev/00000.jsonl.gz"] = {}
    (matrix / "receipt.json").write_text(json.dumps({"schema_version": "concept-baskets-v1", "files": files}))
    original = Path.open

    def guarded(path, *args, **kwargs):
        assert path != held
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded)
    pack()
    (matrix / "train/vocab.json").write_text("{}")
    with pytest.raises(ValueError, match="vocab.json"):
        pack()
