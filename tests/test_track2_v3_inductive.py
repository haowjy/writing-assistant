"""Tests for Track 2 v3: full-vocab descriptions, multi-source packer, and inductive JEPA notebook."""

from __future__ import annotations

import ast
import base64
import bz2
import gzip
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from writing_assistant.priming.tags.descriptions import (
    extract_lead_paragraph,
    join_registry_glosses,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EXTRACT_SCRIPT = REPO_ROOT / "scripts/priming/extract_tvtropes_descriptions.py"
PACKER_V3_SCRIPT = REPO_ROOT / "scripts/priming/pack_track2_v3_bundle.py"
NOTEBOOK_V3_PATH = REPO_ROOT / "notebooks/track2_jepa_v3.ipynb"


def _load_v3_notebook() -> dict:
    return json.loads(NOTEBOOK_V3_PATH.read_text(encoding="utf-8"))


def _code_cells(nb: dict) -> list[str]:
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def _tvt_member_name(tag: str) -> str:
    url = f"https://tvtropes.org/pmwiki/pmwiki.php/{tag}"
    b64 = base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
    return f"pages/{b64}.html.bz2"


def _make_tvt_archive(path: Path, pages: dict[str, str]) -> None:
    with tarfile.open(path, "w:gz") as tf:
        for tag, html in pages.items():
            blob = bz2.compress(html.encode("utf-8"))
            info = tarfile.TarInfo(name=_tvt_member_name(tag))
            info.size = len(blob)
            tf.addfile(info, io.BytesIO(blob))


def _build_synthetic_tvtropes_source(
    root: Path,
    *,
    n_tags: int = 36,
    n_train_groups: int = 24,
    n_dev_groups: int = 12,
) -> tuple[Path, Path, Path]:
    """Create a synthetic TV Tropes matrix dir, descriptions.json, and idea-panel dir."""
    matrix_dir = root / "tvtropes/matrix"
    train_dir = matrix_dir / "train"
    dev_dir = matrix_dir / "loop-dev"
    panel_dir = root / "idea-panel"
    for d in (train_dir, dev_dir, panel_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Poison source-root vocab.json so any read of it immediately fails!
    (matrix_dir / "vocab.json").write_text("{NOT VALID JSON — MUST NEVER BE READ", encoding="utf-8")

    rng = np.random.default_rng(23)
    # Include 2 deterministic meta-tags so NOT_IDEA_WEIGHT is exercised
    tags = ["Main/AdaptationalHeroism", "Main/SpinOff"] + [f"Main/Trope{i:03d}" for i in range(n_tags - 2)]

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

    for i, t in enumerate(tags):
        if support[t] == 0:
            train_rows[i % len(train_rows)]["tags"] = sorted(set(train_rows[i % len(train_rows)]["tags"] + [t]))
            support[t] += 1

    with gzip.open(train_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for row in train_rows:
            f.write(json.dumps(row) + "\n")

    def _term(t: str) -> str:
        if t == "Main/AdaptationalHeroism":
            return "Adaptational Heroism"
        if t == "Main/SpinOff":
            return "Spin-Off"
        return t.split("/", 1)[1]

    train_vocab = {
        t: {"term": _term(t), "train_support": int(support[t]), "rarity": "common"}
        for t in sorted(tags)
    }
    (train_dir / "vocab.json").write_text(json.dumps(train_vocab), encoding="utf-8")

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

    desc_path = root / "descriptions_full.json"
    desc_payload = {
        "max_words": 40,
        "counts": {"requested": len(tags), "descriptions": len(tags)},
        "descriptions": {t: f"Narrative pattern where {_term(t)} drives character choices and plot tension." for t in sorted(tags)},
    }
    desc_path.write_text(json.dumps(desc_payload, indent=2, sort_keys=True), encoding="utf-8")

    ranked = [t for t, _ in sorted(train_vocab.items(), key=lambda kv: (-kv[1]["train_support"], kv[0]))]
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

    return matrix_dir, desc_path, panel_dir


def test_extract_tvtropes_descriptions_full_vocab_and_registry_glosses(tmp_path: Path) -> None:
    pages = {
        "Main/HeroicSacrifice": (
            '<html><body><article id="main-article">'
            '<div class="quote"><p>Ignored quote with many words that should never appear here.</p></div>'
            '<p>A character knowingly gives up their own life to save allies or accomplish a vital goal '
            'as seen in <a href="/pmwiki/pmwiki.php/Film/SomeMovie">Some Movie</a> during the climax.</p>'
            '<p>Examples: this paragraph must stop extraction before listing works.</p>'
            '<p>Trailing paragraph that must be ignored completely after examples.</p>'
            "</article></body></html>"
        ),
        "Main/TimeLoop": (
            '<html><body><article id="main-article">'
            "<p>" + " ".join(f"word{i}" for i in range(60)) + "</p>"
            "</article></body></html>"
        ),
        "Main/IgnoredExtra": (
            '<html><body><article id="main-article">'
            "<p>This tag is not in the requested vocab and should not be extracted.</p>"
            "</article></body></html>"
        ),
    }
    archive = tmp_path / "tvtropes.tar.gz"
    _make_tvt_archive(archive, pages)

    vocab_path = tmp_path / "vocab.json"
    vocab_path.write_text(
        json.dumps({
            "Main/HeroicSacrifice": {"term": "Heroic Sacrifice", "train_support": 100},
            "Main/TimeLoop": {"term": "Time Loop", "train_support": 50},
            "Main/MissingPage": {"term": "Missing Page", "train_support": 5},
        }),
        encoding="utf-8",
    )

    terms_jsonl = tmp_path / "terms.jsonl"
    terms_jsonl.write_text(
        "\n".join([
            json.dumps({
                "term_id": "wikidata/vg:Q1",
                "source": "wikidata/vg",
                "term": "Stealth",
                "gloss": "Gameplay emphasizing avoiding detection by enemies.",
                "path": ["Video games", "Stealth"],
            }),
            json.dumps({
                "term_id": "scholarly/thompson:A1",
                "source": "scholarly/thompson",
                "term": "Identity of creator",
                "gloss": "",
                "path": ["A. Mythological motifs", "A0. Creator", "Identity of creator"],
            }),
            json.dumps({
                "term_id": "other/src:X",
                "source": "other/src",
                "term": "Excluded",
                "gloss": "Should be filtered out by --registry-sources.",
                "path": ["Excluded"],
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    # Unit check on helper functions
    lead = extract_lead_paragraph(pages["Main/HeroicSacrifice"], max_words=40)
    assert lead is not None
    assert "Ignored quote" not in lead
    assert "Some Movie" not in lead
    assert "Trailing paragraph" not in lead
    assert "gives up their own life" in lead

    reg = join_registry_glosses(terms_jsonl, sources=["wikidata/vg", "scholarly/thompson"], max_words=40)
    assert set(reg["descriptions"].keys()) == {"wikidata/vg:Q1", "scholarly/thompson:A1"}
    assert "A. Mythological motifs > A0. Creator > Identity of creator" == reg["descriptions"]["scholarly/thompson:A1"]

    # CLI end-to-end check
    out_json = tmp_path / "descriptions_full.json"
    subprocess.run(
        [
            sys.executable,
            str(EXTRACT_SCRIPT),
            "--vocab",
            str(vocab_path),
            "--archive",
            str(archive),
            "--out",
            str(out_json),
            "--max-words",
            "20",
            "--registry-terms",
            str(terms_jsonl),
            "--registry-sources",
            "wikidata/vg,scholarly/thompson",
            "--progress-every",
            "0",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["max_words"] == 20
    assert data["counts"]["requested"] == 3
    assert data["counts"]["pages_found"] == 2
    assert data["counts"]["descriptions"] == 2
    assert data["counts"]["name_only"] == 1
    assert "Main/IgnoredExtra" not in data["descriptions"]
    assert len(data["descriptions"]["Main/TimeLoop"].split()) == 20
    assert "wikidata/vg:Q1" in data["descriptions"]
    assert "other/src:X" not in data["descriptions"]
    assert list(data["descriptions"].keys()) == sorted(data["descriptions"].keys())


def test_pack_v3_bundle_single_source_uncapped_and_deterministic(tmp_path: Path) -> None:
    matrix_dir, desc_path, panel_dir = _build_synthetic_tvtropes_source(tmp_path / "src")
    out_tar_1 = tmp_path / "out/bundle1.tar.gz"
    out_tar_2 = tmp_path / "out/bundle2.tar.gz"

    dry = subprocess.run(
        [
            sys.executable,
            str(PACKER_V3_SCRIPT),
            "--tvtropes-matrix",
            str(matrix_dir),
            "--descriptions",
            str(desc_path),
            "--idea-panel",
            str(panel_dir),
            "--out",
            str(out_tar_1),
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "[DRY RUN]" in dry.stdout
    assert not out_tar_1.exists()

    for out_tar in (out_tar_1, out_tar_2):
        subprocess.run(
            [
                sys.executable,
                str(PACKER_V3_SCRIPT),
                "--tvtropes-matrix",
                str(matrix_dir),
                "--descriptions",
                str(desc_path),
                "--idea-panel",
                str(panel_dir),
                "--out",
                str(out_tar),
            ],
            check=True,
            capture_output=True,
            text=True,
        )

    with tarfile.open(out_tar_1, "r:gz") as tf1, tarfile.open(out_tar_2, "r:gz") as tf2:
        m1 = json.loads(tf1.extractfile("manifest.json").read().decode("utf-8"))
        m2 = json.loads(tf2.extractfile("manifest.json").read().decode("utf-8"))
        assert m1 == m2
        assert m1["schema_version"] == "track2-v3"
        assert m1["tvtropes_tag_prefix"] == ""
        assert m1["multi_source"] is False
        assert m1["sources"]["tvtropes"]["train_groups"] == 24
        assert m1["sources"]["tvtropes"]["loop_dev_groups"] == 12
        assert m1["description_coverage"]["coverage_ratio"] == 1.0
        ids = json.loads(tf1.extractfile("ids.json").read().decode("utf-8"))
        assert len(ids) == 36
        assert all(t.startswith("Main/") for t in ids)
        names = set(tf1.getnames())
        assert not any("audit-dev" in n or "test" in n for n in names)


def test_pack_v3_bundle_multisource_namespacing_and_leakage_rejection(tmp_path: Path) -> None:
    matrix_dir, desc_path, panel_dir = _build_synthetic_tvtropes_source(tmp_path / "src")

    # Build an extra matrix source (ifdb) with 10 train groups
    ifdb_dir = tmp_path / "src/ifdb"
    (ifdb_dir / "train").mkdir(parents=True)
    (ifdb_dir / "loop-dev").mkdir(parents=True)
    (ifdb_dir / "vocab.json").write_text("{POISON ROOT VOCAB", encoding="utf-8")
    with gzip.open(ifdb_dir / "train/00000.jsonl.gz", "wt", encoding="utf-8") as f:
        for i in range(10):
            f.write(json.dumps({
                "work": f"ifdb_w{i}",
                "group": f"ifdb:g{i}",
                "split": "train",
                "tags": ["amnesia", f"tag_{i % 3}"],
            }) + "\n")
    with gzip.open(ifdb_dir / "loop-dev/00000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({
            "work": "ifdb_dev0",
            "group": "ifdb:dev0",
            "split": "loop-dev",
            "tags": ["amnesia", "tag_0"],
        }) + "\n")

    # Build an extra single-file Layer 2/3 JSONL basket source (openalex)
    oa_file = tmp_path / "src/openalex_baskets.jsonl"
    oa_file.write_text(
        "\n".join([
            json.dumps({"work": "oa1", "group": "oa:g1", "split": "train", "tags": ["thermodynamics", "entropy"]}),
            json.dumps({"work": "oa2", "group": "oa:g2", "split": "train", "tags": ["thermodynamics", "phase_transition"]}),
        ]) + "\n",
        encoding="utf-8",
    )

    out_tar = tmp_path / "out/multisource.tar.gz"
    subprocess.run(
        [
            sys.executable,
            str(PACKER_V3_SCRIPT),
            "--tvtropes-matrix",
            str(matrix_dir),
            "--descriptions",
            str(desc_path),
            "--idea-panel",
            str(panel_dir),
            "--extra-source",
            f"ifdb={ifdb_dir}:6",
            "--extra-source",
            f"openalex={oa_file}",
            "--out",
            str(out_tar),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    with tarfile.open(out_tar, "r:gz") as tf:
        m = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
        assert m["multi_source"] is True
        assert m["tvtropes_tag_prefix"] == "tvtropes:"
        assert m["sources"]["ifdb"]["train_groups"] == 6
        assert m["sources"]["openalex"]["train_groups"] == 2
        ids = json.loads(tf.extractfile("ids.json").read().decode("utf-8"))
        assert any(t.startswith("tvtropes:Main/") for t in ids)
        assert any(t.startswith("ifdb:") for t in ids)
        assert any(t.startswith("openalex:") for t in ids)

    # Anti-leakage: reject audit-dev row in single-file extra source
    leaky_file = tmp_path / "src/leaky.jsonl"
    leaky_file.write_text(
        json.dumps({"work": "bad", "group": "gbad", "split": "audit-dev", "tags": ["a", "b"]}) + "\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(PACKER_V3_SCRIPT),
            "--tvtropes-matrix",
            str(matrix_dir),
            "--idea-panel",
            str(panel_dir),
            "--extra-source",
            f"leaky={leaky_file}",
            "--out",
            str(tmp_path / "out/should_fail.tar.gz"),
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "Anti-leakage violation" in proc.stderr


def test_v3_notebook_nbformat_ast_and_config() -> None:
    assert NOTEBOOK_V3_PATH.is_file(), f"Missing notebook: {NOTEBOOK_V3_PATH}"
    nb = _load_v3_notebook()
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    assert len({c["id"] for c in nb["cells"]}) == 9
    assert nb["cells"][0]["cell_type"] == "markdown"
    assert "3.10%" in "".join(nb["cells"][0]["source"])

    code_cells = _code_cells(nb)
    assert len(code_cells) == 8
    module = REPO_ROOT / "src/writing_assistant/priming/tags/jepa_metadata.py"
    for notebook in (nb, json.loads((REPO_ROOT / "notebooks/stage_b_jepa_decoder.ipynb").read_text())):
        cell = next(c for c in notebook["cells"] if c["id"] == "jepa-metadata")
        assert "".join(cell["source"][1:]) == module.read_text(), "Run scripts/priming/sync_jepa_metadata.py"
    for idx, src in enumerate(code_cells, start=2):
        ast.parse(src, filename=f"track2_jepa_v3.ipynb#cell{idx}")

    config_cell = code_cells[0]
    for token in (
        "BUNDLE_PATH",
        "EMBED_MODEL",
        "Qwen/Qwen3-Embedding-4B",
        "EMBED_DIM",
        "NUM_LAYERS",
        "MAX_TRAIN_GROUPS",
        "RESIDUAL_DROPOUT",
        "NOT_IDEA_WEIGHT",
        "TARGET_SUPPORT_POWER",
        "CSLS_K",
        "CU_RATES_PER_HOUR",
        "1.94",
        "8.88",
        "10.05",
        "18.05",
    ):
        assert token in config_cell, f"Config cell missing expected token: {token}"


@pytest.fixture
def run_v3(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    torch = pytest.importorskip("torch")
    matrix_dir, desc_path, panel_dir = _build_synthetic_tvtropes_source(tmp_path / "src")
    bundle_tar = tmp_path / "bundle/track2_v3_bundle.tar.gz"

    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps({
        "work": "other", "group": "other", "split": "train", "tags": [str(i) for i in range(100)],
    }))
    subprocess.run(
        [
            sys.executable,
            str(PACKER_V3_SCRIPT),
            "--tvtropes-matrix",
            str(matrix_dir),
            "--descriptions",
            str(desc_path),
            "--idea-panel",
            str(panel_dir),
            "--extra-source",
            f"extra={extra}",
            "--out",
            str(bundle_tar),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    cache_dir = tmp_path / "drive-cache"
    work_dir = tmp_path / "work"
    code_cells = _code_cells(_load_v3_notebook())

    def run(run_dir: Path, max_epochs: int = 1, power: str | None = None) -> dict:
        monkeypatch.delenv("LOCAL_DATA_DIR", raising=False)
        monkeypatch.delenv("T2_LOCAL_DATA_DIR", raising=False)
        monkeypatch.setenv("T2_BUNDLE_PATH", str(bundle_tar))
        monkeypatch.setenv("T2_WORK_DIR", str(work_dir))
        monkeypatch.setenv("T2_RUN_DIR", str(run_dir))
        monkeypatch.setenv("T2_CACHE_DIR", str(cache_dir))
        monkeypatch.setenv("T2_RUN_NAME", run_dir.name)
        monkeypatch.setenv("T2_EMBED_MODEL", "hash-test")
        monkeypatch.setenv("T2_TEST_DESC_DIM", "24")
        monkeypatch.setenv("T2_MAX_EPOCHS", str(max_epochs))
        if power is None:
            monkeypatch.delenv("T2_TARGET_SUPPORT_POWER", raising=False)
        else:
            monkeypatch.setenv("T2_TARGET_SUPPORT_POWER", power)
        monkeypatch.setenv("T2_PATIENCE", "5")
        monkeypatch.setenv("T2_BATCH_SIZE", "8")
        monkeypatch.setenv("T2_EMBED_DIM", "32")
        monkeypatch.setenv("T2_NUM_LAYERS", "2")
        monkeypatch.setenv("T2_NUM_HEADS", "2")
        monkeypatch.setenv("T2_RESIDUAL_DROPOUT", "0.3")
        monkeypatch.setenv("T2_NOT_IDEA_WEIGHT", "0.25")
        monkeypatch.setenv("T2_CSLS_K", "5")
        monkeypatch.setenv("T2_NUM_NEGATIVES", "16")
        monkeypatch.setenv("T2_MAX_WALL_MINUTES", "10")
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        ns: dict = {}
        for idx, src in enumerate(code_cells, start=2):
            exec(compile(src, f"track2_jepa_v3.ipynb#cell{idx}", "exec"), ns)
        return ns

    return run


def test_v3_notebook_end_to_end_cache_resume_dual_eval_and_csls(
    tmp_path: Path, run_v3
) -> None:
    torch = pytest.importorskip("torch")
    run_dir = tmp_path / "drive-run"
    code_cells = _code_cells(_load_v3_notebook())

    # Phase 1: fresh run -> Stage 0 computes & caches embeddings, trains epoch 1
    ns1 = run_v3(run_dir, max_epochs=1)
    assert ns1["STAGE0_CACHE_HIT"] is False
    assert ns1["META_TAG_COUNT"] >= 2
    assert (run_dir / "latest.pt").is_file()
    assert (run_dir / "best.pt").is_file()

    # Pre-v3.1 runs always used power zero but did not record the key.
    checkpoint = torch.load(run_dir / "latest.pt", map_location="cpu", weights_only=False)
    assert checkpoint["training_config"].pop("TARGET_SUPPORT_POWER") == 0.0
    torch.save(checkpoint, run_dir / "latest.pt")

    # Simulate partial disconnect
    (run_dir / "latest.pt.tmp").write_bytes(b"corrupt")
    (run_dir / "metrics.jsonl").write_text("{", encoding="utf-8")
    (run_dir / "best.pt").unlink()

    # Phase 2: resume -> Stage 0 hits Drive cache, resumes epoch 2, writes dual-mode + CSLS report
    ns2 = run_v3(run_dir, max_epochs=2)
    assert ns2["STAGE0_CACHE_HIT"] is True
    assert ns2["start_epoch"] == 2
    assert (run_dir / "best.pt").is_file()

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [m["epoch"] for m in metrics] == [1, 2]

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["schema_version"] == "track2-v3"
    assert summary["stage0_cache_hit"] is True
    assert summary["meta_tag_count"] >= 2
    assert set(summary["loop_dev"].keys()) == {"transductive", "zero_shot_inductive"}
    assert set(summary["idea_panel"].keys()) == {"transductive", "zero_shot_inductive"}
    assert summary["loop_dev"]["transductive"]["mode"] == "transductive"
    assert summary["loop_dev"]["zero_shot_inductive"]["mode"] == "zero_shot_inductive"
    assert summary["loop_dev"]["transductive"]["diagnostics"]["effective_rank"] > 1.0
    assert summary["loop_dev"]["zero_shot_inductive"]["diagnostics"]["effective_rank"] > 1.0
    assert "t2_jepa_tvtropes_v2" in summary["baselines"]

    csls = summary["steering_csls"]
    assert csls["csls_k"] == 5
    assert csls["slerp"]["raw_cosine"]["n_queries"] > 0
    assert csls["slerp"]["csls"]["n_queries"] > 0
    assert csls["arithmetic"]["raw_cosine"]["n_queries"] > 0
    assert csls["arithmetic"]["csls"]["n_queries"] > 0

    readme = (run_dir / "README.md").read_text(encoding="utf-8")
    assert "v3 Transductive" in readme
    assert "v3 Zero-Shot Inductive" in readme
    assert "3.10%" in readme
    assert "CSLS" in readme
    assert "SLERP Midpoints" in readme
    assert "12 visible sets" in readme
    assert len(ns2["TV_BAND_OF"]) == 36
    panel = ns2["IDEA_PANEL"]
    hit_counts = {"tvtropes:" + t: 1 for t in panel["labels"]}
    scores = ns2["score_idea_panel"](hit_counts, panel, ns2["TVTROPES_TAG_PREFIX"])
    assert scores["portable_idea"]["weighted_recall"] == pytest.approx(1)

    model = ns2["TagSetJEPA"](2, 16, np.zeros((3, 8), dtype="f"), np.zeros(3, dtype="f"),
                              num_layers=2, residual_dropout=1)
    for table in (model.tag_emb, model.target_tag_emb):
        assert table(torch.tensor([1])).norm() > 0
        assert table(torch.tensor([1]), zero_shot=True).norm() == 0
    assert model.encode_context(torch.zeros(2, 1, dtype=torch.long)).isfinite().all()

    ns2["CONFIG"]["TEST_DESC_DIM"] = 17
    exec(code_cells[4], ns2)
    assert ns2["DESC_DIM"] == 17


@pytest.mark.parametrize("bad_input", ["tags", "group", "work", "test", "vocab.json"])
def test_packer_rejects_malformed_or_held_out_input(tmp_path: Path, bad_input: str) -> None:
    train = {"work": "w", "group": "g", "split": "train", "tags": ["a", "b"]}
    dev = {"work": "v", "group": "h", "split": "loop-dev", "tags": ["a", "b"]}
    source = tmp_path / "matrix.jsonl"
    if bad_input == "tags":
        train["tags"] = "wrong"
    elif bad_input in ("work", "group"):
        dev[bad_input] = train[bad_input]
    elif bad_input == "test":
        source = tmp_path / "test" / "matrix.jsonl"
        source.parent.mkdir()
    else:
        source = tmp_path / bad_input
    source.write_text(json.dumps(train) + "\n" + json.dumps(dev))
    proc = subprocess.run(
        [sys.executable, str(PACKER_V3_SCRIPT), "--tvtropes-matrix", str(source),
         "--idea-panel", str(tmp_path), "--dry-run"],
        capture_output=True, text=True,
    )
    assert proc.returncode != 0
    assert ("tag IDs" if bad_input == "tags" else "Anti-leakage") in proc.stderr


def test_v31_target_support_weighting_and_v2_baseline_row(
    tmp_path: Path, run_v3
) -> None:
    nb = _load_v3_notebook()
    md_cell = "".join(nb["cells"][0]["source"])
    assert "3,622" in md_cell
    assert "4,461" not in md_cell

    def _run_with_power(run_name: str, power: str) -> tuple[dict, dict, str]:
        run_dir = tmp_path / run_name
        ns = run_v3(run_dir, power=power)
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        readme = (run_dir / "README.md").read_text(encoding="utf-8")
        return ns, summary, readme

    ns0, sum0, _ = _run_with_power("v3_p0", "0.0")
    ns5, sum5, readme5 = _run_with_power("v31_p05", "0.5")

    np.testing.assert_array_equal(ns0["TAG_TRAIN_WEIGHT"], ns0["TAG_META_WEIGHT"])
    np.testing.assert_array_equal(ns5["NEG_PROBS"], ns0["NEG_PROBS"])
    expected = ns5["TAG_SUPPORT"][1:] ** -0.5
    np.testing.assert_allclose(ns5["TAG_SUPPORT_WEIGHT"][1:], expected / expected.mean())
    np.testing.assert_allclose(
        ns5["TAG_TRAIN_WEIGHT"][1:], ns5["TAG_META_WEIGHT"][1:] * expected / expected.mean()
    )
    assert ns5["TAG_TRAIN_WEIGHT"][0] == 0

    assert sum5["config"]["TARGET_SUPPORT_POWER"] == 0.5
    assert "TARGET_SUPPORT_POWER=0.5" in readme5
    assert sum5["baselines"]["t2_jepa_tvtropes_v2"]["seen_10"] == 3622
    assert "3,622 (4.24%)" in readme5
    assert "6.19%" in readme5
    assert "4,461" not in readme5

    assert sum5["loop_dev"]["transductive"]["totals"] == sum0["loop_dev"]["transductive"]["totals"]
    assert sum5["loop_dev"]["zero_shot_inductive"]["totals"] == sum0["loop_dev"]["zero_shot_inductive"]["totals"]

    # Resuming with a different TARGET_SUPPORT_POWER must fail the config fingerprint check
    with pytest.raises(ValueError, match="Training data or settings changed"):
        _run_with_power("v31_p05", "0.25")
    with pytest.raises(ValueError, match="underflows"):
        _run_with_power("too_large", "1000")


@pytest.mark.parametrize("power", ["-1", "nan", "inf"])
def test_v31_rejects_invalid_power(monkeypatch: pytest.MonkeyPatch, power: str) -> None:
    pytest.importorskip("torch")
    monkeypatch.setenv("T2_TARGET_SUPPORT_POWER", power)
    with pytest.raises(ValueError, match="T2_TARGET_SUPPORT_POWER"):
        exec(_code_cells(_load_v3_notebook())[0], {})


def test_v3_inference_contract(tmp_path: Path, run_v3, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch
    from writing_assistant.priming.tags.steering import JEPACatalog, load_jepa_checkpoint

    run = tmp_path / "run"
    ns = run_v3(run)
    root, vectors = ns["DATA_ROOT"], ns["DESC_CACHE_NPY"]
    best = run / "best.pt"
    checkpoint = torch.load(best, map_location="cpu", weights_only=True)
    metadata = checkpoint["inference_metadata"]
    assert metadata["architecture"]["num_heads"] == 2
    assert metadata["catalog_identity"]["count"] == len(ns["RANKED_TAGS"])
    assert metadata["source_mapping"] == {"tvtropes": "tvtropes:", "extra": "extra:"}
    assert metadata["vector_identity"]["shape"] == list(ns["DESC_MATRIX"].shape)

    vocab = root / "train_vocab.json"

    def load():
        return load_jepa_checkpoint(best, vocab, vectors_path=vectors,
                                    idea_panel_labels_path=root / "idea-panel/labels.tsv")

    catalog = load()
    assert catalog.num_heads == 2
    reference = JEPACatalog(
        state_dict=catalog.state_dict, tag_ids=ns["RANKED_TAGS"], terms=catalog.terms,
        support=catalog.support, desc_matrix=ns["DESC_MATRIX"], desc_mask=ns["DESC_MASK"], num_heads=2,
    )
    assert np.linalg.norm(catalog.encode_context([0, 1, 2]) - reference.encode_context([0, 1, 2])) == 0
    excluded = {tag for tag, label in ns["IDEA_PANEL"]["labels"].items() if label == "not-idea"}
    assert len(excluded) == 2
    namespaced = {"tvtropes:" + tag for tag in excluded}
    assert set(np.array(catalog.tag_ids)[catalog.build_exclude_mask(exclude_not_idea=True)]) == namespaced

    out = tmp_path / "bundles.jsonl"
    result = subprocess.run([
        sys.executable, str(REPO_ROOT / "scripts/priming/export_jepa_bundles.py"),
        "--checkpoint", str(best), "--bundle-dir", str(root), "--vectors", str(vectors),
        "--limit-prompts", "1", "--out", str(out),
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "Excluded 2 not-idea" in result.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows and not any(c["id"] in namespaced
                            for row in rows for c in row["concepts"])

    monkeypatch.setenv("SB_BASE_LLM", "tiny-test")
    monkeypatch.setenv("SB_LOCAL_DATA_DIR", str(root))
    monkeypatch.setenv("SB_DRIVE_ROOT", str(tmp_path))
    monkeypatch.setenv("SB_JEPA_CHECKPOINT_PATH", str(best))
    monkeypatch.delenv("SB_JEPA_DESC_VECTORS_PATH", raising=False)
    (tmp_path / "cache").symlink_to(vectors.parent, target_is_directory=True)
    cells = _code_cells(json.loads((REPO_ROOT / "notebooks/stage_b_jepa_decoder.ipynb").read_text()))

    def stage_b():
        scope = {}
        for cell in cells:
            exec(cell, scope)
            if "Z_TAGS" in scope:
                return scope["Z_TAGS"]

    np.testing.assert_allclose(stage_b(), catalog.tag_vecs, atol=1e-6)
    for field, key, bad in (("catalog_identity", "sha256", "0" * 64),
                            ("vector_identity", "sha256", "0" * 64),
                            ("architecture", "num_heads", 3)):
        original = metadata[field][key]
        metadata[field][key] = bad
        torch.save(checkpoint, best)
        for consumer in (load, stage_b):
            with pytest.raises(ValueError, match=field):
                consumer()
        metadata[field][key] = original
