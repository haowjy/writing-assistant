"""Tests for the Rolling Multi-Chapter Eval Harness runner, resume, drift, and CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from writing_assistant.evals.longform_structural.assets import (
    DEFAULT_ASSETS_ROOT,
    resolve_constory_assets,
)
from writing_assistant.evals.longform_structural.constory_checker import (
    CONSTORY_TAXONOMY,
    locate_quote,
)
from writing_assistant.evals.longform_structural.drift import compute_luar_trajectory
from writing_assistant.evals.longform_structural.kb import (
    DEFAULT_SEED_BIBLES_PATH,
    load_seed_bibles,
)
from writing_assistant.evals.longform_structural.mocks import (
    MockRollingAnnotatorClient,
    MockWriterClient,
)
from writing_assistant.evals.longform_structural.rolling_chapters import (
    RollingChapterHarness,
    main as rolling_main,
    map_constory_errors_to_chapters,
    stitch_manuscript,
)

_HAS_CONSTORY_ASSETS = (DEFAULT_ASSETS_ROOT / "constory-bench" / "prompts").exists()


# ---------------------------------------------------------------------------
# 1. Resumable per-chapter checkpointing & failure recovery
# ---------------------------------------------------------------------------

class _CrashOnceWriter(MockWriterClient):
    def __init__(self, crash_on_call: int, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.crash_on_call = crash_on_call
        self.crashed = False

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> str:
        if not self.crashed and self.call_count + 1 == self.crash_on_call:
            self.crashed = True
            raise RuntimeError(f"Simulated writer crash at call {self.crash_on_call} ({task_tag})")
        return super().complete_text(messages, task_tag=task_tag)


class _CrashOnceAnnotator(MockRollingAnnotatorClient):
    def __init__(self, crash_on_task_prefix: str, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.crash_on_task_prefix = crash_on_task_prefix
        self.crashed = False

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> dict[str, Any]:
        if not self.crashed and task_tag.startswith(self.crash_on_task_prefix):
            self.crashed = True
            raise RuntimeError(f"Simulated annotator crash at {task_tag}")
        return super().complete_json(messages, task_tag=task_tag)


def test_resumable_per_chapter_checkpointing_and_substage_resume(tmp_path: Path) -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_04_lagrange_greenhouse"])[0]
    ckpt_dir = tmp_path / "ckpts"

    w1 = MockWriterClient(words_per_chapter=200)
    a1 = _CrashOnceAnnotator(crash_on_task_prefix="kb_update:rc_04_lagrange_greenhouse:ch002")
    h1 = RollingChapterHarness(w1, a1, skip_constory=True)
    with pytest.raises(RuntimeError, match="Simulated annotator crash"):
        h1.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w1.call_count == 2

    w2 = _CrashOnceWriter(crash_on_call=2, words_per_chapter=200)
    a2 = MockRollingAnnotatorClient()
    h2 = RollingChapterHarness(w2, a2, skip_constory=True)
    with pytest.raises(RuntimeError, match="Simulated writer crash"):
        h2.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w2.call_count == 1

    w3 = MockWriterClient(words_per_chapter=200)
    a3 = MockRollingAnnotatorClient()
    h3 = RollingChapterHarness(w3, a3, skip_constory=True)
    res = h3.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w3.call_count == 1
    assert a3.call_count == 2
    assert res["num_chapters"] == 4

    w4 = MockWriterClient(words_per_chapter=200)
    a4 = MockRollingAnnotatorClient()
    h4 = RollingChapterHarness(w4, a4, skip_constory=True)
    res_cached = h4.run_bible(seed, num_chapters=4, pov_scoping="strict", checkpoint_dir=ckpt_dir)
    assert w4.call_count == 0
    assert a4.call_count == 0
    assert res_cached["total_words"] == res["total_words"]

    w5 = MockWriterClient(words_per_chapter=200)
    a5 = MockRollingAnnotatorClient()
    h5 = RollingChapterHarness(w5, a5, skip_constory=True)
    res_full = h5.run_bible(seed, num_chapters=2, pov_scoping="full", checkpoint_dir=ckpt_dir)
    assert w5.call_count == 2
    assert res_full["pov_scoping"] == "full"


@pytest.mark.parametrize("stage,status", [("kb_update", "drafted"), ("pov_leak", "kb_updated")])
def test_bad_payload_resumes_at_failed_stage(tmp_path: Path, stage: str, status: str) -> None:
    class Broken(MockRollingAnnotatorClient):
        def complete_json(self, messages, *, task_tag=""):
            result = super().complete_json(messages, task_tag=task_tag)
            if task_tag.startswith(f"{stage}:"):
                if stage == "kb_update":
                    result["new_canon_facts"][0]["fact"] = None
                else:
                    result["leaks"] = [None]
            return result

    writer = MockWriterClient(words_per_chapter=100)
    seed = load_seed_bibles()[0]
    with pytest.raises(ValueError):
        RollingChapterHarness(writer, Broken(), skip_constory=True).run_bible(
            seed, checkpoint_dir=tmp_path, num_chapters=1
        )
    assert json.loads(next(tmp_path.rglob("chapter_001.json")).read_text())["status"] == status
    annotator = MockRollingAnnotatorClient()
    RollingChapterHarness(writer, annotator, skip_constory=True).run_bible(
        seed, checkpoint_dir=tmp_path, num_chapters=1
    )
    assert writer.call_count == 1
    assert annotator.call_count == (2 if stage == "kb_update" else 1)


def test_extension_matches_uninterrupted_run_and_fingerprint_isolates_cache(tmp_path: Path) -> None:
    seed = load_seed_bibles()[0]
    writer = MockWriterClient(words_per_chapter=100)
    harness = RollingChapterHarness(writer, MockRollingAnnotatorClient(), skip_constory=True)
    harness.run_bible(seed, num_chapters=1, checkpoint_dir=tmp_path)
    extended = harness.run_bible(seed, num_chapters=2, checkpoint_dir=tmp_path)
    assert writer.call_count == 2
    assert extended == harness.run_bible(seed, num_chapters=2)

    # Different client fingerprint produces a distinct checkpoint namespace
    other_writer = MockWriterClient(model="mock-cpu-writer-v2", words_per_chapter=100)
    other_harness = RollingChapterHarness(other_writer, MockRollingAnnotatorClient(), skip_constory=True)
    other_harness.run_bible(seed, num_chapters=2, checkpoint_dir=tmp_path)
    assert other_writer.call_count == 2


# ---------------------------------------------------------------------------
# 2. End-to-end 5-chapter (~15k-word) CLI mock run + 10-chapter compaction
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not _HAS_CONSTORY_ASSETS, reason="Pinned ConStory assets not present locally")
def test_mock_5_chapter_15k_scale_e2e_strict_vs_full_and_luar_hook(tmp_path: Path) -> None:
    resolve_constory_assets(DEFAULT_ASSETS_ROOT)

    strict_dir = tmp_path / "strict_15k"
    luar_path = tmp_path / "luar_5ch.npy"
    luar_vecs = np.asarray(
        [
            [1.0, 0.0, 0.0, 0.0] + [0.0] * 12,
            [0.95, 0.30, 0.0, 0.0] + [0.0] * 12,
            [0.85, 0.50, 0.15, 0.0] + [0.0] * 12,
            [0.75, 0.60, 0.25, 0.10] + [0.0] * 12,
            [0.65, 0.65, 0.35, 0.20] + [0.0] * 12,
        ],
        dtype=np.float32,
    )
    np.save(luar_path, luar_vecs)

    rc = rolling_main(
        [
            "--bible-ids",
            "rc_01_cedar_estate",
            "--num-chapters",
            "5",
            "--pov-scoping",
            "strict",
            "--mock",
            "--mock-words-per-chapter",
            "3000",
            "--luar-embeddings",
            str(luar_path),
            "--out-dir",
            str(strict_dir),
        ]
    )
    assert rc == 0

    rep_strict = json.loads((strict_dir / "report.json").read_text(encoding="utf-8"))
    readme_strict = (strict_dir / "README.md").read_text(encoding="utf-8")

    assert rep_strict["diagnostic_only"] is True
    assert rep_strict["n_bibles"] == 1
    assert rep_strict["num_chapters"] == 5
    assert rep_strict["pov_scoping"] == "strict"

    b = rep_strict["bibles"][0]
    assert b["total_words"] >= 14_500
    assert len(b["chapters_meta"]) == 5

    kbi = b["kb_integrity"]
    assert kbi["all_seed_tentative_preserved"] is True
    assert kbi["tentative_auto_promoted_count"] == 0
    assert kbi["tentative_leaked_into_writer_prompts"] == 0
    assert kbi["blocked_promotion_attempts"] == 5
    assert kbi["final_committed_canon_count"] > kbi["seed_committed_canon_count"]
    assert kbi["resolved_threads_final"] >= 1

    cs = b["constory"]
    assert cs is not None
    assert cs["word_count"] >= 14_500
    assert set(cs["category_ced_subtype"].keys()) == set(CONSTORY_TAXONOMY.keys())
    assert cs["subtype_error_count"] >= 1
    assert cs["ced_subtype"] > 0.0
    assert sum(cs["chapter_error_counts"].values()) >= 1
    assert cs["concrete_examples"]

    assert b["pov_leaks"]["chapters_with_leak"] == 0
    assert b["pov_leaks"]["secret_leak_rate"] == 0.0

    drift = b["chapter_drift"]
    assert len(drift["per_chapter"]) == 5
    assert np.mean([r["cross_chapter_templates_per_token"] for r in drift["per_chapter"]]) == pytest.approx(
        drift["manuscript_shaib"]["cross_doc_templates_per_token"]
    )
    assert drift["per_chapter"][0]["cosine_to_ch1"] == pytest.approx(1.0)
    assert drift["per_chapter"][4]["adjacent_rougel"] is not None
    assert drift["luar"]["available"] is True
    assert drift["luar"]["embedding_dim"] == 16
    assert drift["luar"]["drift_last_minus_ch2"] < 0.0

    assert "Per-chapter trajectory" in readme_strict
    assert "ConStory-Checker CED" in readme_strict
    assert "LUAR authorship cosine" in readme_strict

    full_dir = tmp_path / "full_contrast"
    rc_full = rolling_main(
        [
            "--bible-ids",
            "rc_01_cedar_estate",
            "--num-chapters",
            "5",
            "--pov-scoping",
            "full",
            "--mock",
            "--mock-words-per-chapter",
            "400",
            "--skip-constory",
            "--out-dir",
            str(full_dir),
        ]
    )
    assert rc_full == 0
    rep_full = json.loads((full_dir / "report.json").read_text(encoding="utf-8"))
    readme_full = (full_dir / "README.md").read_text(encoding="utf-8")
    pl_full = rep_full["bibles"][0]["pov_leaks"]
    assert pl_full["chapters_with_leak"] >= 3
    assert pl_full["deterministic_leak_count"] >= 3
    assert pl_full["llm_verified_leak_count"] >= 3
    assert pl_full["secret_leak_rate"] > 0.0
    assert pl_full["concrete_examples"]
    assert "Curse-of-Knowledge POV leak examples" in readme_full


def test_long_horizon_10_chapter_rolling_summary_compaction(tmp_path: Path) -> None:
    seed = load_seed_bibles(DEFAULT_SEED_BIBLES_PATH, bible_ids=["rc_05_saltstone_compact"])[0]
    harness = RollingChapterHarness(
        MockWriterClient(words_per_chapter=180),
        MockRollingAnnotatorClient(),
        skip_constory=True,
    )
    res = harness.run_bible(
        seed,
        num_chapters=10,
        pov_scoping="strict",
        checkpoint_dir=tmp_path / "ckpt_10ch",
        luar_embedder=lambda texts: np.eye(len(texts), dtype=np.float32),
    )
    assert res["num_chapters"] == 10
    assert len(res["chapter_drift"]["per_chapter"]) == 10
    assert res["chapter_drift"]["luar"]["available"] is True
    assert res["chapter_drift"]["luar"]["source"] == "callable_hook"


# ---------------------------------------------------------------------------
# 3. LUAR validation & repeated ConStory quote mapping
# ---------------------------------------------------------------------------

def test_luar_npz_and_invalid_vectors(tmp_path: Path) -> None:
    path = tmp_path / "vectors.npz"
    np.savez(path, embeddings=np.eye(1))
    args = [
        "--mock",
        "--mock-words-per-chapter",
        "100",
        "--skip-constory",
        "--bible-ids",
        "rc_01_cedar_estate",
        "--luar-embeddings",
        str(path),
        "--out-dir",
        str(tmp_path),
    ]
    with pytest.raises(ValueError, match="row count"):
        rolling_main(args)
    assert not (tmp_path / "checkpoints").exists()
    rolling_main(args + ["--num-chapters", "1"])
    drift = json.loads((tmp_path / "report.json").read_text())["bibles"][0]["chapter_drift"]
    assert drift["luar"]["cosine_to_ch1"] == [1.0]
    for vec in (np.zeros((1, 0)), [[0]], [[np.nan]]):
        with pytest.raises(ValueError):
            compute_luar_trajectory(["text"], luar_embeddings=vec)


def test_repeated_constory_quote_has_no_unique_chapter() -> None:
    text, spans = stitch_manuscript(
        [
            dict(chapter_num=1, pov_character="A", text="Same refrain."),
            dict(chapter_num=2, pov_character="B", text="Same refrain. Unique ending."),
        ]
    )
    assert locate_quote(text, "Same refrain.") == (True, None)
    errors = [{"exact_quote": q, "quote_verified": True} for q in ("Same refrain.", "Unique ending.")]
    counts = map_constory_errors_to_chapters({"categories": {"cat": {"sub": errors}}}, text, spans)
    assert counts["chapter_error_counts"] == {"1": 0, "2": 1}
    assert counts["unlocated_error_count"] == 1
