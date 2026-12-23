"""The harness failures the portfolio names: a killed run that does not resume, a writer variant
or a record a later manifest moved read as reward or training data, a training row drawing on a
forbidden row, a cached generation served under another writer or merged with another sample,
a slice too small for its bootstrap gate, and a track graded by its own training reward."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from writing_assistant.priming.contract import Generation, Recipe, Row, norm_sha256, raw_sha256
from writing_assistant.priming.harness.generate import Generator, Input
from writing_assistant.priming.harness.records import Records

STOCK = Recipe(writer="Qwen/Qwen3-8B@rev")
VARIANT = STOCK.model_copy(update={"writer_variant": "ftpo-1"})
LIVE = {"p:1": ("train", "fit")}


def _row(split: str = "train", subrole: str = "fit", row_id: str = "p:1") -> Row:
    return Row(row_id=row_id, source="p", source_id=row_id, group_id="g:1", raw_sha256=raw_sha256("x"),
               norm_sha256=norm_sha256("x"), split=split, subrole=subrole)


def _gen(key: str, prompt: str, subrole: str = "fit", recipe: Recipe = STOCK, track: str = "7") -> Generation:
    row = _row(subrole=subrole, row_id=key).model_copy(update={"parents": [prompt]})
    return Generation(row=row, recipe=recipe, seed=0, sample=0, track=track, response=key)


def test_killed_runner_resumes_the_job_from_its_last_shard(tmp_path):
    env = os.environ | {"WA_DATA": str(tmp_path), "CUDA_VISIBLE_DEVICES": ""}
    cli = [sys.executable, "-m", "writing_assistant.priming.harness", "queue"]
    subprocess.run([*cli, "submit-fake", "fake", "--shards", "8", "--seconds", "0.3"], env=env, check=True)
    runner = subprocess.Popen([*cli, "run"], env=env)
    progress = tmp_path / "creative-priming/v0/jobs/fake/progress.jsonl"
    while not progress.exists() or len(progress.read_text().splitlines()) < 3:
        time.sleep(0.05)
    runner.send_signal(signal.SIGKILL)
    runner.wait()
    time.sleep(0.5)  # the job dies with its runner; it must not write after this
    written = len(progress.read_text().splitlines())
    assert 3 <= written < 8
    subprocess.run([*cli, "run"], env=env, check=True)
    out = (tmp_path / "creative-priming/v0/jobs/fake/job.log").read_text().splitlines()
    assert json.loads(out[-1]) == {"done": 8 - written, "skipped": written}
    shards = [json.loads(line)["shard"] for line in progress.read_text().splitlines()]
    assert sorted(shards) == [f"{i:04d}" for i in range(8)]  # each shard once


def test_reward_and_training_readers_never_see_a_writer_variant_or_a_stale_record(tmp_path):
    # Prompt p:2 left the manifest and p:3 moved to cal-check after their generations were written.
    store = Records("loop", tmp_path, live=LIVE | {"p:3": ("train", "cal-check")})
    store.append([_gen("a", "p:1"), _gen("b", "p:1", recipe=VARIANT), _gen("c", "p:2"), _gen("d", "p:3")])
    assert {g.row.row_id for g in store.generations("7", "analysis")} == {"a", "b"}
    assert {g.row.row_id for g in store.generations("7", "reward")} == {"a"}
    assert {g.row.row_id for g in store.generations("7", "train")} == {"a"}
    assert store.check("7") == {STOCK.key()[:16]: {"ok": 1, "dropped": 1, "moved": 1}, VARIANT.key()[:16]: {"ok": 1}}


def test_a_training_row_drawing_on_a_cal_check_generation_is_refused(tmp_path, monkeypatch):
    import pytest
    from writing_assistant.priming import manifest
    from writing_assistant.priming.harness import export

    prompts = [_row(), _row(subrole="cal-check", row_id="p:2")]
    monkeypatch.setattr(manifest, "read", lambda surface, splits=(): prompts)
    store = Records("loop", tmp_path, live={r.row_id: (r.split, r.subrole) for r in prompts})
    store.append([_gen("a", "p:1", track="4"), _gen("r", "p:2", subrole="cal-check", track="refs")])

    def dpo(g, drawn):
        return {"chosen": g.response, "rejected": drawn.generation("r").response}

    with pytest.raises(manifest.Forbidden, match="ancestor r is train/cal-check"):
        export.generations("4", tmp_path / "dpo.jsonl", dpo, records=store)
    export.generations("4", tmp_path / "sft.jsonl", lambda g, drawn: {"text": g.response}, records=store)


def test_cached_generation_is_never_served_under_another_writer(tmp_path, fake_llm):
    llm = fake_llm(["one", "two", "three", "four"])
    gen = Generator(llm, "gemma-4-26b", Records("loop", tmp_path, live=LIVE))
    prompt = [Input(_row(), "Tell me a story.")]
    first = asyncio.run(gen.run(STOCK, prompt, 2, track="1"))
    again = asyncio.run(gen.run(STOCK, prompt, 2, track="1"))
    variant = asyncio.run(gen.run(VARIANT, prompt, 2, track="1"))
    assert [g.response for g in again[0]] == [g.response for g in first[0]] == ["one", "two"]
    assert [g.response for g in variant[0]] == ["three", "four"]
    assert len(llm.requests) == 4


def test_writer_responses_to_equal_primers_stay_separate_generations(tmp_path, fake_llm):
    # Two empty primers give two equal writer inputs; each response keeps its own cache key.
    llm = fake_llm(["", "", "angle", "w0", "w1", "w2"])
    gen = Generator(llm, "gemma-4-26b", Records("loop", tmp_path, live=LIVE))
    prompt = [Input(_row(), "Tell me a story.")]
    primer, writer = STOCK.model_copy(update={"template": "p"}), STOCK.model_copy(update={"template": "w"})
    first = asyncio.run(gen.primed(primer, writer, prompt, 3, track="1", arm="cp"))
    again = asyncio.run(gen.primed(primer, writer, prompt, 3, track="1", arm="cp"))
    assert len({g.row.row_id for g in first[0]}) == 3
    assert sorted(g.response for g in again[0]) == sorted(g.response for g in first[0]) == ["w0", "w1", "w2"]


def test_empty_references_are_excluded_from_quality_bar_and_flagged():
    import numpy as np
    from writing_assistant.priming.harness.auditor import decide
    from writing_assistant.priming.harness.metrics import prompt_table
    from writing_assistant.priming.harness.tracks import TRACKS

    eq = lambda r, heads: [False] * len(heads)
    emb = np.array([[1.0, 0.0], [0.0, 1.0]])
    refs_emb = np.array([[0.0, 1.0]] * 4 + [[1.0, 0.0]] * 4)
    # Four valid refs (mean 30) plus four empty refs (-10) must not pull the quality bar below 30.
    tbl = prompt_table(["a", "b"], emb, [25.0, 35.0], ["r1", "r2", "r3", "r4", "", " ", "", ""],
                       refs_emb, [28.0, 30.0, 32.0, 30.0, -10.0, -10.0, -10.0, -10.0], eq)
    assert tbl["refs_valid"] == 4.0 and tbl["refs_excluded"] == 4.0 and tbl["refs_insufficient"] == 0.0
    assert tbl["survivors"] == 0.0

    # Prompts with too few valid refs are flagged and skipped by the auditor.
    tbl_bad = prompt_table(["a", "b"], emb, [25.0, 35.0], [""] * 8, refs_emb, [-10.0] * 8, eq)
    assert tbl_bad["refs_insufficient"] == 1.0
    base = {f"p:{i}": {"filtered_distinct": 2.0, "quality": 30.0, "refs_quality_sd": 4.0, "refs_insufficient": 0.0}
            for i in range(20)}
    cand = {f"p:{i}": {"filtered_distinct": 3.5, "quality": 29.5, "refs_quality_sd": 4.0, "refs_insufficient": 0.0}
            for i in range(20)}
    base["p:empty"] = {"filtered_distinct": 0.0, "quality": -999.0, "refs_quality_sd": 0.0, "refs_insufficient": 1.0}
    cand["p:empty"] = {"filtered_distinct": 0.0, "quality": -999.0, "refs_quality_sd": 0.0, "refs_insufficient": 1.0}
    verdict = decide(TRACKS["1"], [cand], base, floors=["quality"])
    assert verdict.won and "sd =" in verdict.seeds[0][1].rule


def test_a_slice_with_two_families_is_described_not_gated():
    import pytest
    from writing_assistant.priming.harness.auditor import TooFewUnits, decide, describe
    from writing_assistant.priming.harness.tracks import TRACKS

    base = {f"p:{i}": {"filtered_distinct": 2.0} for i in range(12)}
    cand = {f"p:{i}": {"filtered_distinct": 3.0 + i % 2} for i in range(12)}
    units = {f"p:{i}": f"family-{i % 2}" for i in range(12)}
    with pytest.raises(TooFewUnits):
        decide(TRACKS["1"], [cand], base, units, floors=[])
    assert describe(TRACKS["1"], cand, base, units)["family-1"] == {"mean_diff": 2.0, "prompts": 6.0}


def test_deviation_uses_the_same_reference_count_for_every_prompt():
    import itertools

    import numpy as np
    from writing_assistant.priming.harness.metrics import deviation

    rng = np.random.default_rng(0)
    e, refs = rng.normal(size=(3, 5)), rng.normal(size=(8, 5))
    # The expected nearest of 4 references drawn from 8 equals the mean over every 4-subset.
    brute = np.mean([deviation(e, refs[list(s)], n=4) for s in itertools.combinations(range(8), 4)], axis=0)
    assert np.allclose(deviation(e, refs, n=4), brute)


def test_no_track_is_graded_by_the_model_it_trained_against():
    import pytest
    from writing_assistant.priming.harness.auditor import ArmRun, verdict
    from writing_assistant.priming.harness.records import Score
    from writing_assistant.priming.harness.scorers import TRAINING_REWARD, grader
    from writing_assistant.priming.harness.tracks import TRACKS

    with pytest.raises(ValueError, match="training reward"):
        grader(TRAINING_REWARD)
    store = Records("audit", Path("/nonexistent"), live={f"p:{i}": ("audit-dev", "") for i in range(20)})
    v = TRACKS["4"].eval_version
    store.scores = lambda track: [Score(row_id=f"p:{i}", track="4", arm=a, eval_version=v, run=a, split="audit-dev",
                                        seed=seed, generations=[f"g:{a}:{i}"], scores={"filtered_distinct": 1.0},
                                        grader=TRAINING_REWARD)
                                  for i in range(20) for seed, a in enumerate(("s0", "s1", "base"))]
    with pytest.raises(ValueError, match="not a grader independent"):
        verdict("4", [ArmRun("s0", "s0"), ArmRun("s1", "s1")], ArmRun("base", "base"), records=store)


def test_held_out_test_rows_and_repeated_seeds_never_decide_an_audit(tmp_path):
    import pytest
    from writing_assistant.priming.harness.auditor import ArmRun, verdict
    from writing_assistant.priming.harness.records import Score
    from writing_assistant.priming.harness.tracks import TRACKS

    v = TRACKS["1"].eval_version
    live = {f"d:{i}": ("audit-dev", "") for i in range(20)} | {f"t:{i}": ("test", "") for i in range(40)}
    store = Records("audit", Path("/nonexistent"), live=live)

    def lines(split: str, prefix: str, n: int, run: str, arm: str, seed: int, value: float) -> list[Score]:
        return [Score(row_id=f"{prefix}:{i}", track="1", arm=arm, eval_version=v, run=run, split=split, seed=seed,
                      generations=[f"g:{run}:{i}"], scores={"filtered_distinct": value}, grader="judge:x")
                for i in range(n)]

    # On audit-dev the candidate loses; on test, under the same arm names, it would win.
    scores = (lines("audit-dev", "d", 20, "c0", "cand", 0, 1.0) + lines("audit-dev", "d", 20, "c1", "cand", 1, 1.0)
              + lines("audit-dev", "d", 20, "b", "base", 0, 2.0) + lines("test", "t", 40, "tc", "cand", 0, 9.0)
              + lines("test", "t", 40, "tb", "base", 0, 1.0))
    store.scores = lambda track: scores
    cands, base = [ArmRun("cand", "c0"), ArmRun("cand", "c1")], ArmRun("base", "b")
    assert not verdict("1", cands, base, records=store, floors=[]).won
    with pytest.raises(ValueError, match="comparison is on audit-dev"):
        verdict("1", [ArmRun("cand", "tc")], ArmRun("base", "tb"), records=store, floors=[])
    with pytest.raises(ValueError, match="repeat a seed"):
        verdict("1", [ArmRun("cand", "c0"), ArmRun("cand", "c0")], base, records=store, floors=[])
    with pytest.raises(PermissionError, match="cannot go in the loop store"):
        Records("loop", tmp_path, live={}).score(lines("test", "t", 1, "tc", "cand", 0, 9.0))
    assert not any(tmp_path.rglob("scores.jsonl"))


def test_fiction_rule_rejects_coding_prompts_and_grpo_gen_batch_shrinks():
    from writing_assistant.priming.contract import normalize
    from writing_assistant.priming.sources import FICTION_RULE, is_fiction
    from writing_assistant.priming.train.scaffold import grpo_generation_batch_size

    assert FICTION_RULE == "fiction-kw-v1"
    for coding in ("python script for a nix flake", "title within 140 characters", "matplotlib scatter plot"):
        assert not is_fiction(normalize(coding))
    for fiction in ("write a short story", "episode script for scooby doo", "cyberpunk novella with a plot twist"):
        assert is_fiction(normalize(fiction))
    assert [grpo_generation_batch_size(b, 4) for b in (32, 16, 8, 4, 2, 1)] == [32, 16, 8, 4, 4, 4]
