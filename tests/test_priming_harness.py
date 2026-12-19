"""The harness failures the portfolio names: a killed run that does not resume, a writer variant
read as reward or training data, and a cached generation served under another writer or
merged with another sample."""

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


def _row(split: str = "train", subrole: str = "fit") -> Row:
    return Row(row_id="p:1", source="p", source_id="1", group_id="g:1", raw_sha256=raw_sha256("x"),
               norm_sha256=norm_sha256("x"), split=split, subrole=subrole)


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


def test_reward_and_training_readers_never_see_a_writer_variant(tmp_path):
    store = Records("loop", tmp_path)
    store.append([Generation(row=_row().model_copy(update={"row_id": key}), recipe=recipe, seed=0, sample=0,
                             track="7", response="r")
                  for key, recipe in (("a", STOCK), ("b", VARIANT))])
    assert {g.row.row_id for g in store.generations("7", "analysis")} == {"a", "b"}
    assert {g.row.row_id for g in store.generations("7", "reward")} == {"a"}
    assert {g.row.row_id for g in store.generations("7", "train")} == {"a"}


def test_cached_generation_is_never_served_under_another_writer(tmp_path, fake_llm):
    llm = fake_llm(["one", "two", "three", "four"])
    gen = Generator(llm, "gemma-4-26b", Records("loop", tmp_path))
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
    gen = Generator(llm, "gemma-4-26b", Records("loop", tmp_path))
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
            for i in range(10)}
    cand = {f"p:{i}": {"filtered_distinct": 3.5, "quality": 29.5, "refs_quality_sd": 4.0, "refs_insufficient": 0.0}
            for i in range(10)}
    base["p:empty"] = {"filtered_distinct": 0.0, "quality": -999.0, "refs_quality_sd": 0.0, "refs_insufficient": 1.0}
    cand["p:empty"] = {"filtered_distinct": 0.0, "quality": -999.0, "refs_quality_sd": 0.0, "refs_insufficient": 1.0}
    verdict = decide(TRACKS["1"], [cand], base, floors=["quality"])
    assert verdict.won and "sd =" in verdict.seeds[0][1].rule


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
