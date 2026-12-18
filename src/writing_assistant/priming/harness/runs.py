"""The harness's GPU jobs: stock references and the Table 1 reproduction.

Each job resumes: generations are cached by recipe (a rerun reuses every finished call), and
scores are written as shards per prompt. Generation and scoring take turns on the card: the
writer's server runs for the generation phase and is stopped before the scorers load.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from writing_assistant.priming.contract import Decoder, Recipe
from writing_assistant.priming.harness.evaluate import load_prompts, score_arm
from writing_assistant.priming.harness.generate import RESPONSE_TEMPLATE_ID, PRIMER_TEMPLATE_ID, Generator
from writing_assistant.priming.harness.jobs import Shards
from writing_assistant.priming.harness.metrics import mean_ci
from writing_assistant.priming.harness.queue import die_with_parent
from writing_assistant.priming.harness.records import Records
from writing_assistant.priming.harness.scorers import MODELS

QWEN3_8B = f"{MODELS['qwen3-8b'].repo}@{MODELS['qwen3-8b'].revision}"
# The paper's evaluation decoding (Section 4): temperature 1.0, top-p 1.0, 4096 tokens, thinking on.
EVAL_DECODER = Decoder(temperature=1.0, top_p=1.0, max_tokens=4096)


def stock(quant: str, thinking: bool = True, decoder: Decoder = EVAL_DECODER) -> Recipe:
    return Recipe(writer=QWEN3_8B, writer_quant=quant, thinking=thinking, decoder=decoder)


@contextmanager
def served(client, endpoint: str, log: Path) -> Iterator[None]:
    """The endpoint answering: used as is if something already serves it; else started from its
    models.toml `serve` argv, waited for, and stopped (SIGTERM, then SIGKILL) on exit."""
    ep = client.endpoints[endpoint]
    url = ep["base_url"].rstrip("/") + "/models"

    def up() -> bool:
        try:
            return httpx.get(url, timeout=2).status_code == 200
        except httpx.HTTPError:
            return False

    if up():
        yield
        return
    with log.open("a") as f:
        # Its own session (stopped as a group: vLLM forks an engine process) that dies with
        # this job even if the job is killed outright.
        proc = subprocess.Popen(ep["serve"], stdout=f, stderr=subprocess.STDOUT, start_new_session=True,
                                preexec_fn=die_with_parent)
    try:
        deadline = time.monotonic() + 900
        while not up():
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"{endpoint}: server did not come up (see {log})")
            time.sleep(5)
        yield
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()


async def main(a: argparse.Namespace, models_toml: Path) -> int:
    from writing_assistant.llm.client import LLMClient

    # The queue stops a job with SIGTERM (its runner died): exit through `finally`, so the
    # writer's server is stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    client = LLMClient(models_toml)
    prompts = load_prompts(a.prompts, a.split)
    if a.limit:
        prompts = prompts[: a.limit]
    records = Records(a.surface)
    gen = Generator(client, a.endpoint, records)
    recipe = stock(client.endpoints[a.endpoint].get("quant", ""))
    a.dir.mkdir(parents=True, exist_ok=True)
    t = time.monotonic()
    with served(client, a.endpoint, a.dir / "server.log"):
        refs = await gen.references(recipe, prompts, a.n)
        if a.cmd == "table1":
            primer = recipe.model_copy(update={"template": PRIMER_TEMPLATE_ID})
            writer = recipe.model_copy(update={"primer": f"{QWEN3_8B}:untrained", "template": RESPONSE_TEMPLATE_ID})
            primed = await gen.primed(primer, writer, prompts, a.n, track="1", arm="cp-untrained")
    await client.aclose()
    print(json.dumps({"prompts": len(prompts), **gen.stats, "seconds": round(time.monotonic() - t)}), flush=True)
    if a.cmd == "refs":
        return 0

    from writing_assistant.priming.harness.scorers import DebertaEquivalence, JinaEmbedder, RewardModel

    embed, equivalent, quality = JinaEmbedder(), DebertaEquivalence(), RewardModel()
    shards = Shards(a.dir)
    rows = {"reference": refs, "cp-untrained": primed}
    for i, p in enumerate(prompts):
        def work(name: str, i=i, p=p) -> dict:
            arm = name.split(".")[0]
            s = score_arm("1", arm, [p], [rows[arm][i]], [refs[i]], embed=embed, equivalent=equivalent,
                          quality=quality)
            records.score(s)
            return s[0].scores
        shards.run([f"reference.{i:04d}", f"cp-untrained.{i:04d}"], work)
    table = {arm: {} for arm in rows}
    for arm in rows:
        cols = [shards.read(f"{arm}.{i:04d}") for i in range(len(prompts))]
        for metric in cols[0]:
            table[arm][metric] = mean_ci([c[metric] for c in cols])
    (a.dir / "table1.json").write_text(json.dumps(table, indent=1))
    print(json.dumps({arm: {"diversity": table[arm]["diversity"], "filtered_distinct": table[arm]["filtered_distinct"]}
                      for arm in table}))
    return 0
