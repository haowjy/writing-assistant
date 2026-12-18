"""The harness's GPU jobs: stock references, the Skywork bridge and the Table 1 reproduction.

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
from writing_assistant.priming.harness.evaluate import score_arm, select
from writing_assistant.priming.harness.generate import PRIMER_TEMPLATE_ID, RESPONSE_TEMPLATE_ID, Generator, Input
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


def prompts_for(a: argparse.Namespace) -> list[Input]:
    from writing_assistant.priming import manifest

    if a.cmd == "table1":
        rows = manifest.read("audit", auditor=True, purpose="table1-repro")
        return select(rows, source="noveltybench", split="test", count=a.count or 100)
    rows = manifest.read("loop")
    if a.cmd == "rm-bridge":  # half cal-fit (to fit the bridge), half cal-check (to check it)
        half = (a.count or 200) // 2
        return [*select(rows, source=a.source, split="train", subroles=("cal-fit",), count=half),
                *select(rows, source=a.source, split="train", subroles=("cal-check",), count=half)]
    return select(rows, source=a.source, split="train", subroles=tuple(a.subroles.split(",")), count=a.count,
                  stratify=a.stratify)


async def generate(a: argparse.Namespace, models_toml: Path, prompts: list[Input]):
    from writing_assistant.llm.client import LLMClient

    client = LLMClient(models_toml)
    gen = Generator(client, a.endpoint, Records("audit" if a.cmd == "table1" else "loop"))
    recipe = stock(client.endpoints[a.endpoint].get("quant", ""))
    t = time.monotonic()
    primed = None
    try:
        with served(client, a.endpoint, a.dir / "server.log"):
            refs = await gen.references(recipe, prompts, a.n)
            if a.cmd == "table1":
                primer = recipe.model_copy(update={"template": PRIMER_TEMPLATE_ID})
                writer = recipe.model_copy(update={"primer": f"{QWEN3_8B}:untrained", "template": RESPONSE_TEMPLATE_ID})
                primed = await gen.primed(primer, writer, prompts, a.n, track="1", arm="cp-untrained")
    finally:
        await client.aclose()
    tokens = sum(g.tokens for gs in refs for g in gs)
    print(json.dumps({"phase": "generate", "prompts": len(prompts), **gen.stats, "ref_tokens": tokens,
                      "seconds": round(time.monotonic() - t)}), flush=True)
    return refs, primed


async def main(a: argparse.Namespace, models_toml: Path) -> int:
    # The queue stops a job with SIGTERM (its runner died): exit through `finally`, so the
    # writer's server is stopped too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    a.dir.mkdir(parents=True, exist_ok=True)
    prompts = prompts_for(a)
    refs, primed = await generate(a, models_toml, prompts)
    if a.cmd == "refs":
        return 0
    if a.cmd == "rm-bridge":
        return rm_bridge(a.dir, prompts, refs)
    return table1(a.dir, prompts, refs, primed)


def spearman(a, b) -> float:
    """Spearman's rho with average ranks for ties; nan when either side is constant."""
    import numpy as np

    def ranks(x):
        x = np.asarray(x, dtype=np.float64)
        order = x.argsort(kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x))
        for v in np.unique(x):  # ties take their mean rank
            r[x == v] = r[x == v].mean()
        return r

    ra, rb = ranks(a), ranks(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def rm_bridge(out: Path, prompts: list[Input], refs) -> int:
    """Skywork-V2-Qwen3-4B against Skywork-V2-Llama-3.1-8B on the same stock responses: the
    within-prompt Spearman (macro mean) on cal-fit and cal-check, and a linear map 4B -> 8B fit
    on cal-fit and checked on cal-check. Each RM's scores are a shard per model."""
    import gc

    import numpy as np
    import torch

    from writing_assistant.priming.harness.scorers import RewardModel

    shards = Shards(out)
    for name in ("skywork-v2-qwen3-4b", "skywork-v2-llama-8b"):
        if shards.done(name):
            continue
        t = time.monotonic()
        rm = RewardModel(name)
        shards.write(name, [rm(p.text, [g.response for g in gs]) for p, gs in zip(prompts, refs)])
        print(json.dumps({"phase": name, "seconds": round(time.monotonic() - t)}), flush=True)
        del rm
        gc.collect()
        torch.cuda.empty_cache()
    small, big = shards.read("skywork-v2-qwen3-4b"), shards.read("skywork-v2-llama-8b")
    result: dict = {}
    for sub in ("cal-fit", "cal-check"):
        idx = [i for i, p in enumerate(prompts) if p.row.subrole == sub]
        rhos = [spearman(small[i], big[i]) for i in idx]
        rhos = [r for r in rhos if r == r]  # a prompt with tied scores has no rank correlation
        result[sub] = {"prompts": len(idx), "macro_spearman": float(np.mean(rhos)), "defined": len(rhos)}
    fit = [i for i, p in enumerate(prompts) if p.row.subrole == "cal-fit"]
    chk = [i for i, p in enumerate(prompts) if p.row.subrole == "cal-check"]
    slope, icept = np.polyfit(np.concatenate([small[i] for i in fit]), np.concatenate([big[i] for i in fit]), 1)
    pred, true = (np.concatenate([np.polyval([slope, icept], small[i]) for i in chk]),
                  np.concatenate([big[i] for i in chk]))
    result["bridge"] = {"slope": float(slope), "intercept": float(icept),
                        "check_r2": float(1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum())}
    result["keep_4b"] = result["cal-check"]["macro_spearman"] >= 0.8
    (out / "rm-bridge.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    return 0


def table1(out: Path, prompts: list[Input], refs, primed) -> int:
    from writing_assistant.priming.harness.scorers import DebertaEquivalence, JinaEmbedder, RewardModel

    embed, equivalent, quality = JinaEmbedder(), DebertaEquivalence(), RewardModel()
    records, shards = Records("audit"), Shards(out)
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
    (out / "table1.json").write_text(json.dumps(table, indent=1))
    print(json.dumps({arm: {"diversity": table[arm]["diversity"], "filtered_distinct": table[arm]["filtered_distinct"]}
                      for arm in table}), flush=True)
    return 0
