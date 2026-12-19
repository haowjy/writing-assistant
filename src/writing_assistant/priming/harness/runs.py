"""The harness's jobs: stock references, the Skywork bridge, the Table 1 reproduction, and a
fake job for exercising the queue.

A job is `python -m writing_assistant.priming.harness job <name> --dir <out> [options]`; the
queue passes `{dir}`. Each resumes: generations are cached by recipe (a rerun reuses every
finished call), and scores are written as shards per prompt. Generation and scoring take turns
on the card: the writer's server runs for the generation phase and is stopped before the
scorers load.

The writer is the endpoint's: its models.toml `weights` (`repo@revision`) is the recipe's
writer and, as a local snapshot, the `{weights}` argument of its `serve` argv. A server
already answering on the port is used only if its `/v1/models` root is that snapshot.

The read surface is a job option. `--surface audit` is refused unless the queue started the
job as an auditor job from a commit checkout (`CP_AUDITOR=1`, see `queue.Job.auditor`).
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
from typing import Any

import httpx

from writing_assistant.priming.contract import Decoder, Recipe
from writing_assistant.priming.harness.evaluate import select
from writing_assistant.priming.harness.generate import PRIMER_TEMPLATE_ID, RESPONSE_TEMPLATE_ID, Generator, Input
from writing_assistant.priming.harness.metrics import mean_ci
from writing_assistant.priming.harness.queue import die_with_parent
from writing_assistant.priming.harness.records import Records
from writing_assistant.priming.harness.shards import Shards, atomic

# The paper's evaluation decoding (Section 4): temperature 1.0, top-p 1.0, 4096 tokens, thinking on.
EVAL_DECODER = Decoder(temperature=1.0, top_p=1.0, max_tokens=4096)


def snapshot(weights: str) -> Path:
    """The local Hugging Face snapshot of `repo@revision`; it must already be downloaded."""
    repo, rev = weights.split("@")
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", "~/.cache/huggingface")) / "hub")
    path = hub.expanduser() / f"models--{repo.replace('/', '--')}" / "snapshots" / rev
    if not path.is_dir():
        raise FileNotFoundError(f"{weights} is not in the local Hugging Face cache ({path})")
    return path


def stock(ep: dict[str, Any], thinking: bool = True, decoder: Decoder = EVAL_DECODER) -> Recipe:
    return Recipe(writer=ep["weights"], writer_quant=ep["quant"], thinking=thinking, decoder=decoder)


@contextmanager
def served(client, endpoint: str, log: Path) -> Iterator[None]:
    """The endpoint answering with its pinned weights: used as is if something already serves
    them; else started from its models.toml `serve` argv, waited for, and stopped (SIGTERM,
    then SIGKILL) on exit. A server on the port with other weights is refused."""
    ep = client.endpoints[endpoint]
    url = ep["base_url"].rstrip("/") + "/models"
    weights = str(snapshot(ep["weights"]))

    def up() -> bool:
        try:
            r = httpx.get(url, timeout=2)
        except httpx.HTTPError:
            return False
        if r.status_code != 200:
            return False
        roots = {m.get("root") for m in r.json()["data"]}
        if weights not in roots:
            raise RuntimeError(f"{endpoint} serves {sorted(map(str, roots))}, not {ep['weights']} ({weights})")
        return True

    if up():
        yield
        return
    with log.open("a") as f:
        # Its own session (stopped as a group: vLLM forks an engine process) that dies with
        # this job even if the job is killed outright.
        proc = subprocess.Popen([weights if a == "{weights}" else a for a in ep["serve"]], stdout=f,
                                stderr=subprocess.STDOUT, start_new_session=True, preexec_fn=die_with_parent)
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

    split = a.split or ("audit-dev" if a.surface == "audit" else "train")
    if a.surface == "audit":
        if os.environ.get("CP_AUDITOR") != "1":
            raise manifest.Forbidden("--surface audit runs only as an auditor job from a commit checkout")
        rows = manifest.read("audit", auditor=True, purpose=a.cmd, splits=[split])
    else:
        rows = manifest.read("loop", splits=[split])
    subroles = tuple(a.subroles.split(",")) if split == "train" else ("",)
    sources = tuple(s.strip() for s in a.source.split(",") if s.strip())
    source_arg: str | tuple[str, ...] = sources[0] if len(sources) == 1 else sources
    if a.cmd == "rm-bridge":  # half cal-fit (to fit the bridge), half cal-check (to check it)
        return [*select(rows, source=source_arg, split=split, subroles=("cal-fit",), count=a.count // 2,
                        stratify=a.stratify),
                *select(rows, source=source_arg, split=split, subroles=("cal-check",), count=a.count - a.count // 2,
                        stratify=a.stratify)]
    return select(rows, source=source_arg, split=split, subroles=subroles, count=a.count, stratify=a.stratify)


async def generate(a: argparse.Namespace, models_toml: Path, prompts: list[Input]):
    from writing_assistant.llm.client import LLMClient

    client = LLMClient(models_toml)
    gen = Generator(client, a.endpoint, Records(a.surface), seed=a.seed)
    recipe = stock(client.endpoints[a.endpoint])
    t = time.monotonic()
    primed = None
    try:
        with served(client, a.endpoint, a.dir / "server.log"):
            refs = await gen.references(recipe, prompts, a.n)
            if a.cmd == "table1":
                primer = recipe.model_copy(update={"template": PRIMER_TEMPLATE_ID})
                writer = recipe.model_copy(update={"primer": f"{recipe.writer}:untrained",
                                                   "template": RESPONSE_TEMPLATE_ID})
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
    return table1(a.dir, a.surface, a.seed, prompts, refs, primed)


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
    # Exclude empty responses so cap-inside-thinking empties do not inflate Spearman or skew the bridge.
    valid = [[j for j, g in enumerate(gs) if g.response.strip()] for gs in refs]
    excluded_empty = sum(len(gs) - len(v) for gs, v in zip(refs, valid))
    result: dict = {"excluded_empty": excluded_empty}
    for sub in ("cal-fit", "cal-check"):
        idx = [i for i, p in enumerate(prompts) if p.row.subrole == sub]
        rhos = [spearman([small[i][j] for j in valid[i]], [big[i][j] for j in valid[i]])
                for i in idx if len(valid[i]) >= 2]
        rhos = [r for r in rhos if r == r]  # a prompt with tied scores has no rank correlation
        result[sub] = {"prompts": len(idx), "macro_spearman": float(np.mean(rhos)) if rhos else float("nan"),
                       "defined": len(rhos)}
    fit = [i for i, p in enumerate(prompts) if p.row.subrole == "cal-fit" and valid[i]]
    chk = [i for i, p in enumerate(prompts) if p.row.subrole == "cal-check" and valid[i]]
    fit_s = np.concatenate([[small[i][j] for j in valid[i]] for i in fit])
    fit_b = np.concatenate([[big[i][j] for j in valid[i]] for i in fit])
    slope, icept = np.polyfit(fit_s, fit_b, 1)
    pred = np.concatenate([np.polyval([slope, icept], [small[i][j] for j in valid[i]]) for i in chk])
    true = np.concatenate([[big[i][j] for j in valid[i]] for i in chk])
    pooled_r2 = float(1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum())
    # Within-prompt R^2 removes between-prompt mean differences (which dominate pooled R^2).
    pred_c = np.concatenate([p_i - p_i.mean() for i in chk if len(valid[i]) >= 2
                             for p_i in (np.polyval([slope, icept], [small[i][j] for j in valid[i]]),)])
    true_c = np.concatenate([t_i - t_i.mean() for i in chk if len(valid[i]) >= 2
                             for t_i in (np.asarray([big[i][j] for j in valid[i]], dtype=np.float64),)])
    within_r2 = float(1 - ((true_c - pred_c) ** 2).sum() / (true_c ** 2).sum())
    within_pearson_r2 = float(np.corrcoef(pred_c, true_c)[0, 1] ** 2)
    result["bridge"] = {"slope": float(slope), "intercept": float(icept), "check_r2": pooled_r2,
                        "within_prompt_r2": within_r2, "within_prompt_pearson_r2": within_pearson_r2}
    result["keep_4b"] = result["cal-check"]["macro_spearman"] >= 0.8
    (out / "rm-bridge.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)
    return 0


def table1(out: Path, surface, seed: int, prompts: list[Input], refs, primed) -> int:
    import gc

    import numpy as np
    import torch

    from writing_assistant.priming.harness.metrics import prompt_table
    from writing_assistant.priming.harness.records import Score
    from writing_assistant.priming.harness.scorers import GRADER, DebertaEquivalence, JinaEmbedder, grader
    from writing_assistant.priming.harness.tracks import TRACKS

    records, shards = Records(surface), Shards(out)
    rows = {"reference": refs, "cp-untrained": primed}

    # Stage scorers one family at a time, each saved before the next loads, so a local reward-model
    # grader never shares 24 GB VRAM with Jina+DeBERTa. Grading is a shard per prompt and arm
    # (a judge takes ~30 s a response), under the grader the job pinned on its first run.
    shards.run(["grader"], lambda _: GRADER)
    grader_name = shards.read("grader")
    pending = [f"quality.{arm}.{i:04d}" for arm in rows for i in range(len(prompts))
               if not shards.done(f"quality.{arm}.{i:04d}")]
    if pending:
        t = time.monotonic()
        quality = grader(grader_name)

        def grade(name: str) -> list[float]:
            _, arm, i = name.split(".")
            return quality(prompts[int(i)].text, [g.response for g in rows[arm][int(i)]])

        shards.run(pending, grade)
        print(json.dumps({"phase": "quality", "shards": len(pending), "seconds": round(time.monotonic() - t)}),
              flush=True)
        del quality
        gc.collect()
        torch.cuda.empty_cache()

    emb_dir = out / "emb"
    emb_dir.mkdir(exist_ok=True)
    need_emb = [arm for arm in rows if not (emb_dir / f"{arm}.npy").exists()]
    if need_emb:
        t = time.monotonic()
        jina = JinaEmbedder()
        for arm in need_emb:
            flat = [g.response for gs in rows[arm] for g in gs]
            with atomic(emb_dir / f"{arm}.npy") as f:
                np.save(f, jina(flat).reshape(len(prompts), len(rows[arm][0]), -1))
        print(json.dumps({"phase": "jina", "seconds": round(time.monotonic() - t)}), flush=True)
        del jina
        gc.collect()
        torch.cuda.empty_cache()

    q_by_arm = {arm: [shards.read(f"quality.{arm}.{i:04d}") for i in range(len(prompts))] for arm in rows}
    e_by_arm = {arm: np.load(emb_dir / f"{arm}.npy") for arm in rows}
    version = TRACKS["1"].eval_version
    eq = DebertaEquivalence()
    for i, p in enumerate(prompts):
        def work(name: str, i=i, p=p) -> dict:
            arm = name.split(".")[0]
            texts = [g.response for g in rows[arm][i]]
            rtexts = [g.response for g in refs[i]]
            tbl = prompt_table(texts, e_by_arm[arm][i], q_by_arm[arm][i],
                               rtexts, e_by_arm["reference"][i], q_by_arm["reference"][i], eq)
            records.score([Score(row_id=p.row.row_id, track="1", arm=arm, eval_version=version, scores=tbl,
                                  grader=grader_name, run=out.name, split=p.row.split, seed=seed,
                                  generations=[g.row.row_id for g in rows[arm][i]])])
            return tbl
        shards.run([f"reference.{i:04d}", f"cp-untrained.{i:04d}"], work)
    del eq
    gc.collect()
    torch.cuda.empty_cache()

    table: dict[str, Any] = {arm: {} for arm in rows}
    for arm in rows:
        cols = [shards.read(f"{arm}.{i:04d}") for i in range(len(prompts))]
        kept = [c for c in cols if not c.get("refs_insufficient")]
        table[arm]["dropped_prompts"] = len(cols) - len(kept)
        for metric in cols[0]:
            table[arm][metric] = mean_ci([c[metric] for c in kept])
    (out / "table1.json").write_text(json.dumps(table, indent=1))
    print(json.dumps({arm: {"diversity": table[arm]["diversity"], "filtered_distinct": table[arm]["filtered_distinct"],
                            "dropped_prompts": table[arm]["dropped_prompts"]}
                      for arm in table}), flush=True)
    return 0


def fake(out: Path, shards: int = 10, seconds: float = 1.0) -> dict[str, int]:
    """A CPU-only stand-in for a GPU job: `shards` steps of `seconds` each. Kill it mid-run and
    run it again to see the queue resume it from the next unwritten shard."""
    def step(name: str) -> dict[str, Any]:
        time.sleep(seconds)
        return {"shard": name, "pid": os.getpid()}

    return Shards(out).run([f"{i:04d}" for i in range(shards)], step)
