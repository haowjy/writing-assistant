"""Small matched reader probe: add a source gloss to each required-use uniform label."""
import argparse
import asyncio
from pathlib import Path
import random
import re
import signal
import sys

from draws import K, MODELS_TOML, REQUIRED_TEMPLATE, read, sha256, stock, writer_calls
from writing_assistant.llm.client import LLMClient
from writing_assistant.priming import manifest
from writing_assistant.priming.contract import CP, cache_key, norm_sha256
from writing_assistant.priming.harness.generate import Generator, Input
from writing_assistant.priming.harness.records import Records
from writing_assistant.priming.harness.runs import served
from writing_assistant.priming.harness.shards import Shards

DESCRIPTIONS = CP / "tracks/t2/protocol-fix/tvtropes/20000/description-input-16384/tvtropes.json"


async def run(args):
    raw_plan = read(args.plan)["draws"]
    # Use prompts outside the direct-read subsample, with one frozen sample index per prompt.
    manual = sorted(raw_plan, key=lambda pid: sha256(f"draws2-read:{pid}"))[:6]
    desc = read(DESCRIPTIONS)["descriptions"]
    rows = {row.row_id: row for row in manifest.read("loop", splits=["loop-dev"])}
    selected = []
    prompts = []
    for pid in sorted(raw_plan.keys() - set(manual), key=lambda pid: sha256(f"draws2-gloss:{pid}")):
        s = int(sha256(f"draws2-gloss-sample:{pid}")[:8], 16) % K
        ideas = raw_plan[pid]["use2-uniform"][s]
        glosses = [re.split(r"(?<=[.!?])\s", desc.get(d["tag"], ""), maxsplit=1)[0] for d in ideas]
        if not all(g and g[-1] in ".!?" and len(g.split()) >= 6 for g in glosses):
            continue
        selected.append({"prompt": pid, "sample": s, "ideas": ideas, "glosses": glosses})
        prompts.append(Input(rows[pid], rows[pid].meta["text"]))
        if len(selected) == 10:
            break
    if len(selected) != 10:
        raise RuntimeError("not enough complete source glosses")
    shards = Shards(args.out)
    if shards.done("plan") and shards.read("plan") != selected:
        raise ValueError("gloss plan changed; start a new job")
    if not shards.done("plan"):
        shards.write("plan", selected)
    endpoint = "cp-qwen3-8b"
    client = LLMClient(MODELS_TOML)
    records = Records("loop")
    base = stock(client.endpoints[endpoint])
    try:
        bare, track, bare_calls = writer_calls(base, prompts, raw_plan, "use2-uniform")
        cache = records.cached(track, bare)
        old = [cache[cache_key(bare, norm_sha256(bare_calls[i*K + item["sample"]][0].text), 0, item["sample"])]
               for i, item in enumerate(selected)]
        recipe = bare.model_copy(update={"primer": "draws:use2-uniform-gloss"})
        calls = []
        for p, item in zip(prompts, selected, strict=True):
            labels = "\n".join(f"- {d['term']}: {g}" for d, g in zip(item["ideas"], item["glosses"], strict=True))
            text = REQUIRED_TEMPLATE.format(original_prompt=p.text, ideas=labels)
            calls.append((Input(p.row, text, meta={"arm": "use2-uniform-gloss", "ideas": item["ideas"],
                                                  "glosses": item["glosses"]}), item["sample"]))
        gen = Generator(client, endpoint, records, seed=0)
        with served(client, endpoint, args.out / "server.log"):
            new = await gen.calls(recipe, calls, track=track)
        print(gen.stats, flush=True)
    finally:
        await client.aclose()

    key = {}
    for i, (p, item, bare_g, gloss_g) in enumerate(zip(prompts, selected, old, new, strict=True)):
        for kind, gen in (("bare", bare_g), ("gloss", gloss_g)):
            case = sha256(f"draws2-gloss-blind:{p.row.row_id}:{kind}")[:16]
            candidates = [f"{d['term']}: {g}" for d, g in zip(item["ideas"], item["glosses"], strict=True)]
            random.Random(i).shuffle(candidates)
            key[case] = {"arm": kind, "prompt": p.row.row_id, "generation": gen.row.row_id}
            shards.write(f"packet.{case}", {"prompt": p.text, "answer": gen.response,
                                            "candidates": candidates})
    shards.write("key", key)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan", type=Path)
    p.add_argument("out", type=Path)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    asyncio.run(run(p.parse_args()))


if __name__ == "__main__":
    main()
