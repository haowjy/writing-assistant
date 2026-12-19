"""Loop-dev writer premise test: change the TV Tropes draw rule, not the writer."""
import argparse
import asyncio
import csv
from collections import defaultdict
from functools import cache
from itertools import combinations
import json
from pathlib import Path
import random
import signal
import sys

import numpy as np

from writing_assistant.priming import manifest
from writing_assistant.priming.contract import CP, DATA, sha256
from writing_assistant.priming.harness.calibrations import VS_TEMPLATE, VS_TEMPLATE_ID, _free_cuda
from writing_assistant.priming.harness.evaluate import select
from writing_assistant.priming.harness.generate import RESPONSE_TEMPLATE, RESPONSE_TEMPLATE_ID, Generator, Input
from writing_assistant.priming.harness.metrics import DEVIATION_THRESHOLD, MIN_VALID_REFS, deviation, diversity, partition
from writing_assistant.priming.harness.records import Records
from writing_assistant.priming.harness.runs import served, stock
from writing_assistant.priming.harness.scorers import MODELS_TOML, DebertaEquivalence, JinaEmbedder, RewardModel
from writing_assistant.priming.harness.shards import Shards
from writing_assistant.priming.harness.style import WqrmScorer

DRAWS = ("ease", "uniform", "cross")
ARMS = ("direct", "vs", *DRAWS)
K = 16
GUIDANCE = "Incorporate or adapt these concrete story ideas if they fit:\n"
TV = CP / "tracks/t2/protocol-fix/tvtropes/20000"
EDGE_FILE = DATA / "taxonomy/tvtropes/tvtropes_index_edges.csv"
SOURCE = "tvtropes/tvtropes_index_edges"


def read(path):
    return json.loads(path.read_text())


def make_plan():
    rows = manifest.read("loop", splits=["loop-dev"])
    panel = select(rows, source=("writingprompts", "noveltybench"), split="loop-dev", count=60, stratify="fiction")
    prompts = [p for p in panel if p.row.meta.get("fiction")]
    with np.load(TV / "sample.npz") as data:
        ids, support = data["ids"][:8192], data["support"][:8192]
    labels = read(TV / "matrix/train/vocab.json")

    # Eligible ideas must be in the repaired, eval-allowed registry and the round-3
    # projected fit vocab. A unique display name makes the graph join unambiguous.
    index_members, member_indexes = defaultdict(set), defaultdict(set)
    with EDGE_FILE.open(newline="") as f:
        for edge in csv.DictReader(f):
            index, term = edge["index"].casefold(), edge["member"].casefold()
            index_members[index].add(term)
            member_indexes[term].add(index)
    all_indexes = set(index_members)
    # Omnibus indexes collapse almost the entire graph to four hops.
    index_members = {ix: members for ix, members in index_members.items() if 2 <= len(members) <= 128}
    member_indexes = {term: indexes & index_members.keys() for term, indexes in member_indexes.items()}
    registry = {}
    with (CP / "registry/terms.jsonl").open() as f:
        for line in f:
            t = json.loads(line)
            if t["source"] == SOURCE and t["purpose"]["eval"]:
                name = t["term"].casefold()
                registry[name] = min(t["term_id"], registry.get(name, t["term_id"]))
    by_name = defaultdict(list)
    for i, tag in enumerate(ids):
        by_name[labels[tag]["term"].casefold()].append(i)
    eligible = [ix[0] for name, ix in by_name.items()
                if len(ix) == 1 and name in registry and member_indexes.get(name) and name not in all_indexes]
    terms = {i: labels[ids[i]]["term"].casefold() for i in eligible}

    # In the index/member graph, exclude terms reachable in up to four hops via
    # index memberships. This covers shared categories and categories joined by
    # a mutual member.
    @cache
    def adjacent_indexes(index):
        return {other for member in index_members[index] for other in member_indexes[member]}

    @cache
    def far(i):
        close_indexes = set().union(*(adjacent_indexes(ix) for ix in member_indexes[terms[i]]))
        return [j for j in eligible if member_indexes[terms[j]].isdisjoint(close_indexes)]

    ease_dir = TV / "ease-8192"
    selection = read(ease_dir / "fine-post/selected.json")["weighted"]
    _, ridge, exponent = selection.split("/")
    precision = np.load(ease_dir / f"precision-{ridge}.npy", mmap_mode="r")
    denominator = -precision.diagonal()[eligible]
    prior = float(exponent) * np.log(support[eligible])
    plan = {}
    for p in prompts:
        samples = {a: [] for a in DRAWS}
        for s in range(K):
            rng = random.Random(int(sha256(f"draws:0:{p.row.row_id}:{s}")[:16], 16))
            seed = rng.choice(eligible)
            uniform = rng.choice([i for i in eligible if i != seed])
            distant = rng.choice(far(seed))
            scores = precision[seed, eligible] / denominator + prior
            scores[eligible.index(seed)] = -np.inf
            related = eligible[int(scores.argmax())]
            for arm, other in zip(DRAWS, (related, uniform, distant)):
                samples[arm].append([
                    {"tag": str(ids[i]), "term": labels[ids[i]]["term"], "registry": registry[terms[i]]}
                    for i in (seed, other)
                ])
        plan[p.row.row_id] = samples
    return prompts, {"selection": selection, "eligible": len(eligible), "draws": plan}


async def generate(out, prompts, plan):
    from writing_assistant.llm.client import LLMClient

    endpoint = "cp-qwen3-8b"
    client = LLMClient(MODELS_TOML)
    gen = Generator(client, endpoint, Records("loop"), seed=0)
    recipe = stock(client.endpoints[endpoint])
    try:
        with served(client, endpoint, out / "server.log"):
            groups = {"refs": await gen.references(recipe, prompts, K)}
            # Hold the direct candidates out of the stock pool used to judge them.
            direct = await gen.calls(recipe, [(p, s + K) for p in prompts for s in range(K)], track="refs")
            groups["direct"] = [direct[j:j + K] for j in range(0, len(direct), K)]
            vs = recipe.model_copy(update={"primer": "vs:untrained", "template": VS_TEMPLATE_ID})
            groups["vs"] = await gen.run(vs, [Input(p.row, VS_TEMPLATE.format(original_prompt=p.text))
                                              for p in prompts], K, track="1")
            for arm in DRAWS:
                writer = recipe.model_copy(update={"primer": f"draws:{arm}", "template": RESPONSE_TEMPLATE_ID})
                calls = []
                for p in prompts:
                    for s, ideas in enumerate(plan[p.row.row_id][arm]):
                        guidance = GUIDANCE + "\n".join("- " + idea["term"] for idea in ideas)
                        text = RESPONSE_TEMPLATE.format(original_prompt=p.text, creative_prep=guidance)
                        calls.append((Input(p.row, text, meta={"arm": arm, "ideas": ideas}), s))
                flat = await gen.calls(writer, calls, track="1")
                groups[arm] = [flat[j:j + K] for j in range(0, len(flat), K)]
    finally:
        await client.aclose()
    print(gen.stats, flush=True)
    return groups


def score(shards, prompts, groups):
    cells = {f"{i}-{arm}": (i, arm, [g.response.strip() for g in gs[i]])
             for arm, gs in groups.items() for i in range(len(prompts))}
    for name, factory in (("jina", JinaEmbedder), ("distinct", DebertaEquivalence),
                          ("skywork", RewardModel), ("wqrm_pre", lambda: WqrmScorer(name="wqrm-pre"))):
        pending = [key for key in cells if not shards.done(f"{name}.{key}")]
        if not pending:
            continue
        print(f"{name}: {len(pending)} cells", flush=True)
        model = factory()
        for key in pending:
            i, _, texts = cells[key]
            keep = [j for j, text in enumerate(texts) if text]
            valid = [texts[j] for j in keep]
            result = [None] * K
            if valid:
                match name:
                    case "jina":
                        values = model(valid).tolist()
                    case "distinct":
                        values = partition(valid, model)
                    case "skywork":
                        values = model(prompts[i].text, valid)
                    case "wqrm_pre":
                        values = model.score_documents(valid)
                for j, value in zip(keep, values, strict=True):
                    result[j] = value
            shards.write(f"{name}.{key}", result)
        del model
        _free_cuda()


def summarize(shards, prompts, groups):
    per_prompt = {}
    for i, prompt in enumerate(prompts):
        table = {}
        for arm, gs in groups.items():
            cell = {m: shards.read(f"{m}.{i}-{arm}") for m in ("jina", "distinct", "skywork", "wqrm_pre")}
            cell["rows"] = gs[i]
            table[arm] = cell
        refs = table.pop("refs")
        ref_emb = np.array([e for e in refs["jina"] if e is not None])
        if len(ref_emb) < MIN_VALID_REFS:
            print(f"drop prompt {prompt.row.row_id}: {len(ref_emb)} nonempty references", flush=True)
            continue
        per_prompt[prompt.row.row_id] = {}
        for arm, cell in table.items():
            valid = [j for j, e in enumerate(cell["jina"]) if e is not None]
            emb = np.array([cell["jina"][j] for j in valid])
            dev = deviation(emb, ref_emb) if valid else np.array([])
            metrics = {
                "valid": len(valid),
                "cap": sum(g.row.meta["finish"] == "length" for g in cell["rows"]),
                "deviation": float(100 * dev.mean()) if valid else None,
                "diversity": 100 * diversity(emb),
                "distinct": len({cell["distinct"][j] for j in valid}),
            }
            for judge in ("skywork", "wqrm_pre"):
                ref_q = np.array([q for q in refs[judge] if q is not None and np.isfinite(q)])
                q = np.array([cell[judge][j] for j in valid], dtype=float)
                finite = np.isfinite(q)
                metrics[judge] = float(q[finite].mean()) if finite.any() else None
                metrics[f"pass_{judge}"] = float(100 * np.sum(
                    (q > ref_q.mean()) & (dev > DEVIATION_THRESHOLD)) / K)
                metrics[f"floor_{judge}"] = float(ref_q.mean())
                metrics[f"scored_{judge}"] = int(finite.sum())
            per_prompt[prompt.row.row_id][arm] = metrics

    rng = np.random.default_rng(24094)
    stats = {}
    for axis in ("deviation", "diversity", "distinct", "skywork", "wqrm_pre", "pass_skywork", "pass_wqrm_pre"):
        # Use the same prompt denominator across all cells for a metric.
        data = np.array([[p[a][axis] for a in ARMS] for p in per_prompt.values()], dtype=float)
        data = data[np.isfinite(data).all(axis=1)]
        ix = rng.integers(0, len(data), size=(10000, len(data)))
        bootstrap = data[ix].mean(axis=1)
        averages = data.mean(axis=0)
        stats[axis] = {
            "n": len(data),
            "means": dict(zip(ARMS, averages.tolist())),
            "paired": {f"{ARMS[b]} - {ARMS[a]}": [float(averages[b] - averages[a]),
                       *np.quantile(bootstrap[:, b] - bootstrap[:, a], [0.025, 0.975]).tolist()]
                       for a, b in combinations(range(len(ARMS)), 2)},
        }
    shards.write("metrics", per_prompt)
    shards.write("summary", stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    shards = Shards(args.out)
    prompts, plan = make_plan()
    if shards.done("plan") and shards.read("plan") != plan:
        raise ValueError("planned draws changed; use a new output directory")
    if not shards.done("plan"):
        shards.write("plan", plan)
    print(f"{len(prompts)} prompts, {plan['eligible']} eligible ideas, {plan['selection']}", flush=True)
    if not args.plan_only:
        groups = asyncio.run(generate(args.out, prompts, plan["draws"]))
        score(shards, prompts, groups)
        summarize(shards, prompts, groups)


if __name__ == "__main__":
    main()
