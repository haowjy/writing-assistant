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
from writing_assistant.priming.contract import CP, DATA, cache_key, norm_sha256, sha256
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
REQUIRED = ("use0", "use1", "use2-uniform", "use3", "use2-ease", "use2-cross")
REQUIRED_TEMPLATE = """Write the story requested below. Build every listed idea into the plot: each idea must affect what happens, not just be mentioned. Do not discuss the instructions.

Prompt:
{original_prompt}

Ideas:
{ideas}"""
REQUIRED_TEMPLATE_ID = f"draws-required@{sha256(REQUIRED_TEMPLATE)[:12]}"
K = 16
GUIDANCE = "Incorporate or adapt these concrete story ideas if they fit:\n"
TV = CP / "tracks/t2/protocol-fix/tvtropes/20000"
EDGE_FILE = DATA / "taxonomy/tvtropes/tvtropes_index_edges.csv"
SOURCE = "tvtropes/tvtropes_index_edges"


def read(path):
    return json.loads(path.read_text())


def make_plan(*, required=False):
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
            chosen = dict(zip(DRAWS, ((seed, related), (seed, uniform), (seed, distant))))
            if required:
                third = rng.choice([i for i in eligible if i not in (seed, uniform)])
                chosen.update(zip(REQUIRED, ((), (seed,), chosen["uniform"], (seed, uniform, third),
                                             chosen["ease"], chosen["cross"])))
            for arm, draws in chosen.items():
                samples.setdefault(arm, []).append([
                    {"tag": str(ids[i]), "term": labels[ids[i]]["term"], "registry": registry[terms[i]]}
                    for i in draws
                ])
        plan[p.row.row_id] = samples
    return prompts, {"selection": selection, "eligible": len(eligible), "draws": plan}


def writer_calls(recipe, prompts, plan, arm):
    if arm in ("refs", "direct", "vs"):
        if arm == "vs":
            recipe = recipe.model_copy(update={"primer": "vs:untrained", "template": VS_TEMPLATE_ID})
            prompts = [Input(p.row, VS_TEMPLATE.format(original_prompt=p.text)) for p in prompts]
        offset = K if arm == "direct" else 0
        return recipe, "1" if arm == "vs" else "refs", [(p, s + offset) for p in prompts for s in range(K)]
    required = arm in REQUIRED
    recipe = recipe.model_copy(update={
        "primer": f"draws:{arm}", "template": REQUIRED_TEMPLATE_ID if required else RESPONSE_TEMPLATE_ID,
    })
    calls = []
    for p in prompts:
        for s, ideas in enumerate(plan[p.row.row_id][arm]):
            labels = "\n".join("- " + idea["term"] for idea in ideas)
            if required:
                prompt = REQUIRED_TEMPLATE.format(original_prompt=p.text, ideas=labels or "(None)")
            else:
                prompt = RESPONSE_TEMPLATE.format(original_prompt=p.text, creative_prep=GUIDANCE + labels)
            calls.append((Input(p.row, prompt, meta={"arm": arm, "ideas": ideas}), s))
    return recipe, "1", calls


def cells(flat):
    return [flat[i:i + K] for i in range(0, len(flat), K)]


async def generate(out, prompts, plan, *, reuse=False):
    from writing_assistant.llm.client import LLMClient

    endpoint = "cp-qwen3-8b"
    client = LLMClient(MODELS_TOML)
    records = Records("loop")
    gen = Generator(client, endpoint, records, seed=0)
    recipe = stock(client.endpoints[endpoint])
    old = ("refs", *ARMS)
    groups = {}
    try:
        if reuse:
            for arm in old:
                writer, track, calls = writer_calls(recipe, prompts, plan, arm)
                cache = records.cached(track, writer)
                groups[arm] = cells([cache[cache_key(writer, norm_sha256(p.text), gen.seed, s)] for p, s in calls])
        with served(client, endpoint, out / "server.log"):
            for arm in REQUIRED if reuse else old:
                writer, track, calls = writer_calls(recipe, prompts, plan, arm)
                groups[arm] = cells(await gen.calls(writer, calls, track=track))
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
    arms = tuple(a for a in groups if a != "refs")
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
        data = np.array([[p[a][axis] for a in arms] for p in per_prompt.values()], dtype=float)
        data = data[np.isfinite(data).all(axis=1)]
        ix = rng.integers(0, len(data), size=(10000, len(data)))
        bootstrap = data[ix].mean(axis=1)
        averages = data.mean(axis=0)
        stats[axis] = {
            "n": len(data),
            "means": dict(zip(arms, averages.tolist())),
            "paired": {f"{arms[b]} - {arms[a]}": [float(averages[b] - averages[a]),
                       *np.quantile(bootstrap[:, b] - bootstrap[:, a], [0.025, 0.975]).tolist()]
                       for a, b in combinations(range(len(arms)), 2)},
        }
    shards.write("metrics", per_prompt)
    shards.write("summary", stats)


def reuse_scores(shards, premise, groups):
    for arm in ("refs", *ARMS):
        for i, cell in enumerate(groups[arm]):
            for name in ("jina", "distinct", "skywork", "wqrm_pre"):
                key = f"{name}.{i}-{arm}"
                if shards.done(key):
                    continue
                values = read(premise / f"shards/{key}.json")
                if [v is not None for v in values] != [bool(g.response.strip()) for g in cell]:
                    raise ValueError(f"premise score mask doesn't match the cached generations: {key}")
                shards.write(key, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--required", type=Path, metavar="PREMISE_JOB",
                        help="run the required-use arms, reusing this premise job's generations and scores")
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    shards = Shards(args.out)
    prompts, plan = make_plan(required=bool(args.required))
    if args.required:
        old = read(args.required / "shards/plan.json")
        projection = plan | {"draws": {pid: {a: d[a] for a in DRAWS} for pid, d in plan["draws"].items()}}
        if projection != old or list(projection["draws"]) != list(old["draws"]):
            raise ValueError("premise job had a different draw plan or panel order")
    if shards.done("plan") and shards.read("plan") != plan:
        raise ValueError("planned draws changed; use a new output directory")
    if not shards.done("plan"):
        shards.write("plan", plan)
    print(f"{len(prompts)} prompts, {plan['eligible']} eligible ideas, {plan['selection']}", flush=True)
    if not args.plan_only:
        groups = asyncio.run(generate(args.out, prompts, plan["draws"], reuse=bool(args.required)))
        ids = {a: [[g.row.row_id for g in cell] for cell in gs] for a, gs in groups.items()}
        if shards.done("generations") and shards.read("generations") != ids:
            raise ValueError("generation IDs changed; use a new output directory")
        if not shards.done("generations"):
            shards.write("generations", ids)
        if args.required:
            reuse_scores(shards, args.required, groups)
        score(shards, prompts, groups)
        summarize(shards, prompts, groups)


if __name__ == "__main__":
    main()
