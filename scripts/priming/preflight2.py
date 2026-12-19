"""Run the loop-only creative-priming measurement probes (see docs/creative-priming-preflight2.md)."""
import argparse
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from writing_assistant.priming.contract import CP, Generation, rank
from writing_assistant.priming.harness.evaluate import select
from writing_assistant.priming.harness.metrics import DEVIATION_THRESHOLD, distances
from writing_assistant.priming.harness.shards import Shards


def loop_rows(split):
    # Read and validate only the requested rows from the loop surface.
    from writing_assistant.priming.contract import Row

    with (CP / "surface/loop/rows.jsonl").open() as f:
        return [Row.model_validate(d) for line in f if (d := json.loads(line))["split"] == split
                and d["source"] in {"pg19", "writingprompts", "noveltybench"}]


def cached(track):
    for file in sorted((CP / "records" / track).glob("*.jsonl")):
        if file.name == "scores.jsonl":
            continue
        with file.open() as f:
            for line in f:
                d = json.loads(line)
                if d["row"]["split"] == "loop-dev":
                    yield Generation.model_validate(d)


def deviation(shards):
    source = CP / "jobs/preflight-spread-and-sizing"
    prompts = select(loop_rows("loop-dev"), source=("writingprompts", "noveltybench"), split="loop-dev",
                     count=60, stratify="fiction")
    arrays = {f.stem.removeprefix("jina.on."): np.load(f) for f in (source / "emb").glob("jina.on.*.npy")}
    generations = defaultdict(dict)
    for track in ("refs", "1"):
        for g in cached(track):
            if g.seed == 0 and g.recipe.thinking and g.role == "writer":
                generations[g.recipe.template][g.row.parents[0], g.sample] = g
    from writing_assistant.priming.harness.calibrations import TAXONOMY_TEMPLATE_ID, VS_TEMPLATE_ID
    from writing_assistant.priming.harness.generate import RESPONSE_TEMPLATE_ID

    templates = {"stock": "", "taxonomy": TAXONOMY_TEMPLATE_ID, "vs": VS_TEMPLATE_ID,
                 "cp-untrained": RESPONSE_TEMPLATE_ID}
    table = {a: defaultdict(list) for a in arrays if a != "stock"}
    examples = {}
    clean = defaultdict(list)
    integrity = defaultdict(lambda: defaultdict(int))
    for a, groups in table.items():
        previous = json.loads((source / f"shards/table.on.{a}.json").read_text())["k16"]
        for i, p in enumerate(prompts):
            entries = {arm: [generations[template][p.row.row_id, j] for j in range(16)]
                       for arm, template in (("stock", ""), (a, templates[a]))}
            texts = {arm: [g.response.strip() for g in gs] for arm, gs in entries.items()}
            keep = {arm: np.array([bool(t) for t in ts]) for arm, ts in texts.items()}
            d_all = distances(arrays[a][i], arrays["stock"][i, keep["stock"]])
            # Reproduce the earlier full-pool deviation before trusting positional alignment.
            assert len(d_all) == previous[i]["n"] and d_all.shape[1] == previous[i]["refs_valid"]
            # The old table's deviation is reported x100.
            assert np.isclose(d_all.min(axis=1).mean() * 100, previous[i]["deviation"], atol=1e-6)
            d = d_all[keep[a]]
            good = (d > DEVIATION_THRESHOLD).sum(axis=1)
            flavor = "fiction" if p.row.meta.get("fiction") else "nonfiction"
            groups[flavor].append((good, d))
            if flavor == "fiction":
                for arm, gs in entries.items():
                    stats = integrity[f"{a}:{arm}"]
                    stats["total"] += len(gs)
                    stats["empty"] += sum(not g.response.strip() for g in gs)
                    stats["cap"] += sum(g.row.meta.get("finish") == "length" for g in gs)
                cand = np.array([g.row.meta.get("finish") == "stop" for g in entries[a]])[keep[a]]
                ref = np.array([g.row.meta.get("finish") == "stop" for g in entries["stock"]])[keep["stock"]]
                if ref.sum() >= 8 and cand.any():
                    got = (d[cand][:, ref] > DEVIATION_THRESHOLD).sum(axis=1)
                    clean[a].append([len(got), float(np.mean([
                        math.comb(int(x), 8) / math.comb(int(ref.sum()), 8) for x in got
                    ]))])
            lost = np.flatnonzero((good > 0) & (good < d.shape[1]))
            if a not in examples and len(lost) and flavor == "fiction":
                j = lost[0]
                examples[a] = {"prompt": p.text, "row": p.row.row_id,
                               "candidate": np.array(texts[a])[keep[a]][j][:240],
                               "nearest": np.array(texts["stock"])[keep["stock"]][d[j].argmin()][:240],
                               "above_threshold": int(good[j]), "references": d.shape[1],
                               "min": float(d[j].min()), "mean": float(d[j].mean())}
    result = {}
    rng = np.random.default_rng(780)
    for a, groups in table.items():
        result[a] = {}
        for flavor, data in groups.items():
            result[a][flavor] = {}
            for n in (4, 8, 16, 32, 64):
                # Keep the exact same candidates across n<=16 on the complete-case panel.
                pool = [(g, d) for g, d in data if d.shape[1] >= max(n, 16)]
                if not pool:
                    continue
                by_prompt = []
                for g, d in pool:
                    min_rate = np.mean([math.comb(int(x), n) / math.comb(d.shape[1], n) for x in g])
                    subset = np.array([rng.choice(d.shape[1], n, replace=False) for _ in range(512)])
                    mean_rate = (d[:, subset].mean(axis=-1) > DEVIATION_THRESHOLD).mean()
                    # Exact expected pass for a fixed 8 drawn from any pool of >=8 refs.
                    fixed8 = np.mean([math.comb(int(x), 8) / math.comb(d.shape[1], 8) for x in g])
                    by_prompt.append([min_rate, mean_rate, fixed8])
                result[a][flavor][n] = dict(zip(("min", "mean", "fixed8"), np.mean(by_prompt, axis=0))) | {
                    "prompts": len(pool), "candidates": sum(len(g) for g, _ in pool),
                }
            # Check monotonicity on each individual prompt (including incomplete reference pools).
            for g, d in data:
                for x in g:
                    seq = [math.comb(int(x), n) / math.comb(d.shape[1], n) for n in range(1, d.shape[1]+1)]
                    assert np.all(np.diff(seq) <= 1e-10)
    shards.write("deviation", {"rates": result, "examples": examples, "fiction_integrity": integrity,
                               "stop_only_fixed8": {k: {"prompts": len(v),
                               "candidates": int(sum(x[0] for x in v)),
                               "pass_rate": np.mean([x[1] for x in v])} for k, v in clean.items()}})


def style(shards, book_id):
    from writing_assistant.priming.harness.calibrations import PG19_ROOT, _free_cuda
    from writing_assistant.priming.harness.style import LuarEmbedder, StyleDistanceEmbedder, cosine_sim

    row = next(r for r in loop_rows("train") if r.source == "pg19" and r.source_id == book_id)
    book = (PG19_ROOT / "train" / f"{book_id}.txt").read_text()
    book = re.sub(r"(?m)^VOLUME [IVX]+ *$", "", book)
    book = re.split(r"(?m)^(?:A NOTE ON THE TEXT|AUTHOR'S NOTE TO )", book)[0]
    if book_id == "102":
        book = re.sub(r"<DW\d+>", "", book)
    heads = {
        "158": r"^CHAPTER [IVX]+ *$",
        "121": r"^CHAPTER [0-9]+ *$",
        "107": r"^CHAPTER [IVXLCDM]+ *$",
        "102": r"^(?:CHAPTER [0-9]+ -- .*|CONCLUSION *)$",
        "46675": r"^CHAPTER [IVXLCDM]+ -- [^\n]*(?:\n[A-Z][A-Z ,'’;.-]+)*",
    }
    chapters = re.split(heads[book_id], book, flags=re.M)[1:]
    snippets, metadata = [], []
    for number, body in enumerate(chapters, 1):
        if book_id == "107":
            body = re.sub(r"^\s*[A-Z][A-Z ,.'’;–—-]+\n[ \t]*\n", "", body, count=1)
        body = re.split(r"(?im)^\s*(?:end of (?:the |this )?project gutenberg|\*\*\* end)", body)[0]
        # Mark quoted words before cutting passages, so quotation state survives window boundaries.
        words = body.split()
        quoted = []
        inside = False
        for word in words:
            if book_id == "46675":
                # This edition uses apostrophes for speech. Contractions and dialect forms
                # such as 'em don't open speech; punctuation before a quote marks its end.
                if re.search(r"(?:^|--)'[A-Z]", word):
                    inside = True
                quoted.append(inside)
                if re.search(r"[.!?,:;—]'(?:$|--)", word):
                    inside = False
            else:
                word = word.replace("“", '"').replace("”", '"')
                if word.startswith('"'):
                    inside = not inside
                    word = word[1:]
                quoted.append(inside)
                if word.count('"') % 2:
                    inside = not inside
        for start in range(0, len(words) - 249, 250):
            original = " ".join(words[start:start + 250])
            snippets.append(original)
            metadata.append({"chapter": int(number), "start": start,
                             "quote_share": sum(quoted[start:start + 250]) / 250, "excerpt": original[:180]})
    # Natural chapters remain in their original order. Restrict direct 5v5 comparison to equally
    # sized chapter episodes (first five windows); choose extreme registers by those exact windows.
    groups = defaultdict(list)
    for i, m in enumerate(metadata):
        groups[m["chapter"]].append(i)
    episodes = {ch: ix[:5] for ch, ix in groups.items() if len(ix) >= 5}
    quote_share = {ch: np.mean([metadata[i]["quote_share"] for i in ix]) for ch, ix in episodes.items()}
    bounds = np.quantile(list(quote_share.values()), [.25, .75])
    if bounds[0] == bounds[1]:
        raise ValueError(f"book {book_id}: quote proxy did not separate chapter registers")
    shards.write("chapters", {"row": row.row_id, "book": row.source_id, "chapter_count": len(chapters),
                              "passages": metadata,
                              "episodes": episodes, "quote_share": quote_share, "quartiles": bounds.tolist()})
    for name, factory in (("luar-mud", LuarEmbedder), ("styledistance", StyleDistanceEmbedder)):
        if shards.done(name):
            continue
        enc = factory()
        e1 = enc.embed_passages(snippets)
        e5 = enc.embed_episodes([[snippets[i] for i in ix] for ix in episodes.values()])
        del enc
        _free_cuda()
        for axis, emb, ids in (("passage", e1, list(range(len(snippets)))), ("chapter", e5, list(episodes))):
            sim = cosine_sim(emb, emb)
            shards.write(f"{name}-{axis}", {"ids": ids, "cosine": sim.tolist()})
        shards.write(name, {"finished": True})


def style_summary(shards):
    data = shards.read("chapters")
    lows, highs = data["quartiles"]
    shares = {int(k): v for k, v in data["quote_share"].items()}
    passage = data["passages"]
    ceiling = json.loads((CP / "jobs/preflight-av-ceiling-floor/summary.json").read_text())["encoders"]
    result = {}
    author = next(r.meta["author"] for r in loop_rows("train") if r.row_id == data["row"])
    for name in ("luar-mud", "styledistance"):
        result[name] = {}
        for axis, granularity in (("passage", "1v1"), ("chapter", "5v5")):
            scores = shards.read(f"{name}-{axis}")
            ids = scores["ids"]
            if axis == "passage":
                ch = np.array([passage[i]["chapter"] for i in ids])
                share = np.array([passage[i]["quote_share"] for i in ids])
                low, high = np.quantile(share, [.25, .75])
            else:
                ch = np.array(ids)
                share = np.array([shares[i] for i in ids])
                low, high = lows, highs
            a, b = np.triu_indices(len(ids), 1)
            sim = np.asarray(scores["cosine"])[a, b]
            same = ch[a] == ch[b]
            opposite = ((share[a] <= low) & (share[b] >= high)) | ((share[b] <= low) & (share[a] >= high))
            same_reg = ((share[a] <= low) & (share[b] <= low)) | ((share[a] >= high) & (share[b] >= high))
            reference = ceiling[name][granularity]["cross_author_floor"]
            mean_floor = reference["mean"]
            author_floor = ceiling[name][granularity]["by_author"][author]["floor_mean"]
            buckets = {"different_chapter": ~same, "opposite_register": ~same & opposite,
                       "same_register": ~same & same_reg, "adjacent_chapter": np.abs(ch[a] - ch[b]) == 1}
            if axis == "passage":
                buckets["same_chapter"] = same
            # Treat the prior study's mean and quartiles as comparison markers, not decision thresholds.
            stats = {"cross_author": reference, "matched_author_cross_author_mean": author_floor,
                     "quote_share_quartiles": [low, high]}
            for label, keep in buckets.items():
                values = sim[keep]
                stats[label] = {"pairs": len(values), "mean": values.mean(), "sd": values.std(),
                                "q10": np.quantile(values, .1), "q90": np.quantile(values, .9),
                                "below_cross_author_mean": (values < mean_floor).mean(),
                                "below_matched_author_cross_author_mean": (values < author_floor).mean(),
                                "inside_cross_author_iqr": ((values >= reference["q25"]) &
                                                            (values <= reference["q75"])).mean()}
            i = np.flatnonzero(~same & opposite)
            worst = i[sim[i].argmin()]
            stats["lowest_opposite_register"] = {"ids": [ids[a[worst]], ids[b[worst]]],
                                                 "similarity": sim[worst]}
            result[name][granularity] = stats
    shards.write("summary", result)


def pairs(shards):
    rows = {r.row_id: r for r in loop_rows("loop-dev") if r.meta.get("fiction")}
    groups = defaultdict(dict)
    for g in cached("refs"):
        pid = g.row.parents[0]
        if (pid in rows and g.seed == 0 and g.recipe.thinking and not g.recipe.template
                and g.response.strip() and g.row.meta.get("finish") == "stop"):
            groups[pid][g.sample] = g
    selected = sorted(groups, key=rank)
    result = []
    for pid in selected:
        gs = sorted(groups[pid].items())
        if len(gs) < 2:
            continue
        # Two reproducibly random, non-overlapping pairs per prompt, without model-based selection.
        order = np.random.default_rng(int(rank(pid), 16)).permutation(len(gs))[:4]
        for i, j in zip(order[::2], order[1::2]):
            a, b = gs[i][1], gs[j][1]
            result.append({"id": f"p{len(result):03}", "prompt_id": pid,
                           "keys": [a.row.row_id, b.row.row_id], "a": a.response, "b": b.response})
        if len({p["prompt_id"] for p in result}) == 50:
            break
    shards.write("pairs", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("probe", choices=("deviation", "style", "style-summary", "pairs"))
    p.add_argument("out", type=Path)
    p.add_argument("--book", default="158")
    a = p.parse_args()
    shards = Shards(a.out)
    if a.probe == "style":
        style(shards, a.book)
    else:
        {"deviation": deviation, "style-summary": style_summary, "pairs": pairs}[a.probe](shards)
