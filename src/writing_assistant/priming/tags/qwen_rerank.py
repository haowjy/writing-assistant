"""Track 2: does a stock Qwen3 know which tags go together beyond what counting finds?

Conditional co-occurrence proposes its top POOL tags; each Qwen3 size scores every candidate
by the log-likelihood of `" <tag>,"` after a tag list holding the visible tags, and the pool
is reranked by that score alone, by it minus the candidate's likelihood with no visible tags
(LM association), or by combining their within-pool z-scores with those of log counting. All rankings go through the
frozen evaluator. Steps, each resumable: `candidates` (CPU), `score` (GPU, one shard of
groups at a time), `report` (CPU).
"""

from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..contract import CP
from . import eval as evaluation
from .baseline import top_indices
from .jepa import _pin
from .jepa_bands import _mask_metadata
from .jepa_scale import _sample, conditional_scores
from .matrix import LEGACY_MATRIX_ROOT, log, write_json

EVALUATOR = "663c5cb5bc58809c451e3800e35d441e2a130257d80424cd024267c5906fd673"
OUT = CP / "tracks/t2/qwen-rerank-v1"
POOL = 50
SHARD = 250
SOURCES = {
    "ao3": ("ao3", "Archive of Our Own fanfiction tags:"),
    "ifdb": ("games/ifdb", "IFDB interactive fiction tags:"),
}
# Snapshots pinned in CP/logs/model-downloads.log.
MODELS = {
    "qwen3-0.6b": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
    "qwen3-1.7b": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "qwen3-4b": ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c"),
    "qwen3-8b": ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218"),
}


def _counting(source, matrix, out):
    """Train-only conditional co-occurrence: the sum over visible tags of P(candidate | tag).

    AO3 uses the 200,000-group train sample JEPA round 1 fit on; IFDB the frozen baseline's
    fit (all 10,550 train groups). Both order tags by sample support, the ties' order."""
    if matrix != LEGACY_MATRIX_ROOT / SOURCES[source][0] or out != OUT / source:
        ids, baskets, support = _sample(matrix, out, 200_000 if source == "ao3" else 20_000)
        return ids, conditional_scores(ids, baskets, support)
    if source == "ao3":
        with np.load(CP / "tracks/t2/jepa/ao3-scale-v1/groups-200000/seed-17/sample.npz") as data:
            ids, baskets, support = list(data["ids"]), data["baskets"], data["support"]
        return ids, conditional_scores(ids, baskets, support)
    base = matrix / "baseline-v2"
    ids = json.loads((base / "fit.json").read_text())["tags"]
    with np.load(base / "models.npz") as data:
        support, offsets, cols, counts = (data[k] for k in ("support", "offsets", "cols", "counts"))

    def edges(o):
        edge = slice(offsets[o], offsets[o + 1])
        return cols[edge], counts[edge] / support[o]
    index = {tag: i for i, tag in enumerate(ids)}
    cache = {}

    def score(visible):
        observed = [index[t] for t in visible if t in index]
        total = np.zeros(len(ids))
        for o in observed:
            if o not in cache:
                cache[o] = edges(o)
            col, p = cache[o]
            total[col] += p
        return total, observed

    return ids, score


def _check_evaluator():
    if hashlib.sha256(Path(evaluation.__file__).read_bytes()).hexdigest() != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")


def _read(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _matrix_inputs(out, matrix):
    _pin(out / "inputs.json", {"matrix": str(matrix.resolve()), "evaluator": EVALUATOR,
                               "splits": {str(p.relative_to(matrix)): [p.stat().st_size, p.stat().st_mtime_ns]
                                          for split in ("train", "loop-dev")
                                          for p in (matrix / split).iterdir() if p.is_file()}})


def candidates(source, *, matrix_root=LEGACY_MATRIX_ROOT, root=OUT):
    _check_evaluator()
    matrix = matrix_root / SOURCES[source][0]
    out = root / source
    out.mkdir(parents=True, exist_ok=True)
    path = out / "candidates.jsonl.gz"
    if root != OUT:
        _matrix_inputs(out, matrix)
    if path.exists():
        log(out, status="candidates exist")
        return
    ids, score = _counting(source, matrix, out)
    trials = _mask_metadata(matrix)
    calls = Counter()

    def counting(visible, k):
        row = trials[calls["conditional"]]
        if tuple(row["visible"]) != visible:
            raise ValueError("mask replay differs from frozen evaluator")
        calls["conditional"] += 1
        total, observed = score(visible)
        pool = top_indices(total.copy(), observed, POOL)
        row["candidates"] = [ids[i] for i in pool]
        row["count"] = [float(total[i]) for i in pool]
        return row["candidates"][:k]

    def popular(visible, k):
        observed = {t for t in visible}
        return [t for t in ids if t not in observed][:k]

    result = evaluation.evaluate(matrix, {"conditional": counting, "popular": popular})
    if calls["conditional"] != len(trials):
        raise ValueError("evaluation group count differs from replay")
    tmp = path.with_suffix(".tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for row in trials:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    write_json(out / "counting.json", result)
    log(out, status="candidates", groups=len(trials), pool=POOL, recall=result["recall"])


def _loglik(model, sequences, device, budget):
    """Sum log P(target tokens | context) for each (context ids, target ids) pair."""
    import torch

    totals = np.zeros(len(sequences), dtype=np.float64)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]) + len(sequences[i][1]))
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and (end + 1 - start) * sum(map(len, sequences[order[end]])) <= budget:
            end += 1
        batch = order[start:end]
        width = max(sum(map(len, sequences[i])) for i in batch)
        ids = torch.zeros((len(batch), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        rows, positions, targets, owners = [], [], [], []
        for b, i in enumerate(batch):
            context, target = sequences[i]
            ids[b, :len(context) + len(target)] = torch.tensor(context + target)
            mask[b, :len(context) + len(target)] = 1
            for j, t in enumerate(target):
                rows.append(b)
                positions.append(len(context) - 1 + j)
                targets.append(t)
                owners.append(i)
        with torch.inference_mode():
            hidden = model.model(input_ids=ids.to(device), attention_mask=mask.to(device)).last_hidden_state
            picked = hidden[torch.tensor(rows), torch.tensor(positions)]
            target = torch.tensor(targets, device=device)
            # Short sequences pack thousands of target tokens per batch; project them
            # onto the 151k vocabulary a slice at a time.
            for i in range(0, len(targets), 1024):
                logits = model.lm_head(picked[i:i + 1024]).float()
                lp = logits.gather(1, target[i:i + 1024, None])[:, 0] - logits.logsumexp(-1)
                np.add.at(totals, owners[i:i + 1024], lp.cpu().double().numpy())
        start = end
    return totals


def score(source, name, device, shards, budget, *, root=OUT, split="loop-dev", matrix=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = root / source / name
    out.mkdir(parents=True, exist_ok=True)
    rows = _read(root / source / "candidates.jsonl.gz")
    matrix = matrix if matrix is not None else LEGACY_MATRIX_ROOT / SOURCES[source][0]
    labels = json.loads((matrix / split / "vocab.json").read_text())
    repo, revision = MODELS[name]
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, local_files_only=True,
        dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    header = tok(SOURCES[source][1], add_special_tokens=False)["input_ids"]
    pieces = {}

    def piece(tag):
        if tag not in pieces:
            pieces[tag] = tok(f" {labels[tag]['term']},", add_special_tokens=False)["input_ids"]
        return pieces[tag]

    prior_path = out / "prior.json"
    if not prior_path.exists():
        tags = sorted({t for row in rows for t in row["candidates"]})
        ll = _loglik(model, [(header, piece(t)) for t in tags], device, budget)
        write_json(prior_path, dict(zip(tags, ll.tolist())))
        log(out, status="prior", tags=len(tags))
    n_shards = math.ceil(len(rows) / SHARD)
    for s in range(min(n_shards, shards or n_shards)):
        path = out / f"shard-{s:04d}.npy"
        if path.exists():
            continue
        part = rows[s * SHARD:(s + 1) * SHARD]
        sequences = []
        for row in part:
            context = header + [t for v in row["visible"] for t in piece(v)]
            sequences.extend((context, piece(c)) for c in row["candidates"])
        ll = _loglik(model, sequences, device, budget).reshape(len(part), POOL).astype(np.float32)
        with path.with_suffix(".tmp").open("wb") as f:
            np.save(f, ll)
        path.with_suffix(".tmp").replace(path)
        log(out, status="shard", shard=s, of=n_shards, groups=len(part))
    log(out, status="scored", model=repo, revision=revision)


def zscore(values):
    sd = values.std()
    return (values - values.mean()) / sd if sd else np.zeros_like(values)


def _orders(row, ll, prior):
    count = np.log(np.maximum(np.array(row["count"]), 1e-12))
    pmi = ll - np.array([prior[t] for t in row["candidates"]])
    scores = {"qwen": ll, "qwen-pmi": pmi, "count+qwen": zscore(count) + zscore(ll), "count+qwen-pmi": zscore(count) + zscore(pmi)}
    # Stable: equal scores keep counting's order.
    return {v: [row["candidates"][i] for i in np.argsort(-s, kind="stable")] for v, s in scores.items()}


def report(source, *, matrix_root=LEGACY_MATRIX_ROOT, root=OUT):
    _check_evaluator()
    matrix = matrix_root / SOURCES[source][0]
    out = root / source
    rows = _read(out / "candidates.jsonl.gz")
    labels = json.loads((matrix / "loop-dev/vocab.json").read_text())
    train = json.loads((matrix / "train/vocab.json").read_text())
    ordered = sorted(train, key=lambda t: (-train[t]["train_support"], t))
    head, torso = math.ceil(len(ordered) * 0.01), math.ceil(len(ordered) * 0.10)
    band = {t: "head" if i < head else "torso" if i < torso else "tail" for i, t in enumerate(ordered)}
    n_shards = math.ceil(len(rows) / SHARD)
    rankings = {"conditional": [row["candidates"] for row in rows]}
    # Control for qwen-pmi: does dividing out popularity alone, with no LM, find the same tags?
    rankings["count-pmi"] = [
        [row["candidates"][i] for i in np.argsort(
            -(np.log(np.maximum(row["count"], 1e-12)) - np.log([train[t]["train_support"] for t in row["candidates"]])),
            kind="stable")]
        for row in rows]
    for name in MODELS:
        if not all((out / name / f"shard-{s:04d}.npy").exists() for s in range(n_shards)):
            continue
        ll = np.concatenate([np.load(out / name / f"shard-{s:04d}.npy") for s in range(n_shards)])
        prior = json.loads((out / name / "prior.json").read_text())
        for i, row in enumerate(rows):
            for variant, order in _orders(row, ll[i], prior).items():
                rankings.setdefault(f"{name}/{variant}", []).append(order)
    calls = Counter()

    def predictor(name):
        def predict(visible, k):
            i = calls[name]
            if tuple(rows[i]["visible"]) != visible:
                raise ValueError("mask replay differs from frozen evaluator")
            calls[name] += 1
            return rankings[name][i][:k]
        return predict

    result = evaluation.evaluate(matrix, {name: predictor(name) for name in rankings})
    assert all(calls[n] == len(rows) for n in rankings)
    bands = ("head", "torso", "tail", "unseen")
    counts = {b: Counter() for b in bands}
    # "new": a hit neither counting ranking (conditional, count-pmi) has in its top 10.
    new, lost = {b: Counter() for b in bands}, Counter()
    examples = {name: [] for name in rankings if "/" in name}
    for i, row in enumerate(rows):
        conditional = set(row["candidates"][:10])
        counting = conditional | set(rankings["count-pmi"][i][:10])
        for tag in row["masked"]:
            b = band.get(tag, "unseen")
            counts[b]["targets"] += 1
            for k in (10, 20, POOL):
                counts[b][f"pool@{k}"] += tag in row["candidates"][:k]
            for name, ranks in rankings.items():
                hit = tag in ranks[i][:10]
                counts[b][name] += hit
                lost[name] += tag in conditional and not hit
                if "/" not in name or not hit or tag in counting:
                    continue
                new[b][name] += 1
                if sum(e["band"] == b for e in examples[name]) < 3:
                    examples[name].append({
                        "group": row["group"], "band": b, "hidden_hit": labels[tag]["term"],
                        "rank": ranks[i].index(tag) + 1,
                        "conditional_rank": row["candidates"].index(tag) + 1,
                        "visible": [labels[t]["term"] for t in row["visible"]],
                        "conditional_top10": [labels[t]["term"] for t in row["candidates"][:10]],
                        "count_pmi_top10": [labels[t]["term"] for t in rankings["count-pmi"][i][:10]],
                        "top10": [labels[t]["term"] for t in ranks[i][:10]],
                    })
    seen = bands[:3]
    for name in rankings:
        assert sum(counts[b][name] for b in seen) / result["target_counts"]["seen"] == result["recall"][name]["seen"]["10"]
    result["bands"] = {b: dict(c) for b, c in counts.items()}
    result["band_sizes"] = {"head": head, "torso": torso - head, "tail": len(ordered) - torso}
    result["new_vs_counting@10"] = {b: dict(c) for b, c in new.items()}
    result["lost_vs_conditional@10"] = dict(lost)
    result["examples"] = examples
    result["counting"] = json.loads((out / "counting.json").read_text())["recall"]
    result["pool"] = POOL
    write_json(out / "report-zscore.json", result)
    log(out, status="report", models=[n for n in MODELS if f"{n}/qwen" in rankings],
        seen10={n: r["seen"]["10"] for n, r in result["recall"].items()})


def main():
    parser = ArgumentParser()
    sub = parser.add_subparsers(dest="step", required=True)
    commands = {}
    for step in ("candidates", "report", "score"):
        commands[step] = child = sub.add_parser(step)
        child.add_argument("source", choices=SOURCES)
        child.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
        child.add_argument("--run-dir", type=Path, default=OUT)
    s = commands["score"]
    s.add_argument("model", choices=MODELS)
    s.add_argument("--device", default="cuda")
    s.add_argument("--shards", type=int, default=0, help="score only the first N shards (smoke)")
    s.add_argument("--budget", type=int, default=16384, help="padded tokens per forward pass")
    a = parser.parse_args()
    if a.matrix_root != LEGACY_MATRIX_ROOT and a.run_dir == OUT:
        parser.error("a different matrix root needs a fresh --run-dir")
    if a.step != "candidates" and a.run_dir != OUT:
        _matrix_inputs(a.run_dir / a.source, a.matrix_root / SOURCES[a.source][0])
    if a.step == "candidates":
        candidates(a.source, matrix_root=a.matrix_root, root=a.run_dir)
    elif a.step == "score":
        score(a.source, a.model, a.device, a.shards, a.budget, root=a.run_dir,
              matrix=a.matrix_root / SOURCES[a.source][0])
    else:
        report(a.source, matrix_root=a.matrix_root, root=a.run_dir)


if __name__ == "__main__":
    main()
