"""Calibrate Qwen fusion on train; on loop-dev replay only existing LM scores."""
from argparse import ArgumentParser
import gzip
import json
import math
from pathlib import Path

import numpy as np

from .baseline import top_indices
from .jepa import _pin
from .jepa_bands import _mask_metadata
from .matrix import write_json
from .qwen_rerank import MODELS, OUT as CACHE, POOL, SHARD, SOURCES, _read, score, zscore
from .review_baselines import Counts
from .review_protocol import OUT, add_paths, bands, loop_report, paths, prepare, select, tally, vocabulary, weighted_recall

WEIGHTS = (.125, .25, .5, 1., 2.)
SIZES = {"ao3": 200_000, "ifdb": 20_000}


def pool(rows, counting):
    for row in rows:
        obs = counting.observed(row["visible"])
        values = counting.score(obs)
        inds = top_indices(values.copy(), obs, POOL)
        yield {**row, "candidates": counting.ids[inds].tolist(), "count": values[inds].tolist()}


def candidates(source, root, rows, fit):
    out = root / source
    out.mkdir(parents=True, exist_ok=True)
    path = out / "candidates.jsonl.gz"
    if not path.exists():
        with gzip.open(path.with_suffix(".tmp"), "wt") as f:
            for row in pool(rows, Counts(*fit)):
                f.write(json.dumps(row) + "\n")
        path.with_suffix(".tmp").replace(path)


def score_rows(root, source, model, rows):
    out = root / source / model
    n = math.ceil(len(rows) / SHARD)
    values = np.concatenate([np.load(out / f"shard-{s:04d}.npy") for s in range(n)])
    assert values.shape == (len(rows), POOL) and np.isfinite(values).all()
    prior = json.loads((out / "prior.json").read_text())
    return [{t: (ll, ll - prior[t]) for t, ll in zip(row["candidates"], v, strict=True)}
            for row, v in zip(rows, values, strict=True)]


def fused(rows, scores, names):
    rankings = {name: [] for name in names}
    for row, cached in zip(rows, scores, strict=True):
        ids = row["candidates"]
        count = zscore(np.log(np.maximum(row["count"], 1e-12)))
        available = np.array([i for i, t in enumerate(ids) if t in cached], dtype=np.intp)
        ll = np.zeros(len(ids))
        pmi = np.zeros(len(ids))
        if len(available):
            vals = np.array([cached[ids[i]] for i in available])
            ll[available], pmi[available] = (zscore(v) for v in vals.T)
        for name in names:
            kind, _, w = name.partition(":")
            # No LM adjustment for a candidate absent from the frozen score cache.
            lm = pmi if kind.endswith("pmi") else ll
            if w:
                rank = np.argsort(-(count + float(w) * lm), kind="stable")
            else:
                rank = available[np.argsort(-lm[available], kind="stable")]
            rankings[name].append([ids[i] for i in rank[:20]])
    return rankings


def calibrate(source, models, root, out, fit):
    band = bands(dict(zip(fit[0].tolist(), fit[2].tolist())))
    val = _read(root / source / "candidates.jsonl.gz")
    variants = ["qwen", "qwen-pmi",
                *(f"{kind}:{w}" for kind in ("count+qwen", "count+qwen-pmi") for w in WEIGHTS)]
    cv_ranks = {}
    for model in models:
        vals = score_rows(root, source, model, val)
        cv_ranks.update({f"{model}/{k}": v for k, v in fused(val, vals, variants).items()})
    cv = tally(val, band, cv_ranks)
    families = {kind: select(cv, [n for n in cv_ranks if n.split("/")[1].split(":")[0] == kind])
                for kind in ("qwen", "qwen-pmi", "count+qwen", "count+qwen-pmi")}
    bar = json.loads((out / "baseline-selected.json").read_text())["bar"]
    config = {"families": families, "bar": bar}
    _pin(out / "qwen-selected.json", config)
    write_json(out / "qwen-validation.json", cv)
    return config


def report(source, matrix, out, fit, config, cache_root, *, weighted_replay=False):
    path = out / "qwen-loop-dev.json"
    if path.exists() and not weighted_replay:
        return
    counting = Counts(*fit)
    families, bar = config["families"], config["bar"]
    chosen = list(dict.fromkeys(n for c in families.values() for n in c.values()))
    rows = list(pool(_mask_metadata(matrix), counting))
    cache = _read(cache_root / source / "candidates.jsonl.gz")
    if [(r["group"], r["visible"]) for r in rows] != [(r["group"], r["visible"]) for r in cache]:
        raise ValueError("cached Qwen groups do not match frozen evaluator")
    comparisons = list(dict.fromkeys((n, bar[b]) for c in families.values() for b, n in c.items()))
    ranks = counting.rank(rows, list(dict.fromkeys(bar.values())))
    for model in MODELS:
        names = [n.split("/")[1] for n in chosen if n.startswith(model + "/")]
        if names:
            vals = score_rows(cache_root, source, model, cache)
            ranks.update({f"{model}/{k}": v for k, v in fused(rows, vals, names).items()})
    if path.exists():
        write_json(out / "qwen-weighted.json", weighted_recall(rows, ranks, vocabulary(matrix)))
        return
    result = loop_report(matrix, rows, ranks, examples=comparisons)
    result["coverage"] = {
        "scored": sum(len(set(r["candidates"]).intersection(c["candidates"])) for r, c in zip(rows, cache, strict=True)),
        "proposed": sum(len(r["candidates"]) for r in rows),
    }
    write_json(out / "qwen-loop-dev.json", result)


def main():
    p = ArgumentParser()
    p.add_argument("step", choices=("candidates", "score", "select", "loop-candidates", "loop-score", "report"))
    p.add_argument("source", choices=SOURCES)
    p.add_argument("models", nargs="*")
    p.add_argument("--cache-root", type=Path)
    p.add_argument("--weighted-replay", action="store_true")
    add_paths(p)
    a = p.parse_args()
    if any(m not in MODELS for m in a.models):
        p.error(f"models must be from {', '.join(MODELS)}")
    inputs = paths(p, a)
    matrix, out, fit, val = prepare(a.source, SIZES[a.source], **inputs)
    root = a.run_dir / "qwen-validation"
    fresh_cache = a.run_dir / "qwen-loop"
    if a.step == "candidates":
        candidates(a.source, root, val, fit)
    elif a.step == "score":
        for model in a.models:
            score(a.source, model, "cuda", 0, 16384, root=root, split="train", matrix=matrix)
    elif a.step == "loop-candidates":
        candidates(a.source, fresh_cache, _mask_metadata(matrix), fit)
    elif a.step == "loop-score":
        config = json.loads((out / "qwen-selected.json").read_text())
        chosen = {name.split("/")[0] for family in config["families"].values() for name in family.values()}
        if not set(a.models) <= chosen:
            p.error("loop scoring is limited to validation-selected models")
        for model in a.models:
            score(a.source, model, "cuda", 0, 16384, root=fresh_cache, matrix=matrix)
    else:
        if a.step == "report" and (out / "qwen-loop-dev.json").exists():
            config = json.loads((out / "qwen-selected.json").read_text())
        else:
            config = calibrate(a.source, a.models or list(MODELS), root, out, fit)
        if a.step == "report":
            cache = a.cache_root or (CACHE if a.run_dir == OUT else fresh_cache)
            report(a.source, matrix, out, fit, config, cache, weighted_replay=a.weighted_replay)


if __name__ == "__main__":
    main()
