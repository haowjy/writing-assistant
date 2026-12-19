"""Rerank a union of independently selected proposals, with coverage reported."""
from argparse import ArgumentParser
from collections import Counter
from itertools import chain
import gzip
import json
from pathlib import Path

import numpy as np

from writing_assistant.priming.tags.fair_data import prepare
from writing_assistant.priming.tags.fair_review import POST, checked_loop, exact, own_examples, select, cohorts
from writing_assistant.priming.tags.jepa import _pin
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import file_stamp, log, write_json, read_json
from writing_assistant.priming.tags.qwen_rerank import MODELS, SOURCES, _loglik, _read, zscore
from writing_assistant.priming.tags.review_baselines import Counts
from writing_assistant.priming.tags.review_protocol import BANDS, vocabulary
from writing_assistant.priming.tags.review_qwen import WEIGHTS

MODEL = "qwen3-8b"
HEADERS = {s: spec[1] for s, spec in SOURCES.items()} | {"tvtropes": "TV Tropes story tags:"}
QUOTA, CHUNK = 25, 64


def union(rows, fit, baseline_choices):
    selected = baseline_choices["families"] if "families" in baseline_choices else baseline_choices
    names = list(dict.fromkeys(chain.from_iterable(selected[family].values()
                                                   for family in ("conditional", "knn", "popularity", "ease", "bm25"))))
    candidates = Counts(*fit).rank(rows, names, QUOTA)
    for i, row in enumerate(rows):
        votes = Counter()
        for results in candidates.values():
            for rank, tag in enumerate(results[i], 1):
                votes[tag] += 1. / (20 + rank)
        order = sorted(votes, key=lambda t: (-votes[t], t))
        yield {**row, "candidates": order, "rrf": [votes[t] for t in order]}


def pools(path, rows, fit, selection):
    if not path.exists():
        with gzip.open(path.with_suffix(".tmp"), "wt", compresslevel=1) as f:
            for row in union(rows, fit, selection):
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        path.with_suffix(".tmp").replace(path)
    cached = _read(path)
    if [(r["group"], r["visible"], r["masked"]) for r in cached] != [
        (r["group"], r["visible"], r["masked"]) for r in rows
    ]:
        raise ValueError("candidate masks do not match the requested split")
    return cached


def coverage(rows, vocab):
    band = cohorts(vocab)
    targets, covered, oracle = Counter(), Counter(), Counter()
    for r in rows:
        pool = set(r["candidates"])
        rs = Counter(band.get(t, "unseen") for t in r["masked"])
        hits = Counter(band.get(t, "unseen") for t in r["masked"] if t in pool)
        for name, counts in (("overall", BANDS), ("seen", BANDS[:3])):
            rs[name] = sum(rs[b] for b in counts)
            hits[name] = sum(hits[b] for b in counts)
        targets.update(rs)
        covered.update(hits)
        oracle.update({b: min(10, n) for b, n in hits.items()})
    return {"targets": targets, "covered": covered, "oracle_hits": oracle,
            "mean_candidate_count": sum(len(r["candidates"]) for r in rows) / len(rows)}


def score(source, matrix, out, split, rows, pool_file):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    repo, revision = MODELS[MODEL]
    stamp = {"model": repo, "revision": revision, "pool": file_stamp(pool_file), "header": HEADERS[source],
             "shard_rows": CHUNK, "token_budget": 8192}
    _pin(out / f"{split}-qwen-recipe.json", stamp)
    target = out / f"{split}-qwen"
    target.mkdir(exist_ok=True)
    done = target / "complete.json"
    if done.exists():
        return
    vocab = read_json(matrix / split / "vocab.json")
    tok = AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, revision=revision, local_files_only=True, dtype=torch.bfloat16,
    ).to("cuda").eval()
    header = tok(HEADERS[source], add_special_tokens=False)["input_ids"]
    pieces = {}

    def piece(tag):
        if tag not in pieces:
            pieces[tag] = tok(f" {vocab[tag]['term']},", add_special_tokens=False)["input_ids"]
        return pieces[tag]

    def likelihood(context, targets):
        return _loglik(model, [(context, piece(t)) for t in targets], "cuda", stamp["token_budget"])

    prior = target / "prior.json"
    if not prior.exists():
        tags = sorted({t for r in rows for t in r["candidates"]})
        cached = {}
        for start in range(0, len(tags), 2048):
            shard = target / f"prior-{start:07d}.json"
            if not shard.exists():
                part = tags[start:start + 2048]
                lp = likelihood(header, part)
                write_json(shard, {t: [float(v), len(piece(t))] for t, v in zip(part, lp, strict=True)})
            cached.update(read_json(shard))
        write_json(prior, cached)
    for start in range(0, len(rows), CHUNK):
        shard = target / f"{start:06d}.npy"
        if shard.exists():
            continue
        part = rows[start:start + CHUNK]
        seq = []
        for r in part:
            context = header + [x for t in r["visible"] for x in piece(t)]
            seq.extend((context, piece(t)) for t in r["candidates"])
        probs = _loglik(model, seq, "cuda", stamp["token_budget"]).astype(np.float32)
        if not np.isfinite(probs).all():
            raise FloatingPointError("nonfinite Qwen score")
        with shard.with_suffix(".tmp").open("wb") as f:
            np.save(f, probs)
        shard.with_suffix(".tmp").replace(shard)
        log(target, rows=start + len(part), total=len(rows), scores=len(probs))
    write_json(done, {"rows": len(rows), "scores": sum(len(r["candidates"]) for r in rows)})


def variants():
    return {
        "union": ["union"],
        **{kind: [f"{kind}/{norm}/{w}/{a}"
                  for norm in ("total", "token") for w in mix for a in POST]
           for kind, mix in (("qwen", (0.,)), ("qwen-pmi", (0.,)),
                             ("union+qwen", WEIGHTS), ("union+qwen-pmi", WEIGHTS))},
    }


def rerank(out, split, rows, support, names):
    path = out / f"{split}-qwen"
    if not (path / "complete.json").exists():
        raise ValueError(f"score the whole candidate pool first: {path}")
    prior = read_json(path / "prior.json")
    result = {name: [] for name in names}
    for start in range(0, len(rows), CHUNK):
        shard = np.load(path / f"{start:06d}.npy")
        cursor = 0
        for r in rows[start:start + CHUNK]:
            ids = np.array(r["candidates"])
            raw = shard[cursor:cursor + len(ids)]
            cursor += len(ids)
            pri = np.asarray([prior[t] for t in ids]).reshape(-1, 2)
            log_s = np.log([support[t] for t in ids])
            union_prior = zscore(np.asarray(r["rrf"]))
            ll = {"total": raw, "token": raw / pri[:, 1]}
            pm = {"total": raw - pri[:, 0], "token": (raw - pri[:, 0]) / pri[:, 1]}
            for name in names:
                if name == "union":
                    result[name].append(ids[:20].tolist())
                    continue
                kind, norm, w, a = name.split("/")
                values = (pm if kind.endswith("pmi") else ll)[norm] + float(a) * log_s
                if kind.startswith("union+"):
                    values = union_prior + float(w) * zscore(values)
                result[name].append(ids[np.argsort(-values, kind="stable")[:20]].tolist())
        if cursor != len(shard):
            raise ValueError("score cache shape changed")
    return result


def run(step, source, matrix, out, fit, val, split):
    sel = read_json(out / "baseline-selection.json")
    vocab = vocabulary(matrix)
    support = dict(zip(fit[0].tolist(), fit[2].tolist(), strict=True))
    path = out / f"{split}-union.jsonl.gz"
    config = out / "qwen-selection.json"
    if split == "loop-dev" and not config.exists():
        raise ValueError("lock settings on train validation before opening loop-dev Qwen pools")
    rows = pools(path, val if split == "train" else _mask_metadata(matrix), fit, sel)
    write_json(out / f"{split}-union-coverage.json", coverage(rows, vocab))
    if step == "pool":
        return
    if step == "score":
        score(source, matrix, out, split, rows, path)
        return
    if split == "train":
        choices = variants()
        ranked = rerank(out, split, rows, support, list(chain.from_iterable(choices.values())))
        results = exact(rows, ranked, vocab)
        selected = {name: select(results, variants_) for name, variants_ in choices.items()}
        _pin(config, selected)
        write_json(out / "qwen-validation.json", results)
    else:
        selected = read_json(config)
        bar = sel["bar"]
        ranked = rerank(out, split, rows, support, dict.fromkeys(chain.from_iterable(x.values() for x in selected.values())))
        ranked.update(Counts(*fit).rank(rows, dict.fromkeys(bar.values())))
        results = checked_loop(matrix, rows, ranked, vocab)
        chosen = selected | {"bar": bar}
        write_json(out / "qwen-loop-dev.json", {
            "selected": chosen, "metrics": results, "examples": own_examples(matrix, rows, ranked, chosen, vocab),
        })


def main():
    p = ArgumentParser()
    p.add_argument("step", choices=("pool", "score", "report"))
    p.add_argument("source", choices=HEADERS)
    p.add_argument("cap", type=int)
    p.add_argument("--split", required=True, choices=("train", "loop-dev"))
    p.add_argument("--matrix-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    run(a.step, a.source, *prepare(a.source, a.out, a.matrix_root, a.cap), a.split)


if __name__ == "__main__":
    main()
