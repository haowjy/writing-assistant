"""Select each method on the train fold and report the same targets on loop-dev."""
from argparse import ArgumentParser
from collections import Counter
from functools import partial
from itertools import chain
from pathlib import Path

import numpy as np
import torch

from ..contract import sha256
from . import review_qwen as qwen
from .jepa_bands import _mask_metadata
from .matrix import write_json
from .review_baselines import Counts, FAMILIES
from .review_contrast import DIMS, ranks
from .review_examples import contrast, qwen_scores, read
from .review_protocol import prepare, vocabulary
from .review_round3 import ARMS, CHECKS, Model, metrics, predict


def chose(scores, candidates):
    return {target: max(candidates, key=lambda k: scores[k][target]["hits"])
            for target in scores[candidates[0]] if target != "unseen"}


def existing(source, cap, out, fit, val, review, validation_scores):
    counting = Counts(*fit)
    names = list(chain.from_iterable(FAMILIES.values()))
    validation_scores.update(counting.rank(val, names))
    families = {**FAMILIES, "baseline": names}
    old = {f"dim-{dim}": contrast(out, fit, f"dim-{dim}") for dim in DIMS}
    validation_scores.update({name: ranks(f, val) for name, f in old.items()})
    families["round2"] = list(old)
    has_qwen = cap == qwen.SIZES.get(source) and (out / "qwen-loop-dev.json").exists()
    if has_qwen:
        cache, scores = qwen_scores(source, review / "qwen-validation", val)
        for kind in ("qwen", "qwen-pmi", "count+qwen", "count+qwen-pmi"):
            variants = [f"{kind}:{x}" for x in qwen.WEIGHTS] if kind.startswith("count+") else [kind]
            validation_scores.update(qwen.fused(cache, scores, variants))
            families[kind] = variants

    def replay(rows, choices):
        ranked = counting.rank(rows, [k for k in choices if k in names])
        ranked.update({k: ranks(f, rows) for k, f in old.items() if k in choices})
        variants = [k for k in choices if "qwen" in k]
        if variants:
            cache, scores = qwen_scores(source, review / "qwen-loop", rows)
            ranked.update(qwen.fused(cache, scores, variants))
        return ranked

    return families, replay


def report(source, cap, matrix_root, review, root, previous_only):
    matrix, old, fit, val = prepare(source, cap, matrix_root=matrix_root, run_dir=review)
    ids, _, support = fit
    full = vocabulary(matrix)
    kind = read(review / "kinds" / source / "labels.json")
    if set(full) != set(kind):
        raise ValueError("label and matrix vocabularies differ")
    train_score = partial(metrics, support=dict(zip(ids.tolist(), support.tolist(), strict=True)), kinds=kind)
    loop_score = partial(metrics, support={t: v["train_support"] for t, v in full.items()}, kinds=kind)
    out = root / source / str(cap)
    out.mkdir(parents=True, exist_ok=True)
    valid = {}
    families, replay = existing(source, cap, old, fit, val, review, valid)
    scores = {k: train_score(val, v) for k, v in valid.items()}
    del valid
    if not previous_only:
        for arm in ARMS:
            history = read(out / arm / "validation.json")
            if set(map(int, history)) != set(CHECKS):
                raise ValueError(f"incomplete fit: {arm}")
            families[arm] = [f"{arm}/{e}" for e in CHECKS]
            scores.update({f"{arm}/{e}": history[str(e)] for e in CHECKS})
        families["many guesses"] = families["guesses-2"] + families["guesses-4"]
    selected = {family: chose(scores, names) for family, names in families.items()}
    write_json(out / "selection.json", selected)
    write_json(out / "validation-metrics.json", scores)
    rows = _mask_metadata(matrix)
    choices = dict.fromkeys(chain.from_iterable(d.values() for d in selected.values()))
    ranked = replay(rows, choices)
    head_info = {}
    for choice in choices:
        arm, _, epoch = choice.partition("/")
        if arm not in ARMS:
            continue
        use_names, k = ARMS[arm]
        n = read(out / arm / "recipe.json")["n"]
        names = torch.from_numpy(np.load(out / "names-vectors/vectors.npy")) if use_names else None
        model = Model(n, k, names)
        model.load_state_dict(torch.load(out / arm / f"epoch-{epoch}.pt", weights_only=True))
        ranked[choice], heads = predict(model.eval(), ids[:n], rows, detail=k > 1)
        if heads:
            head_info[choice] = heads
    tested = {name: loop_score(rows, rank) for name, rank in ranked.items()}
    write_json(out / "loop-dev.json", {family: {target: {"configuration": name, **tested[name][target]}
                                               for target, name in d.items()}
                                     for family, d in selected.items()})
    labels = read(matrix / "loop-dev/vocab.json")
    examples = []
    for i in sorted(range(len(rows)), key=lambda j: sha256("round3-near-v1:" + rows[j]["group"]))[:32]:
        row = rows[i]
        examples.append({"group": row["group"], "visible": [labels[t]["term"] for t in row["visible"]],
                         "hidden": [labels[t]["term"] for t in row["masked"]],
                         "methods": {family: [{"term": labels[t]["term"], "hit": t in row["masked"]}
                                              for t in ranked[d["overall"]][i][:10]]
                                     for family, d in selected.items()}})
    write_json(out / "near-input.json", examples)
    if head_info:
        detail = {}
        for choice, heads in head_info.items():
            tags, winner, hits, top = Counter(), Counter(), Counter(), {}
            for i, h in enumerate(heads):
                for tag, head in h["target_heads"].items():
                    tags[(head, kind[tag])] += 1
                    winner[head] += 1
                for t, head in zip(ranked[choice][i][:10], h["rank_heads"][:10], strict=True):
                    hits[head] += t in rows[i]["masked"]
                    top.setdefault(head, Counter())[labels[t]["term"]] += 1
            sample = sorted((i for i, h in enumerate(heads) if len(set(h["target_heads"].values())) >= 2),
                            key=lambda i: sha256("round3-heads-v1:" + rows[i]["group"]))[:10]
            detail[choice] = {"winner_counts": winner, "hit_counts": hits,
                              "target_kind_counts": {str(h): {k: c for (hh, k), c in tags.items() if h == hh}
                                                     for h in winner},
                              "common_top10": {h: v.most_common(10) for h, v in top.items()},
                              "examples": [{"group": rows[i]["group"],
                                            "visible": [labels[t]["term"] for t in rows[i]["visible"]],
                                            "hidden_head": {labels[t]["term"]: h for t, h in heads[i]["target_heads"].items()},
                                            "guesses": [[labels[t]["term"] for t in head] for head in heads[i]["per_head"]]}
                                           for i in sample]}
        write_json(out / "guess-heads.json", detail)
    print(out)


def main():
    p = ArgumentParser()
    p.add_argument("source")
    p.add_argument("cap", type=int)
    p.add_argument("--matrix-root", type=Path, required=True)
    p.add_argument("--review", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--previous-only", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    report(a.source, a.cap, a.matrix_root, a.review, a.out, a.previous_only)


if __name__ == "__main__":
    main()
