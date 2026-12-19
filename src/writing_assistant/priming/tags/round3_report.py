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
from .review_protocol import bands, loop_report, prepare, vocabulary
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
        model.load_state_dict(torch.load(out / arm / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True))
        ranked[choice], heads = predict(model.eval(), ids[:n], rows, detail=k > 1)
        if heads:
            head_info[choice] = heads
    frozen = loop_report(matrix, rows, ranked)
    tested = {name: loop_score(rows, rank) for name, rank in ranked.items()}
    for name, scores in tested.items():
        bands_seen = ("head", "torso", "tail")
        for cohort, band_names in (("seen", bands_seen), ("unseen", ("unseen",))):
            hits = sum(scores[b]["hits"] for b in band_names)
            total = sum(scores[b]["targets"] for b in band_names)
            if (hits / total if total else None) != frozen["recall"][name][cohort]["10"]:
                raise ValueError(f"Round 3 differs from frozen exact recall: {name}, {cohort}")
    results = {family: {target: {"configuration": name, **tested[name][target]}
                        for target, name in d.items()} for family, d in selected.items()}
    write_json(out / "loop-dev.json", results)
    labels = read(matrix / "loop-dev/vocab.json")
    describe(out, source, cap, rows, results, ranked, labels, full, kind)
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


def describe(out, source, cap, rows, results, ranked, labels, full, kind):
    cohort = bands({t: v["train_support"] for t, v in full.items()})
    primary = "idea/weighted" if source == "tvtropes" else "idea/torso"
    sections = {
        primary: "Story ideas beyond popularity",
        "overall": "All hidden tags",
        "head": "Most common tags",
        "torso": "Middle-frequency tags",
        "tail": "Least common train-seen tags",
    }
    bar = results["baseline"]
    text = [
        f"# {source}: tag guesses on loop-dev", "",
        f"Each method gets the same {len(rows):,} masked works and at most ten guesses per work. "
        f"The fit cap was {cap:,} train groups; that cap is not the number of tested works.",
        "The baseline is the strongest candidate on the separate train-fold slice for each target, "
        "not the strongest in hindsight on loop-dev. Exact match is not a usefulness rating.",
        "Support sets the bands: the most frequent 1% of train tags, the rest of the highest 10%, "
        "and all remaining train-seen tags. An unseen target counts toward overall, not the bands.",
        "An idea score counts only hidden tags labelled ideas. The list of guesses is unchanged, "
        "so a meta guess can still crowd an idea off the list.", "",
    ]
    for target, heading in sections.items():
        text.extend([f"## {heading}", ""])
        if target == "idea/weighted":
            text.extend(["The score is the share of hidden idea weight recovered. Each idea gets "
                         "weight one divided by the square root of its train support, so a rare "
                         "trope counts more than a common one.", ""])
        if target == "idea/torso":
            text.extend(["Only hidden tags in the middle band and labelled as ideas count here.", ""])
        reference = bar[target]
        for family, methods in results.items():
            if family != "baseline" and family not in ("round2", "count+qwen-pmi", "control",
                                                        "names", "many guesses"):
                continue
            m = methods[target]
            if m["recall"] is None:
                text.append(f"- **{family}:** no targets in this slice.")
                continue
            unit = " units of idea weight" if target == "idea/weighted" else " hidden tags"
            fmt = ".2f" if target == "idea/weighted" else ",d"
            relation = ""
            if family != "baseline":
                delta = 100 * (m["recall"] - reference["recall"])
                relation = (f"; {abs(delta):.2f} percentage points "
                            f"{'above' if delta > 0 else 'below'} the baseline" if delta else
                            "; tied with the baseline")
            text.append(f"- **{family}** (`{m['configuration']}`): recovered "
                        f"{format(m['hits'], fmt)} of {format(m['targets'], fmt)}{unit} "
                        f"({m['recall']:.2%}){relation}.")
        text.append("")
    text.extend(["## Same works, different guesses", ""])
    base = bar[primary]["configuration"]
    for family in ("round2", "count+qwen-pmi", "names", "many guesses"):
        if family not in results:
            continue
        name = results[family][primary]["configuration"]
        for reverse in (False, True):
            left, right = (base, name) if reverse else (name, base)
            for i, row in enumerate(rows):
                l, r = ranked[left][i][:10], ranked[right][i][:10]
                found = next((t for t in row["masked"] if kind.get(t) == "idea"
                              and t in l and t not in r
                              and (primary != "idea/torso" or cohort.get(t) == "torso")), None)
                if found:
                    observed = ", ".join(labels[t]["term"] for t in row["visible"])
                    suffix = "baseline" if reverse else family
                    other = family if reverse else "the baseline"
                    text.append(f"- With {observed} visible, {suffix} found **{labels[found]['term']}** "
                                f"at rank {l.index(found)+1}; {other} missed it.")
                    break
    text.extend(["", "See `loop-dev.json` for all methods and idea bands, and `selection.json` "
                 "and `validation-metrics.json` for the train-fold choices. "
                 "`near-input.json` holds a fixed-hash subset with predictions for a separate "
                 "near-miss judge. Multi-query runs also write `guess-heads.json` with target "
                 "winner counts and guesses from individual heads.", ""])
    (out / "README.md").write_text("\n".join(text))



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
