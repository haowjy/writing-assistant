"""Compare work-basket retrieval on full-train bands and a larger grouped fold."""
from argparse import ArgumentParser
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np

from .baseline import MIN_COUNT, top_indices
from .fair_data import prepare
from .jepa import SOURCES, _pin
from .jepa_bands import _mask_metadata
from .jepa_contrast import ContrastiveSet, _fit
from .matrix import log, write_json, read_json
from .review_baselines import Counts, EASE_LIMIT, FAMILIES
from .review_protocol import BANDS, bands, loop_report, vocabulary, weighted_recall

POST = (-1., -.75, -.5, -.25, 0., .25, .5, .75, 1., 1.25, 1.5)
TARGETS = ("seen", "head", "torso", "tail", "weighted")
WIDTHS = (32, 64)
EPOCHS = 60
STEP = 5
SEED = 17


def cohorts(vocab):
    return bands({t: v["train_support"] for t, v in vocab.items()})


def exact(rows, ranked, vocab):
    band = cohorts(vocab)
    totals, ceiling = Counter(), Counter()
    matched = {k: Counter() for k in ranked}
    for i, row in enumerate(rows):
        trial = Counter(band.get(t, "unseen") for t in row["masked"])
        trial["seen"] = sum(trial[b] for b in BANDS[:3])
        trial["overall"] = len(row["masked"])
        totals.update(trial)
        ceiling.update({b: min(10, n) for b, n in trial.items()})
        for name, rank in ranked.items():
            top = set(rank[i][:10])
            hit = Counter(band.get(t, "unseen") for t in row["masked"] if t in top)
            hit["seen"] = sum(hit[b] for b in BANDS[:3])
            hit["overall"] = hit["seen"] + hit["unseen"]
            matched[name].update(hit)
    weights = weighted_recall(rows, ranked, vocab)
    results = {}
    for name, hits in matched.items():
        stats = {b: {"targets": totals[b], "hits": hits[b], "oracle_hits": ceiling[b],
                     "recall": hits[b] / totals[b] if totals[b] else None,
                     "oracle_normalized": hits[b] / ceiling[b] if ceiling[b] else None}
                 for b in (*BANDS, "seen", "overall")}
        stats["weighted"] = {"recall": weights[name]}
        results[name] = stats
    return results


def select(scores, names):
    return {b: max(names, key=lambda n: scores[n][b]["recall"] or 0.) for b in TARGETS}


def baseline_selection(fit, val, vocab):
    names = list(chain.from_iterable(FAMILIES.values()))
    model = Counts(*fit)
    scores = exact(val, model.rank(val, names, 10), vocab)
    chosen = {name: select(scores, variants) for name, variants in {**FAMILIES, "bar": names}.items()}
    return model, scores, chosen


def checked_loop(matrix, rows, ranked, vocab):
    result = loop_report(matrix, rows, ranked)
    summary = exact(rows, ranked, vocab)
    for name, by_target in summary.items():
        for cohort in ("seen", "unseen"):
            if by_target[cohort]["recall"] != result["recall"][name][cohort]["10"]:
                raise ValueError(f"frozen evaluator mismatch: {name}/{cohort}")
    return summary


def own_examples(matrix, rows, ranked, selection, vocab):
    labels = read_json(matrix / "loop-dev/vocab.json")
    band = cohorts(vocab)
    output = {}
    for family, choices in selection.items():
        if family == "bar":
            continue
        for target in BANDS[:3]:
            one, two = choices[target], selection["bar"][target]
            if one == two:
                continue
            for i, row in enumerate(rows):
                found = set(ranked[one][i][:10]) - set(ranked[two][i][:10])
                tag = next((t for t in row["masked"] if band.get(t) == target and t in found), None)
                if tag is not None:
                    output[f"{family}/{target}"] = {
                        "group": row["group"], "target": labels[tag]["term"],
                        "visible": [labels[t]["term"] for t in row["visible"]],
                        "rank": ranked[one][i].index(tag) + 1,
                        "method": one, "comparator": two,
                    }
                    break
    return output


def reach(rows, ids, vocab, k=10):
    eligible = set(ids)
    band = cohorts(vocab)
    totals = Counter()
    for row in rows:
        by_band = Counter(band.get(t, "unseen") for t in row["masked"] if t in eligible)
        by_band["seen"] = sum(by_band[b] for b in BANDS[:3])
        totals.update({b: min(k, v) for b, v in by_band.items()})
    return totals


def baseline_report(matrix, out, fit, val):
    vocab = vocabulary(matrix)
    chosen_path = out / "baseline-selection.json"
    if chosen_path.exists():
        chosen, model = read_json(chosen_path), Counts(*fit)
    else:
        model, cv, chosen = baseline_selection(fit, val, vocab)
        write_json(out / "baseline-validation.json", cv)
        _pin(chosen_path, chosen)
    rows = _mask_metadata(matrix)
    ranked = model.rank(rows, dict.fromkeys(chain.from_iterable(d.values() for d in chosen.values())))
    result = checked_loop(matrix, rows, ranked, vocab)
    write_json(out / "baseline-loop-dev.json", {
        "metrics": result, "selected": chosen,
        "candidate_oracle": {"ease": reach(rows, fit[0][:EASE_LIMIT], vocab),
                             "counts": reach(rows, fit[0], vocab)},
        "examples": own_examples(matrix, rows, ranked, chosen, vocab),
    })
    log(out, phase="baselines", loop_groups=len(rows), methods=len(ranked))


def contrast_ranks(model, ids, support, rows, exponents, k=20):
    import torch

    index = {t: i for i, t in enumerate(ids)}
    log_support = np.log(support)
    cand = model.targets.weight.detach()[1:].numpy()
    result = {a: [] for a in exponents}
    with torch.inference_mode():
        for start in range(0, len(rows), 32):
            observed = [[index[t] for t in r["visible"] if t in index] for r in rows[start:start + 32]]
            width = max(1, max(map(len, observed)))
            visible = torch.tensor([[j + 1 for j in x] + [0] * (width - len(x)) for x in observed])
            raw = model(visible).numpy() @ cand.T
            for score, obs in zip(raw, observed, strict=True):
                for a in result:
                    result[a].append(ids[top_indices(score + a * log_support, obs, k)].tolist() if obs else [])
    return result


def fit_contrast(matrix, out, fit, val, width, epochs):
    import fcntl
    import torch

    ids, baskets, support = fit
    n = int(np.count_nonzero(support >= MIN_COUNT))
    arm = out / f"contrast-{width}"
    arm.mkdir(exist_ok=True)
    history_path = arm / "validation.json"
    vocab = vocabulary(matrix)
    with (arm / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _pin(arm / "recipe.json", {"width": width, "epochs": epochs, "every": STEP,
                                   "seed": SEED, "steps": list(POST), "n": n})
        history = read_json(history_path) if history_path.exists() else {}

        def check(epoch, model):
            if epoch % STEP or str(epoch) in history:
                return False
            rankings = contrast_ranks(model, ids[:n], support[:n], val, POST, 10)
            tests = exact(val, rankings, vocab)
            history[str(epoch)] = {str(k): v for k, v in tests.items()}
            path = arm / f"epoch-{epoch}.pt"
            torch.save(model.state_dict(), path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
            write_json(history_path, history)
            log(arm, phase="validation", epoch=epoch, groups=len(val))
            return False

        _fit(baskets.restrict(n), support[:n], arm, SEED, epochs, dim=width, check=check)


def contrast_report(matrix, out, fit, _val, widths):
    import torch

    ids, _, support = fit
    vocab = vocabulary(matrix)
    baseline = read_json(out / "baseline-selection.json")["bar"]
    scores = {}
    for width in widths:
        path = out / f"contrast-{width}"
        history = read_json(path / "validation.json")
        for epoch, curve in history.items():
            scores.update({f"{width}/{epoch}/{a}": record for a, record in curve.items()})
        if max(map(int, history)) != read_json(path / "recipe.json")["epochs"]:
            raise ValueError(f"incomplete fit: {path}")
    choose = select(scores, list(scores))
    _pin(out / "contrast-selection.json", choose)
    rows = _mask_metadata(matrix)
    ranked = Counts(*fit).rank(rows, dict.fromkeys(baseline.values()))
    n = int(np.count_nonzero(support >= MIN_COUNT))
    for name in dict.fromkeys(choose.values()):
        width, epoch, exponent = name.split("/")
        model = ContrastiveSet(n, int(width)).eval()
        path = out / f"contrast-{width}/epoch-{epoch}.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        a = float(exponent)
        ranked[name] = contrast_ranks(model, ids[:n], support[:n], rows, (a,))[a]
    result = checked_loop(matrix, rows, ranked, vocab)
    write_json(out / "contrast-loop-dev.json", {
        "metrics": result, "selected": {"contrast": choose, "bar": baseline},
        "candidate_oracle": {"contrast": reach(rows, ids[:n], vocab)},
        "examples": own_examples(matrix, rows, ranked, {"contrast": choose, "bar": baseline}, vocab),
    })
    log(out, phase="contrast-report", loop_groups=len(rows), methods=len(ranked))


def main():
    import torch

    p = ArgumentParser()
    p.add_argument("step", choices=("baselines", "contrast-fit", "contrast-report"))
    p.add_argument("source", choices=SOURCES)
    p.add_argument("cap", type=int)
    p.add_argument("--matrix-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--width", type=int, choices=WIDTHS)
    p.add_argument("--epochs", type=int, choices=range(STEP, EPOCHS + 1, STEP), default=EPOCHS)
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    args = prepare(a.source, a.out, a.matrix_root, a.cap)
    if a.step == "baselines":
        baseline_report(*args)
    elif a.step == "contrast-fit":
        if not a.width:
            p.error("--width required for contrast-fit")
        fit_contrast(*args, a.width, a.epochs)
    else:
        contrast_report(*args, (a.width,) if a.width else WIDTHS)


if __name__ == "__main__":
    main()
