"""L³AE: a tag-name semantic regularizer on the matched work-basket EASE fit."""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..contract import sha256

from .baseline import top_indices
from .fair_data import prepare
from .fair_review import POST, TARGETS, checked_loop, cohorts, exact, own_examples, reach, select
from .jepa import SOURCES, _pin
from .jepa_bands import _mask_metadata
from .matrix import file_stamp, log, write_json, read_json
from .review_baselines import Counts, EASE_LIMIT, LAMBDAS
from .review_protocol import vocabulary
from .tag_names import atomic_numpy, name_vectors

TEXT_REG = (.1, 1., 10.)
FRACTIONS = (.125, .5, .875)
FINE_POST = tuple(sorted((*POST, -.2, -.15, -.1, -.075, -.05, -.025)))


def semantic_factors(names, reg):
    # Woodbury applied to Eq. 10: the semantic solve is in the embedding dimension.
    system = names.T @ names
    system.flat[::len(system) + 1] += reg
    basis = np.linalg.solve(system, names.T)
    diagonal = np.einsum("ij,ji->i", names, basis)
    denom = 1 - diagonal
    return basis / denom


def collab_precision(gram, total):
    a = gram.copy()
    a.flat[::len(a) + 1] += total
    return np.linalg.inv(a)


def l3ae_delta(precision, p_names, basis):
    # The diagonal of F @ basis cancels against Eq. 12's diagonal constraint.
    effect = p_names @ basis
    correction = effect.diagonal() / precision.diagonal()
    for start in range(0, len(precision), 2048):
        block = slice(start, start + 2048)
        effect[block] -= precision[block] * correction
    return effect


def combined(precision, delta, weight):
    result = np.divide(precision, -precision.diagonal())
    if weight:
        for start in range(0, len(precision), 2048):
            block = slice(start, start + 2048)
            result[block] += weight * delta[block]
    np.fill_diagonal(result, 0)
    return result


def locations(out, text, limit):
    label = "l3ae" if text is None else "l3ae-description"
    if limit != EASE_LIMIT:
        label += f"-{limit}"
    return label, out / f"{label}-vectors"


def session(out, matrix, fit, device, text=None, limit=EASE_LIMIT):
    ids = fit[0][:limit]
    labels = vocabulary(matrix)
    details = read_json(text)["descriptions"] if text is not None else {}
    terms = [f"{labels[t]['term']}: {details[t]}" if t in details else labels[t]["term"] for t in ids]
    _, vector_out = locations(out, text, limit)
    prefix = locations(out, text, EASE_LIMIT)[1] if limit > EASE_LIMIT else None
    vectors = name_vectors(terms, vector_out, device, prefix=prefix, chunk=512 if text else 2048)
    names = vectors[1:].numpy().astype(np.float64)
    return names / np.linalg.norm(names, axis=1, keepdims=True)


def precision_for(out, gram, total, limit):
    if limit == EASE_LIMIT:
        return collab_precision(gram, total)
    path = out / f"ease-{limit}" / f"precision-{total}.npy"
    if not path.exists():
        atomic_numpy(path, collab_precision(gram, total))
    return np.load(path, mmap_mode="r")


def baseline_at(out, limit):
    raw = read_json(out / "baseline-selection.json")
    if limit == EASE_LIMIT:
        return {m: int(name.split(":")[1]) for m, name in raw["ease"].items()}
    chosen = read_json(out / f"ease-{limit}/unscaled-selected.json")
    return {m: int(name.split("/")[1]) for m, name in chosen.items()}


def gram_at(out, path, fit, limit):
    cached = out / ("l3ae" if limit == EASE_LIMIT else f"ease-{limit}") / "gram.npy"
    target = cached if cached.exists() else path / "gram.npy"
    if not target.exists():
        atomic_numpy(target, Counts(*fit).ease_gram(limit))
    return np.load(target, mmap_mode="r")


def rank(weights, ids, obs, support, exponents, k=20):
    result = {a: [] for a in exponents}
    prior = np.log(support)
    for tagged in obs:
        values = weights[tagged].sum(axis=0) if tagged else np.zeros(len(ids))
        for a in result:
            ranking = top_indices(values + a * prior, tagged, k)
            result[a].append(ids[ranking].tolist())
    return result


def observations(rows, ids):
    index = {t: i for i, t in enumerate(ids)}
    return [[index[t] for t in row["visible"] if t in index] for row in rows]


def curve(matrix, out, fit, val, device, text=None, limit=EASE_LIMIT, fine=False):
    v = vocabulary(matrix)
    ids, _, support = fit
    n = min(limit, len(ids))
    ids, support = ids[:n], support[:n]
    label, vector_out = locations(out, text, limit)
    path = out / (label + "-fine" if fine else label)
    path.mkdir(exist_ok=True)
    post = FINE_POST if fine else POST
    base = baseline_at(out, limit)
    names = session(out, matrix, fit, device, text, limit)
    totals = sorted(set(base.values()))
    _pin(path / "recipe.json", {"total_regularization": totals, "semantic_regularization": list(TEXT_REG),
                                "distillation_fractions": list(FRACTIONS), "post": list(post),
                                "names": file_stamp(vector_out / "vectors.npy")["sha256"],
                                "candidate_count": n, "validator": file_stamp(out / "validation.json.gz")["sha256"]})
    gram = gram_at(out, path, fit, limit)
    obs = observations(val, ids)
    scores, control_scores = {}, {}
    for total in totals:
        prec = None
        pure = out / f"ease-{limit}"
        pure = pure / "fine-post" if fine else pure
        paired = (out / "l3ae" / f"{total}-paired-ease.json" if limit == EASE_LIMIT else
                  pure / f"{total}-validation.json")
        if not paired.exists():
            paired = path / f"{total}-paired-ease.json"
        if not paired.exists():
            prec = precision_for(out, gram, total, limit)
            w = combined(prec, None, 0.)
            matches = exact(val, rank(w, ids, obs, support, post, 10), v)
            write_json(paired, {f"paired-ease/{total}/{a}": score for a, score in matches.items()})
        control_scores.update({"paired-ease/" + key.split("/", 1)[1]: value for key, value in read_json(paired).items()})
        for reg in TEXT_REG:
            key = path / f"{total}-{reg}.json"
            if not key.exists():
                if prec is None:
                    prec = precision_for(out, gram, total, limit)
                factor = semantic_factors(names, reg)
                effect = l3ae_delta(prec, prec @ names, factor)
                records = {}
                for frac in FRACTIONS:
                    w = combined(prec, effect, total * frac)
                    r = rank(w, ids, obs, support, post, 10)
                    by_post = exact(val, r, v)
                    records.update({f"{total}/{reg}/{frac}/{a}": state for a, state in by_post.items()})
                write_json(key, records)
                log(path, regularization=total, semantic=reg, validation_groups=len(val))
            scores.update(read_json(key))
    selected, paired = {}, {}
    # Follow the paper's constraint: tune pure EASE's strength first, then keep
    # that total unchanged when selecting the semantic fraction for each target.
    for target in TARGETS:
        total = str(base[target])
        allowed = [name for name in scores if name.split("/")[0] == total]
        selected[target] = max(allowed, key=lambda name: scores[name][target]["recall"] or 0.)
        controls = [name for name in control_scores if name.split("/")[1] == total]
        paired[target] = max(controls, key=lambda name: control_scores[name][target]["recall"] or 0.)
    _pin(path / "selected.json", {"l3ae": selected, "paired-ease": paired})
    write_json(path / "validation-metrics.json", scores | control_scores)


def group_hits(rows, ranked, selected, vocab):
    band = cohorts(vocab)
    counts = {}
    for target in ("seen", "head", "torso", "tail"):
        trials = [{t for t in r["masked"] if (t in band if target == "seen" else band.get(t) == target)}
                  for r in rows]
        counts[target] = {"targets": list(map(len, trials))}
        for method in ("l3ae", "paired-ease", "wide-ease"):
            if method not in selected:
                continue
            ranks = ranked[selected[method][target]]
            counts[target][method] = [len(trial.intersection(top[:10]))
                                      for trial, top in zip(trials, ranks, strict=True)]
    identity = sha256(json.dumps([(r["group"], r["visible"], r["masked"]) for r in rows]))
    return {"masks": identity, "counts": counts}


def paired_intervals(first, second, ref):
    if first["masks"] != second["masks"]:
        raise ValueError("paired models scored different masks")
    rng = np.random.default_rng(17)
    outcomes = {}
    for target, counts in first["counts"].items():
        comparator = second["counts"][target]
        if counts["targets"] != comparator["targets"]:
            raise ValueError("paired models scored different targets")
        delta = np.array(counts["l3ae"]) - np.array(comparator[ref])
        denom = np.array(counts["targets"])
        samples = []
        for _ in range(20):
            indices = rng.integers(0, len(denom), size=(100, len(denom)))
            per_draw = denom[indices].sum(axis=1)
            hits = delta[indices].sum(axis=1)
            samples.extend((hits[per_draw > 0] / per_draw[per_draw > 0]).tolist())
        outcomes[target] = {
            "extra_hits": int(delta.sum()), "targets": int(denom.sum()),
            "paired_95_recall_change": np.quantile(samples, [.025, .975]).tolist() if samples else None,
            "resampling_unit": "loop-dev group", "draws": 2000,
        }
    return outcomes


def report(matrix, out, fit, text=None, limit=EASE_LIMIT, fine=False):
    vocab = vocabulary(matrix)
    label, vector_out = locations(out, text, limit)
    label += "-fine" if fine else ""
    path = out / label
    chosen = read_json(path / "selected.json")
    base = read_json(out / "baseline-selection.json")
    ids, _, support = fit
    n = min(limit, len(ids))
    ids, support = ids[:n], support[:n]
    gram = gram_at(out, path, fit, limit)
    from_embeddings = np.load(vector_out / "vectors.npy")[1:].astype(np.float64)
    names = from_embeddings / np.linalg.norm(from_embeddings, axis=1, keepdims=True)
    rows = _mask_metadata(matrix)
    obs = observations(rows, ids)
    ranked = Counts(*fit).rank(rows, dict.fromkeys((*base["bar"].values(), *base["ease"].values())))
    groups = defaultdict(list)
    for name in dict.fromkeys(chosen["l3ae"].values()):
        total, reg, frac, a = name.split("/")
        groups[int(total)].append((float(reg), float(frac), float(a), name))
    for total, params in groups.items():
        precision = precision_for(out, gram, total, limit)
        p_names = precision @ names
        for reg, frac, a, name in params:
            factors = semantic_factors(names, reg)
            w = combined(precision, l3ae_delta(precision, p_names, factors), total * frac)
            ranked[name] = rank(w, ids, obs, support, (a,))[a]
        for name in dict.fromkeys(chosen["paired-ease"].values()):
            _, total_ease, exponent = name.split("/")
            if int(total_ease) == total:
                a = float(exponent)
                ranked[name] = rank(combined(precision, None, 0.), ids, obs, support, (a,))[a]
    selected = chosen | {"ease": base["ease"], "bar": base["bar"]}
    if limit != EASE_LIMIT:
        baseline = read_json(out / f"ease-{limit}{'-fine' if fine else ''}-loop-dev.json")["selected"]
        selected["wide-ease"] = baseline
        for name in dict.fromkeys(baseline.values()):
            _, total, exponent = name.split("/")
            a = float(exponent)
            prec = precision_for(out, gram, int(total), limit)
            ranked[name] = rank(combined(prec, None, 0.), ids, obs, support, (a,))[a]
    metrics = checked_loop(matrix, rows, ranked, vocab)
    paired = group_hits(rows, ranked, selected, vocab)
    write_json(path / "loop-group-hits.json", paired)
    result = {"metrics": metrics, "selected": selected,
              "candidate_oracle": {"l3ae_and_ease": reach(rows, ids, vocab)},
              "paired_vs_ease": paired_intervals(paired, paired, "paired-ease"),
              "examples": own_examples(matrix, rows, ranked,
                                       selected | {"bar": selected.get("wide-ease", selected["bar"])}, vocab)}
    if "wide-ease" in selected:
        result["paired_vs_wide_ease"] = paired_intervals(paired, paired, "wide-ease")
    if text is not None:
        name_label = locations(out, None, limit)[0] + ("-fine" if fine else "")
        prior = out / name_label / "loop-group-hits.json"
        if prior.exists():
            result["paired_vs_name"] = paired_intervals(paired, read_json(prior), "l3ae")
    write_json(out / f"{label}-loop-dev.json", result)
    log(path, phase="loop-dev", methods=len(ranked), groups=len(rows))


def wider_ease(matrix, out, fit, val, limit, fine=False):
    vocab = vocabulary(matrix)
    ids, _, support = fit
    if limit <= EASE_LIMIT or limit > len(ids):
        raise ValueError("item limit must lift the standard cap without exceeding the sampled vocabulary")
    base = out / f"ease-{limit}"
    base.mkdir(exist_ok=True)
    path = base / "fine-post" if fine else base
    path.mkdir(exist_ok=True)
    gram = gram_at(out, base, fit, limit)
    ids, support = ids[:limit], support[:limit]
    obs = observations(val, ids)
    curves = {}
    for lam in LAMBDAS:
        cache = path / f"{lam}-validation.json"
        if not cache.exists():
            weights = combined(precision_for(out, gram, lam, limit), None, 0.)
            old = read_json(base / f"{lam}-validation.json") if fine else {}
            missing = tuple(a for a in (FINE_POST if fine else POST) if f"ease{limit}/{lam}/{a}" not in old)
            curve = exact(val, rank(weights, ids, obs, support, missing, 10), vocab)
            write_json(cache, old | {f"ease{limit}/{lam}/{a}": row for a, row in curve.items()})
            log(path, ridge=lam, validation_groups=len(val))
        curves.update(read_json(cache))
    selection = select(curves, list(curves))
    _pin(path / "selected.json", selection)
    unscaled = select(curves, [name for name in curves if name.endswith("/0.0")])
    _pin(path / "unscaled-selected.json", unscaled)
    rows = _mask_metadata(matrix)
    obs = observations(rows, ids)
    cols = {}
    for name in dict.fromkeys(selection.values()):
        _, lam, a = name.split("/")
        lam, a = int(lam), float(a)
        weights = combined(precision_for(out, gram, lam, limit), None, 0.)
        cols[name] = rank(weights, ids, obs, support, (a,))[a]
    result = checked_loop(matrix, rows, cols, vocab)
    suffix = "-fine" if fine else ""
    write_json(out / f"ease-{limit}{suffix}-loop-dev.json", {
        "selected": selection, "metrics": result, "candidate_oracle": reach(rows, ids, vocab),
        "validation": curves,
    })
    log(path, phase="loop-dev", methods=len(cols), groups=len(rows))



def main():
    import torch

    p = ArgumentParser()
    p.add_argument("step", choices=("embed", "fit", "report", "wider-ease"))
    p.add_argument("source", choices=SOURCES)
    p.add_argument("cap", type=int)
    p.add_argument("--matrix-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--description-json", type=Path)
    p.add_argument("--items", type=int)
    p.add_argument("--fine-post", action="store_true", help="exploratory denser popularity grid around zero")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    matrix, out, fit, val = prepare(a.source, a.out, a.matrix_root, a.cap)
    limit = a.items or (8192 if a.step == "wider-ease" else EASE_LIMIT)
    if a.fine_post and limit == EASE_LIMIT:
        p.error("the fine popularity probe applies to widened EASE and its paired controls")
    if a.step == "embed":
        session(out, matrix, fit, a.device, a.description_json, limit)
    elif a.step == "fit":
        curve(matrix, out, fit, val, a.device, a.description_json, limit, a.fine_post)
    elif a.step == "report":
        report(matrix, out, fit, a.description_json, limit, a.fine_post)
    else:
        wider_ease(matrix, out, fit, val, limit, a.fine_post)


if __name__ == "__main__":
    main()
