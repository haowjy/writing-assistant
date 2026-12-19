"""L³AE: a tag-name semantic regularizer on the matched work-basket EASE fit."""
from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np

from .baseline import top_indices
from .fair_data import prepare
from .fair_review import POST, TARGETS, checked_loop, exact, own_examples, reach
from .jepa import SOURCES, _pin
from .jepa_bands import _mask_metadata
from .matrix import file_stamp, log, write_json
from .review_baselines import Counts, EASE_LIMIT
from .review_examples import read
from .review_protocol import vocabulary
from .review_round3 import atomic_numpy, name_vectors

TEXT_REG = (.1, 1., 10.)
FRACTIONS = (.125, .5, .875)


def semantic_factors(names, reg):
    # Woodbury applied to Eq. 10: the semantic solve is in the embedding dimension.
    system = names.T @ names
    system.flat[::len(system) + 1] += reg
    basis = np.linalg.solve(system, names.T)
    diagonal = np.einsum("ij,ji->i", names, basis)
    denom = 1 - diagonal
    return basis / denom, diagonal / denom


def collab_precision(gram, total):
    a = gram.copy()
    a.flat[::len(a) + 1] += total
    return np.linalg.inv(a)


def l3ae_delta(precision, p_names, basis, semantic_diag):
    # Eq. 12 is affine in lambda_KD for a fixed lambda_X + lambda_KD.
    effect = p_names @ basis - precision * semantic_diag
    return effect - precision * (effect.diagonal() / precision.diagonal())


def combined(precision, delta, weight):
    result = weight * delta - precision / precision.diagonal()
    np.fill_diagonal(result, 0)
    return result


def session(out, matrix, fit, device):
    ids = fit[0][:EASE_LIMIT]
    labels = vocabulary(matrix)
    vectors = name_vectors([labels[t]["term"] for t in ids], out / "l3ae-vectors", device)
    names = vectors[1:].numpy().astype(np.float64)
    return names / np.linalg.norm(names, axis=1, keepdims=True)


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


def curve(matrix, out, fit, val, device):
    v = vocabulary(matrix)
    ids, _, support = fit
    n = min(EASE_LIMIT, len(ids))
    ids, support = ids[:n], support[:n]
    path = out / "l3ae"
    path.mkdir(exist_ok=True)
    base = read(out / "baseline-selection.json")
    names = session(out, matrix, fit, device)
    totals = sorted({int(x.split(":")[1]) for x in base["ease"].values()})
    _pin(path / "recipe.json", {"total_regularization": totals, "semantic_regularization": list(TEXT_REG),
                                "distillation_fractions": list(FRACTIONS), "post": list(POST),
                                "names": file_stamp(out / "l3ae-vectors/vectors.npy")["sha256"],
                                "candidate_count": n, "validator": file_stamp(out / "validation.json.gz")["sha256"]})
    gp = path / "gram.npy"
    if not gp.exists():
        atomic_numpy(gp, Counts(*fit).ease_gram())
    gram = np.load(gp)
    obs = observations(val, ids)
    scores, control_scores = {}, {}
    for total in totals:
        prec = None
        paired = path / f"{total}-paired-ease.json"
        if not paired.exists():
            prec = collab_precision(gram, total)
            w = combined(prec, np.zeros_like(prec), 0.)
            matches = exact(val, rank(w, ids, obs, support, POST, 10), v)
            write_json(paired, {f"paired-ease/{total}/{a}": score for a, score in matches.items()})
        control_scores.update(read(paired))
        for reg in TEXT_REG:
            key = path / f"{total}-{reg}.json"
            if not key.exists():
                if prec is None:
                    prec = collab_precision(gram, total)
                factor, di = semantic_factors(names, reg)
                effect = l3ae_delta(prec, prec @ names, factor, di)
                records = {}
                for frac in FRACTIONS:
                    w = combined(prec, effect, total * frac)
                    r = rank(w, ids, obs, support, POST, 10)
                    by_post = exact(val, r, v)
                    records.update({f"{total}/{reg}/{frac}/{a}": state for a, state in by_post.items()})
                write_json(key, records)
                log(path, regularization=total, semantic=reg, validation_groups=len(val))
            scores.update(read(key))
    selected, paired = {}, {}
    # Follow the paper's constraint: tune pure EASE's strength first, then keep
    # that total unchanged when selecting the semantic fraction for each target.
    for target in TARGETS:
        total = base["ease"][target].split(":")[1]
        allowed = [name for name in scores if name.split("/")[0] == total]
        selected[target] = max(allowed, key=lambda name: scores[name][target]["recall"] or 0.)
        controls = [name for name in control_scores if name.split("/")[1] == total]
        paired[target] = max(controls, key=lambda name: control_scores[name][target]["recall"] or 0.)
    _pin(path / "selected.json", {"l3ae": selected, "paired-ease": paired})
    write_json(path / "validation-metrics.json", scores | control_scores)


def report(matrix, out, fit):
    vocab = vocabulary(matrix)
    path = out / "l3ae"
    chosen = read(path / "selected.json")
    base = read(out / "baseline-selection.json")
    ids, _, support = fit
    n = min(EASE_LIMIT, len(ids))
    ids, support = ids[:n], support[:n]
    gram = np.load(path / "gram.npy")
    from_embeddings = np.load(out / "l3ae-vectors/vectors.npy")[1:].astype(np.float64)
    names = from_embeddings / np.linalg.norm(from_embeddings, axis=1, keepdims=True)
    rows = _mask_metadata(matrix)
    obs = observations(rows, ids)
    ranked = Counts(*fit).rank(rows, dict.fromkeys((*base["bar"].values(), *base["ease"].values())))
    groups = defaultdict(list)
    for name in dict.fromkeys(chosen["l3ae"].values()):
        total, reg, frac, a = name.split("/")
        groups[int(total)].append((float(reg), float(frac), float(a), name))
    for total, params in groups.items():
        precision = collab_precision(gram, total)
        p_names = precision @ names
        for reg, frac, a, name in params:
            factors = semantic_factors(names, reg)
            w = combined(precision, l3ae_delta(precision, p_names, *factors), total * frac)
            ranked[name] = rank(w, ids, obs, support, (a,))[a]
        for name in dict.fromkeys(chosen["paired-ease"].values()):
            _, total_ease, exponent = name.split("/")
            if int(total_ease) == total:
                a = float(exponent)
                ranked[name] = rank(combined(precision, np.zeros_like(precision), 0.), ids, obs, support, (a,))[a]
    selected = chosen | {"ease": base["ease"], "bar": base["bar"]}
    result = {"metrics": checked_loop(matrix, rows, ranked, vocab), "selected": selected,
              "candidate_oracle": {"l3ae_and_ease": reach(rows, ids, vocab)},
              "examples": own_examples(matrix, rows, ranked, selected, vocab)}
    write_json(out / "l3ae-loop-dev.json", result)
    log(path, phase="loop-dev", methods=len(ranked), groups=len(rows))


def main():
    import torch

    p = ArgumentParser()
    p.add_argument("step", choices=("embed", "fit", "report"))
    p.add_argument("source", choices=SOURCES)
    p.add_argument("cap", type=int)
    p.add_argument("--matrix-root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    matrix, out, fit, val = prepare(a.source, a.out, a.matrix_root, a.cap)
    if a.step == "embed":
        session(out, matrix, fit, a.device)
    elif a.step == "fit":
        curve(matrix, out, fit, val, a.device)
    else:
        report(matrix, out, fit)


if __name__ == "__main__":
    main()
