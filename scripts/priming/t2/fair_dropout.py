"""Test scalar and feature-specific regularization on the fixed wide TV fit."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from writing_assistant.priming.tags.fair_data import prepare
from writing_assistant.priming.tags.fair_l3ae import FINE_POST, collab_precision, combined, observations, rank
from writing_assistant.priming.tags.fair_review import POST, checked_loop, exact, select
from writing_assistant.priming.tags.jepa import _pin
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.matrix import log, write_json, read_json
from writing_assistant.priming.tags.review_protocol import vocabulary
from writing_assistant.priming.tags.tag_names import atomic_numpy

RIDGES = (2500, 5000)
DROPOUT = ((.2, 0), (.5, 0), (.8, 0), (.5, 10))


def penalties(gram, p, floor):
    return gram.diagonal() * (p / (1 - p)) + floor


def dlae_weights(precision, penalty):
    # Eq. 5's self-weight never contributes to an unseen guess.
    weights = precision * -penalty
    np.fill_diagonal(weights, 0)
    return weights


def precision_cache(path, label, gram, penalty):
    file = path / f"{label}-precision.npy"
    if not file.exists():
        atomic_numpy(file, collab_precision(gram, penalty))
    return np.load(file, mmap_mode="r")


def run(matrix, out, fit, val, limit, fine):
    root = out / f"ease-{limit}"
    base = root / "dropout-review"
    path = base / "fine-post" if fine else base
    path.mkdir(parents=True, exist_ok=True)
    post = FINE_POST if fine else POST
    gram = np.load(root / "gram.npy", mmap_mode="r")
    ids, _, support = fit
    ids, support = ids[:limit], support[:limit]
    voc = vocabulary(matrix)
    obs = observations(val, ids)
    _pin(path / "recipe.json", {"limit": limit, "constant_ridge": list(RIDGES),
                                "p_and_floor": [list(x) for x in DROPOUT], "post": list(post)})
    val_metrics = {}
    families = {"large-ridge": [], "edlae": [], "dlae": []}
    specs = {}
    models = [(f"ridge-{lam}", lam, ("large-ridge",)) for lam in RIDGES]
    models += [(f"p{p}-floor{floor}", penalties(gram, p, floor), ("edlae", "dlae")) for p, floor in DROPOUT]
    for label, penalty, arms in models:
        prec = None
        for family in arms:
            key = f"{family}/{label}"
            score = path / f"{family}-{label}-validation.json"
            specs[key] = (label, penalty, family)
            if not score.exists():
                if prec is None:
                    prec = precision_cache(base, label, gram, penalty)
                w = dlae_weights(prec, penalty) if family == "dlae" else combined(prec, None, 0.)
                cached = read_json(base / score.name) if fine else {}
                missing = tuple(a for a in post if f"{key}/{a}" not in cached)
                curve = exact(val, rank(w, ids, obs, support, missing, 10), voc)
                write_json(score, cached | {f"{key}/{a}": metric for a, metric in curve.items()})
                log(path, variant=key, validation_groups=len(val))
            scores = read_json(score)
            val_metrics.update(scores)
            families[family].extend(scores)
    chosen = {family: select(val_metrics, names) for family, names in families.items()}
    _pin(path / "selected.json", chosen)
    rows = _mask_metadata(matrix)
    obs = observations(rows, ids)
    ranked = {}
    for key in dict.fromkeys(k for setting in chosen.values() for k in setting.values()):
        variant, exponent = key.rsplit("/", 1)
        label, penalty, arm = specs[variant]
        precision = precision_cache(base, label, gram, penalty)
        w = dlae_weights(precision, penalty) if arm == "dlae" else combined(precision, None, 0.)
        a = float(exponent)
        ranked[key] = rank(w, ids, obs, support, (a,))[a]
    measures = checked_loop(matrix, rows, ranked, voc)
    newly = set(ids[8192:])
    slot_counts = {}
    for key, guesses in ranked.items():
        slot_counts[key] = {
            "new_candidate_slots": sum(sum(t in newly for t in rank_[:10]) for rank_ in guesses),
            "all_slots": sum(len(rank_[:10]) for rank_ in guesses),
            "hits_from_new_slots": sum(len(set(row["masked"]) & newly & set(rank_[:10]))
                                       for row, rank_ in zip(rows, guesses, strict=True)),
        }
    suffix = "-fine" if fine else ""
    write_json(out / f"dropout-{limit}{suffix}-loop-dev.json", {"metrics": measures, "selected": chosen,
               "validation_metrics": val_metrics, "new_slots": slot_counts})
    log(path, phase="loop-dev", methods=len(ranked), groups=len(rows))


def main():
    p = ArgumentParser()
    p.add_argument("--matrix-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--items", type=int, default=16384)
    p.add_argument("--fine-post", action="store_true")
    a = p.parse_args()
    run(*prepare("tvtropes", a.out, a.matrix_root, 20_000), a.items, a.fine_post)


if __name__ == "__main__":
    main()
