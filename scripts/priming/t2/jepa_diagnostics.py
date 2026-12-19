from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from writing_assistant.priming.contract import CP
from writing_assistant.priming.tags import eval as evaluation
from writing_assistant.priming.tags.baseline import top_indices
from writing_assistant.priming.tags.jepa import EVALUATOR, JEPA, _predictor
from writing_assistant.priming.tags.matrix import LEGACY_MATRIX_ROOT, file_stamp, log, write_json


OUT = CP / "tracks/t2/jepa/jepa-v1/tvtropes"


def geometry(x):
    x = np.asarray(x, dtype=np.float64)
    singular = np.linalg.svd(x - x.mean(axis=0), compute_uv=False)
    p = singular[singular > 0] / singular.sum()
    unit = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    std = x.std(axis=0)
    return {"vectors": len(x), "dimension_std": std.tolist(),
            "std_min": float(std.min()), "std_mean": float(std.mean()), "std_max": float(std.max()),
            "effective_rank": float(np.exp(-np.sum(p * np.log(p)))) if len(p) else 0.0,
            "mean_unit_direction_norm": float(np.linalg.norm(unit.mean(axis=0)))}


@torch.inference_mode()
def run(seed, *, matrix_root=LEGACY_MATRIX_ROOT, run_dir=OUT):
    model_out = run_dir / f"seed-{seed}"
    matrix = matrix_root / "tvtropes"
    baseline = matrix / "baseline-v2"
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    torch.set_num_threads(2)
    train = json.loads((matrix / "train/vocab.json").read_text())
    fit = json.loads((baseline / "fit.json").read_text())
    all_ids = fit["tags"]
    all_index = {tag: i for i, tag in enumerate(all_ids)}
    with np.load(run_dir / "sample.npz") as data:
        ids = data["ids"].tolist()
    with np.load(baseline / "models.npz") as data:
        prior = np.log(data["support"] / fit["train_groups"])
    if ids != all_ids[:fit["item2vec_tags"]] or len(set(all_ids)) != len(all_ids) or set(all_ids) - set(train):
        raise ValueError("unexpected candidate set")
    state = torch.load(model_out / "checkpoint.pt", weights_only=True)
    model = JEPA(len(ids)).eval()
    model.load_state_dict(state["model"])
    target = state["teacher"]["weight"][1:]
    center = F.normalize(target).numpy()
    raw_predict = _predictor(ids, model, target)
    queries = []
    top1 = Counter()
    checked = 0
    empty = 0

    def observed(visible):
        return [all_index[tag] for tag in visible if tag in all_index]

    def score(visible, k, use_prior):
        nonlocal checked, empty
        obs = observed(visible)
        known = [i for i in obs if i < len(ids)]
        if not known:
            if not use_prior:
                empty += 1
                return []
        ranking = prior.copy() if use_prior else np.zeros(len(ids), np.float32)
        if known:
            raw = model(torch.tensor([known]) + 1)
            if not use_prior:
                queries.append(raw[0].numpy())
            ranking[:len(ids)] += center @ F.normalize(raw)[0].numpy()
        excluded = obs if use_prior else known
        candidates = all_ids if use_prior else ids
        selected = top_indices(ranking, excluded, k)
        tags = [candidates[i] for i in selected]
        if not use_prior:
            if checked < 100:
                ref = np.argsort(-ranking, kind="stable")[:min(k, len(ids) - len(excluded))]
                if selected != ref.tolist() or tags != raw_predict(visible, k):
                    raise ValueError("JEPA ranking differs from exhaustive cosine ranking")
                checked += 1
            if tags:
                top1[tags[0]] += 1
        return tags

    result = evaluation.evaluate(matrix, {
        "jepa": lambda tags, k: score(tags, k, False),
        "jepa_plus_prior": lambda tags, k: score(tags, k, True),
        "prior_only": lambda tags, k: [all_ids[i] for i in top_indices(prior.copy(), observed(tags), k)],
    })
    original = json.loads((model_out / "loop-dev.json").read_text())
    bar = json.loads((baseline / "loop-dev.json").read_text())
    if result["recall"]["jepa"] != original["recall"]["jepa"] or result["recall"]["prior_only"] != bar["recall"]["popular"]:
        raise ValueError("diagnostic did not reproduce original scorers")
    result["diagnostics"] = {"ema_target": geometry(target.numpy()), "queries": geometry(queries),
                             "checked_rankings": checked, "empty_queries": empty,
                             "train_vocab": len(train), "jepa_candidates": len(ids),
                             "prior_candidates": len(all_ids), "distinct_top1": len(top1),
                             "most_common_top1": top1.most_common(5)}
    write_json(model_out / "diagnostics.json", result)
    log(model_out, status="diagnosed", **result["diagnostics"], recall=result["recall"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.matrix_root != LEGACY_MATRIX_ROOT and args.run_dir == OUT:
        parser.error("a different matrix root needs its matching --run-dir")
    for seed in (17, 29):
        run(seed, matrix_root=args.matrix_root, run_dir=args.run_dir)
