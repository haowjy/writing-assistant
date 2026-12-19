"""Hold TV Tropes evaluation fixed while diagnosing the contrastive refit."""
from argparse import ArgumentParser
from collections import Counter
import fcntl
import heapq
from pathlib import Path
import shutil

import numpy as np
import torch

from writing_assistant.priming.contract import sha256
from writing_assistant.priming.tags.baseline import MIN_COUNT
from writing_assistant.priming.tags.baskets import Baskets
from writing_assistant.priming.tags.fair_data import prepare, validation
from writing_assistant.priming.tags.fair_review import POST, SEED, TARGETS, checked_loop, cohorts, contrast_ranks, exact, reach, select
from writing_assistant.priming.tags.jepa import _pin
from writing_assistant.priming.tags.jepa_bands import _mask_metadata
from writing_assistant.priming.tags.jepa_contrast import ContrastiveSet, _fit
from writing_assistant.priming.tags.matrix import file_stamp, log, read_rows, write_json, read_json
from writing_assistant.priming.tags.review_protocol import vocabulary

MODES = {"work": ("work", .5), "work32": ("work32", .5), "union32": ("union32", .5), "uniform": ("work", 0.)}
WIDTH, FIRST, STEP, PATIENCE, LIMIT = 64, 60, 5, 20, 180


def pack(groups, mode):
    works = []
    for group in sorted(groups):
        for work, tags in groups[group]:
            if mode == "work":
                works.append(tags)
            elif mode == "work32":
                kept = tags if len(tags) <= 32 else sorted(sorted(
                    tags, key=lambda t: sha256(f"track2-truncate-work-v1:{work}:{t}"))[:32])
                works.append(kept)
        if mode == "union32":
            union = set(t for _, tags in groups[group] for t in tags)
            picked = heapq.nsmallest(32, union, key=lambda t: sha256(f"track2-fit-v0:{group}:{t}"))
            works.append(sorted(picked))
    support = Counter(t for work in works for t in work)
    ids = sorted(support, key=lambda t: (-support[t], t))
    index = {t: i for i, t in enumerate(ids, 1)}
    lengths = np.array(list(map(len, works)))
    values = np.fromiter((index[t] for work in works for t in work), np.int32, count=int(lengths.sum()))
    return np.array(ids), Baskets(values, np.r_[0, lengths.cumsum()]), np.array([support[t] for t in ids])


def control_groups(matrix, root, cap, anchor):
    path = root / "samples"
    path.mkdir(parents=True, exist_ok=True)
    with (path / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready = path / "checked.json"
        if ready.exists():
            return
        rows = [r for r in read_rows(matrix, "train") if r["tags"] and not validation(r["group"])]
        keys = set(heapq.nsmallest(cap, {r["group"] for r in rows},
                                   key=lambda g: sha256(f"track2-fit-v0:{g}")[:16]))
        groups = {}
        for r in rows:
            if r["group"] in keys:
                groups.setdefault(r["group"], []).append((r["work"], r["tags"]))
        ids, works, support = pack(groups, "work")
        if not all(np.array_equal(a, b) for a, b in (
            (ids, anchor[0]), (support, anchor[2]), (works.values, anchor[1].values),
            (works.offsets, anchor[1].offsets)
        )):
            raise ValueError("diagnostic fit groups are not the reference fit groups")
        counts = {}
        for mode in ("work32", "union32"):
            ids, works, support = pack(groups, mode)
            file = path / f"{mode}.npz"
            with file.with_suffix(".tmp").open("wb") as f:
                np.savez(f, ids=ids, values=works.values, offsets=works.offsets, support=support)
            file.with_suffix(".tmp").replace(file)
            counts[mode] = {"rows": len(works), "tags": len(ids)}
        write_json(ready, {"fit_groups": len(keys), "group_hash": sha256("\n".join(sorted(keys))),
                           "verified_exact_uncapped_sample": True, "variants": counts})


def sample(root, mode, anchor):
    if mode == "work":
        return anchor
    with np.load(root / "samples" / f"{mode}.npz") as s:
        return s["ids"], Baskets(s["values"], s["offsets"]), s["support"]


def plateau(history, epoch):
    if epoch < FIRST:
        return False
    # End only after each target has gone PATIENCE epochs without a new best.
    peaks = {b: max(sorted(history, key=int), key=lambda e: max(
        x[b]["recall"] or 0. for x in history[e].values())) for b in TARGETS}
    return epoch - max(map(int, peaks.values())) >= PATIENCE


def overlap_noise(works, weights):
    # Probability mass a query's positive/observed basket removes from a global negative draw.
    counts = np.add.reduceat(weights[works.values - 1], works.offsets[:-1])
    return float(counts.mean() / weights.sum())


def fit(root, out, matrix, val, anchor, variant, continuation=None):
    mode, power = MODES[variant]
    ids, works, support = sample(continuation or root, mode, anchor)
    n = int(np.count_nonzero(support >= MIN_COUNT))
    data = works.restrict(n)
    vocab = vocabulary(matrix)
    arm = root / variant
    arm.mkdir(parents=True, exist_ok=True)
    hist = arm / "validation.json"
    with (arm / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        limit = None if continuation else LIMIT
        recipe = {"baskets": mode, "neg_power": power, "patience": PATIENCE,
                  "first": FIRST, "limit": limit, "width": WIDTH, "seed": SEED,
                  "validator": file_stamp(out / "validation.json.gz")["sha256"]}
        _pin(arm / "recipe.json", recipe)
        if (continuation or variant == "work") and not (arm / "checkpoint.pt").exists():
            prior = continuation / variant if continuation else out / f"contrast-{WIDTH}"
            previous = read_json(prior / "recipe.json")
            if continuation:
                if previous | {"limit": None} != recipe:
                    raise ValueError("plateau continuation changed its training recipe")
                read_json(prior / "finished.json")
            elif previous["epochs"] != FIRST:
                raise ValueError("unexpected reference fit horizon")
            # Resume the identical optimizer, work order, held-out fold and noise law.
            for p in (*prior.glob("epoch-*.pt"), prior / "validation.json", prior / "checkpoint.pt"):
                tmp = arm / p.with_suffix(".copy").name
                shutil.copyfile(p, tmp)
                tmp.replace(arm / p.name)
        weights = support[:n].astype(float) ** power
        band = cohorts(vocab)
        total = weights.sum()
        masses = Counter()
        for tag, w in zip(ids[:n], weights, strict=True):
            masses[band[tag]] += w / total
        length = data.lengths
        diag = {"examples": len(data), "candidate_tags": n, "tag_uses": int(length.sum()),
                "pairs": int((length * (length - 1) // 2).sum()),
                "typical_tags": float(np.median(length)), "max_tags": int(length.max()),
                "mean_negative_mass_removed_by_basket": overlap_noise(data, weights),
                "negative_mass_by_band": masses}
        write_json(arm / "input-diagnostics.json", diag)
        history = read_json(hist) if hist.exists() else {}

        def check(epoch, model):
            if epoch % STEP:
                return False
            if str(epoch) not in history:
                predictions = contrast_ranks(model, ids[:n], support[:n], val, POST, 10)
                history[str(epoch)] = {str(a): r for a, r in exact(val, predictions, vocab).items()}
                ck = arm / f"epoch-{epoch}.pt"
                torch.save(model.state_dict(), ck.with_suffix(".tmp"))
                ck.with_suffix(".tmp").replace(ck)
                write_json(hist, history)
                log(arm, phase="validation", epoch=epoch, groups=len(val))
            return plateau(history, epoch)

        _fit(data, support[:n], arm, SEED, limit, dim=WIDTH, check=check, noise_power=power)
        final = max(map(int, history))
        write_json(arm / "finished.json", {"last_epoch": final, "plateau": plateau(history, final)})


def report(root, matrix, anchor, variants, continuation=None):
    vocab = vocabulary(matrix)
    rows = _mask_metadata(matrix)
    scores, ranks_by_variant = {}, {}
    for variant in variants:
        arm = root / variant
        done = read_json(arm / "finished.json")
        mode, _ = MODES[variant]
        ids, _, support = sample(continuation or root, mode, anchor)
        n = int(np.count_nonzero(support >= MIN_COUNT))
        hist = read_json(arm / "validation.json")
        candidates = {f"{e}/{a}": metrics for e, grid in hist.items() for a, metrics in grid.items()}
        chosen = select(candidates, list(candidates))
        predictions = {}
        for name in dict.fromkeys(chosen.values()):
            epoch, exp = name.split("/")
            model = ContrastiveSet(n, WIDTH).eval()
            model.load_state_dict(torch.load(arm / f"epoch-{epoch}.pt", map_location="cpu", weights_only=True))
            a = float(exp)
            predictions[name] = contrast_ranks(model, ids[:n], support[:n], rows, (a,))[a]
        evaluation = checked_loop(matrix, rows, predictions, vocab)
        ranks_by_variant[variant] = {b: predictions[name] for b, name in chosen.items()}
        scores[variant] = {"finish": done, "selected": chosen,
                           "metrics": {b: evaluation[name][b] for b, name in chosen.items()},
                           "coverage_oracle": reach(rows, ids[:n], vocab),
                           "input_diagnostics": read_json(arm / "input-diagnostics.json")}
    band = cohorts(vocab)
    vocabulary_labels = read_json(matrix / "loop-dev/vocab.json")
    for name, selected_ranks in ranks_by_variant.items():
        examples = scores[name]["examples"] = {}
        for b in ("torso", "tail"):
            hits = []
            for i, (row, ranks) in enumerate(zip(rows, selected_ranks[b], strict=True)):
                comparison = {t for other, other_ranks in ranks_by_variant.items() if other != name
                              for t in other_ranks[b][i][:10]}
                for t in row["masked"]:
                    if band.get(t) == b and t in ranks[:10] and t not in comparison:
                        hits.append((row["group"], t, ranks.index(t) + 1, row["visible"]))
            order = sorted(hits, key=lambda h: sha256(f"contrast-diagnosis-example-v1:{h[0]}:{h[1]}"))
            examples[b] = [
                {"group": g, "tag": vocabulary_labels[t]["term"], "rank": rank,
                 "visible": [vocabulary_labels[v]["term"] for v in visible]}
                for g, t, rank, visible in order[:2]
            ]
    complete = {"work", "union32"} if continuation else set(MODES)
    suffix = "" if set(variants) == complete else "-" + "-".join(variants)
    write_json(root / f"loop-dev{suffix}.json", scores)


def main():
    p = ArgumentParser()
    p.add_argument("step", choices=("prepare", "fit", "report"))
    p.add_argument("--matrix-root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--variants", nargs="+", choices=MODES)
    p.add_argument("--plateau", action="store_true", help="continue both main basket arms until validation stops improving")
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    matrix, out, anchor, val = prepare("tvtropes", a.out, a.matrix_root, 20_000)
    diagnosis = out / "contrast-diagnosis"
    control_groups(matrix, diagnosis, 20_000, anchor)
    plateau_arms = ["work", "union32"]
    variants = a.variants or (plateau_arms if a.plateau else list(MODES))
    if a.plateau and set(variants) - set(plateau_arms):
        p.error("continue only the two primary basket arms")
    root = out / "contrast-plateau" if a.plateau else diagnosis
    continuation = diagnosis if a.plateau else None
    if a.step == "fit":
        for variant in variants:
            fit(root, out, matrix, val, anchor, variant, continuation)
    elif a.step == "report":
        report(root, matrix, anchor, variants, continuation)


if __name__ == "__main__":
    main()
