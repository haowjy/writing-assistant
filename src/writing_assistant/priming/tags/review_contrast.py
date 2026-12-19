"""Select Round 2 capacity and stopping on the fixed train fold, then score once."""
from argparse import ArgumentParser
import fcntl
import json

import numpy as np
import torch

from .baseline import MIN_COUNT
from .jepa import SOURCES, _pin
from .jepa_bands import _mask_metadata
from .jepa_contrast import ContrastiveSet, _fit, _predictor
from .matrix import write_json
from .review_baselines import Counts
from .review_protocol import add_paths, bands, loop_report, paths, prepare, select, tally, vocabulary, weighted_recall

DIMS = (32, 64)
CHECK_EVERY = 5
PATIENCE = 3
CAP = 80
SEED = 17


def ranks(predict, rows):
    return [predict(row["visible"], 20) for row in rows]


def fit(groups, dim, cap=CAP, *, source="ao3", **inputs):
    matrix, root, (ids, baskets, support), val = prepare(source, groups, **inputs)
    out = root / f"contrast-{dim}"
    out.mkdir(exist_ok=True)
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(out / "config.json", {"dim": dim, "seed": SEED, "cap": cap, "patience": PATIENCE,
                                  "check_every": CHECK_EVERY, "torch": str(torch.__version__)})
        train = dict(zip(ids.tolist(), support.tolist()))
        band = bands(train)
        n = int(np.count_nonzero(support >= MIN_COUNT))
        path = out / "validation.json"
        history = json.loads(path.read_text()) if path.exists() else {}
        best_path = out / "selected.pt"

        def check(epoch, model):
            if epoch % CHECK_EVERY:
                return False
            key = str(epoch)
            if key not in history:
                pred = ranks(_predictor(ids[:n], model), val)
                history[key] = tally(val, band, {key: pred})
                if best_epoch() == epoch:
                    tmp = best_path.with_suffix(".tmp")
                    torch.save({"epoch": epoch, "n": n, "model": model.state_dict()}, tmp)
                    tmp.replace(best_path)
                write_json(path, history)
            return epoch - best_epoch() >= CHECK_EVERY * PATIENCE

        def best_epoch():
            return max(sorted(map(int, history)),
                       key=lambda ep: sum(history[str(ep)][b][str(ep)] for b in ("head", "torso", "tail")))

        kept = np.where(baskets <= n, baskets, 0)
        usable = kept[np.count_nonzero(kept, axis=1) >= 2]
        usable.sort(axis=1)
        _fit(np.ascontiguousarray(usable[:, ::-1]), support[:n], out, SEED, cap, dim=dim, check=check)
        return best_epoch()


def report(groups, *, source="ao3", weighted_replay=False, **inputs):
    matrix, out, (ids, baskets, support), val = prepare(source, groups, **inputs)
    band = bands(dict(zip(ids.tolist(), support.tolist())))
    models = {}
    for dim in DIMS:
        state = torch.load(out / f"contrast-{dim}/selected.pt", weights_only=True)
        history = json.loads((out / f"contrast-{dim}/validation.json").read_text())
        last = max(map(int, history))
        cap = json.loads((out / f"contrast-{dim}/config.json").read_text())["cap"]
        if last != cap and last - state["epoch"] < CHECK_EVERY * PATIENCE:
            raise ValueError(f"DIM {dim} validation run is still in progress")
        model = ContrastiveSet(state["n"], dim).eval()
        model.load_state_dict(state["model"])
        models[f"dim-{dim}"] = _predictor(ids[:state["n"]], model)
    report_path = out / "contrast-loop-dev.json"
    selection_path = out / "contrast-selected.json"
    if report_path.exists():
        if not weighted_replay:
            return
        selection = json.loads(selection_path.read_text())
    else:
        selection = select(tally(val, band, {k: ranks(p, val) for k, p in models.items()}), list(models))
        _pin(selection_path, selection)
    bar = json.loads((out / "baseline-selected.json").read_text())["bar"]
    rows = _mask_metadata(matrix)
    ranked = {k: ranks(models[k], rows) for k in dict.fromkeys(selection.values())}
    if report_path.exists():
        write_json(out / "contrast-weighted.json", weighted_recall(rows, ranked, vocabulary(matrix)))
    else:
        ranked.update(Counts(ids, baskets, support).rank(rows, dict.fromkeys(bar.values())))
        comparison = list(dict.fromkeys((n, bar[b]) for b, n in selection.items()))
        write_json(report_path, loop_report(matrix, rows, ranked, examples=comparison))


def main():
    p = ArgumentParser()
    p.add_argument("groups", type=int, choices=(20_000, 200_000, 2_000_000))
    p.add_argument("--source", choices=SOURCES, default="ao3")
    p.add_argument("--dim", type=int, choices=DIMS)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--cap", type=int, choices=range(20, 81, 5), default=CAP)
    p.add_argument("--weighted-replay", action="store_true")
    add_paths(p)
    a = p.parse_args()
    inputs = paths(p, a)
    if a.source != "ao3" and a.groups != 20_000:
        p.error("larger fits are AO3-only")
    torch.set_num_threads(a.threads)
    if a.dim:
        fit(a.groups, a.dim, a.cap, source=a.source, **inputs)
    else:
        report(a.groups, source=a.source, weighted_replay=a.weighted_replay, **inputs)


if __name__ == "__main__":
    main()
