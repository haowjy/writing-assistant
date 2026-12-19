"""Round 2: contrastive tag reconstruction with a contextual set encoder."""

from argparse import ArgumentParser
import fcntl
from itertools import count
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ..contract import CP
from . import eval as evaluation
from .baseline import FIT_GROUPS, MIN_COUNT, top_indices
from .baskets import Baskets
from .jepa import DIM, EVALUATOR, SOURCES, _mask, _pin
from .jepa_scale import _conditional, _sample
from .matrix import LEGACY_MATRIX_ROOT, file_stamp, log, write_json

BATCH = 512
NEGATIVES = 192
OUT = CP / "tracks/t2/jepa/contrast-v1"
SIZES = (FIT_GROUPS, 200_000, 2_000_000)


class ContrastiveSet(nn.Module):
    def __init__(self, n, dim=DIM):
        super().__init__()
        self.scale = dim ** -0.5
        self.tags = nn.Embedding(n + 1, dim, padding_idx=0, sparse=True)
        self.targets = nn.Embedding(n + 1, dim + 1, padding_idx=0, sparse=True)
        nn.init.normal_(self.targets.weight[1:, :-1], std=0.1)
        nn.init.zeros_(self.targets.weight[:, -1])
        self.attend = nn.Linear(dim, dim)
        self.project = nn.Sequential(nn.Linear(2 * dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))

    def encode(self, visible):
        values = self.tags(visible)
        valid = visible != 0
        mean = values.sum(dim=1) / valid.sum(dim=1, keepdim=True).clamp_min(1)
        # The mean only supplies a contextual attention query and residual.
        # Which tag gets weight depends on the whole visible set.
        score = (values * self.attend(mean)[:, None]).sum(dim=-1) * self.scale
        weights = score.masked_fill(~valid, torch.finfo(score.dtype).min).softmax(dim=1)
        pooled = (values * weights[:, :, None]).sum(dim=1)
        return torch.cat((mean, pooled), dim=1)

    def forward(self, visible):
        query = F.normalize(self.project(self.encode(visible))) * 8
        return torch.cat((query, torch.ones_like(query[:, :1])), dim=1)


def _fit(works, support, out, seed, epochs, *, dim=DIM, check=None, noise_power=.5):
    if not len(works):
        raise ValueError("no groups with at least two fitted tags")
    if epochs is None and check is None:
        raise ValueError("uncapped fit requires a validation stop")
    torch.manual_seed(seed)
    model = ContrastiveSet(len(support), dim)
    embeddings = torch.optim.Adagrad([model.tags.weight, model.targets.weight], lr=0.15)
    encoder = torch.optim.AdamW([*model.attend.parameters(), *model.project.parameters()], lr=0.003)
    checkpoint = out / "checkpoint.pt"
    start_epoch = 1
    if checkpoint.exists():
        state = torch.load(checkpoint, weights_only=True)
        model.load_state_dict(state["model"])
        embeddings.load_state_dict(state["embeddings"])
        encoder.load_state_dict(state["encoder"])
        start_epoch = state["epoch"] + 1
        log(out, status="resumed", epoch=state["epoch"])

    if check is not None and start_epoch > 1 and check(start_epoch - 1, model.eval()):
        return model
    model.train()

    # Binary noise contrast: at optimum a candidate's score estimates log
    # P(hidden tag | visible) / q(tag), up to an additive query constant.
    # q proportional to sqrt(support) softens popularity without making
    # frequent negatives as scarce as uniform sampling would.
    cdf = np.cumsum(np.sqrt(support) if noise_power == .5 else support.astype(np.float64) ** noise_power)
    panels = np.full(len(support) + 1, -1, dtype=np.int64)
    lengths = works.lengths if isinstance(works, Baskets) else None
    schedule = count(start_epoch) if epochs is None else range(start_epoch, epochs + 1)
    for epoch in schedule:
        started = monotonic()
        rng = np.random.default_rng([seed, epoch])
        metrics = torch.zeros(2)
        batches = 0
        order = rng.permutation(len(works))
        if lengths is not None:
            order = order[np.argsort(lengths[order], kind="stable")]
        batches_in_epoch = np.array_split(order, (len(works) + BATCH - 1) // BATCH)
        if lengths is not None:
            rng.shuffle(batches_in_epoch)
        for rows in batches_in_epoch:
            batch = works[rows]
            batch = batch[:, :np.count_nonzero(batch, axis=1).max()]
            visible, hidden = _mask(batch, rng)
            row, col = np.nonzero(hidden)
            positive = hidden[row, col]
            sampled = np.searchsorted(cdf, rng.random(NEGATIVES) * cdf[-1]) + 1
            negative, frequency = np.unique(sampled, return_counts=True)
            panels[negative] = np.arange(len(negative))
            overlap = panels[batch]
            ignore_row, ignore_col = np.nonzero(overlap >= 0)
            query = model(torch.from_numpy(visible))
            pos = (query[row] * model.targets(torch.from_numpy(positive))).sum(dim=-1)
            neg = query @ model.targets(torch.from_numpy(negative)).T
            neg[ignore_row, overlap[ignore_row, ignore_col]] = -torch.inf
            panels[negative] = -1
            pos_loss = F.softplus(-pos).mean()
            neg_loss = (F.softplus(neg) @ torch.from_numpy(frequency.astype(np.float32))).mean() / NEGATIVES
            embeddings.zero_grad(set_to_none=True)
            encoder.zero_grad(set_to_none=True)
            (pos_loss + neg_loss).backward()
            embeddings.step()
            encoder.step()
            metrics += torch.stack((pos_loss.detach(), neg_loss.detach()))
            batches += 1
        if not torch.isfinite(metrics).all():
            raise FloatingPointError("nonfinite contrastive loss")
        tmp = checkpoint.with_suffix(".tmp")
        torch.save({"epoch": epoch, "model": model.state_dict(), "encoder": encoder.state_dict(),
                    "embeddings": embeddings.state_dict()}, tmp)
        tmp.replace(checkpoint)
        log(out, epoch=epoch, seconds=round(monotonic() - started, 3),
            positive_loss=float(metrics[0] / batches), negative_loss=float(metrics[1] / batches))
        if check is not None and check(epoch, model.eval()):
            break
        model.train()
    return model.eval()


def _predictor(ids, model):
    index = {tag: i for i, tag in enumerate(ids)}
    candidates = model.targets.weight.detach()[1:].numpy()

    @torch.inference_mode()
    def predict(visible, k):
        observed = [index[tag] for tag in visible if tag in index]
        if not observed:
            return []
        query = model(torch.tensor([observed]) + 1)[0].numpy()
        return [ids[i] for i in top_indices(candidates @ query, observed, k)]

    return predict


def predictors(ids, baskets, support, model):
    conditional = _conditional(ids, baskets, support)
    return with_latent(conditional, ids, support, model)


def with_latent(conditional, ids, support, model):
    contrastive = _predictor(ids[:np.count_nonzero(support >= MIN_COUNT)], model)

    # Fixed, count-dominant reciprocal rank fusion, with no fitted blend weight.
    # The memo keeps both component ranks for the current evaluator query only.
    visible_key = None
    ranks = None

    def rankings(visible):
        nonlocal visible_key, ranks
        if visible != visible_key:
            ranks = conditional(visible, 100), contrastive(visible, 100)
            visible_key = visible
        return ranks

    def blend(visible, k):
        counts, latent = rankings(visible)
        scores = {tag: 1 / (10 + rank) for rank, tag in enumerate(counts, 1)}
        for rank, tag in enumerate(latent, 1):
            scores[tag] = scores.get(tag, 0) + 0.25 / (10 + rank)
        return sorted(scores, key=lambda tag: (-scores[tag], tag))[:k]

    return {"conditional": lambda v, k: rankings(v)[0][:k],
            "contrastive": lambda v, k: rankings(v)[1][:k], "blend": blend}


def location(source, groups, *, matrix_root=LEGACY_MATRIX_ROOT, run_dir=OUT):
    matrix = matrix_root / SOURCES[source]
    out = run_dir / source / f"groups-{groups}"
    return matrix, out


def run(source, groups, seed, epochs, threads, *, matrix_root=LEGACY_MATRIX_ROOT, run_dir=OUT):
    started = monotonic()
    torch.set_num_threads(threads)
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("Track 2 evaluator changed")
    matrix, shared = location(source, groups, matrix_root=matrix_root, run_dir=run_dir)
    out = shared / f"seed-{seed}"
    out.mkdir(parents=True, exist_ok=True)
    with (shared / "sample.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _pin(shared / "inputs.json", {
            "groups": groups, "matrix": str(matrix), "evaluator": EVALUATOR,
            "code": {name: file_stamp(Path(__file__).with_name(name))["sha256"]
                     for name in ("jepa_contrast.py", "jepa_scale.py", "jepa.py", "baseline.py", "matrix.py")},
            "surface": {str(p.relative_to(matrix)): [p.stat().st_size, p.stat().st_mtime_ns]
                        for split in ("train", "loop-dev") for p in (matrix / split).glob("*") if p.is_file()},
        })
        ids, baskets, support = _sample(matrix, shared, groups)

    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _pin(out / "config.json", {"seed": seed, "epochs": epochs, "threads": threads,
                                  "torch": str(torch.__version__)})
        report = out / "loop-dev.json"
        if report.exists():
            return
        n = int(np.count_nonzero(support >= MIN_COUNT))
        kept = np.where(baskets <= n, baskets, 0)
        usable = kept[(kept != 0).sum(axis=1) >= 2]
        del kept
        # Trimming a batch's trailing padding in _fit requires packed tags.
        usable.sort(axis=1)
        usable = np.ascontiguousarray(usable[:, ::-1])
        log(out, status="fitting", groups=len(baskets), usable_groups=len(usable), tags=n)
        model = _fit(usable, support[:n], out, seed, epochs)
        del usable
        result = evaluation.evaluate(matrix, predictors(ids, baskets, support, model))
        write_json(report, result)
        log(out, status="finished", seconds=round(monotonic() - started, 3),
            peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss, recall=result["recall"],
            groups=result["groups"], target_counts=result["target_counts"])


def main():
    parser = ArgumentParser()
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("--groups", type=int, choices=SIZES, default=FIT_GROUPS)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--matrix-root", type=Path, default=LEGACY_MATRIX_ROOT)
    parser.add_argument("--run-dir", type=Path, default=OUT)
    args = parser.parse_args()
    if args.matrix_root != LEGACY_MATRIX_ROOT and args.run_dir == OUT:
        parser.error("a different matrix root needs a fresh --run-dir")
    epochs = args.epochs if args.epochs is not None else (40 if args.groups == FIT_GROUPS else 5)
    if args.seed < 0 or epochs < 1 or args.threads < 1:
        parser.error("nonnegative seed and positive epochs and threads required")
    if args.groups != FIT_GROUPS and args.source != "ao3":
        parser.error("the scaling sweep is AO3 only")
    run(args.source, args.groups, args.seed, epochs, args.threads,
        matrix_root=args.matrix_root, run_dir=args.run_dir)


if __name__ == "__main__":
    main()
