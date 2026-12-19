"""Matched tag-name and competitive multi-query experiments on regrouped tags."""
from argparse import ArgumentParser
import fcntl
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from writing_assistant.priming.tags.baseline import MIN_COUNT
from writing_assistant.priming.tags.fair_data import prepare
from writing_assistant.priming.tags.jepa import SOURCES, _mask, _pin
from writing_assistant.priming.tags.jepa_contrast import BATCH, NEGATIVES, ContrastiveSet
from writing_assistant.priming.tags.matrix import file_stamp, log
from writing_assistant.priming.tags.review_protocol import vocabulary
from writing_assistant.priming.tags.tag_names import name_vectors

ARMS = {"control": (False, 1), "names": (True, 1), "guesses-2": (False, 2), "guesses-4": (False, 4)}
DIM, SEED, EPOCHS = 64, 17, 40
CHECKS = range(5, EPOCHS + 1, 5)


class Model(ContrastiveSet):
    def __init__(self, n, queries, names):
        super().__init__(n, DIM)
        self.queries = queries
        self.project[-1] = nn.Linear(2 * DIM, queries * DIM)
        self.register_buffer("names", names, persistent=False)
        if names is not None:
            self.text = nn.Linear(names.shape[1], DIM, bias=False)
            nn.init.zeros_(self.targets.weight)

    def forward(self, visible):
        z = self.project(self.encode(visible)).reshape(-1, self.queries, DIM)
        return 8 * F.normalize(z, dim=-1)

    def target(self, ids):
        table = self.targets(ids)
        vec, bias = table[..., :-1], table[..., -1]
        if self.names is not None:
            vec = F.normalize(self.text(self.names[ids]), dim=-1) + vec
        return vec, bias


def save(path, payload):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


@torch.inference_mode()
def predict(model, ids, rows, *, detail=False):
    index = {t: i for i, t in enumerate(ids, 1)}
    device = model.tags.weight.device
    vec, bias = model.target(torch.arange(1, len(ids) + 1, device=device))
    ranks, ownership = [], []
    for begin in range(0, len(rows), 32):
        trial = rows[begin:begin + 32]
        obs = [[index[t] for t in row["visible"] if t in index] for row in trial]
        packed = torch.tensor([x + [0] * (max(1, max(map(len, obs))) - len(x)) for x in obs], device=device)
        query = model(packed)
        scores = query @ vec.T + bias
        best, head = scores.max(1)
        rr, cc = torch.where(packed > 0)
        best[rr, packed[rr, cc] - 1] = -torch.inf
        vals, inds = best.topk(min(20, len(ids)), dim=-1)
        for j, (v, ii) in enumerate(zip(vals.tolist(), inds.tolist(), strict=True)):
            chosen = [k for k, value in zip(ii, v, strict=True) if value > -float("inf")] if obs[j] else []
            ranks.append(ids[chosen].tolist())
            if detail:
                target = [index[t] - 1 for t in trial[j]["masked"] if t in index] if obs[j] else []
                ownership.append({
                    "rank_heads": head[j, chosen].tolist(),
                    "target_heads": dict(zip(ids[target].tolist(), head[j, target].tolist(), strict=True)),
                    "per_head": [ids[inds[torch.isfinite(values)].cpu().numpy()].tolist()
                                 for values, inds in zip(*scores[j].masked_fill(
                                     ~best[j].isfinite(), -torch.inf).topk(min(5, len(ids)), dim=-1), strict=True)]
                    if obs[j] else [],
                })
    return ranks, ownership


def train(works, support, model, out, check, device):
    embeddings = [model.tags.weight, model.targets.weight]
    sparse = torch.optim.SparseAdam(embeddings, lr=.03)
    dense = torch.optim.AdamW([p for p in model.parameters() if all(p is not q for q in embeddings)], lr=.003)
    path = out / "checkpoint.pt"
    start = 1
    if path.exists():
        ckpt = torch.load(path, weights_only=True)
        model.load_state_dict(ckpt["model"])
        sparse.load_state_dict(ckpt["sparse"])
        dense.load_state_dict(ckpt["dense"])
        start = ckpt["epoch"] + 1
        check(start - 1, model.eval())
    cdf = np.cumsum(np.sqrt(support))
    lengths = works.lengths
    panel = np.full(len(support) + 1, -1, dtype=np.int32)
    for epoch in range(start, EPOCHS + 1):
        model.train()
        rng = np.random.default_rng([SEED, epoch])
        total = torch.zeros((), device=device)
        perm = rng.permutation(len(works))
        order = perm[np.argsort(lengths[perm], kind="stable")]
        batches = np.array_split(order, (len(works) + BATCH - 1) // BATCH)
        rng.shuffle(batches)
        for indices in batches:
            batch = works[indices]
            batch = batch[:, :np.count_nonzero(batch, axis=1).max()]
            vis, hid = _mask(batch, rng)
            row, col = np.nonzero(hid)
            negative, freq = np.unique(np.searchsorted(cdf, rng.random(NEGATIVES) * cdf[-1]) + 1,
                                       return_counts=True)
            panel[negative] = np.arange(len(negative))
            row_n, col_n = np.where(panel[batch] >= 0)
            ignore = panel[batch[row_n, col_n]]
            panel[negative] = -1
            query = model(torch.as_tensor(vis, device=device))
            pos, bias = model.target(torch.as_tensor(hid[row, col], device=device))
            closest = (query[row] * pos[:, None]).sum(-1).max(1).values + bias
            neg, bias = model.target(torch.as_tensor(negative, device=device))
            # Penalize the score used at retrieval, without pulling nonwinning heads toward positives.
            worst = (query @ neg.T).max(1).values + bias
            worst[row_n, ignore] = -torch.inf
            loss = F.softplus(-closest).mean() + (
                F.softplus(worst) @ torch.as_tensor(freq, dtype=query.dtype, device=device)
            ).mean() / NEGATIVES
            sparse.zero_grad(set_to_none=True)
            dense.zero_grad(set_to_none=True)
            loss.backward()
            sparse.step()
            dense.step()
            total += loss.detach()
        if not total.isfinite():
            raise FloatingPointError("nonfinite contrastive loss")
        save(path, {"epoch": epoch, "model": model.state_dict(), "sparse": sparse.state_dict(),
                    "dense": dense.state_dict()})
        log(out, epoch=epoch, loss=float(total / len(batches)), groups=len(works))
        check(epoch, model.eval())


def fit(source, cap, arm, matrix_root, protocol, out_root, device):
    matrix, _, (ids, baskets, support), _ = prepare(source, protocol, matrix_root, cap)
    out = out_root / source / str(cap)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return fit_arm(matrix, out, ids, baskets, support, arm, device)


def fit_arm(matrix, out, ids, baskets, support, arm, device):
    use_names, k = ARMS[arm]
    n = int(np.count_nonzero(support >= MIN_COUNT))
    vocab = vocabulary(matrix)
    arm_dir = out / arm
    arm_dir.mkdir(exist_ok=True)
    _pin(arm_dir / "recipe.json", {"n": n, "q": k, "dim": DIM, "seed": SEED, "device": device,
                                   "epochs": EPOCHS, "source": file_stamp(Path(__file__))["sha256"]})
    names = name_vectors([vocab[t]["term"] for t in ids[:n]], out / "names-vectors", device) if use_names else None
    torch.manual_seed(SEED)
    model = Model(n, k, names).to(device)

    def check(epoch, current):
        path = arm_dir / f"epoch-{epoch}.pt"
        if epoch in CHECKS and not path.exists():
            save(path, current.state_dict())

    train(baskets.restrict(n), support[:n], model, arm_dir, check, device)


def main():
    p = ArgumentParser()
    p.add_argument("source", choices=SOURCES)
    p.add_argument("cap", type=int)
    p.add_argument("arm", choices=ARMS)
    p.add_argument("--matrix-root", required=True, type=Path)
    p.add_argument("--protocol", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    args = p.parse_args()
    torch.set_num_threads(2)
    fit(args.source, args.cap, args.arm, args.matrix_root, args.protocol, args.out, args.device)


if __name__ == "__main__":
    main()
