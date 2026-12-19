"""Pinned semantic tag-name vectors, cached in independently resumable chunks."""
import json

import numpy as np
import torch

from ..contract import sha256
from ..harness.scorers import JinaEmbedder, MODELS
from .jepa import _pin
from .matrix import log


def name_vectors(terms, out, device, prefix=None, chunk=2048):
    path = out / "vectors.npy"
    out.mkdir(exist_ok=True)
    setup = {"revision": MODELS["jina-v5-small"].revision,
             "task": "text-matching", "max_length": 128, "device": device}
    schema = setup | {"terms_hash": sha256("\0".join(terms))}
    if chunk != 2048:
        schema["chunk"] = chunk
    _pin(out / "config.json", schema)
    if not path.exists():
        embed = None
        values = []
        begin = 0
        if prefix is not None and (prefix / "vectors.npy").exists():
            cached = np.load(prefix / "vectors.npy", mmap_mode="r")
            n = len(cached) - 1
            cfg = json.loads((prefix / "config.json").read_text())
            identity = setup | {"terms_hash": sha256("\0".join(terms[:n]))}
            if 0 < n < len(terms) and all(cfg.get(k) == value for k, value in identity.items()):
                values.append(cached[1:])
                begin = n
                log(out, reused_prefix=n, total=len(terms))
        for i in range(begin, len(terms), chunk):
            shard = out / f"{i:07d}.npy"
            if not shard.exists():
                if embed is None:
                    embed = JinaEmbedder(device=device, batch=128, max_length=128)
                z = embed(terms[i:i + chunk])
                if len(z) != len(terms[i:i + chunk]) or not np.isfinite(z).all():
                    raise ValueError("invalid tag-name embeddings")
                atomic_numpy(shard, z)
                log(out, encoded=i + len(z), total=len(terms))
            values.append(np.load(shard))
        z = np.concatenate(values)
        atomic_numpy(path, np.pad(z, ((1, 0), (0, 0))))
    return torch.from_numpy(np.load(path))


def atomic_numpy(path, values):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        np.save(f, values)
    tmp.replace(path)
