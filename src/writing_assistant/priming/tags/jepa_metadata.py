import hashlib
import json
from pathlib import Path

import numpy as np


def _catalog_identity(tags):
    data = json.dumps(tags, ensure_ascii=False, separators=(",", ":")).encode()
    return {"count": len(tags), "sha256": hashlib.sha256(data).hexdigest()}


def _vector_identity(vectors):
    return {
        "shape": list(vectors.shape),
        "dtype": str(vectors.dtype),
        "sha256": hashlib.sha256(np.ascontiguousarray(vectors)).hexdigest(),
    }


def bundle_prefixes(manifest):
    if not manifest:
        return {"tvtropes": ""}
    if "source_mapping" in manifest:
        return manifest["source_mapping"]
    # Original track2-v3 bundles recorded the TV prefix and source names.
    tv = manifest["tvtropes_tag_prefix"]
    return {name: tv if name == "tvtropes" else name + ":" for name in manifest["sources"]}


def inference_metadata(model, tags, prefixes, vectors, cache_path):
    encoder = model.context_encoder
    return {
        "schema_version": 1,
        "architecture": {
            "num_heads": encoder.attn.num_heads,
            "d_model": encoder.attn.embed_dim,
            "num_layers": len(encoder.blocks) + 1,
            "dim_feedforward": encoder.ffn[0].out_features,
            "dropout": encoder.attn.dropout,
            "residual_dropout": model.tag_emb.residual_dropout,
        },
        "catalog_identity": _catalog_identity(tags),
        "source_mapping": prefixes,
        "vector_identity": {"name": Path(cache_path).name, **_vector_identity(vectors)},
    }


def validate_jepa_metadata(metadata, state, tags, vocab):
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported JEPA metadata schema")
    if (metadata["catalog_identity"] != _catalog_identity(tags) or len(tags) != len(vocab)
            or set(tags) != vocab.keys()):
        raise ValueError("JEPA catalog_identity mismatch")
    prefixes = metadata["source_mapping"]
    if "tvtropes" not in prefixes or (len(prefixes) > 1 and not all(prefixes.values())):
        raise ValueError("JEPA source_mapping mismatch")
    for tag, entry in vocab.items():
        prefix = prefixes.get(entry["source"])
        if prefix is None or not tag.startswith(prefix):
            raise ValueError(f"JEPA source_mapping mismatch for {tag}")
    arch = metadata["architecture"]
    heads, dim, layers = arch["num_heads"], arch["d_model"], arch["num_layers"]
    ff = arch["dim_feedforward"]
    blocks = {key.split(".")[2] for key in state if key.startswith("context_encoder.blocks.")}
    if not (
        isinstance(heads, int) and heads > 0 and dim % heads == 0
        and 0 <= arch["dropout"] <= 1 and 0 <= arch["residual_dropout"] <= 1
        and layers >= 1 and blocks == {str(i) for i in range(layers - 1)}
        and state["tag_emb.id_residual.weight"].shape == (len(tags) + 1, dim)
        and state["tag_emb.desc_proj.0.weight"].shape == (dim, metadata["vector_identity"]["shape"][1])
        and state["context_encoder.attn.in_proj_weight"].shape == (3 * dim, dim)
        and state["context_encoder.ffn.0.weight"].shape == (ff, dim)
        and all(state[f"context_encoder.blocks.{i}.linear1.weight"].shape == (ff, dim)
                for i in blocks)
    ):
        raise ValueError("JEPA architecture mismatch")
    return heads


def validate_stage0(metadata, tags, ids, vectors):
    if ids != tags:
        raise ValueError("Stage 0 cache IDs do not match catalog order")
    identity = metadata["vector_identity"]
    if (vectors.ndim != 2 or len(vectors) != len(tags) + 1 or np.any(vectors[0])
            or any(identity.get(k) != value for k, value in _vector_identity(vectors).items())):
        raise ValueError("JEPA vector_identity mismatch")
