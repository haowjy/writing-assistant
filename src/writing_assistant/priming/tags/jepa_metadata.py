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


V2_CORE_SLOTS = (
    "psychology", "decision_policy", "voice", "socioeconomic_background", "theme", "setting_genre",
)
V2_EXTENDED_SLOTS = (
    "cultural_tradition_era",
    "relationships_bonds",
    "capabilities_leverage",
    "tone_register",
    "narrative_role_arc_stage",
)
V2_ALL_SLOTS = V2_CORE_SLOTS + V2_EXTENDED_SLOTS
V2_SLOTS = V2_CORE_SLOTS
V2_TIERS = ("A_permissive", "A_sharealike", "B_noncommercial")


def inference_metadata_v2(
    model, slot_names, concept_banks_meta, vectors, cache_path, *,
    license_tiers, manifest_sha256, modality_schema=("text",),
):
    slot_names = list(slot_names)
    if not slot_names or tuple(slot_names) != tuple(model.slot_names):
        raise ValueError("JEPA v2 slot_names mismatch")
    layer = model.predictor.layers[0]
    metadata = {
        "schema_version": 2,
        "slot_names": slot_names,
        "slot_dim": model.W_in[slot_names[0]].in_features,
        "beat_dim": model.f_beat[-1].out_features,
        "predictor_arch": {
            "d_model": layer.self_attn.embed_dim,
            "heads": layer.self_attn.num_heads,
            "layers": len(model.predictor.layers),
        },
        "concept_banks": concept_banks_meta,
        "modality_schema": list(modality_schema),
        "license_tiers": list(license_tiers),
        "manifest_sha256": manifest_sha256,
        "vector_identity": {"name": Path(cache_path).name, **_vector_identity(vectors)},
    }
    validate_jepa_v2_metadata(metadata, model.state_dict())
    return metadata


def validate_jepa_v2_metadata(metadata, state_dict):
    import re

    expected = {
        "schema_version": 2,
        "slot_dim": 128,
        "beat_dim": 512,
        "predictor_arch": {"d_model": 512, "layers": 4, "heads": 8},
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"JEPA v2 {key} mismatch")
    slot_names = metadata.get("slot_names")
    if (
        not isinstance(slot_names, list)
        or not slot_names
        or not all(isinstance(slot, str) for slot in slot_names)
        or len(set(slot_names)) != len(slot_names)
        or not set(slot_names).issubset(V2_ALL_SLOTS)
    ):
        raise ValueError("JEPA v2 slot_names mismatch")
    for key in ("modality_schema", "license_tiers"):
        items = metadata.get(key)
        if not isinstance(items, list) or not items or not all(
            isinstance(item, str) and item.strip() for item in items
        ):
            raise ValueError(f"Invalid JEPA v2 {key}")
    if not set(metadata["license_tiers"]).issubset(V2_TIERS):
        raise ValueError("Invalid JEPA v2 license_tiers")
    digest = metadata.get("manifest_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ValueError("Invalid JEPA v2 manifest_sha256")

    identity = metadata.get("vector_identity")
    if not isinstance(identity, dict):
        raise ValueError("Missing JEPA v2 vector_identity")
    shape = identity.get("shape")
    if not (
        isinstance(shape, list) and len(shape) == 2
        and all(type(n) is int and n > 0 for n in shape)
        and identity.get("dtype") in ("float16", "float32", "float64")
        and isinstance(identity.get("sha256"), str)
        and re.fullmatch("[0-9a-fA-F]{64}", identity["sha256"])
    ):
        raise ValueError("Invalid JEPA v2 vector_identity")

    reference = _v2_shapes(shape[1], metadata["slot_dim"], metadata["beat_dim"],
                           slot_names=slot_names, **metadata["predictor_arch"])
    if reference.keys() != state_dict.keys():
        raise ValueError("JEPA v2 state_dict keys mismatch")
    for name, size in reference.items():
        if getattr(state_dict[name], "shape", None) != size:
            raise ValueError(f"JEPA v2 shape mismatch: {name}")
    digest_tensor = state_dict["slot_order_digest"]
    if "uint8" not in str(getattr(digest_tensor, "dtype", "")):
        raise ValueError("JEPA v2 slot_order_digest dtype mismatch")
    expected_digest = hashlib.sha256(",".join(slot_names).encode("utf-8")).digest()
    if bytes(digest_tensor.tolist()) != expected_digest:
        raise ValueError("JEPA v2 slot_order_digest mismatch")


def _v2_shapes(d_0, slot, beat, d_model, layers, heads, slot_names=V2_SLOTS):
    if d_model % heads:
        raise ValueError("Invalid JEPA v2 attention head width")
    shapes = {
        "slot_order_digest": (32,),
        "slot_emb": (len(slot_names), d_model),
        "mask_tokens": (len(slot_names), d_model),
    }

    def linear(name, inputs, outputs):
        shapes[name + ".weight"] = (outputs, inputs)
        shapes[name + ".bias"] = (outputs,)

    for axis in slot_names:
        for encoder in ("f_axis", "f_axis_ema"):
            linear(f"{encoder}.{axis}.0", d_0, d_model)
            linear(f"{encoder}.{axis}.2", d_model, slot)
        linear(f"W_in.{axis}", slot, d_model)
        linear(f"W_out.{axis}", d_model, slot)
    for i in range(layers):
        prefix = f"predictor.layers.{i}."
        shapes[prefix + "self_attn.in_proj_weight"] = (3 * d_model, d_model)
        shapes[prefix + "self_attn.in_proj_bias"] = (3 * d_model,)
        linear(prefix + "self_attn.out_proj", d_model, d_model)
        linear(prefix + "linear1", d_model, 4 * d_model)
        linear(prefix + "linear2", 4 * d_model, d_model)
        for norm in ("norm1", "norm2"):
            for param in ("weight", "bias"):
                shapes[prefix + norm + "." + param] = (d_model,)

    linear("f_beat.0", d_0, beat)
    linear("f_beat.2", beat, beat)
    for part in ("ih", "hh"):
        shapes[f"dynamics.history.weight_{part}_l0"] = (3 * beat, beat)
        shapes[f"dynamics.history.bias_{part}_l0"] = (3 * beat,)
    linear("dynamics.control", beat, beat)
    linear("dynamics.router", beat, 6)
    linear("dynamics.atoms", beat, 6 * beat)
    linear("dynamics.causal.0", 2 * beat, beat)
    linear("dynamics.causal.2", beat, 2)
    return shapes
