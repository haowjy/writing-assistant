"""E0: Recoverable sharded feature extractor for causal LMs on Helsinki Prosody Corpus.

Extracts per labeled word:
- Token surprisal (``-log p`` in nats): ``surprisal_sum`` and ``surprisal_mean``.
- Per-layer / per-head incoming attention summaries (optional, ``--extract-attention``):
  - ``vwa_strict_nosink``: mean_{i > j, i not sink} alpha_{ij} * ||W_O v_j||_2
  - ``vwa_incl_nosink``:   mean_{i >= j, i not sink} alpha_{ij} * ||W_O v_j||_2
  - ``raw_strict_nosink``: mean_{i > j, i not sink} alpha_{ij}
  - ``raw_strict_allsink``: mean_{i > j} alpha_{ij}
- Frozen last-subword hidden states across selected layers (float16).

``torch`` and ``transformers`` are lazy-imported so CPU-only environments can import
and unit-test the alignment and attention math without the ``train`` extra.

CLI:
    python -m writing_assistant.evals.prosody.e0_extract \
        --model Qwen/Qwen3-0.6B \
        --helsinki-split /path/to/test.txt \
        --out-dir /path/to/shards \
        [--dedup-against /path/to/train_360.txt /path/to/train_100.txt] \
        [--extract-attention] [--hidden-layers auto] [--shard-size 256]
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from writing_assistant.evals.prosody.helsinki import (
    HelsinkiToken,
    HelsinkiUtterance,
    deduplicate_test_utterances,
    load_helsinki_split,
    reconstruct_utterance_text,
)

ATTENTION_KEYS = (
    "vwa_strict_nosink",
    "vwa_incl_nosink",
    "raw_strict_nosink",
    "raw_strict_allsink",
)


def parse_hidden_layers(spec: str, num_hidden_layers: int) -> list[int]:
    """Resolve ``--hidden-layers`` spec into sorted unique layer indices in ``[0, L]``."""
    spec = spec.strip().lower()
    if spec == "all":
        return list(range(num_hidden_layers + 1))
    if spec == "auto":
        if num_hidden_layers <= 28:
            return list(range(num_hidden_layers + 1))
        grid = np.linspace(0, num_hidden_layers, 10, dtype=int).tolist()
        return sorted(set(grid))
    layers = sorted({int(part.strip()) for part in spec.split(",") if part.strip()})
    if not layers:
        raise ValueError(f"empty hidden-layers spec: {spec!r}")
    for idx in layers:
        if idx < 0 or idx > num_hidden_layers:
            raise ValueError(f"hidden layer {idx} out of range [0, {num_hidden_layers}]")
    return layers


def align_words_to_subwords(
    token_char_spans: Sequence[tuple[int, int]],
    labeled_word_indices: Sequence[int],
    offset_mapping: Sequence[tuple[int, int]],
) -> list[list[int]]:
    """Map each labeled Helsinki word to its overlapping subword token indices.

    Special tokens (``start == end``) are ignored. Every labeled word must overlap
    at least one subword token; raises ``ValueError`` otherwise.
    """
    valid_subwords = [
        (sub_idx, int(s), int(e))
        for sub_idx, (s, e) in enumerate(offset_mapping)
        if e > s
    ]

    word_subwords: list[list[int]] = []
    for tok_idx in labeled_word_indices:
        w_start, w_end = token_char_spans[tok_idx]
        matched = [
            sub_idx
            for sub_idx, s, e in valid_subwords
            if e > w_start and s < w_end
        ]
        if not matched:
            raise ValueError(
                f"labeled token index {tok_idx} span {(w_start, w_end)} matched no subwords"
            )
        word_subwords.append(matched)
    return word_subwords


def identify_sink_positions(
    token_char_spans: Sequence[tuple[int, int]],
    tokens: Sequence[HelsinkiToken],
    offset_mapping: Sequence[tuple[int, int]],
) -> np.ndarray:
    """Return boolean mask ``[seq_len]`` marking BOS/position-0 and punctuation sinks.

    Position 0 is always marked as a sink (attention sink even without explicit BOS).
    Any special token (``start == end``) or subword token that does not overlap any
    alphanumeric (non-punctuation) Helsinki token is also marked as a sink.
    """
    seq_len = len(offset_mapping)
    sink = np.zeros(seq_len, dtype=bool)
    if seq_len == 0:
        return sink

    sink[0] = True
    word_spans = [
        token_char_spans[i]
        for i, tok in enumerate(tokens)
        if not tok.is_punct
    ]

    for sub_idx, (s, e) in enumerate(offset_mapping):
        if sub_idx == 0:
            continue
        if e <= s:
            sink[sub_idx] = True
            continue
        overlaps_word = any(e > ws and s < we for ws, we in word_spans)
        if not overlaps_word:
            sink[sub_idx] = True
    return sink


def aggregate_subwords_surprisal(
    token_surprisals: np.ndarray,
    word_subwords: Sequence[Sequence[int]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate per-token surprisals (``[T]``, with ``token_surprisals[0] == NaN``) to words.

    Returns ``(surprisal_sum, surprisal_mean, is_first_token)`` each of shape ``[N_words]``.
    """
    n_words = len(word_subwords)
    s_sum = np.full(n_words, np.nan, dtype=np.float32)
    s_mean = np.full(n_words, np.nan, dtype=np.float32)
    is_first = np.zeros(n_words, dtype=bool)

    for w_idx, subs in enumerate(word_subwords):
        if subs[0] == 0:
            is_first[w_idx] = True
        non_bos = [t for t in subs if t > 0 and np.isfinite(token_surprisals[t])]
        if non_bos:
            vals = token_surprisals[non_bos]
            s_sum[w_idx] = float(np.sum(vals))
            s_mean[w_idx] = float(np.mean(vals))
    return s_sum, s_mean, is_first


def compute_vwa_norm_numpy(
    attn_weights: np.ndarray,
    v_proj_out: np.ndarray,
    o_proj_weight: np.ndarray,
    num_heads: int,
    num_kv_heads: int,
    sink_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact incoming attention & value-weighted norm summaries in pure NumPy.

    Args:
        attn_weights: ``[H_q, T, T]`` non-negative attention weights ``alpha[h, query_i, key_j]``.
        v_proj_out: ``[T, H_kv * head_dim]`` output of ``self_attn.v_proj``.
        o_proj_weight: ``[hidden_size, H_q * head_dim]`` weight matrix of ``self_attn.o_proj``.
        num_heads: Number of query heads ``H_q``.
        num_kv_heads: Number of key/value heads ``H_kv`` (supports GQA).
        sink_mask: Boolean ``[T]`` where True marks BOS/position-0 and punctuation sinks.

    Returns:
        Dict with keys ``vwa_strict_nosink``, ``vwa_incl_nosink``, ``raw_strict_nosink``,
        ``raw_strict_allsink``, each of shape ``[H_q, T]`` (float32, ``NaN`` where no
        valid query exists, e.g. final token for strictly-later queries).
    """
    if num_heads % num_kv_heads != 0:
        raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")

    attn = np.asarray(attn_weights, dtype=np.float64)
    v = np.asarray(v_proj_out, dtype=np.float64)
    o_w = np.asarray(o_proj_weight, dtype=np.float64)
    sink = np.asarray(sink_mask, dtype=bool)

    seq_len = attn.shape[-1]
    n_rep = num_heads // num_kv_heads
    head_dim = v.shape[-1] // num_kv_heads
    hidden_size = o_w.shape[0]

    # Expand GQA KV heads to match query heads (matches HF repeat_kv).
    v_heads = v.reshape(seq_len, num_kv_heads, head_dim)
    v_rep = np.repeat(v_heads, n_rep, axis=1)  # [T, H_q, head_dim]
    o_heads = o_w.reshape(hidden_size, num_heads, head_dim)

    # ||W_O^(h) v_j^(h_kv)||_2 for every (h, j): shape [H_q, T].
    wo_v = np.einsum("thd,ohd->hto", v_rep, o_heads)
    wo_v_norm = np.linalg.norm(wo_v, axis=-1)  # [H_q, T]

    # Masks indexed by [query_i, key_j].
    tril_strict = np.tril(np.ones((seq_len, seq_len), dtype=bool), k=-1)  # i > j
    tril_incl = np.tril(np.ones((seq_len, seq_len), dtype=bool), k=0)     # i >= j
    non_sink_q = (~sink)[:, None]

    masks = {
        "strict_nosink": tril_strict & non_sink_q,
        "incl_nosink": tril_incl & non_sink_q,
        "strict_allsink": tril_strict,
    }

    def _mean_over_queries(mask: np.ndarray) -> np.ndarray:
        denom = mask.sum(axis=0).astype(np.float64)  # [T]
        num = (attn * mask[None, :, :]).sum(axis=1)  # [H_q, T]
        out = np.full((num_heads, seq_len), np.nan, dtype=np.float64)
        valid = denom > 0
        out[:, valid] = num[:, valid] / denom[None, valid]
        return out

    raw_strict_nosink = _mean_over_queries(masks["strict_nosink"])
    raw_incl_nosink = _mean_over_queries(masks["incl_nosink"])
    raw_strict_allsink = _mean_over_queries(masks["strict_allsink"])

    return {
        "vwa_strict_nosink": (raw_strict_nosink * wo_v_norm).astype(np.float32),
        "vwa_incl_nosink": (raw_incl_nosink * wo_v_norm).astype(np.float32),
        "raw_strict_nosink": raw_strict_nosink.astype(np.float32),
        "raw_strict_allsink": raw_strict_allsink.astype(np.float32),
    }


def aggregate_token_matrix_to_words(
    token_values: np.ndarray,
    word_subwords: Sequence[Sequence[int]],
) -> np.ndarray:
    """Average per-subword array ``[..., T]`` across each word's subwords -> ``[N_words, ...]``."""
    leading_shape = token_values.shape[:-1]
    n_words = len(word_subwords)
    out = np.full((n_words, *leading_shape), np.nan, dtype=np.float32)
    for w_idx, subs in enumerate(word_subwords):
        sub_slice = token_values[..., subs]
        valid_count = np.sum(np.isfinite(sub_slice), axis=-1)
        summed = np.nansum(sub_slice, axis=-1)
        out[w_idx] = np.where(valid_count > 0, summed / np.maximum(valid_count, 1), np.nan)
    return out


def _compute_layer_incoming_attention_torch(
    attn_weights: Any,
    v_proj_out: Any,
    o_proj_weight: Any,
    num_heads: int,
    num_kv_heads: int,
    sink_mask_t: Any,
) -> dict[str, np.ndarray]:
    """PyTorch equivalent of ``compute_vwa_norm_numpy`` for GPU/CPU model extraction."""
    import torch

    with torch.no_grad():
        attn = attn_weights.float()  # [H_q, T, T]
        v = v_proj_out.float()       # [T, H_kv * head_dim]
        o_w = o_proj_weight.float()  # [hidden_size, H_q * head_dim]

        seq_len = attn.shape[-1]
        n_rep = num_heads // num_kv_heads
        head_dim = v.shape[-1] // num_kv_heads
        hidden_size = o_w.shape[0]

        v_heads = v.view(seq_len, num_kv_heads, head_dim)
        v_rep = v_heads.repeat_interleave(n_rep, dim=1)  # [T, H_q, head_dim]
        o_heads = o_w.view(hidden_size, num_heads, head_dim)

        wo_v = torch.einsum("thd,ohd->hto", v_rep, o_heads)
        wo_v_norm = torch.linalg.vector_norm(wo_v, dim=-1)  # [H_q, T]

        device = attn.device
        ones = torch.ones((seq_len, seq_len), dtype=torch.bool, device=device)
        tril_strict = torch.tril(ones, diagonal=-1)
        tril_incl = torch.tril(ones, diagonal=0)
        non_sink_q = (~sink_mask_t).unsqueeze(1)

        def _mean_over_queries(mask: Any) -> Any:
            denom = mask.sum(dim=0).float()  # [T]
            num = (attn * mask.unsqueeze(0)).sum(dim=1)  # [H_q, T]
            valid = denom > 0
            out = torch.full((num_heads, seq_len), float("nan"), dtype=torch.float32, device=device)
            out[:, valid] = num[:, valid] / denom[valid].unsqueeze(0)
            return out

        raw_strict_nosink = _mean_over_queries(tril_strict & non_sink_q)
        raw_incl_nosink = _mean_over_queries(tril_incl & non_sink_q)
        raw_strict_allsink = _mean_over_queries(tril_strict)

        return {
            "vwa_strict_nosink": (raw_strict_nosink * wo_v_norm).cpu().numpy(),
            "vwa_incl_nosink": (raw_incl_nosink * wo_v_norm).cpu().numpy(),
            "raw_strict_nosink": raw_strict_nosink.cpu().numpy(),
            "raw_strict_allsink": raw_strict_allsink.cpu().numpy(),
        }


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_write_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        np.savez(f, **arrays)
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    os.replace(tmp, path)


def _get_transformer_layers(model: Any) -> Sequence[Any]:
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError(f"unsupported model architecture for v_proj hooks: {type(model).__name__}")


def extract_shards(
    *,
    model_name: str,
    utterances: Sequence[HelsinkiUtterance],
    out_dir: str | Path,
    split_path: str = "",
    extract_attention: bool = False,
    hidden_layers_spec: str = "auto",
    shard_size: int = 256,
    device: str = "auto",
) -> dict[str, Any]:
    """Run recoverable sharded extraction over ``utterances`` and save to ``out_dir``."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    manifest_path = out_path / "manifest.json"

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device
    dtype = torch.bfloat16 if resolved_device.startswith("cuda") else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    load_kwargs: dict[str, Any] = {"dtype": dtype}
    if extract_attention:
        load_kwargs["attn_implementation"] = "eager"

    model = AutoModelForCausalLM.from_pretrained(model_name, **load_kwargs)
    model.to(resolved_device)
    model.eval()

    cfg = model.config
    num_layers = int(cfg.num_hidden_layers)
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    hidden_size = int(cfg.hidden_size)
    selected_layers = parse_hidden_layers(hidden_layers_spec, num_layers)

    n_utts = len(utterances)
    n_shards = (n_utts + shard_size - 1) // shard_size if n_utts > 0 else 0

    completed: set[int] = set()
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text(encoding="utf-8"))
        if prev.get("model_name") == model_name and prev.get("n_utterances") == n_utts:
            for sidx in prev.get("completed_shards", []):
                npz_p = out_path / f"shard_{sidx:04d}.npz"
                meta_p = out_path / f"shard_{sidx:04d}.meta.jsonl"
                if npz_p.is_file() and meta_p.is_file():
                    completed.add(int(sidx))

    manifest: dict[str, Any] = {
        "model_name": model_name,
        "split_path": split_path,
        "n_utterances": n_utts,
        "n_shards": n_shards,
        "shard_size": shard_size,
        "extract_attention": extract_attention,
        "hidden_layers": selected_layers,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "hidden_size": hidden_size,
        "device": resolved_device,
        "completed_shards": sorted(completed),
    }
    _atomic_write_json(manifest_path, manifest)

    # Register v_proj hooks only when extracting attention.
    v_cache: dict[int, Any] = {}
    hooks: list[Any] = []
    layers = _get_transformer_layers(model) if extract_attention else []
    if extract_attention:
        for layer_idx, layer in enumerate(layers):
            def _make_hook(idx: int):
                def _hook(_module: Any, _inp: Any, out: Any) -> None:
                    v_cache[idx] = out[0].detach()
                return _hook
            hooks.append(layer.self_attn.v_proj.register_forward_hook(_make_hook(layer_idx)))

    try:
        for shard_idx in range(n_shards):
            if shard_idx in completed:
                continue
            start = shard_idx * shard_size
            end = min(start + shard_size, n_utts)
            shard_utts = utterances[start:end]

            meta_rows: list[dict[str, Any]] = []
            surp_sum_parts: list[np.ndarray] = []
            surp_mean_parts: list[np.ndarray] = []
            hidden_parts: list[np.ndarray] = []
            attn_parts: dict[str, list[np.ndarray]] = {k: [] for k in ATTENTION_KEYS}

            for utt in shard_utts:
                if not utt.labeled_word_indices:
                    continue
                text, token_spans = reconstruct_utterance_text(utt)
                enc = tokenizer(
                    text,
                    return_offsets_mapping=True,
                    return_tensors="pt",
                    add_special_tokens=True,
                )
                offset_mapping = [
                    (int(s), int(e)) for s, e in enc["offset_mapping"][0].tolist()
                ]
                word_subwords = align_words_to_subwords(
                    token_spans, utt.labeled_word_indices, offset_mapping
                )
                sink_mask = identify_sink_positions(token_spans, utt.tokens, offset_mapping)

                input_ids = enc["input_ids"].to(resolved_device)
                attention_mask = enc["attention_mask"].to(resolved_device)
                v_cache.clear()

                with torch.no_grad():
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        output_attentions=extract_attention,
                        use_cache=False,
                    )

                # Surprisal: -log p(x_t | x_<t) for t >= 1.
                logits = outputs.logits[0].float()  # [T, V]
                seq_len = int(input_ids.shape[1])
                tok_surp = np.full(seq_len, np.nan, dtype=np.float32)
                if seq_len > 1:
                    log_probs = torch.log_softmax(logits[:-1], dim=-1)
                    target_ids = input_ids[0, 1:]
                    gathered = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
                    tok_surp[1:] = (-gathered).cpu().numpy()

                w_sum, w_mean, is_first = aggregate_subwords_surprisal(tok_surp, word_subwords)
                surp_sum_parts.append(w_sum)
                surp_mean_parts.append(w_mean)

                # Hidden states at last subword of each labeled word: [N_w, n_sel_layers, D].
                last_subs = [subs[-1] for subs in word_subwords]
                utt_hidden = np.stack(
                    [
                        outputs.hidden_states[layer_idx][0, last_subs, :]
                        .to(torch.float16)
                        .cpu()
                        .numpy()
                        for layer_idx in selected_layers
                    ],
                    axis=1,
                )
                hidden_parts.append(utt_hidden)

                if extract_attention:
                    sink_mask_t = torch.as_tensor(sink_mask, dtype=torch.bool, device=resolved_device)
                    per_key_layers: dict[str, list[np.ndarray]] = {k: [] for k in ATTENTION_KEYS}
                    for layer_idx in range(num_layers):
                        attn_l = outputs.attentions[layer_idx][0]  # [H_q, T, T]
                        v_out = v_cache[layer_idx]                 # [T, H_kv * head_dim]
                        o_w = layers[layer_idx].self_attn.o_proj.weight
                        layer_res = _compute_layer_incoming_attention_torch(
                            attn_l, v_out, o_w, num_heads, num_kv_heads, sink_mask_t
                        )
                        for k in ATTENTION_KEYS:
                            per_key_layers[k].append(layer_res[k])
                    for k in ATTENTION_KEYS:
                        stacked = np.stack(per_key_layers[k], axis=0)  # [L, H_q, T]
                        word_arr = aggregate_token_matrix_to_words(stacked, word_subwords)
                        attn_parts[k].append(word_arr.astype(np.float16))

                for w_idx, (tok_idx, subs) in enumerate(
                    zip(utt.labeled_word_indices, word_subwords, strict=True)
                ):
                    tok = utt.tokens[tok_idx]
                    assert tok.prom_disc is not None and tok.prom_cont is not None
                    meta_rows.append(
                        {
                            "file_id": utt.file_id,
                            "speaker_id": utt.speaker_id,
                            "word_idx": w_idx,
                            "word": tok.text,
                            "prom_disc": tok.prom_disc,
                            "prom_cont": tok.prom_cont,
                            "n_subwords": len(subs),
                            "is_first_token": bool(is_first[w_idx]),
                        }
                    )

            arrays: dict[str, np.ndarray] = {
                "surprisal_sum": np.concatenate(surp_sum_parts, axis=0)
                if surp_sum_parts
                else np.empty((0,), dtype=np.float32),
                "surprisal_mean": np.concatenate(surp_mean_parts, axis=0)
                if surp_mean_parts
                else np.empty((0,), dtype=np.float32),
                "hidden_states": np.concatenate(hidden_parts, axis=0)
                if hidden_parts
                else np.empty((0, len(selected_layers), hidden_size), dtype=np.float16),
            }
            if extract_attention:
                for k in ATTENTION_KEYS:
                    arrays[k] = (
                        np.concatenate(attn_parts[k], axis=0)
                        if attn_parts[k]
                        else np.empty((0, num_layers, num_heads), dtype=np.float16)
                    )

            _atomic_write_npz(out_path / f"shard_{shard_idx:04d}.npz", arrays)
            _atomic_write_jsonl(out_path / f"shard_{shard_idx:04d}.meta.jsonl", meta_rows)
            completed.add(shard_idx)
            manifest["completed_shards"] = sorted(completed)
            _atomic_write_json(manifest_path, manifest)
    finally:
        for h in hooks:
            h.remove()

    return manifest


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="E0: Extract surprisal, VWA attention, and hidden states")
    parser.add_argument("--model", required=True, help="HuggingFace model name or local path")
    parser.add_argument("--helsinki-split", required=True, help="Path to Helsinki .txt split")
    parser.add_argument("--out-dir", required=True, help="Output directory for shards and manifest.json")
    parser.add_argument(
        "--dedup-against",
        nargs="*",
        default=[],
        help="Optional Helsinki train .txt split(s) to deduplicate utterance texts against",
    )
    parser.add_argument("--extract-attention", action="store_true", help="Extract VWA and raw incoming attention")
    parser.add_argument("--hidden-layers", default="auto", help="Layer indices: 'auto', 'all', or comma-separated ints")
    parser.add_argument("--shard-size", type=int, default=256, help="Utterances per shard (default: 256)")
    parser.add_argument("--device", default="auto", help="Device: 'auto', 'cpu', or 'cuda'")
    parser.add_argument("--max-utterances", type=int, default=None, help="Optional cap for smoke runs")
    args = parser.parse_args(argv)

    utts = load_helsinki_split(args.helsinki_split)
    if args.dedup_against:
        train_utts: list[HelsinkiUtterance] = []
        for p in args.dedup_against:
            train_utts.extend(load_helsinki_split(p))
        utts, dropped = deduplicate_test_utterances(utts, train_utts)
        print(f"Deduplicated against {len(args.dedup_against)} split(s): kept {len(utts)}, dropped {len(dropped)}")

    if args.max_utterances is not None:
        utts = utts[: args.max_utterances]

    manifest = extract_shards(
        model_name=args.model,
        utterances=utts,
        out_dir=args.out_dir,
        split_path=args.helsinki_split,
        extract_attention=args.extract_attention,
        hidden_layers_spec=args.hidden_layers,
        shard_size=args.shard_size,
        device=args.device,
    )
    print(
        f"Extraction complete: {manifest['n_utterances']} utts in {manifest['n_shards']} shards -> {args.out_dir}"
    )


if __name__ == "__main__":
    main()
