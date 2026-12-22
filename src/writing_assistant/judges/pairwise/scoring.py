"""Domain-agnostic pairwise A/B verdict-token scoring with swap debiasing and disk caching.

Contract:
- Single verdict token `'A'` or `'B'` with `enable_thinking=False`
- Debiased logit: `delta_ab = 0.5 * ((lA_fwd - lB_fwd) - (lA_rev - lB_rev))`
- Calibrated probability: `P(A > B) = sigmoid(delta_ab / T)`
- Domain formatting is injected via `format_messages(pair, order) -> list[dict[str, str]]`.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx

from writing_assistant.episode.store import append_jsonl

Order = Literal["fwd", "rev"]
MessageFormatter = Callable[[dict[str, Any], Order], list[dict[str, str]]]

DEFAULT_OPENAI_BASE_URL = "http://minibox:8400/v1"
DEFAULT_OPENAI_MODEL = "qwen3-14b"
DEFAULT_BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"


def _sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def adapter_fingerprint(directory: Path | None) -> str:
    """Content hash of a PEFT LoRA adapter directory (or `'base'` when None)."""
    if directory is None:
        return "base"
    return _sha256_hex(
        "".join(
            _sha256_hex((directory / name).read_bytes())
            for name in ("adapter_config.json", "adapter_model.safetensors")
        )
    )


def _message_cache_key(pair_id: str, messages: list[dict[str, str]]) -> str:
    return _sha256_hex(json.dumps([pair_id, messages], sort_keys=True, ensure_ascii=False))


class LogprobCache:
    """Append-only JSONL cache keyed by `(model, pair_key, order)` with torn-tail recovery."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._store: dict[tuple[str, str, str], tuple[float, float]] = {}
        if self.path.exists():
            append_jsonl(self.path, ())  # Drop an interrupted tail before UTF-8 decoding.
            with self.path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                        key = (str(rec["model"]), str(rec["pair_id"]), str(rec["order"]))
                        self._store[key] = (float(rec["la"]), float(rec["lb"]))
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                        continue

    def get(self, model: str, pair_id: str, order: str) -> tuple[float, float] | None:
        return self._store.get((model, pair_id, order))

    def put(
        self,
        model: str,
        pair_id: str,
        order: str,
        la: float,
        lb: float,
        top_logprobs: Any = None,
    ) -> None:
        key = (model, pair_id, order)
        self._store[key] = (float(la), float(lb))
        rec: dict[str, Any] = {
            "model": model,
            "pair_id": pair_id,
            "order": order,
            "la": float(la),
            "lb": float(lb),
        }
        if top_logprobs is not None:
            rec["top_logprobs"] = top_logprobs
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def __len__(self) -> int:
        return len(self._store)


def resolve_ab_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Return exact single-token IDs for `'A'` and `'B'`."""
    ids_a = tokenizer.encode("A", add_special_tokens=False)
    ids_b = tokenizer.encode("B", add_special_tokens=False)
    if len(ids_a) != 1 or len(ids_b) != 1:
        raise ValueError(f"Expected single-token IDs for A/B, got A={ids_a}, B={ids_b}")
    return int(ids_a[0]), int(ids_b[0])


def extract_ab_logprobs(top_logprobs: list[dict] | dict[str, float]) -> tuple[float, float]:
    """Extract logprobs for verdict tokens `'A'` and `'B'` from OpenAI `top_logprobs`."""
    lp_a: float | None = None
    lp_b: float | None = None
    all_lps: list[float] = []

    if isinstance(top_logprobs, dict):
        items = list(top_logprobs.items())
    else:
        items = [(d.get("token", ""), float(d.get("logprob", -20.0))) for d in top_logprobs]

    for tok, lp in items:
        all_lps.append(lp)
        t = tok.strip()
        if t == "A" and (lp_a is None or lp > lp_a):
            lp_a = lp
        elif t == "B" and (lp_b is None or lp > lp_b):
            lp_b = lp

    floor = (min(all_lps) - 10.0) if all_lps else -20.0
    return (lp_a if lp_a is not None else floor, lp_b if lp_b is not None else floor)


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def swap_debiased_score(
    la_fwd: float,
    lb_fwd: float,
    la_rev: float,
    lb_rev: float,
    *,
    temperature: float = 1.0,
) -> dict[str, float]:
    """Cancel additive position bias in logit space and apply temperature scaling."""
    margin_fwd = la_fwd - lb_fwd
    margin_rev = la_rev - lb_rev
    delta_ab = 0.5 * (margin_fwd - margin_rev)
    pos_bias = 0.5 * (margin_fwd + margin_rev)
    t = max(float(temperature), 1e-4)
    return {
        "delta_ab": delta_ab,
        "pos_bias": pos_bias,
        "margin_fwd": margin_fwd,
        "margin_rev": margin_rev,
        "p_a": sigmoid(delta_ab / t),
    }


def encode_verdict_prompt(
    tokenizer: Any,
    pair: dict[str, Any],
    order: Order = "fwd",
    *,
    format_messages: MessageFormatter,
    max_seq_length: int | None = 4096,
) -> list[int]:
    """Format a pairwise prompt with `enable_thinking=False` and return prompt token IDs.

    The final token in the returned sequence is the last token of the assistant generation
    prompt, so the model's next-token distribution at position `-1` directly predicts `'A'`/`'B'`.
    Over-budget pairs have their text fields symmetrically trimmed so the closing prompt and
    assistant generation suffix are never truncated.
    """

    def _encode(cur_pair: dict[str, Any]) -> list[int]:
        msgs = format_messages(cur_pair, order)
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(tokenizer.encode(rendered, add_special_tokens=False))

    ids = _encode(pair)
    if max_seq_length is None:
        return ids
    budget = max_seq_length - 1
    if len(ids) <= budget:
        return ids

    # Symmetrically trim candidate text fields (then context) on a shallow copy.
    trimmed = dict(pair)
    text_keys = [k for k in ("chosen", "rejected", "text_a", "text_b") if isinstance(trimmed.get(k), str)]
    for _ in range(12):
        if len(ids) <= budget:
            return ids
        ratio = max(0.2, (budget / len(ids)) * 0.92)
        if text_keys and any(len(trimmed[k]) > 200 for k in text_keys):
            for k in text_keys:
                trimmed[k] = trimmed[k][: max(100, int(len(trimmed[k]) * ratio))]
        elif isinstance(trimmed.get("context"), str) and trimmed["context"]:
            trimmed["context"] = trimmed["context"][: max(0, int(len(trimmed["context"]) * ratio))]
        else:
            break
        ids = _encode(trimmed)

    # Hard fallback: preserve the final 64 tokens (closing question + assistant header).
    if len(ids) > budget:
        keep_tail = min(64, budget // 2)
        ids = ids[: budget - keep_tail] + ids[-keep_tail:]
    return ids


def forward_verdict_logits(
    model: Any,
    input_ids: Any,
    attention_mask: Any | None = None,
    verdict_pos: Any | None = None,
) -> Any:
    """Project `lm_head` ONLY at `verdict_pos` (shape `(B, vocab_size)` in float32)."""
    import torch

    bsz = input_ids.shape[0]
    device = input_ids.device
    if verdict_pos is None:
        verdict_pos = torch.full((bsz,), input_ids.shape[1] - 1, dtype=torch.long, device=device)
    else:
        verdict_pos = verdict_pos.to(device)
    batch_idx = torch.arange(bsz, device=device)

    kwargs: dict[str, Any] = {"input_ids": input_ids}
    if attention_mask is not None:
        kwargs["attention_mask"] = attention_mask

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(base, "model") and hasattr(base, "lm_head"):
        hidden = base.model(**kwargs, use_cache=False).last_hidden_state
        return base.lm_head(hidden[batch_idx, verdict_pos, :]).float()
    outputs = model(**kwargs)
    return outputs.logits[batch_idx, verdict_pos, :].float()


def _build_scored_record(
    pair: dict[str, Any],
    la_fwd: float,
    lb_fwd: float,
    la_rev: float,
    lb_rev: float,
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    debiased = swap_debiased_score(la_fwd, lb_fwd, la_rev, lb_rev, temperature=temperature)
    return {
        "pair_id": str(pair["pair_id"]),
        "bucket": str(pair.get("bucket", "unknown")),
        "subsource": str(pair.get("subsource", "unknown")),
        "kind": str(pair.get("kind", "default")),
        "group_id": pair.get("group_id"),
        "la_fwd": float(la_fwd),
        "lb_fwd": float(lb_fwd),
        "la_rev": float(la_rev),
        "lb_rev": float(lb_rev),
        **debiased,
    }


async def _call_openai_once(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    top_logprobs: int = 5,
    max_retries: int = 5,
) -> tuple[float, float, list[dict[str, Any]]]:
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            content_lp = (choice.get("logprobs") or {}).get("content") or []
            if not content_lp:
                raise ValueError(f"Missing logprobs.content in response: {data}")
            top_lps = content_lp[0].get("top_logprobs") or []
            la, lb = extract_ab_logprobs(top_lps)
            return la, lb, top_lps
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(2.0**attempt, 16.0))
    raise RuntimeError(f"OpenAI judge call failed after {max_retries} attempts: {last_err!r}") from last_err


async def score_pairs_openai_async(
    pairs: Sequence[dict[str, Any]],
    *,
    format_messages: MessageFormatter,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = DEFAULT_OPENAI_MODEL,
    concurrency: int = 4,
    cache: LogprobCache | None = None,
    api_key: str | None = None,
    top_logprobs: int = 5,
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Score pairs via OpenAI-compatible endpoint with swap debiasing and disk caching."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    model_tag = f"{url}:{model}:top{top_logprobs}"
    sem = asyncio.Semaphore(max(1, concurrency))
    results: dict[tuple[str, str], tuple[float, float]] = {}

    async def _score_one(client: httpx.AsyncClient, pair: dict[str, Any], order: Order) -> None:
        pair_id = str(pair["pair_id"])
        messages = format_messages(pair, order)
        cache_key = _message_cache_key(pair_id, messages) if cache is not None else ""
        if cache is not None:
            cached = cache.get(model_tag, cache_key, order)
            if cached is not None:
                results[(pair_id, order)] = cached
                return

        async with sem:
            la, lb, top_lps = await _call_openai_once(
                client,
                url,
                model,
                messages,
                top_logprobs=top_logprobs,
            )
        if cache is not None:
            cache.put(model_tag, cache_key, order, la, lb, top_logprobs=top_lps)
        results[(pair_id, order)] = (la, lb)

    timeout = httpx.Timeout(120.0, connect=15.0)
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        tasks = [_score_one(client, pair, order) for pair in pairs for order in ("fwd", "rev")]
        await asyncio.gather(*tasks)

    return [
        _build_scored_record(
            pair,
            *results[(str(pair["pair_id"]), "fwd")],
            *results[(str(pair["pair_id"]), "rev")],
            temperature=temperature,
        )
        for pair in pairs
    ]


def score_pairs_openai(
    pairs: Sequence[dict[str, Any]],
    *,
    format_messages: MessageFormatter,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = DEFAULT_OPENAI_MODEL,
    concurrency: int = 4,
    cache: LogprobCache | None = None,
    api_key: str | None = None,
    top_logprobs: int = 5,
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Synchronous wrapper around `score_pairs_openai_async`."""
    return asyncio.run(
        score_pairs_openai_async(
            pairs,
            format_messages=format_messages,
            base_url=base_url,
            model=model,
            concurrency=concurrency,
            cache=cache,
            api_key=api_key,
            top_logprobs=top_logprobs,
            temperature=temperature,
        )
    )


def score_pairs_with_loaded_model(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    *,
    format_messages: MessageFormatter,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    cache: LogprobCache | None = None,
    model_tag: str = "local",
    temperature: float = 1.0,
) -> list[dict[str, Any]]:
    """Score pairs with an already-loaded causal LM + tokenizer in one forward pass per order."""
    import torch
    import torch.nn.functional as F

    id_a, id_b = resolve_ab_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    results: dict[tuple[str, str], tuple[float, float]] = {}
    pending: list[tuple[str, Order, str, list[int]]] = []

    for pair in pairs:
        pid = str(pair["pair_id"])
        for order in ("fwd", "rev"):
            cache_key = _message_cache_key(pid, format_messages(pair, order)) if cache is not None else ""
            if cache is not None:
                cached = cache.get(model_tag, cache_key, order)
                if cached is not None:
                    results[(pid, order)] = cached
                    continue
            prompt_ids = encode_verdict_prompt(
                tokenizer,
                pair,
                order,
                format_messages=format_messages,
                max_seq_length=max_seq_length,
            )
            pending.append((pid, order, cache_key, prompt_ids))

    if pending:
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        pending.sort(key=lambda item: len(item[3]))
        try:
            with torch.no_grad():
                for start in range(0, len(pending), max(1, batch_size)):
                    chunk = pending[start : start + max(1, batch_size)]
                    max_len = max(len(item[3]) for item in chunk)
                    bsz = len(chunk)
                    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                    verdict_pos = torch.empty(bsz, dtype=torch.long, device=device)
                    for i, (_, _, _, seq) in enumerate(chunk):
                        n = len(seq)
                        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
                        attention_mask[i, :n] = 1
                        verdict_pos[i] = n - 1

                    verdict_logits = forward_verdict_logits(model, input_ids, attention_mask, verdict_pos)
                    log_probs = F.log_softmax(verdict_logits, dim=-1)
                    la_batch = log_probs[:, id_a].cpu().tolist()
                    lb_batch = log_probs[:, id_b].cpu().tolist()

                    for (pid, order, cache_key, _), la, lb in zip(chunk, la_batch, lb_batch):
                        results[(pid, order)] = (float(la), float(lb))
                        if cache is not None:
                            cache.put(model_tag, cache_key, order, float(la), float(lb))
        finally:
            if was_training:
                model.train()

    return [
        _build_scored_record(
            pair,
            *results[(str(pair["pair_id"]), "fwd")],
            *results[(str(pair["pair_id"]), "rev")],
            temperature=temperature,
        )
        for pair in pairs
    ]


class LocalJudgeScorer:
    """Loads a local causal LM (+ optional PEFT LoRA adapter) for batched pairwise scoring."""

    def __init__(
        self,
        *,
        format_messages: MessageFormatter,
        base_model: str = DEFAULT_BASE_MODEL,
        lora_path: Path | str | None = None,
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
    ) -> None:
        import unsloth  # noqa: F401
        from peft import PeftModel
        from unsloth import FastLanguageModel

        self.format_messages = format_messages
        self.base_model = base_model
        self.lora_path = str(lora_path) if lora_path else None
        self.max_seq_length = max_seq_length

        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=base_model,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
            dtype=None,
        )
        if self.lora_path:
            model = PeftModel.from_pretrained(model, self.lora_path)
        FastLanguageModel.for_inference(model)
        self.model = model
        self.tokenizer = tokenizer
        adapter = adapter_fingerprint(Path(self.lora_path) if self.lora_path else None)
        self.model_tag = f"local:{base_model}:{adapter}:{max_seq_length}:{load_in_4bit}"

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        format_messages: MessageFormatter | None = None,
        batch_size: int = 4,
        cache: LogprobCache | None = None,
        temperature: float = 1.0,
    ) -> list[dict[str, Any]]:
        return score_pairs_with_loaded_model(
            self.model,
            self.tokenizer,
            pairs,
            format_messages=format_messages or self.format_messages,
            max_seq_length=self.max_seq_length,
            batch_size=batch_size,
            cache=cache,
            model_tag=self.model_tag,
            temperature=temperature,
        )
