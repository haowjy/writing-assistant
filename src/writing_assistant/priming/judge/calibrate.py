"""Calibration, evaluation, non-saturation, and GGUF/PyTorch parity suite for the pairwise judge.

Supports two backends:
- `openai`: async OpenAI-compatible `/v1/chat/completions` (e.g. `http://minibox:8400/v1`)
  with per-(model, pair_id, order) append-only JSONL disk cache for full resumability.
- `local`: local 4-bit Qwen3-14B (+ optional PEFT LoRA) on RTX 3090, extracting exact
  verdict-token logprobs in one batched forward pass per order.
"""

from __future__ import annotations

from writing_assistant.episode.store import append_jsonl
from writing_assistant.priming.contract import sha256

import asyncio
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from writing_assistant.priming.judge.prompts import (
    PairKind,
    extract_ab_logprobs,
    format_pairwise_messages,
    sigmoid,
    swap_debiased_score,
)

DEFAULT_OPENAI_BASE_URL = "http://minibox:8400/v1"
DEFAULT_OPENAI_MODEL = "qwen3-14b"
DEFAULT_BASE_MODEL = "unsloth/Qwen3-14B-unsloth-bnb-4bit"


# ---------------------------------------------------------------------------
# I/O and resumable disk cache
# ---------------------------------------------------------------------------


def load_pairs_jsonl(path: Path | str, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load pairwise JSONL records, optionally capped to the first `limit` rows."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def write_jsonl(path: Path | str, rows: Sequence[dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def adapter_fingerprint(directory: Path | None) -> str:
    if directory is None:
        return "base"
    return sha256("".join(
        sha256((directory / name).read_bytes())
        for name in ("adapter_config.json", "adapter_model.safetensors")
    ))


def _pair_cache_key(pair: dict[str, Any]) -> str:
    # Pair IDs are ordinal within a build, not stable across datasets.
    return sha256(json.dumps([pair["pair_id"], pair["chosen"], pair["rejected"],
                              pair.get("context"), pair.get("kind")]))


class LogprobCache:
    """Append-only JSONL cache keyed by `(model, pair_id, order)`."""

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
                        # Ignore a partial trailing line from an interrupted write.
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


# ---------------------------------------------------------------------------
# Tokenization helpers shared with train_judge.py
# ---------------------------------------------------------------------------


def resolve_ab_token_ids(tokenizer: Any) -> tuple[int, int]:
    """Return exact single-token IDs for `'A'` and `'B'`."""
    ids_a = tokenizer.encode("A", add_special_tokens=False)
    ids_b = tokenizer.encode("B", add_special_tokens=False)
    if len(ids_a) != 1 or len(ids_b) != 1:
        raise ValueError(f"Expected single-token IDs for A/B, got A={ids_a}, B={ids_b}")
    return int(ids_a[0]), int(ids_b[0])


def encode_verdict_prompt(
    tokenizer: Any,
    text_a: str,
    text_b: str,
    *,
    context: str = "",
    kind: PairKind = "prose",
    max_seq_length: int = 4096,
) -> list[int]:
    """Format a pairwise prompt with `enable_thinking=False` and return prompt token IDs.

    The final token in the returned sequence is the last token of the assistant generation
    prompt (`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`), so the model's next-token
    distribution at position `-1` directly predicts `'A'` or `'B'`.

    If the prompt exceeds `max_seq_length - 1`, `text_a` and `text_b` are symmetrically trimmed
    from the end so the prompt wrapper and assistant generation suffix are never truncated.
    """
    budget = max_seq_length - 1

    def _encode(a: str, b: str, ctx: str) -> list[int]:
        msgs = format_pairwise_messages(a, b, context=ctx, kind=kind)
        rendered = tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return list(tokenizer.encode(rendered, add_special_tokens=False))

    ids = _encode(text_a, text_b, context)
    if len(ids) <= budget:
        return ids

    # Symmetrically trim text_a and text_b (and context if still over) to preserve suffix.
    a_cur, b_cur, ctx_cur = text_a, text_b, context
    for _ in range(12):
        if len(ids) <= budget:
            return ids
        ratio = max(0.2, (budget / len(ids)) * 0.92)
        if len(a_cur) > 200 or len(b_cur) > 200:
            a_cur = a_cur[: max(100, int(len(a_cur) * ratio))]
            b_cur = b_cur[: max(100, int(len(b_cur) * ratio))]
        elif ctx_cur:
            ctx_cur = ctx_cur[: max(0, int(len(ctx_cur) * ratio))]
        else:
            break
        ids = _encode(a_cur, b_cur, ctx_cur)

    # Hard fallback: preserve the final 64 tokens (closing question + assistant header).
    if len(ids) > budget:
        keep_tail = min(64, budget // 2)
        ids = ids[: budget - keep_tail] + ids[-keep_tail:]
    return ids


# ---------------------------------------------------------------------------
# Scoring backends
# ---------------------------------------------------------------------------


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
        "kind": str(pair.get("kind", "prose")),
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
                await asyncio.sleep(min(2.0 ** attempt, 16.0))
    raise RuntimeError(f"OpenAI judge call failed after {max_retries} attempts: {last_err!r}") from last_err


async def score_pairs_openai_async(
    pairs: Sequence[dict[str, Any]],
    *,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = DEFAULT_OPENAI_MODEL,
    concurrency: int = 4,
    cache: LogprobCache | None = None,
    api_key: str | None = None,
    top_logprobs: int = 5,
) -> list[dict[str, Any]]:
    """Score pairs via OpenAI-compatible endpoint with swap debiasing and disk caching."""
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    model_tag = f"{url}:{model}:top{top_logprobs}"
    sem = asyncio.Semaphore(max(1, concurrency))
    results: dict[tuple[str, str], tuple[float, float]] = {}

    async def _score_one(
        client: httpx.AsyncClient,
        pair: dict[str, Any],
        order: str,
    ) -> None:
        pair_id = str(pair["pair_id"])
        if cache is not None:
            cached = cache.get(model_tag, _pair_cache_key(pair), order)
            if cached is not None:
                results[(pair_id, order)] = cached
                return

        if order == "fwd":
            text_a, text_b = pair["chosen"], pair["rejected"]
        else:
            text_a, text_b = pair["rejected"], pair["chosen"]

        kind: PairKind = "plot" if pair.get("kind") == "plot" else "prose"
        messages = format_pairwise_messages(
            text_a,
            text_b,
            context=str(pair.get("context") or ""),
            kind=kind,
        )
        async with sem:
            la, lb, top_lps = await _call_openai_once(
                client,
                url,
                model,
                messages,
                top_logprobs=top_logprobs,
            )
        if cache is not None:
            cache.put(model_tag, _pair_cache_key(pair), order, la, lb, top_logprobs=top_lps)
        results[(pair_id, order)] = (la, lb)

    timeout = httpx.Timeout(120.0, connect=15.0)
    async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
        tasks = [
            _score_one(client, pair, order)
            for pair in pairs
            for order in ("fwd", "rev")
        ]
        await asyncio.gather(*tasks)

    scored: list[dict[str, Any]] = []
    for pair in pairs:
        pid = str(pair["pair_id"])
        la_fwd, lb_fwd = results[(pid, "fwd")]
        la_rev, lb_rev = results[(pid, "rev")]
        scored.append(_build_scored_record(pair, la_fwd, lb_fwd, la_rev, lb_rev))
    return scored


def score_pairs_openai(
    pairs: Sequence[dict[str, Any]],
    *,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    model: str = DEFAULT_OPENAI_MODEL,
    concurrency: int = 4,
    cache: LogprobCache | None = None,
    api_key: str | None = None,
    top_logprobs: int = 5,
) -> list[dict[str, Any]]:
    """Synchronous wrapper around `score_pairs_openai_async`."""
    return asyncio.run(
        score_pairs_openai_async(
            pairs,
            base_url=base_url,
            model=model,
            concurrency=concurrency,
            cache=cache,
            api_key=api_key,
            top_logprobs=top_logprobs,
        )
    )


def score_pairs_with_loaded_model(
    model: Any,
    tokenizer: Any,
    pairs: Sequence[dict[str, Any]],
    *,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    cache: LogprobCache | None = None,
    model_tag: str = "local",
) -> list[dict[str, Any]]:
    """Score pairs with an already-loaded causal LM + tokenizer in one forward pass per order."""
    import torch
    import torch.nn.functional as F

    id_a, id_b = resolve_ab_token_ids(tokenizer)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0

    results: dict[tuple[str, str], tuple[float, float]] = {}
    pending: list[tuple[str, str, list[int]]] = []
    cache_keys = {str(p["pair_id"]): _pair_cache_key(p) for p in pairs} if cache is not None else {}

    for pair in pairs:
        pid = str(pair["pair_id"])
        kind: PairKind = "plot" if pair.get("kind") == "plot" else "prose"
        ctx = str(pair.get("context") or "")
        for order in ("fwd", "rev"):
            if cache is not None:
                cached = cache.get(model_tag, cache_keys[pid], order)
                if cached is not None:
                    results[(pid, order)] = cached
                    continue
            text_a, text_b = (
                (pair["chosen"], pair["rejected"])
                if order == "fwd"
                else (pair["rejected"], pair["chosen"])
            )
            prompt_ids = encode_verdict_prompt(
                tokenizer,
                text_a,
                text_b,
                context=ctx,
                kind=kind,
                max_seq_length=max_seq_length,
            )
            pending.append((pid, order, prompt_ids))

    if pending:
        was_training = model.training
        model.eval()
        device = next(model.parameters()).device
        # Sort by length to minimize padding waste during batched forward passes.
        pending.sort(key=lambda item: len(item[2]))
        try:
            with torch.no_grad():
                for start in range(0, len(pending), max(1, batch_size)):
                    chunk = pending[start : start + max(1, batch_size)]
                    max_len = max(len(item[2]) for item in chunk)
                    bsz = len(chunk)
                    input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
                    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
                    verdict_pos = torch.empty(bsz, dtype=torch.long, device=device)
                    for i, (_, _, seq) in enumerate(chunk):
                        n = len(seq)
                        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long, device=device)
                        attention_mask[i, :n] = 1
                        verdict_pos[i] = n - 1

                    batch_idx = torch.arange(bsz, device=device)
                    base = model.get_base_model() if hasattr(model, "get_base_model") else model
                    if hasattr(base, "model") and hasattr(base, "lm_head"):
                        hidden = base.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        ).last_hidden_state
                        last_hidden = hidden[batch_idx, verdict_pos, :]
                        verdict_logits = base.lm_head(last_hidden).float()
                    else:
                        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                        verdict_logits = outputs.logits[batch_idx, verdict_pos, :].float()
                    log_probs = F.log_softmax(verdict_logits, dim=-1)
                    la_batch = log_probs[:, id_a].cpu().tolist()
                    lb_batch = log_probs[:, id_b].cpu().tolist()

                    for (pid, order, _), la, lb in zip(chunk, la_batch, lb_batch):
                        results[(pid, order)] = (float(la), float(lb))
                        if cache is not None:
                            cache.put(model_tag, cache_keys[pid], order, float(la), float(lb))
        finally:
            if was_training:
                model.train()

    scored: list[dict[str, Any]] = []
    for pair in pairs:
        pid = str(pair["pair_id"])
        la_fwd, lb_fwd = results[(pid, "fwd")]
        la_rev, lb_rev = results[(pid, "rev")]
        scored.append(_build_scored_record(pair, la_fwd, lb_fwd, la_rev, lb_rev))
    return scored


class LocalJudgeScorer:
    """Loads 4-bit Qwen3-14B (+ optional PEFT LoRA adapter) for fast local scoring."""

    def __init__(
        self,
        *,
        base_model: str = DEFAULT_BASE_MODEL,
        lora_path: Path | str | None = None,
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
    ) -> None:
        # Unsloth must be imported before transformers/peft.
        import unsloth  # noqa: F401
        from peft import PeftModel
        from unsloth import FastLanguageModel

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
        batch_size: int = 4,
        cache: LogprobCache | None = None,
    ) -> list[dict[str, Any]]:
        return score_pairs_with_loaded_model(
            self.model,
            self.tokenizer,
            pairs,
            max_seq_length=self.max_seq_length,
            batch_size=batch_size,
            cache=cache,
            model_tag=self.model_tag,
        )


# ---------------------------------------------------------------------------
# Metrics, temperature scaling, non-saturation, and parity
# ---------------------------------------------------------------------------


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def compute_roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float | None:
    """Exact rank-based ROC-AUC (Mann-Whitney U with average ranks for ties)."""
    n = len(scores)
    if n == 0 or n != len(labels):
        return None
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return None

    order = sorted(range(n), key=lambda i: scores[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        s_val = scores[order[i]]
        while j + 1 < n and scores[order[j + 1]] == s_val:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(ranks[idx] for idx, y in enumerate(labels) if y == 1)
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_ece(probs: Sequence[float], labels: Sequence[int], *, n_bins: int = 10) -> float:
    """Expected Calibration Error across `n_bins` equal-width bins in `[0, 1]`."""
    n = len(probs)
    if n == 0:
        return 0.0
    bin_sums_p = [0.0] * n_bins
    bin_sums_y = [0.0] * n_bins
    bin_counts = [0] * n_bins
    for p, y in zip(probs, labels):
        idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bin_sums_p[idx] += p
        bin_sums_y[idx] += float(y)
        bin_counts[idx] += 1
    ece = 0.0
    for c, sp, sy in zip(bin_counts, bin_sums_p, bin_sums_y):
        if c > 0:
            ece += (c / n) * abs((sy / c) - (sp / c))
    return ece


def fit_temperature(
    deltas: Sequence[float],
    *,
    t_min: float = 0.1,
    t_max: float = 20.0,
) -> float:
    """Fit scalar temperature `T > 0` minimizing NLL of `sigmoid(delta_ab / T)` on val pairs.

    Optimizes the strictly convex objective `L(beta) = mean(softplus(-beta * delta_i))`
    over `beta = 1 / T in [1/t_max, 1/t_min]` via log-grid search + damped Newton-Raphson.
    """
    if not deltas:
        return 1.0
    arr = np.asarray(deltas, dtype=np.float64)
    beta_lo = 1.0 / max(t_max, 1e-4)
    beta_hi = 1.0 / max(t_min, 1e-4)

    def _loss(beta: float) -> float:
        x = -beta * arr
        # Numerically stable softplus(x) = log(1 + exp(x))
        return float(np.mean(np.logaddexp(0.0, x)))

    grid = np.geomspace(beta_lo, beta_hi, 200)
    losses = [_loss(float(b)) for b in grid]
    beta = float(grid[int(np.argmin(losses))])

    for _ in range(50):
        z = np.clip(beta * arr, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # dL/dbeta = mean(-delta * (1 - p)), d2L/dbeta2 = mean(delta^2 * p * (1 - p))
        grad = float(np.mean(-arr * (1.0 - p)))
        hess = float(np.mean((arr * arr) * p * (1.0 - p)))
        if hess < 1e-12:
            break
        step = grad / hess
        cand = min(beta_hi, max(beta_lo, beta - step))
        # Backtrack if needed.
        cur_loss = _loss(beta)
        alpha = 1.0
        while _loss(cand) > cur_loss + 1e-12 and alpha > 1e-4:
            alpha *= 0.5
            cand = min(beta_hi, max(beta_lo, beta - alpha * step))
        if abs(cand - beta) < 1e-10:
            beta = cand
            break
        beta = cand

    return float(1.0 / beta)


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {k: 0.0 for k in ("p10", "p25", "p50", "p75", "p90")}
    arr = np.asarray(values, dtype=np.float64)
    qs = np.percentile(arr, [10, 25, 50, 75, 90])
    return {
        "p10": float(qs[0]),
        "p25": float(qs[1]),
        "p50": float(qs[2]),
        "p75": float(qs[3]),
        "p90": float(qs[4]),
    }


def apply_temperature(scored_pairs: Sequence[dict[str, Any]], temperature: float) -> list[dict[str, Any]]:
    t = max(float(temperature), 1e-4)
    out: list[dict[str, Any]] = []
    for row in scored_pairs:
        r = dict(row)
        r["p_a"] = sigmoid(float(r["delta_ab"]) / t)
        r["temperature"] = t
        out.append(r)
    return out


def compute_pair_metrics(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute accuracy, ROC-AUC, Brier, NLL, ECE, position bias, flip rate, and quantiles."""
    n = len(scored_pairs)
    if n == 0:
        return {"n": 0}

    t = max(float(temperature), 1e-4)
    deltas = [float(r["delta_ab"]) for r in scored_pairs]
    pos_biases = [float(r["pos_bias"]) for r in scored_pairs]
    margins_fwd = [float(r["margin_fwd"]) for r in scored_pairs]
    margins_rev = [float(r["margin_rev"]) for r in scored_pairs]
    probs = [sigmoid(d / t) for d in deltas]

    acc = sum(1 for d in deltas if d > 0.0) / n
    brier = sum((1.0 - p) ** 2 for p in probs) / n
    nll = sum(_softplus(-d / t) for d in deltas) / n

    # Symmetric expansion for well-defined pairwise ROC-AUC and ECE.
    sym_scores = deltas + [-d for d in deltas]
    sym_labels = [1] * n + [0] * n
    auc_debiased = compute_roc_auc(sym_scores, sym_labels)

    raw_scores = margins_fwd + margins_rev
    raw_labels = [1] * n + [0] * n
    auc_raw = compute_roc_auc(raw_scores, raw_labels)

    sym_probs = probs + [1.0 - p for p in probs]
    ece = compute_ece(sym_probs, sym_labels, n_bins=10)

    # Forward picks chosen iff margin_fwd > 0; reverse picks chosen iff margin_rev < 0.
    # They disagree (flip) iff both have the same sign (or tie at 0).
    flips = sum(1 for mf, mr in zip(margins_fwd, margins_rev) if (mf >= 0.0) == (mr >= 0.0))
    flip_rate = flips / n

    sat = sum(1 for p in probs if p > 0.95 or p < 0.05) / n

    return {
        "n": n,
        "temperature": t,
        "acc": acc,
        "auc": auc_debiased,
        "auc_raw": auc_raw,
        "brier": brier,
        "nll": nll,
        "ece": ece,
        "pos_bias_mean": float(np.mean(pos_biases)),
        "pos_bias_abs_mean": float(np.mean(np.abs(pos_biases))),
        "flip_rate": flip_rate,
        "frac_saturated": sat,
        "p_quantiles": _quantiles(probs),
    }


def summarize_split(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Compute overall, per-bucket, and per-subsource metrics for a labeled split."""
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_subsource: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_pairs:
        by_bucket[str(r.get("bucket", "unknown"))].append(r)
        by_subsource[str(r.get("subsource", "unknown"))].append(r)

    return {
        "overall": compute_pair_metrics(scored_pairs, temperature=temperature),
        "by_bucket": {
            k: compute_pair_metrics(v, temperature=temperature)
            for k, v in sorted(by_bucket.items())
        },
        "by_subsource": {
            k: compute_pair_metrics(v, temperature=temperature)
            for k, v in sorted(by_subsource.items())
        },
    }


def _rollout_group_stats(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float,
) -> dict[str, Any]:
    n = len(scored_pairs)
    if n == 0:
        return {"n": 0}
    t = max(float(temperature), 1e-4)
    deltas = [float(r["delta_ab"]) for r in scored_pairs]
    pos_biases = [float(r["pos_bias"]) for r in scored_pairs]
    margins_fwd = [float(r["margin_fwd"]) for r in scored_pairs]
    margins_rev = [float(r["margin_rev"]) for r in scored_pairs]
    probs = [sigmoid(d / t) for d in deltas]

    flips = sum(1 for mf, mr in zip(margins_fwd, margins_rev) if (mf >= 0.0) == (mr >= 0.0))
    sat = sum(1 for p in probs if p > 0.95 or p < 0.05) / n
    return {
        "n": n,
        "temperature": t,
        "mean_p": float(np.mean(probs)),
        "std_p": float(np.std(probs)),
        "mean_abs_delta": float(np.mean(np.abs(deltas))),
        "frac_saturated": sat,
        "quantiles": _quantiles(probs),
        "pos_bias_mean": float(np.mean(pos_biases)),
        "pos_bias_abs_mean": float(np.mean(np.abs(pos_biases))),
        "flip_rate": flips / n,
    }


def compute_rollout_stats(
    scored_pairs: Sequence[dict[str, Any]],
    *,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Non-saturation check on `base_rollout_pairs.jsonl`, overall and per subsource."""
    by_subsource: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in scored_pairs:
        by_subsource[str(r.get("subsource", "unknown"))].append(r)
    return {
        "overall": _rollout_group_stats(scored_pairs, temperature=temperature),
        "by_subsource": {
            k: _rollout_group_stats(v, temperature=temperature)
            for k, v in sorted(by_subsource.items())
        },
    }


def compute_parity(
    local_scores: Sequence[dict[str, Any]],
    openai_scores: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Compare `delta_ab` between local PyTorch PEFT and minibox GGUF LoRA."""
    local_map = {str(r["pair_id"]): float(r["delta_ab"]) for r in local_scores}
    openai_map = {str(r["pair_id"]): float(r["delta_ab"]) for r in openai_scores}
    common_ids = [pid for pid in local_map if pid in openai_map]
    if not common_ids:
        return {"n": 0, "pearson_r": None, "mae": None, "max_abs_diff": None, "sign_agreement": None}

    x = np.asarray([local_map[pid] for pid in common_ids], dtype=np.float64)
    y = np.asarray([openai_map[pid] for pid in common_ids], dtype=np.float64)
    diffs = np.abs(x - y)

    if len(common_ids) >= 2 and float(np.std(x)) > 1e-12 and float(np.std(y)) > 1e-12:
        pearson_r: float | None = float(np.corrcoef(x, y)[0, 1])
    else:
        pearson_r = None

    sign_agree = sum(1 for a, b in zip(x, y) if (a > 0.0) == (b > 0.0)) / len(common_ids)
    return {
        "n": len(common_ids),
        "pearson_r": pearson_r,
        "mae": float(np.mean(diffs)),
        "max_abs_diff": float(np.max(diffs)),
        "sign_agreement": sign_agree,
        "pairs": [
            {
                "pair_id": pid,
                "delta_local": float(local_map[pid]),
                "delta_openai": float(openai_map[pid]),
                "abs_diff": float(abs(local_map[pid] - openai_map[pid])),
            }
            for pid in common_ids
        ],
    }


# ---------------------------------------------------------------------------
# Human-readable report rendering
# ---------------------------------------------------------------------------


def _fmt(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "n/a"
    return f"{val:.{digits}f}"


def _metrics_table(rows: dict[str, dict[str, Any]], label_col: str) -> list[str]:
    lines = [
        f"| {label_col} | N | Acc | AUC | Brier | NLL | ECE | PosBias | |PosBias| | Flip | Sat% |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, m in rows.items():
        if not m or m.get("n", 0) == 0:
            continue
        lines.append(
            f"| {name} | {m['n']} | {_fmt(m['acc'])} | {_fmt(m['auc'])} | "
            f"{_fmt(m['brier'])} | {_fmt(m['nll'])} | {_fmt(m['ece'])} | "
            f"{_fmt(m['pos_bias_mean'], 3)} | {_fmt(m['pos_bias_abs_mean'], 3)} | "
            f"{_fmt(m['flip_rate'])} | {m['frac_saturated'] * 100:.1f}% |"
        )
    return lines


def render_calibration_readme(report: dict[str, Any]) -> str:
    """Render calibration JSON report into a human-readable Markdown summary."""
    lines: list[str] = ["# Pairwise Judge Calibration Report", ""]
    meta = report.get("meta", {})
    lines.append(f"- **Backend:** `{meta.get('backend', 'unknown')}`")
    lines.append(f"- **Model:** `{meta.get('model', 'unknown')}`")
    if meta.get("lora_path"):
        lines.append(f"- **LoRA:** `{meta['lora_path']}`")
    lines.append(f"- **Fitted temperature T:** `{_fmt(report.get('temperature'), 4)}`")
    lines.append("")

    if "val_uncalibrated" in report:
        lines.append("## Validation Split (Temperature Fit)")
        lines.append("")
        val_rows = {
            "val (T=1.0)": report["val_uncalibrated"]["overall"],
            f"val (T={_fmt(report.get('temperature'), 3)})": report["val_calibrated"]["overall"],
        }
        lines.extend(_metrics_table(val_rows, "Split"))
        lines.append("")

    if "calib_calibrated" in report:
        lines.append("## Held-Out Calibration Split")
        lines.append("")
        calib_rows = {
            "calib (T=1.0)": report["calib_uncalibrated"]["overall"],
            f"calib (T={_fmt(report.get('temperature'), 3)})": report["calib_calibrated"]["overall"],
        }
        lines.extend(_metrics_table(calib_rows, "Split"))
        q = report["calib_calibrated"]["overall"].get("p_quantiles", {})
        if q:
            lines.append("")
            lines.append(
                f"Calibrated `P(A > B)` quantiles: "
                f"p10={_fmt(q['p10'], 3)}, p25={_fmt(q['p25'], 3)}, p50={_fmt(q['p50'], 3)}, "
                f"p75={_fmt(q['p75'], 3)}, p90={_fmt(q['p90'], 3)}"
            )
        lines.append("")
        lines.append("### Calib by Bucket")
        lines.append("")
        lines.extend(_metrics_table(report["calib_calibrated"]["by_bucket"], "Bucket"))
        lines.append("")
        lines.append("### Calib by Subsource")
        lines.append("")
        lines.extend(_metrics_table(report["calib_calibrated"]["by_subsource"], "Subsource"))
        lines.append("")

    if "base_rollout" in report:
        lines.append("## Base-Rollout Non-Saturation Check")
        lines.append("")
        lines.append("| Subsource | N | Mean P | Std P | Mean |delta| | p10 | p25 | p50 | p75 | p90 | Sat% | Flip |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        groups = {"overall": report["base_rollout"]["overall"], **report["base_rollout"]["by_subsource"]}
        for name, g in groups.items():
            if not g or g.get("n", 0) == 0:
                continue
            q = g["quantiles"]
            lines.append(
                f"| {name} | {g['n']} | {_fmt(g['mean_p'], 3)} | {_fmt(g['std_p'], 3)} | "
                f"{_fmt(g['mean_abs_delta'], 3)} | {_fmt(q['p10'], 3)} | {_fmt(q['p25'], 3)} | "
                f"{_fmt(q['p50'], 3)} | {_fmt(q['p75'], 3)} | {_fmt(q['p90'], 3)} | "
                f"{g['frac_saturated'] * 100:.1f}% | {_fmt(g['flip_rate'], 3)} |"
            )
        lines.append("")

    if "parity" in report:
        p = report["parity"]
        lines.append("## GGUF vs PyTorch Parity Check")
        lines.append("")
        lines.append(f"- **Pairs compared:** {p.get('n', 0)}")
        lines.append(f"- **Pearson r:** `{_fmt(p.get('pearson_r'), 4)}`")
        lines.append(f"- **MAE (`delta_ab`):** `{_fmt(p.get('mae'), 4)}`")
        lines.append(f"- **Max |diff|:** `{_fmt(p.get('max_abs_diff'), 4)}`")
        lines.append(f"- **Sign agreement:** `{_fmt(p.get('sign_agreement'), 4)}`")
        lines.append("")

    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# End-to-end calibration runner
# ---------------------------------------------------------------------------


def run_calibration(
    *,
    backend: str,
    output_dir: Path | str,
    val_path: Path | str | None = None,
    calib_path: Path | str | None = None,
    base_rollout_path: Path | str | None = None,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    api_key: str | None = None,
    concurrency: int = 4,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_path: Path | str | None = None,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    fixed_temperature: float | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full calibration suite across val, calib, and base_rollout splits."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cache = LogprobCache(out / f"{backend}_logprob_cache.jsonl")

    local_scorer: LocalJudgeScorer | None = None
    if backend == "local":
        local_scorer = LocalJudgeScorer(
            base_model=base_model,
            lora_path=lora_path,
            max_seq_length=max_seq_length,
        )
    elif backend != "openai":
        raise ValueError(f"Unsupported backend: {backend!r} (expected 'openai' or 'local')")

    def _score(pairs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if backend == "openai":
            return score_pairs_openai(
                pairs,
                base_url=base_url,
                model=openai_model,
                concurrency=concurrency,
                cache=cache,
                api_key=api_key,
            )
        assert local_scorer is not None
        return local_scorer.score_pairs(pairs, batch_size=batch_size, cache=cache)

    report: dict[str, Any] = {
        "meta": {
            "backend": backend,
            "model": openai_model if backend == "openai" else base_model,
            "lora_path": str(lora_path) if lora_path else None,
            "base_url": base_url if backend == "openai" else None,
        },
        "temperature": 1.0,
    }

    temperature = float(fixed_temperature) if fixed_temperature is not None else 1.0

    if val_path is not None and Path(val_path).exists():
        val_pairs = load_pairs_jsonl(val_path, limit=limit)
        val_scored = _score(val_pairs)
        if fixed_temperature is None:
            temperature = fit_temperature([r["delta_ab"] for r in val_scored])
        report["temperature"] = temperature
        report["val_uncalibrated"] = summarize_split(val_scored, temperature=1.0)
        report["val_calibrated"] = summarize_split(val_scored, temperature=temperature)
        write_jsonl(out / "scores" / "val_scores.jsonl", apply_temperature(val_scored, temperature))

    if calib_path is not None and Path(calib_path).exists():
        calib_pairs = load_pairs_jsonl(calib_path, limit=limit)
        calib_scored = _score(calib_pairs)
        report["calib_uncalibrated"] = summarize_split(calib_scored, temperature=1.0)
        report["calib_calibrated"] = summarize_split(calib_scored, temperature=temperature)
        write_jsonl(out / "scores" / "calib_scores.jsonl", apply_temperature(calib_scored, temperature))

    if base_rollout_path is not None and Path(base_rollout_path).exists():
        rollout_pairs = load_pairs_jsonl(base_rollout_path, limit=limit)
        rollout_scored = _score(rollout_pairs)
        report["base_rollout"] = compute_rollout_stats(rollout_scored, temperature=temperature)
        write_jsonl(
            out / "scores" / "base_rollout_scores.jsonl",
            apply_temperature(rollout_scored, temperature),
        )

    (out / "calibration.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(render_calibration_readme(report), encoding="utf-8")
    return report


def run_parity_check(
    *,
    pairs_path: Path | str,
    output_dir: Path | str,
    base_model: str = DEFAULT_BASE_MODEL,
    lora_path: Path | str | None = None,
    base_url: str = DEFAULT_OPENAI_BASE_URL,
    openai_model: str = DEFAULT_OPENAI_MODEL,
    api_key: str | None = None,
    n_pairs: int = 20,
    max_seq_length: int = 4096,
    batch_size: int = 4,
    concurrency: int = 4,
) -> dict[str, Any]:
    """Compare `delta_ab` on `n_pairs` between local PyTorch PEFT and minibox GGUF LoRA."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs_jsonl(pairs_path, limit=n_pairs)

    local_cache = LogprobCache(out / "parity_local_cache.jsonl")
    openai_cache = LogprobCache(out / "parity_openai_cache.jsonl")

    scorer = LocalJudgeScorer(
        base_model=base_model,
        lora_path=lora_path,
        max_seq_length=max_seq_length,
    )
    local_scores = scorer.score_pairs(pairs, batch_size=batch_size, cache=local_cache)
    openai_scores = score_pairs_openai(
        pairs,
        base_url=base_url,
        model=openai_model,
        concurrency=concurrency,
        cache=openai_cache,
        api_key=api_key,
    )

    parity = compute_parity(local_scores, openai_scores)
    report = {
        "meta": {
            "backend": "parity",
            "model": f"{base_model} vs {openai_model}",
            "lora_path": str(lora_path) if lora_path else None,
            "base_url": base_url,
        },
        "temperature": 1.0,
        "parity": parity,
    }
    (out / "parity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out / "README.md").write_text(render_calibration_readme(report), encoding="utf-8")
    return report
