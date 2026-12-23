"""Model-agnostic judge adapters, verdict observability, and checkpoint-keyed caching.

Supports three explicit capabilities:
- `pairwise_token`: single-token A/B logprob judges (OpenAI/minibox, local PyTorch, batch/Fireworks, offline replay)
- `pairwise_cot`: chain-of-thought pairwise judges (both orders, parsed verdict, invalid tracking, calibrated veto)
- `unary_veto`: single-passage or per-side binary veto/grounding judges
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import httpx

from writing_assistant.judges.fiction_prompts import format_fiction_messages
from writing_assistant.judges.pairwise.calibration import load_pairs_jsonl
from writing_assistant.judges.pairwise.scoring import (
    DEFAULT_BASE_MODEL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    LocalJudgeScorer,
    MessageFormatter,
    Order,
    encode_verdict_prompt,
    extract_ab_logprobs,
    sigmoid,
    swap_debiased_score,
)

Capability = Literal["pairwise_token", "pairwise_cot", "unary_veto"]
VerdictStatus = Literal["both_observed", "one_censored", "neither_observed", "over_budget"]

_METADATA_FIELDS: tuple[str, ...] = (
    "bucket",
    "subsource",
    "kind",
    "group_id",
    "seed_id",
    "probe_name",
    "family",
    "pair_type",
    "origin",
    "writer_model",
    "has_context",
    "length_a",
    "length_b",
    "char_length_a",
    "char_length_b",
    "length_ratio",
    "is_diagnostic_family",
)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_messages(messages: Sequence[dict[str, Any]]) -> str:
    """Deterministic SHA-256 hash of rendered chat messages."""
    return _sha256_hex(json.dumps(list(messages), sort_keys=True, ensure_ascii=False))


def hash_inference_config(config: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of inference configuration parameters."""
    return _sha256_hex(json.dumps(config, sort_keys=True, ensure_ascii=False))


def rendered_messages_chars(messages: Sequence[dict[str, Any]]) -> int:
    """Total character length across all message contents."""
    return sum(len(str(m.get("content") or "")) for m in messages)


def check_prompt_budget(
    pair: dict[str, Any],
    format_messages: MessageFormatter,
    max_prompt_chars: int | None,
) -> tuple[bool, int]:
    """Check whether both `fwd` and `rev` rendered prompts fit within `max_prompt_chars`."""
    len_fwd = rendered_messages_chars(format_messages(pair, "fwd"))
    len_rev = rendered_messages_chars(format_messages(pair, "rev"))
    peak = max(len_fwd, len_rev)
    if max_prompt_chars is None:
        return True, peak
    return peak <= max_prompt_chars, peak


def inspect_ab_top_logprobs(
    top_logprobs: list[dict[str, Any]] | dict[str, float] | None,
) -> tuple[float, float, VerdictStatus]:
    """Extract `(la, lb)` and explicit `verdict_status` from OpenAI `top_logprobs`.

    Distinguishes real ties (`both_observed`) from missing verdict tokens such as
    `{"<think>": 0.0}` (`neither_observed`), which `extract_ab_logprobs` alone floors
    to identical values.
    """
    if not top_logprobs:
        return -20.0, -20.0, "neither_observed"

    if isinstance(top_logprobs, dict):
        items = list(top_logprobs.items())
    else:
        items = [(str(d.get("token", "")), float(d.get("logprob", -20.0))) for d in top_logprobs]

    seen_a = False
    seen_b = False
    for tok, _ in items:
        t = str(tok).strip()
        if t == "A":
            seen_a = True
        elif t == "B":
            seen_b = True

    la, lb = extract_ab_logprobs(top_logprobs)
    if seen_a and seen_b:
        status: VerdictStatus = "both_observed"
    elif seen_a or seen_b:
        status = "one_censored"
    else:
        status = "neither_observed"
    return la, lb, status


def combine_verdict_statuses(status_fwd: VerdictStatus, status_rev: VerdictStatus) -> tuple[VerdictStatus, bool]:
    """Combine forward and reverse verdict statuses into a pair status and validity flag."""
    if status_fwd == "over_budget" or status_rev == "over_budget":
        return "over_budget", False
    if status_fwd == "neither_observed" or status_rev == "neither_observed":
        return "neither_observed", False
    if status_fwd == "one_censored" or status_rev == "one_censored":
        return "one_censored", True
    return "both_observed", True


def _extract_pair_metadata(pair: dict[str, Any]) -> dict[str, Any]:
    meta: dict[str, Any] = {}
    for field in _METADATA_FIELDS:
        if field in pair and pair[field] is not None:
            meta[field] = pair[field]
    if "bucket" not in meta:
        meta["bucket"] = "unknown"
    if "subsource" not in meta:
        meta["subsource"] = "unknown"
    if "kind" not in meta:
        meta["kind"] = "prose"
    # Derive word lengths if not already tagged.
    if "length_a" not in meta:
        text_a = pair.get("chosen", pair.get("text_a"))
        if isinstance(text_a, str):
            meta["length_a"] = len(text_a.split())
    if "length_b" not in meta:
        text_b = pair.get("rejected", pair.get("text_b"))
        if isinstance(text_b, str):
            meta["length_b"] = len(text_b.split())
    return meta


def build_normalized_token_record(
    pair: dict[str, Any],
    *,
    checkpoint_id: str,
    la_fwd: float | None,
    lb_fwd: float | None,
    la_rev: float | None,
    lb_rev: float | None,
    status_fwd: VerdictStatus,
    status_rev: VerdictStatus,
    temperature: float = 1.0,
    top_logprobs_fwd: Any = None,
    top_logprobs_rev: Any = None,
    prompt_chars: int | None = None,
) -> dict[str, Any]:
    """Build a normalized pairwise_token scored record with explicit validity and observability."""
    combined_status, valid = combine_verdict_statuses(status_fwd, status_rev)
    record: dict[str, Any] = {
        "pair_id": str(pair["pair_id"]),
        "checkpoint_id": checkpoint_id,
        "capability": "pairwise_token",
        **_extract_pair_metadata(pair),
        "verdict_status": combined_status,
        "verdict_status_fwd": status_fwd,
        "verdict_status_rev": status_rev,
        "valid": valid,
        "la_fwd": float(la_fwd) if la_fwd is not None else None,
        "lb_fwd": float(lb_fwd) if lb_fwd is not None else None,
        "la_rev": float(la_rev) if la_rev is not None else None,
        "lb_rev": float(lb_rev) if lb_rev is not None else None,
    }
    if prompt_chars is not None:
        record["prompt_chars"] = prompt_chars
    if top_logprobs_fwd is not None:
        record["top_logprobs_fwd"] = top_logprobs_fwd
    if top_logprobs_rev is not None:
        record["top_logprobs_rev"] = top_logprobs_rev

    if valid and la_fwd is not None and lb_fwd is not None and la_rev is not None and lb_rev is not None:
        debiased = swap_debiased_score(la_fwd, lb_fwd, la_rev, lb_rev, temperature=temperature)
        record.update(debiased)
    else:
        record.update(
            {
                "delta_ab": None,
                "pos_bias": None,
                "margin_fwd": None,
                "margin_rev": None,
                "p_a": None,
            }
        )
    return record


class AuditCache:
    """Append-only JSONL cache keyed by `(checkpoint_id, rendered_prompt_hash, order, inference_config_hash)`.

    Tolerates torn/corrupted trailing lines on load so killed runs resume cleanly.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._store: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        with self.path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    key = (
                        str(rec["checkpoint_id"]),
                        str(rec["rendered_prompt_hash"]),
                        str(rec["order"]),
                        str(rec["inference_config_hash"]),
                    )
                    payload = rec.get("payload")
                    if isinstance(payload, dict):
                        self._store[key] = payload
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    continue

    def get(
        self,
        checkpoint_id: str,
        rendered_prompt_hash: str,
        order: str,
        inference_config_hash: str,
    ) -> dict[str, Any] | None:
        return self._store.get((checkpoint_id, rendered_prompt_hash, order, inference_config_hash))

    def put(
        self,
        checkpoint_id: str,
        rendered_prompt_hash: str,
        order: str,
        inference_config_hash: str,
        payload: dict[str, Any],
    ) -> None:
        key = (checkpoint_id, rendered_prompt_hash, order, inference_config_hash)
        self._store[key] = payload
        rec = {
            "checkpoint_id": checkpoint_id,
            "rendered_prompt_hash": rendered_prompt_hash,
            "order": order,
            "inference_config_hash": inference_config_hash,
            "payload": payload,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()

    def __len__(self) -> int:
        return len(self._store)


async def _call_openai_top_logprobs(
    client: httpx.AsyncClient,
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    top_logprobs: int = 5,
    max_retries: int = 5,
    extra_body: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": 1,
        "temperature": 0.0,
        "logprobs": True,
        "top_logprobs": top_logprobs,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if extra_body:
        payload.update(extra_body)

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
                return []
            return list(content_lp[0].get("top_logprobs") or [])
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(2.0**attempt, 16.0))
    raise RuntimeError(f"OpenAI judge call failed after {max_retries} attempts: {last_err!r}") from last_err


class PairwiseOpenAIAdapter:
    """OpenAI-compatible single-token pairwise judge adapter with verdict observability."""

    capability: Capability = "pairwise_token"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        model: str = DEFAULT_OPENAI_MODEL,
        format_messages: MessageFormatter = format_fiction_messages,
        api_key: str | None = None,
        top_logprobs: int = 5,
        concurrency: int = 4,
        temperature: float = 1.0,
        max_prompt_chars: int | None = None,
        extra_body: dict[str, Any] | None = None,
        call_fn: Callable[[list[dict[str, str]]], list[dict[str, Any]] | dict[str, float]] | None = None,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.format_messages = format_messages
        self.api_key = api_key
        self.top_logprobs = top_logprobs
        self.concurrency = max(1, concurrency)
        self.temperature = temperature
        self.max_prompt_chars = max_prompt_chars
        self.extra_body = dict(extra_body) if extra_body else None
        self.call_fn = call_fn
        self.inference_config = {
            "adapter": "pairwise_openai",
            "model": model,
            "top_logprobs": top_logprobs,
            "max_tokens": 1,
            "temperature": 0.0,
            "enable_thinking": False,
            "extra_body": self.extra_body,
        }
        self.inference_config_hash = hash_inference_config(self.inference_config)

    async def score_pairs_async(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        temp = self.temperature if temperature is None else temperature
        url = f"{self.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        sem = asyncio.Semaphore(self.concurrency)
        order_results: dict[tuple[str, str], tuple[float, float, VerdictStatus, Any]] = {}
        budget_info: dict[str, tuple[bool, int]] = {}

        eligible_pairs: list[dict[str, Any]] = []
        for pair in pairs:
            pid = str(pair["pair_id"])
            fits, peak_chars = check_prompt_budget(pair, self.format_messages, self.max_prompt_chars)
            budget_info[pid] = (fits, peak_chars)
            if fits:
                eligible_pairs.append(pair)

        async def _score_one(client: httpx.AsyncClient | None, pair: dict[str, Any], order: Order) -> None:
            pid = str(pair["pair_id"])
            messages = self.format_messages(pair, order)
            prompt_hash = hash_messages(messages)
            if cache is not None:
                cached = cache.get(self.checkpoint_id, prompt_hash, order, self.inference_config_hash)
                if cached is not None:
                    order_results[(pid, order)] = (
                        float(cached["la"]),
                        float(cached["lb"]),
                        cached["verdict_status"],
                        cached.get("top_logprobs"),
                    )
                    return

            if self.call_fn is not None:
                top_lps = self.call_fn(messages)
            else:
                assert client is not None
                async with sem:
                    top_lps = await _call_openai_top_logprobs(
                        client,
                        url,
                        self.model,
                        messages,
                        top_logprobs=self.top_logprobs,
                        extra_body=self.extra_body,
                    )

            la, lb, status = inspect_ab_top_logprobs(top_lps)
            if cache is not None:
                cache.put(
                    self.checkpoint_id,
                    prompt_hash,
                    order,
                    self.inference_config_hash,
                    {"la": la, "lb": lb, "verdict_status": status, "top_logprobs": top_lps},
                )
            order_results[(pid, order)] = (la, lb, status, top_lps)

        if eligible_pairs:
            if self.call_fn is not None:
                for pair in eligible_pairs:
                    for order in ("fwd", "rev"):
                        await _score_one(None, pair, order)
            else:
                timeout = httpx.Timeout(120.0, connect=15.0)
                async with httpx.AsyncClient(headers=headers, timeout=timeout) as client:
                    tasks = [_score_one(client, pair, order) for pair in eligible_pairs for order in ("fwd", "rev")]
                    await asyncio.gather(*tasks)

        scored: list[dict[str, Any]] = []
        for pair in pairs:
            pid = str(pair["pair_id"])
            fits, peak_chars = budget_info[pid]
            if not fits:
                scored.append(
                    build_normalized_token_record(
                        pair,
                        checkpoint_id=self.checkpoint_id,
                        la_fwd=None,
                        lb_fwd=None,
                        la_rev=None,
                        lb_rev=None,
                        status_fwd="over_budget",
                        status_rev="over_budget",
                        temperature=temp,
                        prompt_chars=peak_chars,
                    )
                )
                continue
            la_fwd, lb_fwd, st_fwd, tlp_fwd = order_results[(pid, "fwd")]
            la_rev, lb_rev, st_rev, tlp_rev = order_results[(pid, "rev")]
            scored.append(
                build_normalized_token_record(
                    pair,
                    checkpoint_id=self.checkpoint_id,
                    la_fwd=la_fwd,
                    lb_fwd=lb_fwd,
                    la_rev=la_rev,
                    lb_rev=lb_rev,
                    status_fwd=st_fwd,
                    status_rev=st_rev,
                    temperature=temp,
                    top_logprobs_fwd=tlp_fwd,
                    top_logprobs_rev=tlp_rev,
                    prompt_chars=peak_chars,
                )
            )
        return scored

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        return asyncio.run(self.score_pairs_async(pairs, cache=cache, temperature=temperature))


class PairwiseBatchAdapter:
    """Adapter wrapping any injected batch/Fireworks forward callable `(pairs, format_messages) -> list[dict]`."""

    capability: Capability = "pairwise_token"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        forward_fn: Callable[[Sequence[dict[str, Any]], MessageFormatter], list[dict[str, Any]]],
        format_messages: MessageFormatter = format_fiction_messages,
        temperature: float = 1.0,
        max_prompt_chars: int | None = None,
        inference_config: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.forward_fn = forward_fn
        self.format_messages = format_messages
        self.temperature = temperature
        self.max_prompt_chars = max_prompt_chars
        self.inference_config = inference_config or {"adapter": "pairwise_batch"}
        self.inference_config_hash = hash_inference_config(self.inference_config)

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        temp = self.temperature if temperature is None else temperature
        pending: list[dict[str, Any]] = []
        cached_records: dict[str, dict[str, Any]] = {}
        budget_info: dict[str, tuple[bool, int]] = {}
        prompt_hashes: dict[str, tuple[str, str]] = {}

        for pair in pairs:
            pid = str(pair["pair_id"])
            fits, peak_chars = check_prompt_budget(pair, self.format_messages, self.max_prompt_chars)
            budget_info[pid] = (fits, peak_chars)
            if not fits:
                continue
            h_fwd = hash_messages(self.format_messages(pair, "fwd"))
            h_rev = hash_messages(self.format_messages(pair, "rev"))
            prompt_hashes[pid] = (h_fwd, h_rev)
            if cache is not None:
                c_fwd = cache.get(self.checkpoint_id, h_fwd, "fwd", self.inference_config_hash)
                c_rev = cache.get(self.checkpoint_id, h_rev, "rev", self.inference_config_hash)
                if c_fwd is not None and c_rev is not None:
                    cached_records[pid] = build_normalized_token_record(
                        pair,
                        checkpoint_id=self.checkpoint_id,
                        la_fwd=c_fwd.get("la"),
                        lb_fwd=c_fwd.get("lb"),
                        la_rev=c_rev.get("la"),
                        lb_rev=c_rev.get("lb"),
                        status_fwd=c_fwd.get("verdict_status", "both_observed"),
                        status_rev=c_rev.get("verdict_status", "both_observed"),
                        temperature=temp,
                        prompt_chars=peak_chars,
                    )
                    continue
            pending.append(pair)

        raw_by_id: dict[str, dict[str, Any]] = {}
        if pending:
            raw_outputs = self.forward_fn(pending, self.format_messages)
            if len(raw_outputs) != len(pending):
                raise ValueError(
                    f"forward_fn returned {len(raw_outputs)} rows for {len(pending)} pending pairs"
                )
            for pair, raw in zip(pending, raw_outputs):
                pid = str(raw.get("pair_id", pair["pair_id"]))
                raw_by_id[pid] = raw

        scored: list[dict[str, Any]] = []
        for pair in pairs:
            pid = str(pair["pair_id"])
            fits, peak_chars = budget_info[pid]
            if not fits:
                scored.append(
                    build_normalized_token_record(
                        pair,
                        checkpoint_id=self.checkpoint_id,
                        la_fwd=None,
                        lb_fwd=None,
                        la_rev=None,
                        lb_rev=None,
                        status_fwd="over_budget",
                        status_rev="over_budget",
                        temperature=temp,
                        prompt_chars=peak_chars,
                    )
                )
                continue
            if pid in cached_records:
                scored.append(cached_records[pid])
                continue
            rec = _normalize_external_token_row(
                pair,
                raw_by_id[pid],
                checkpoint_id=self.checkpoint_id,
                temperature=temp,
                prompt_chars=peak_chars,
            )
            if cache is not None and rec["la_fwd"] is not None and rec["la_rev"] is not None:
                h_fwd, h_rev = prompt_hashes[pid]
                cache.put(
                    self.checkpoint_id,
                    h_fwd,
                    "fwd",
                    self.inference_config_hash,
                    {
                        "la": rec["la_fwd"],
                        "lb": rec["lb_fwd"],
                        "verdict_status": rec["verdict_status_fwd"],
                    },
                )
                cache.put(
                    self.checkpoint_id,
                    h_rev,
                    "rev",
                    self.inference_config_hash,
                    {
                        "la": rec["la_rev"],
                        "lb": rec["lb_rev"],
                        "verdict_status": rec["verdict_status_rev"],
                    },
                )
            scored.append(rec)
        return scored


class PairwiseLocalAdapter:
    """Adapter wrapping `LocalJudgeScorer` for local PyTorch/PEFT single-token scoring."""

    capability: Capability = "pairwise_token"

    def __init__(
        self,
        *,
        checkpoint_id: str | None = None,
        scorer: LocalJudgeScorer | None = None,
        format_messages: MessageFormatter = format_fiction_messages,
        base_model: str = DEFAULT_BASE_MODEL,
        lora_path: Path | str | None = None,
        max_seq_length: int = 4096,
        load_in_4bit: bool = True,
        batch_size: int = 4,
        temperature: float = 1.0,
        max_prompt_chars: int | None = None,
    ) -> None:
        self._scorer = scorer
        self.format_messages = format_messages
        self.base_model = base_model
        self.lora_path = str(lora_path) if lora_path else None
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.batch_size = batch_size
        self.temperature = temperature
        self.max_prompt_chars = max_prompt_chars
        self.checkpoint_id = checkpoint_id or (
            scorer.model_tag if scorer is not None else f"local:{base_model}:{self.lora_path or 'base'}"
        )
        self.inference_config = {
            "adapter": "pairwise_local",
            "reject_truncation": True,
            "base_model": base_model,
            "lora_path": self.lora_path,
            "max_seq_length": scorer.max_seq_length if scorer else max_seq_length,
            "load_in_4bit": load_in_4bit,
        }
        self.inference_config_hash = hash_inference_config(self.inference_config)

    def _ensure_scorer(self) -> LocalJudgeScorer:
        if self._scorer is None:
            self._scorer = LocalJudgeScorer(
                format_messages=self.format_messages,
                base_model=self.base_model,
                lora_path=self.lora_path,
                max_seq_length=self.max_seq_length,
                load_in_4bit=self.load_in_4bit,
            )
        return self._scorer

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        temp = self.temperature if temperature is None else temperature
        scorer = self._ensure_scorer()

        def _forward(batch: Sequence[dict[str, Any]], fmt: MessageFormatter) -> list[dict[str, Any]]:
            fits = [
                all(len(encode_verdict_prompt(scorer.tokenizer, pair, order, format_messages=fmt,
                                              max_seq_length=None)) < scorer.max_seq_length
                    for order in ("fwd", "rev"))
                for pair in batch
            ]
            eligible = [pair for pair, ok in zip(batch, fits) if ok]
            scores = iter(scorer.score_pairs(
                eligible, format_messages=fmt, batch_size=self.batch_size, temperature=temp,
            ) if eligible else [])
            return [
                next(scores) if ok else {"valid": False, "verdict_status": "over_budget"}
                for ok in fits
            ]

        batch_adapter = PairwiseBatchAdapter(
            checkpoint_id=self.checkpoint_id,
            forward_fn=_forward,
            format_messages=self.format_messages,
            temperature=temp,
            max_prompt_chars=self.max_prompt_chars,
            inference_config=self.inference_config,
        )
        return batch_adapter.score_pairs(pairs, cache=cache, temperature=temp)


def _normalize_external_token_row(
    pair: dict[str, Any],
    raw: dict[str, Any],
    *,
    checkpoint_id: str,
    temperature: float = 1.0,
    prompt_chars: int | None = None,
) -> dict[str, Any]:
    """Normalize Fireworks / scored JSONL / batch-callable row into the canonical scored schema."""
    merged_pair = {**raw, **pair}

    if raw.get("valid") is False:
        status: VerdictStatus = "over_budget" if raw.get("verdict_status") == "over_budget" else "neither_observed"
        return build_normalized_token_record(
            merged_pair, checkpoint_id=checkpoint_id, la_fwd=None, lb_fwd=None,
            la_rev=None, lb_rev=None, status_fwd=status, status_rev=status,
            temperature=temperature, prompt_chars=prompt_chars,
        )

    # Case 1: top_logprobs provided per order.
    if "top_logprobs_fwd" in raw and "top_logprobs_rev" in raw:
        la_fwd, lb_fwd, st_fwd = inspect_ab_top_logprobs(raw["top_logprobs_fwd"])
        la_rev, lb_rev, st_rev = inspect_ab_top_logprobs(raw["top_logprobs_rev"])
        return build_normalized_token_record(
            merged_pair,
            checkpoint_id=checkpoint_id,
            la_fwd=la_fwd,
            lb_fwd=lb_fwd,
            la_rev=la_rev,
            lb_rev=lb_rev,
            status_fwd=st_fwd,
            status_rev=st_rev,
            temperature=temperature,
            top_logprobs_fwd=raw["top_logprobs_fwd"],
            top_logprobs_rev=raw["top_logprobs_rev"],
            prompt_chars=prompt_chars,
        )

    # Case 2: explicit la/lb logprobs (standard scored JSONL or Fireworks logit_a/b).
    la_fwd = raw.get("la_fwd", raw.get("logit_a_fwd"))
    lb_fwd = raw.get("lb_fwd", raw.get("logit_b_fwd"))
    la_rev = raw.get("la_rev", raw.get("logit_a_rev"))
    lb_rev = raw.get("lb_rev", raw.get("logit_b_rev"))
    if all(v is not None for v in (la_fwd, lb_fwd, la_rev, lb_rev)):
        st_fwd: VerdictStatus = raw.get("verdict_status_fwd") or raw.get("verdict_status") or "both_observed"
        st_rev: VerdictStatus = raw.get("verdict_status_rev") or raw.get("verdict_status") or "both_observed"
        return build_normalized_token_record(
            merged_pair,
            checkpoint_id=checkpoint_id,
            la_fwd=float(la_fwd),
            lb_fwd=float(lb_fwd),
            la_rev=float(la_rev),
            lb_rev=float(lb_rev),
            status_fwd=st_fwd,
            status_rev=st_rev,
            temperature=temperature,
            prompt_chars=prompt_chars,
        )

    # Case 3: margin_fwd / margin_rev only.
    mf = raw.get("margin_fwd")
    mr = raw.get("margin_rev")
    if mf is not None and mr is not None:
        st: VerdictStatus = raw.get("verdict_status") or "both_observed"
        return build_normalized_token_record(
            merged_pair,
            checkpoint_id=checkpoint_id,
            la_fwd=float(mf),
            lb_fwd=0.0,
            la_rev=float(mr),
            lb_rev=0.0,
            status_fwd=st,
            status_rev=st,
            temperature=temperature,
            prompt_chars=prompt_chars,
        )

    # Reconstruct both orders only when both independent statistics are available.
    delta = raw.get("delta_ab")
    if delta is not None and raw.get("pos_bias") is not None:
        d = float(delta)
        pb = float(raw["pos_bias"])
        # Reconstruct margins consistent with delta_ab = 0.5*(mf - mr) and pos_bias = 0.5*(mf + mr).
        mf_rec = pb + d
        mr_rec = pb - d
        st = raw.get("verdict_status") or "both_observed"
        return build_normalized_token_record(
            merged_pair,
            checkpoint_id=checkpoint_id,
            la_fwd=mf_rec,
            lb_fwd=0.0,
            la_rev=mr_rec,
            lb_rev=0.0,
            status_fwd=st,
            status_rev=st,
            temperature=temperature,
            prompt_chars=prompt_chars,
        )

    # Missing/unparseable scores -> invalid (`neither_observed`).
    return build_normalized_token_record(
        merged_pair,
        checkpoint_id=checkpoint_id,
        la_fwd=None,
        lb_fwd=None,
        la_rev=None,
        lb_rev=None,
        status_fwd="neither_observed",
        status_rev="neither_observed",
        temperature=temperature,
        prompt_chars=prompt_chars,
    )


class OfflineReplayAdapter:
    """Loads recorded prediction JSONLs (Fireworks `calib_predictions.jsonl` or scored JSONLs)."""

    capability: Capability = "pairwise_token"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        predictions_path: Path | str | None = None,
        records: Sequence[dict[str, Any]] | None = None,
        temperature: float = 1.0,
    ) -> None:
        if predictions_path is None and records is None:
            raise ValueError("OfflineReplayAdapter requires either predictions_path or records")
        self.checkpoint_id = checkpoint_id
        self.temperature = temperature
        raw_rows = list(records) if records is not None else load_pairs_jsonl(predictions_path)  # type: ignore[arg-type]
        self._by_id: dict[str, dict[str, Any]] = {}
        self._rows: list[dict[str, Any]] = []
        for idx, row in enumerate(raw_rows):
            pid = str(row.get("pair_id", f"row_{idx}"))
            r = dict(row)
            r.setdefault("pair_id", pid)
            self._by_id[pid] = r
            self._rows.append(r)

    def replay_all(self, *, temperature: float | None = None) -> list[dict[str, Any]]:
        temp = self.temperature if temperature is None else temperature
        return [
            _normalize_external_token_row(row, row, checkpoint_id=self.checkpoint_id, temperature=temp)
            for row in self._rows
        ]

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        del cache  # Replay is already offline/deterministic.
        temp = self.temperature if temperature is None else temperature
        if not pairs:
            return self.replay_all(temperature=temp)
        out: list[dict[str, Any]] = []
        for pair in pairs:
            pid = str(pair["pair_id"])
            raw = self._by_id.get(pid)
            if raw is None:
                out.append(
                    build_normalized_token_record(
                        pair,
                        checkpoint_id=self.checkpoint_id,
                        la_fwd=None,
                        lb_fwd=None,
                        la_rev=None,
                        lb_rev=None,
                        status_fwd="neither_observed",
                        status_rev="neither_observed",
                        temperature=temp,
                    )
                )
            else:
                out.append(
                    _normalize_external_token_row(pair, raw, checkpoint_id=self.checkpoint_id, temperature=temp)
                )
        return out


_COT_VERDICT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<verdict>\s*(A|B|TIE)\s*</verdict>", re.IGNORECASE),
    re.compile(r"\bverdict\s*[:=-]\s*\**\s*(A|B|TIE)\b", re.IGNORECASE),
    re.compile(r"\bwinner\s*[:=-]\s*\**\s*(A|B|TIE)\b", re.IGNORECASE),
    re.compile(r"(?:^|\n)\s*\**\s*(A|B|TIE)\s*\**\s*$", re.IGNORECASE),
)
_COT_VETO_SCORE_RE = re.compile(r"\bveto_score\s*[:=-]\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)
_COT_VETO_BOOL_RE = re.compile(r"\bveto\s*[:=-]\s*(true|false|yes|no)", re.IGNORECASE)


def default_parse_cot_response(text: str) -> dict[str, Any]:
    """Parse verdict (`A`, `B`, `TIE`, or `None`) and optional veto signal from CoT output."""
    verdict: str | None = None
    for pat in _COT_VERDICT_PATTERNS:
        m = pat.search(text)
        if m:
            verdict = m.group(1).upper()
            break

    veto_score: float | None = None
    ms = _COT_VETO_SCORE_RE.search(text)
    if ms:
        try:
            veto_score = float(ms.group(1))
        except ValueError:
            veto_score = None

    veto_flag: bool | None = None
    mb = _COT_VETO_BOOL_RE.search(text)
    if mb:
        veto_flag = mb.group(1).lower() in ("true", "yes")

    return {"verdict": verdict, "veto_score": veto_score, "veto": veto_flag}


def fit_veto_threshold(
    val_records: Sequence[dict[str, Any]],
    *,
    max_fp_rate: float = 0.05,
    score_key: str = "veto_score",
    label_key: str = "is_defect",
) -> float:
    """Fit veto threshold `tau` on `val` records only, maximizing recall under `fp_rate <= max_fp_rate`.

    Records with `label_key == False` (clean) are negatives; `True` (defect) are positives.
    """
    neg_scores: list[float] = []
    pos_scores: list[float] = []
    for r in val_records:
        if not r.get("valid", True):
            continue
        sc = r.get(score_key)
        if sc is None:
            continue
        if r.get(label_key):
            pos_scores.append(float(sc))
        else:
            neg_scores.append(float(sc))

    if not neg_scores and not pos_scores:
        return 0.5

    candidates = sorted(set(neg_scores + pos_scores + [0.0, 1.0]))
    best_tau = max(candidates) + 1e-6
    best_recall = -1.0
    for tau in candidates:
        fp_rate = (sum(1 for s in neg_scores if s >= tau) / len(neg_scores)) if neg_scores else 0.0
        if fp_rate <= max_fp_rate + 1e-12:
            recall = (sum(1 for s in pos_scores if s >= tau) / len(pos_scores)) if pos_scores else 0.0
            if recall > best_recall or (recall == best_recall and tau < best_tau):
                best_recall = recall
                best_tau = tau
    return float(best_tau)


class PairwiseCoTAdapter:
    """Lane 2 pairwise-CoT adapter: runs both orders, parses reasoning + verdict, supports calibrated veto `tau`.

    Standalone library contract for Lane 2 grounding audits until wired into `runner.py`.
    """

    capability: Capability = "pairwise_cot"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        call_fn: Callable[[list[dict[str, str]]], str],
        format_messages: MessageFormatter = format_fiction_messages,
        parse_fn: Callable[[str], dict[str, Any]] = default_parse_cot_response,
        veto_tau: float = 0.5,
        temperature: float = 1.0,
        max_prompt_chars: int | None = None,
        inference_config: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.call_fn = call_fn
        self.format_messages = format_messages
        self.parse_fn = parse_fn
        self.veto_tau = veto_tau
        self.temperature = temperature
        self.max_prompt_chars = max_prompt_chars
        self.inference_config = inference_config or {"adapter": "pairwise_cot", "veto_tau": veto_tau}
        self.inference_config_hash = hash_inference_config(self.inference_config)

    def _run_order(
        self,
        pair: dict[str, Any],
        order: Order,
        cache: AuditCache | None,
    ) -> dict[str, Any]:
        messages = self.format_messages(pair, order)
        prompt_hash = hash_messages(messages)
        if cache is not None:
            cached = cache.get(self.checkpoint_id, prompt_hash, order, self.inference_config_hash)
            if cached is not None:
                return cached
        raw_text = self.call_fn(messages)
        parsed = self.parse_fn(raw_text)
        payload = {
            "raw_text": raw_text,
            "verdict": parsed.get("verdict"),
            "veto_score": parsed.get("veto_score"),
            "veto": parsed.get("veto"),
        }
        if cache is not None:
            cache.put(self.checkpoint_id, prompt_hash, order, self.inference_config_hash, payload)
        return payload

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        temp = self.temperature if temperature is None else temperature
        scored: list[dict[str, Any]] = []
        val_map = {"A": 1.0, "B": -1.0, "TIE": 0.0}

        for pair in pairs:
            fits, peak_chars = check_prompt_budget(pair, self.format_messages, self.max_prompt_chars)
            meta = _extract_pair_metadata(pair)
            if not fits:
                scored.append(
                    {
                        "pair_id": str(pair["pair_id"]),
                        "checkpoint_id": self.checkpoint_id,
                        "capability": self.capability,
                        **meta,
                        "valid": False,
                        "verdict_status": "over_budget",
                        "delta_ab": None,
                        "pos_bias": None,
                        "margin_fwd": None,
                        "margin_rev": None,
                        "p_a": None,
                        "prompt_chars": peak_chars,
                    }
                )
                continue

            res_fwd = self._run_order(pair, "fwd", cache)
            res_rev = self._run_order(pair, "rev", cache)
            vf = res_fwd.get("verdict")
            vr = res_rev.get("verdict")
            valid = vf in val_map and vr in val_map

            # Aggregate veto signal across both orders.
            scores = [s for s in (res_fwd.get("veto_score"), res_rev.get("veto_score")) if s is not None]
            veto_score = max(float(s) for s in scores) if scores else None
            if veto_score is not None:
                veto_triggered = veto_score >= self.veto_tau
            else:
                veto_triggered = bool(res_fwd.get("veto") or res_rev.get("veto"))

            rec: dict[str, Any] = {
                "pair_id": str(pair["pair_id"]),
                "checkpoint_id": self.checkpoint_id,
                "capability": self.capability,
                **meta,
                "verdict_fwd": vf,
                "verdict_rev": vr,
                "reasoning_fwd": res_fwd.get("raw_text", ""),
                "reasoning_rev": res_rev.get("raw_text", ""),
                "veto_score": veto_score,
                "veto_tau": self.veto_tau,
                "veto_triggered": veto_triggered,
                "valid": valid,
                "verdict_status": "both_observed" if valid else "neither_observed",
                "prompt_chars": peak_chars,
            }
            if valid:
                mf = val_map[vf]
                mr = val_map[vr]
                delta_ab = 0.5 * (mf - mr)
                pos_bias = 0.5 * (mf + mr)
                rec.update(
                    {
                        "margin_fwd": mf,
                        "margin_rev": mr,
                        "delta_ab": delta_ab,
                        "pos_bias": pos_bias,
                        "p_a": sigmoid(delta_ab / max(float(temp), 1e-4)),
                    }
                )
            else:
                rec.update(
                    {
                        "margin_fwd": None,
                        "margin_rev": None,
                        "delta_ab": None,
                        "pos_bias": None,
                        "p_a": None,
                    }
                )
            scored.append(rec)
        return scored


class UnaryVetoAdapter:
    """Unary veto/grounding adapter evaluating each passage (or both sides of a pair) independently.

    Standalone library contract for Lane 2 grounding audits until wired into `runner.py`.
    """

    capability: Capability = "unary_veto"

    def __init__(
        self,
        *,
        checkpoint_id: str,
        score_fn: Callable[[str, str], dict[str, Any]],
        veto_tau: float = 0.5,
        max_prompt_chars: int | None = None,
        inference_config: dict[str, Any] | None = None,
    ) -> None:
        self.checkpoint_id = checkpoint_id
        self.score_fn = score_fn
        self.veto_tau = veto_tau
        self.max_prompt_chars = max_prompt_chars
        self.inference_config = inference_config or {"adapter": "unary_veto", "veto_tau": veto_tau}
        self.inference_config_hash = hash_inference_config(self.inference_config)

    def _eval_text(self, text: str, context: str, side: str, cache: AuditCache | None) -> dict[str, Any]:
        if self.max_prompt_chars is not None and (len(text) + len(context)) > self.max_prompt_chars:
            return {"valid": False, "veto": None, "veto_score": None, "reason": "over_budget"}
        prompt_hash = _sha256_hex(json.dumps({"context": context, "text": text}, sort_keys=True, ensure_ascii=False))
        if cache is not None:
            cached = cache.get(self.checkpoint_id, prompt_hash, side, self.inference_config_hash)
            if cached is not None:
                return cached
        raw = self.score_fn(text, context)
        valid = bool(raw.get("valid", True))
        score = raw.get("veto_score", raw.get("score"))
        if score is not None:
            score = float(score)
            veto = score >= self.veto_tau
        else:
            veto = bool(raw.get("veto", False)) if valid else None
        payload = {
            "valid": valid,
            "veto": veto,
            "veto_score": score,
            "reason": str(raw.get("reason", "")),
        }
        if cache is not None:
            cache.put(self.checkpoint_id, prompt_hash, side, self.inference_config_hash, payload)
        return payload

    def score_pairs(
        self,
        pairs: Sequence[dict[str, Any]],
        *,
        cache: AuditCache | None = None,
        temperature: float | None = None,
    ) -> list[dict[str, Any]]:
        del temperature
        out: list[dict[str, Any]] = []
        for pair in pairs:
            ctx = str(pair.get("context") or "")
            text_a = str(pair.get("chosen", pair.get("text_a", "")))
            text_b = pair.get("rejected", pair.get("text_b"))
            res_a = self._eval_text(text_a, ctx, "side_a", cache)
            if isinstance(text_b, str):
                res_b = self._eval_text(text_b, ctx, "side_b", cache)
                valid = bool(res_a["valid"] and res_b["valid"])
                any_veto = bool(res_a["veto"] or res_b["veto"]) if valid else None
                veto_score = (
                    max(s for s in (res_a["veto_score"], res_b["veto_score"]) if s is not None)
                    if any(s is not None for s in (res_a["veto_score"], res_b["veto_score"]))
                    else None
                )
            else:
                res_b = None
                valid = bool(res_a["valid"])
                any_veto = res_a["veto"] if valid else None
                veto_score = res_a["veto_score"]

            out.append(
                {
                    "pair_id": str(pair["pair_id"]),
                    "checkpoint_id": self.checkpoint_id,
                    "capability": self.capability,
                    **_extract_pair_metadata(pair),
                    "valid": valid,
                    "verdict_status": "both_observed" if valid else "neither_observed",
                    "veto_a": res_a["veto"],
                    "veto_b": res_b["veto"] if res_b is not None else None,
                    "veto_score_a": res_a["veto_score"],
                    "veto_score_b": res_b["veto_score"] if res_b is not None else None,
                    "veto_score": veto_score,
                    "veto_tau": self.veto_tau,
                    "veto_triggered": any_veto,
                    "reason_a": res_a["reason"],
                    "reason_b": res_b["reason"] if res_b is not None else None,
                }
            )
        return out
