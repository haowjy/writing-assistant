"""One-shot judge chat and embeddings over endpoints named in models.toml.

The local_only guard refuses to send local_dev text to hosted endpoints.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import os
import tomllib
from pathlib import Path
from typing import Any

import httpx
import httpx2
import numpy as np
from pydantic_ai.retries import AsyncHTTPX2TenacityTransport, wait_retry_after
from tenacity import before_sleep_log, retry_if_exception, stop_after_attempt, wait_exponential

from writing_assistant.episode import CallRecord
from writing_assistant.episode.store import LocalOnly, under_local_only

log = logging.getLogger(__name__)

ANTHROPIC_URL = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
EMBED_BATCH = 64
TIMEOUT = 600.0  # seconds; local models on small GPUs are slow; per endpoint: `timeout = ...`
STREAM_TIMEOUT = {"connect": 30.0, "read": 180.0, "write": 60.0, "pool": 60.0}
CONCURRENCY = 16  # requests in flight per endpoint; per endpoint: `concurrency = ...`
# Attempts on 429, 5xx and connection errors, backing off 2, 4, 8, ... s (or Retry-After).
# Streaming chat also retries stalled bodies; a non-streaming read timeout is terminal.
RETRIES = 6
ACCOUNT_STATUSES = (401, 402, 403)  # the key or the account, not this request: no call can succeed
# Each adapter's stop words mapped to one vocabulary; anything else is kept as the host said it.
_FINISH = {
    "stop": "stop", "end_turn": "stop", "stop_sequence": "stop", "eos": "stop",
    "length": "length", "max_tokens": "length", "model_length": "length",
    "tool_calls": "tool_call", "tool_use": "tool_call", "function_call": "tool_call",
    "content_filter": "refusal", "refusal": "refusal",
}

def _retryable_status(status: int) -> bool:
    return status == 429 or status >= 500


def _retry_agent_request(error: BaseException) -> bool:
    # The transport cannot retry body reads. Let the harness handle timeouts at either phase.
    return isinstance(error, (httpx2.NetworkError, httpx2.RemoteProtocolError)) or (
        isinstance(error, httpx2.HTTPStatusError) and _retryable_status(error.response.status_code)
    )


def _check_retry_status(response: httpx2.Response) -> None:
    if _retryable_status(response.status_code):
        response.raise_for_status()


def _agent_retry_exhausted(state):
    # Hand a final HTTP error back to the provider SDK. Connection errors have no response.
    error = state.outcome.exception()
    if isinstance(error, httpx2.HTTPStatusError):
        return error.response
    raise error


class AccountError(RuntimeError):
    """The host refused the account (401, 402, 403): every later call would fail the same
    way, so a run stops instead of playing its remaining tasks into the error."""


class LLMClient:
    def __init__(self, models_toml: str | Path) -> None:
        # models.toml is parsed here once; judges_from and cli.py read `config`.
        self.config: dict[str, Any] = tomllib.loads(Path(models_toml).read_text())
        self.endpoints: dict[str, dict[str, Any]] = self.config["endpoints"]
        self._http: httpx.AsyncClient | None = None
        self._agent_http: httpx2.AsyncClient | None = None
        self._slots: dict[str, asyncio.Semaphore] = {}
        self.spent: dict[str, float] = {}  # endpoint -> USD the host reported for this client's calls
        # Endpoint -> the names returned by the provider, not the requested model names.
        self.served: dict[str, set[str]] = {}

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        endpoint: str,
        temperature: float,
        max_tokens: int,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> CallRecord:
        """`params`: extra request-body fields for this call (top_p, chat_template_kwargs ...),
        over the endpoint's own `params`; openai endpoints only."""
        ep = self._guard(endpoint)
        if ep["kind"] == "openai":
            adapter, options = _openai_compat, {"seed": seed, "params": params or {}}
        elif ep["kind"] == "anthropic":
            adapter, options = _anthropic, {}
        else:
            raise ValueError(f"endpoint {endpoint!r} is kind {ep['kind']!r}, not a chat endpoint")
        async with self._slot(endpoint):
            rec = await adapter(self._client(), ep, self._headers(ep), messages, temperature, max_tokens, **options)
        rec.endpoint = endpoint
        self.spent[endpoint] = self.spent.get(endpoint, 0.0) + rec.usage.get("cost_usd", 0.0)
        if served := rec.ext.get("served"):
            self.served.setdefault(endpoint, set()).add(served)
        return rec

    async def embed(self, texts: list[str], *, endpoint: str) -> np.ndarray:
        ep = self._guard(endpoint)
        if ep["kind"] != "openai-embeddings":
            raise ValueError(f"endpoint {endpoint!r} is kind {ep['kind']!r}, not openai-embeddings")
        rows: list[list[float]] = []
        for i in range(0, len(texts), EMBED_BATCH):
            async with self._slot(endpoint):
                rows += await _openai_embeddings(self._client(), ep, self._headers(ep), texts[i : i + EMBED_BATCH])
        return np.asarray(rows, dtype=np.float32).reshape(len(texts), -1) if rows else np.zeros((0, 0), np.float32)

    def sharing(self) -> LLMClient:
        """A client on this one's connections and per-endpoint request caps that counts its
        own spend: how one batch keeps `concurrency` global while each run directory records
        what its calls cost. The connections are closed by closing this one, never the other."""
        self._client(), self.agent_http()  # made now, so both clients hold the same ones
        other = copy.copy(self)
        other.spent, other.served = {}, {}
        return other

    async def aclose(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._agent_http is not None:
            await self._agent_http.aclose()
            self._agent_http = None

    def agent_http(self) -> httpx2.AsyncClient:
        if self._agent_http is None:
            transport = AsyncHTTPX2TenacityTransport(
                {
                    "retry": retry_if_exception(_retry_agent_request),
                    "wait": wait_retry_after(wait_exponential(multiplier=2, max=60)),
                    "stop": stop_after_attempt(RETRIES),
                    "before_sleep": before_sleep_log(log, logging.WARNING),
                    "retry_error_callback": _agent_retry_exhausted,
                },
                validate_response=_check_retry_status,
            )
            self._agent_http = httpx2.AsyncClient(timeout=httpx2.Timeout(**STREAM_TIMEOUT), transport=transport)
        return self._agent_http

    def _guard(self, name: str) -> dict[str, Any]:
        ep = self._endpoint(name)
        if under_local_only() and not ep.get("local", False):
            raise LocalOnly(f"endpoint {name!r} is hosted (no `local = true`) and this call carries local_dev text")
        return ep

    def _slot(self, name: str) -> asyncio.Semaphore:
        if name not in self._slots:
            self._slots[name] = asyncio.Semaphore(self.endpoints[name].get("concurrency", CONCURRENCY))
        return self._slots[name]

    def _endpoint(self, name: str) -> dict[str, Any]:
        if name not in self.endpoints:
            raise KeyError(f"unknown endpoint {name!r}; models.toml has {sorted(self.endpoints)}")
        return self.endpoints[name]

    def _client(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient(timeout=TIMEOUT)
        return self._http

    @staticmethod
    def _headers(ep: dict[str, Any]) -> dict[str, str]:
        var = ep.get("api_key_env", "")
        if not var:
            return {}
        key = os.environ.get(var)
        if not key:
            raise RuntimeError(f"endpoint model {ep['model']!r} needs ${var}, which is not set")
        if ep["kind"] == "anthropic":
            return {"x-api-key": key}
        return {"Authorization": f"Bearer {key}"}


async def _post(
    http: httpx.AsyncClient, url: str, headers: dict, body: dict, timeout: float | httpx.Timeout,
    *, stream: bool = False,
) -> dict[str, Any]:
    for attempt in range(1, RETRIES + 1):
        wait = 2.0**attempt
        try:
            async with http.stream("POST", url, json=body, headers=headers, timeout=timeout) as resp:
                status = resp.status_code
                if status == 429 or status >= 500:
                    if attempt == RETRIES:
                        resp.raise_for_status()
                    after = resp.headers.get("retry-after", "")
                    wait = float(after) if after.replace(".", "", 1).isdigit() else wait
                    failure = f"HTTP {status}"
                elif status in ACCOUNT_STATUSES:
                    raise AccountError(f"HTTP {status} from {url}")
                elif resp.is_error:
                    resp.raise_for_status()
                elif stream and resp.headers.get("content-type", "").partition(";")[0].strip() != "application/json":
                    return await _chat_stream(resp)
                else:
                    await resp.aread()
                    return resp.json()
        except httpx.TransportError as e:
            if attempt == RETRIES or (not stream and isinstance(e, httpx.TimeoutException)):
                raise
            failure = type(e).__name__
        log.warning("%s: %s; retry %d in %.0fs", url, failure, attempt, wait)
        await asyncio.sleep(wait)
    raise AssertionError("unreachable")


async def _chat_stream(resp: httpx.Response) -> dict[str, Any]:
    # Reassemble the JSON response shape so both formats share reasoning and usage extraction.
    content, reasoning = [], []
    finish = ""
    done = False
    data: dict[str, Any] = {}
    async for line in resp.aiter_lines():
        if not line.startswith("data:") or not (payload := line[5:].strip()):
            continue
        if payload == "[DONE]":
            done = True
            break
        chunk = json.loads(payload)
        if error := chunk.get("error"):
            raise ValueError(f"Streaming chat error: {str(error)[:300]}")
        for key in ("model", "system_fingerprint", "usage", "provider"):
            if chunk.get(key):
                data[key] = chunk[key]
        if choices := chunk.get("choices"):
            choice = choices[0]
            delta = choice.get("delta") or {}
            content.append(delta.get("content") or "")
            reasoning.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
            finish = choice.get("finish_reason") or finish
    if not (done or finish):
        raise httpx.RemoteProtocolError("chat stream ended without a finish reason or [DONE]", request=resp.request)
    data["choices"] = [{
        "message": {"content": "".join(content), "reasoning_content": "".join(reasoning)},
        "finish_reason": finish,
    }]
    return data


def split_reasoning(content: str, reasoning: str = "") -> tuple[str, str]:
    """(reply, reasoning). Text after the last `</think>` is the reply (some servers drop the
    opening tag); a `<think>` never closed means the reply was cut off while thinking, so
    the whole text is reasoning and the reply is empty."""
    if "</think>" in content:
        head, content = content.rsplit("</think>", 1)
        reasoning = "\n\n".join(x for x in (reasoning, head.replace("<think>", "", 1).strip()) if x)
    elif content.lstrip().startswith("<think>"):
        reasoning = "\n\n".join(x for x in (reasoning, content.lstrip()[len("<think>"):].strip()) if x)
        content = ""
    return content.strip(), reasoning


def _usage(usage: dict[str, Any], names: tuple[tuple[str, str], ...]) -> dict[str, float]:
    out = {k: usage[src] for k, src in names if isinstance(usage.get(src), int | float)}
    for field in ("estimated_cost", "cost"):  # DeepInfra (`estimated_cost`) / OpenRouter (`cost`)
        if type(usage.get(field)) in (int, float):
            out["cost_usd"] = usage[field]
            break
    return out


async def _openai_compat(http, ep, headers, messages, temperature, max_tokens, *, seed=None, params=None) -> CallRecord:
    body: dict[str, Any] = {
        "model": ep["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    body |= ep.get("params", {}) | (params or {})  # per-endpoint, then per-call extras
    if seed is not None:
        body["seed"] = seed
    body["stream"] = True
    if body.setdefault("stream_options", {"include_usage": True}) is None:
        del body["stream_options"]
    timeout = ep.get("timeout", httpx.Timeout(**STREAM_TIMEOUT))
    data = await _post(http, ep["base_url"].rstrip("/") + "/chat/completions", headers, body, timeout, stream=True)
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0].get("message"), dict):
        raise ValueError(f"{ep['model']}: response has no message: {str(data)[:300]}")
    msg = choices[0]["message"]
    reply, reasoning = split_reasoning(msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "")
    finish = choices[0].get("finish_reason") or ""
    ext = {"served": " ".join(str(x) for x in (data.get("model"), data.get("system_fingerprint")) if x)}
    if isinstance(host := data.get("provider"), str) and host:
        ext["host"] = host
    return CallRecord(
        response=reply,
        usage=_usage(data.get("usage") or {}, (("input_tokens", "prompt_tokens"), ("output_tokens", "completion_tokens"))),
        finish_reason=_FINISH.get(finish, finish),
        reasoning=reasoning,
        ext=ext,
    )


async def _openai_embeddings(http, ep, headers, texts) -> list[list[float]]:
    body = {"model": ep["model"], "input": texts}
    data = await _post(http, ep["base_url"].rstrip("/") + "/embeddings", headers, body, ep.get("timeout", TIMEOUT))
    rows = sorted(data.get("data") or [], key=lambda d: d["index"])
    if len(rows) != len(texts):
        raise ValueError(f"{ep['model']}: {len(rows)} embeddings for {len(texts)} texts")
    return [r["embedding"] for r in rows]


async def _anthropic(http, ep, headers, messages, temperature, max_tokens) -> CallRecord:
    # No temperature or seed: current Claude models reject sampling parameters (400), and the
    # Messages API has no seed. Claude runs are unpinned, as they are through Claude Code.
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    body = {"model": ep["model"], "max_tokens": max_tokens,
            "messages": [m for m in messages if m["role"] != "system"]}
    if system:
        body["system"] = system
    url = ep.get("base_url", ANTHROPIC_URL).rstrip("/") + "/messages"
    data = await _post(http, url, headers | {"anthropic-version": ANTHROPIC_VERSION}, body, ep.get("timeout", TIMEOUT))
    if not isinstance(data.get("content"), list):
        raise ValueError(f"{ep['model']}: response has no content: {str(data)[:300]}")
    finish = data.get("stop_reason") or ""
    return CallRecord(
        response="".join(b.get("text", "") for b in data["content"] if b.get("type") == "text"),
        reasoning="".join(b.get("thinking", "") for b in data["content"] if b.get("type") == "thinking"),
        finish_reason=_FINISH.get(finish, finish),
        usage=_usage(data.get("usage") or {}, (("input_tokens", "input_tokens"), ("output_tokens", "output_tokens"))),
    )
