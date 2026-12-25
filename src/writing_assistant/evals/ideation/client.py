"""OpenAI-compatible chat, text-completion and embeddings client for the $0 ideation eval suite."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Protocol

import httpx
import numpy as np

from writing_assistant.evals.ideation.schema import assert_not_fireworks
from writing_assistant.evals.longform_structural.llm_client import (
    extract_json_object,
    resolve_api_key,
)

_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.IGNORECASE | re.DOTALL)


def is_qwen3_model(model: str) -> bool:
    """Return True if the model identifier refers to a Qwen3 family model."""
    lowered = (model or "").lower()
    return "qwen3" in lowered or "qwen-3" in lowered


def qwen3_sampling_defaults(thinking: bool) -> dict[str, Any]:
    """Official Qwen3 sampling defaults (model-sampling-guidance.md).

    - Thinking: T=0.6, top_p=0.95, top_k=20, min_p=0.0
    - Non-thinking: T=0.7, top_p=0.8, top_k=20, min_p=0.0
    """
    if thinking:
        return {"temperature": 0.6, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    return {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}


def same_origin(url_a: str, url_b: str) -> bool:
    """Return True if both URLs share scheme, host and port, so one API key may serve both."""
    a, b = httpx.URL(url_a), httpx.URL(url_b)
    return (a.scheme, a.raw_host, a.port) == (b.scheme, b.raw_host, b.port)


def strip_thinking(
    raw_text: str,
    *,
    reasoning_content: str | None = None,
) -> tuple[str, int]:
    """Strip <think>...</think> blocks and return (clean_text, thinking_chars)."""
    thinking_chars = len(reasoning_content or "")
    for match in _THINK_BLOCK_RE.finditer(raw_text):
        thinking_chars += len(match.group(1))
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    return cleaned, thinking_chars


class LLMRequestError(RuntimeError):
    """Raised when completion retries are exhausted, carrying accumulated usage."""

    def __init__(
        self,
        message: str,
        *,
        usage: dict[str, int] | None = None,
        latency_s: float = 0.0,
        thinking_chars: int = 0,
    ) -> None:
        super().__init__(message)
        u = usage or {}
        self.prompt_tokens = int(u.get("prompt_tokens", 0))
        self.completion_tokens = int(u.get("completion_tokens", 0))
        self.usage: dict[str, int] = {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }
        self.latency_s = float(latency_s)
        self.thinking_chars = int(thinking_chars)


@dataclass(frozen=True)
class LLMResponse:
    """Result of one text or JSON completion with exact token/latency accounting."""

    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    thinking_chars: int = 0
    parsed_json: dict[str, Any] | None = None


class IdeationClient(Protocol):
    """Protocol implemented by IdeationLLMClient and MockIdeationClient."""

    model: str
    embedding_model: str | None

    def fingerprint(self) -> dict[str, Any]:
        ...

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        ...

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        ...

    def complete_raw(
        self,
        prompt: str,
        *,
        stop: list[str] | None = None,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        ...

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        ...


class IdeationLLMClient:
    """OpenAI-compatible `/chat/completions`, `/completions` and `/embeddings` client."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        embedding_base_url: str | None = None,
        embedding_model: str | None = None,
        api_key: str | None = None,
        api_key_env: str = "IDEATION_API_KEY",
        embedding_api_key: str | None = None,
        embedding_api_key_env: str = "IDEATION_EMBEDDING_API_KEY",
        thinking: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        min_p: float | None = None,
        max_tokens: int = 2048,
        timeout_s: float = 180.0,
        max_retries: int = 3,
        retry_backoff_s: float = 1.5,
    ) -> None:
        assert_not_fireworks(base_url)
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embedding_base_url = (embedding_base_url or base_url).rstrip("/")
        assert_not_fireworks(self.embedding_base_url)
        self.embedding_model = embedding_model
        self.api_key = resolve_api_key(api_key, base_url=self.base_url, env_var=api_key_env)
        if same_origin(self.base_url, self.embedding_base_url) and embedding_api_key is None:
            self.embedding_api_key = self.api_key
        else:
            self.embedding_api_key = resolve_api_key(
                embedding_api_key,
                base_url=self.embedding_base_url,
                env_var=embedding_api_key_env,
            )
        self.thinking = bool(thinking)

        defaults = qwen3_sampling_defaults(self.thinking)
        self.temperature = defaults["temperature"] if temperature is None else float(temperature)
        self.top_p = defaults["top_p"] if top_p is None else float(top_p)
        self.top_k = defaults["top_k"] if top_k is None else int(top_k)
        self.min_p = defaults["min_p"] if min_p is None else float(min_p)

        if is_qwen3_model(self.model) and self.temperature <= 0.0:
            raise ValueError(
                f"Greedy decoding (temperature={self.temperature}) is forbidden on Qwen3 "
                f"model {self.model!r}; use official sampling defaults "
                "(T=0.6 thinking / T=0.7 non-thinking)."
            )

        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.retry_backoff_s = float(retry_backoff_s)

    @staticmethod
    def _headers_for_key(key: str) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if key and key != "EMPTY":
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def fingerprint(self) -> dict[str, Any]:
        return {
            "client": "ideation_llm",
            "base_url": self.base_url,
            "model": self.model,
            "thinking": self.thinking,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": self.max_tokens,
        }

    def _sampling_payload(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "min_p": self.min_p,
            "max_tokens": self.max_tokens,
        }

    def _build_chat_payload(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> dict[str, Any]:
        payload = {**self._sampling_payload(), "messages": messages}
        if is_qwen3_model(self.model):
            payload["chat_template_kwargs"] = {"enable_thinking": self.thinking}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post_once(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code == 400 and "response_format" in payload:
                fallback = dict(payload)
                fallback.pop("response_format", None)
                resp = client.post(url, json=fallback, headers=headers)
            resp.raise_for_status()
            return resp.json()

    def _complete(
        self, path: str, payload: dict[str, Any], *, json_mode: bool = False, task_tag: str,
        on_retry: Callable[[LLMRequestError], None] | None,
    ) -> LLMResponse:
        start = time.monotonic()
        prompt_tokens = completion_tokens = thinking_chars = 0
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                data = self._post_once(path, payload)
            except httpx.HTTPError as exc:
                last_err = exc
            else:
                # A malformed or truncated generation still consumed tokens.
                usage = data["usage"]
                prompt_tokens += int(usage["prompt_tokens"])
                completion_tokens += int(usage["completion_tokens"])
                choices = data["choices"]
                choice = choices[0] if choices else {}
                # `/completions` choices carry `text` where chat choices carry `message`.
                msg = choice.get("message") or {"content": choice.get("text")}
                reasoning = msg.get("reasoning_content")
                cleaned, chars = strip_thinking(
                    msg.get("content") or "",
                    reasoning_content=reasoning if isinstance(reasoning, str) else None,
                )
                thinking_chars += chars
                try:
                    finish_reason = choice.get("finish_reason")
                    if finish_reason not in (None, "stop"):
                        raise ValueError(f"Incomplete response: finish_reason={finish_reason!r}")
                    if not cleaned:
                        raise ValueError("Empty response after stripping <think> blocks")
                    parsed = extract_json_object(cleaned) if json_mode else None
                except ValueError as exc:
                    last_err = exc
                else:
                    return LLMResponse(
                        text=cleaned,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        latency_s=time.monotonic() - start,
                        thinking_chars=thinking_chars,
                        parsed_json=parsed,
                    )
            if attempt < self.max_retries:
                if on_retry is not None and (prompt_tokens or completion_tokens):
                    # The caller checkpoints this attempt; don't charge it again on return.
                    on_retry(LLMRequestError(
                        f"Attempt {attempt} failed for {task_tag}: {last_err}",
                        usage={"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
                        latency_s=time.monotonic() - start,
                        thinking_chars=thinking_chars,
                    ))
                    prompt_tokens = completion_tokens = thinking_chars = 0
                    start = time.monotonic()
                time.sleep(self.retry_backoff_s * attempt)
        raise LLMRequestError(
            f"Call failed for {task_tag or 'request'} after {self.max_retries} attempts: {last_err}",
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            latency_s=time.monotonic() - start,
            thinking_chars=thinking_chars,
        ) from last_err

    def complete_text(
        self, messages: list[dict[str, str]], *, task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        payload = self._build_chat_payload(messages, json_mode=False)
        return self._complete("/chat/completions", payload, task_tag=task_tag, on_retry=on_retry)

    def complete_json(
        self, messages: list[dict[str, str]], *, task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        payload = self._build_chat_payload(messages, json_mode=True)
        return self._complete("/chat/completions", payload, json_mode=True, task_tag=task_tag, on_retry=on_retry)

    def complete_raw(
        self, prompt: str, *, stop: list[str] | None = None, task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        """Continue a raw text prompt with no chat template (for pre-RLHF base models)."""
        payload = {**self._sampling_payload(), "prompt": prompt}
        if stop:
            payload["stop"] = stop
        return self._complete("/completions", payload, task_tag=task_tag, on_retry=on_retry)

    def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> np.ndarray:
        """Fetch unit L2-normalized embeddings; raises on zero or non-finite vectors."""
        if not self.embedding_model:
            raise ValueError("embedding_model is not configured on IdeationLLMClient")
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        url = f"{self.embedding_base_url}/embeddings"
        headers = self._headers_for_key(self.embedding_api_key)

        all_vecs: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            last_err: Exception | None = None
            data: dict[str, Any] | None = None
            for attempt in range(1, self.max_retries + 1):
                try:
                    with httpx.Client(timeout=self.timeout_s) as client:
                        resp = client.post(
                            url,
                            json={"model": self.embedding_model, "input": batch},
                            headers=headers,
                        )
                        resp.raise_for_status()
                        data = resp.json()
                    break
                except Exception as exc:
                    last_err = exc
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff_s * attempt)
            if data is None:
                raise RuntimeError(
                    f"Embedding call failed after {self.max_retries} attempts: {last_err}"
                ) from last_err

            items = sorted(data["data"], key=lambda item: item["index"])
            if [item["index"] for item in items] != list(range(len(batch))):
                raise ValueError(
                    f"Invalid embedding indices for batch of size {len(batch)}"
                )
            for item in items:
                all_vecs.append(item["embedding"])

        mat = np.asarray(all_vecs, dtype=np.float32)
        if mat.ndim != 2 or mat.shape[0] != len(texts) or mat.shape[1] == 0:
            raise ValueError(f"Unexpected embedding matrix shape: {mat.shape}")
        if not np.all(np.isfinite(mat)):
            raise ValueError("Embedding response contains NaN or Inf values")

        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Embedding response contains zero-norm vector(s)")
        return (mat / norms).astype(np.float32)


class MockIdeationClient:
    """Deterministic offline client for unit tests."""

    def __init__(
        self,
        *,
        model: str = "mock-qwen3-14b",
        embedding_model: str | None = "mock-embed",
        text_fn: Callable[[list[dict[str, str]], str], str] | None = None,
        json_fn: Callable[[list[dict[str, str]], str], dict[str, Any]] | None = None,
        raw_fn: Callable[[str, str], str] | None = None,
        embed_fn: Callable[[list[str]], np.ndarray] | None = None,
        embed_dim: int = 16,
    ) -> None:
        self.model = model
        self.embedding_model = embedding_model
        self._text_fn = text_fn
        self._json_fn = json_fn
        self._raw_fn = raw_fn
        self._embed_fn = embed_fn
        self._embed_dim = embed_dim
        self.text_calls: list[dict[str, Any]] = []
        self.json_calls: list[dict[str, Any]] = []
        self.raw_calls: list[dict[str, Any]] = []
        self.embed_calls: list[list[str]] = []

    def fingerprint(self) -> dict[str, Any]:
        return {
            "client": "mock_ideation",
            "model": self.model,
            "embedding_model": self.embedding_model,
        }

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        self.text_calls.append({"messages": messages, "task_tag": task_tag})
        if self._text_fn is not None:
            raw = self._text_fn(messages, task_tag)
        else:
            raw = f"Premise generated for {task_tag or 'task'}: a concrete dramatic turn."
        cleaned, thinking_chars = strip_thinking(raw)
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        completion_tokens = max(1, len(cleaned.split()))
        return LLMResponse(
            text=cleaned,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_s=0.01,
            thinking_chars=thinking_chars,
        )

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        self.json_calls.append({"messages": messages, "task_tag": task_tag})
        if self._json_fn is not None:
            parsed = self._json_fn(messages, task_tag)
        else:
            parsed = {"ok": True}
        prompt_tokens = sum(len(m.get("content", "").split()) for m in messages)
        return LLMResponse(
            text=str(parsed),
            prompt_tokens=prompt_tokens,
            completion_tokens=24,
            latency_s=0.01,
            thinking_chars=0,
            parsed_json=parsed,
        )

    def complete_raw(
        self,
        prompt: str,
        *,
        stop: list[str] | None = None,
        task_tag: str = "",
        on_retry: Callable[[LLMRequestError], None] | None = None,
    ) -> LLMResponse:
        self.raw_calls.append({"prompt": prompt, "stop": stop, "task_tag": task_tag})
        if self._raw_fn is not None:
            raw = self._raw_fn(prompt, task_tag)
        else:
            raw = f"Premise continued for {task_tag or 'task'}: a concrete dramatic turn."
        cleaned, thinking_chars = strip_thinking(raw)
        return LLMResponse(
            text=cleaned,
            prompt_tokens=len(prompt.split()),
            completion_tokens=max(1, len(cleaned.split())),
            latency_s=0.01,
            thinking_chars=thinking_chars,
        )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        self.embed_calls.append(list(texts))
        if self._embed_fn is not None:
            mat = np.asarray(self._embed_fn(texts), dtype=np.float32)
        else:
            rows = []
            for text in texts:
                digest = hashlib.sha256(text.encode("utf-8")).digest()
                vec = np.frombuffer(digest[: self._embed_dim], dtype=np.uint8).astype(np.float32)
                vec = vec - 127.5
                if np.linalg.norm(vec) <= 1e-12:
                    vec[0] = 1.0
                rows.append(vec)
            mat = np.asarray(rows, dtype=np.float32)
        if not np.all(np.isfinite(mat)):
            raise ValueError("Mock embedding contains NaN or Inf")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError("Mock embedding contains zero-norm vector")
        return (mat / norms).astype(np.float32)
