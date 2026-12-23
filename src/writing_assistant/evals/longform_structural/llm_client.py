"""Pluggable OpenAI-compatible JSON annotator and text writer clients."""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol

import httpx


class AnnotatorClient(Protocol):
    """Minimal protocol for a JSON-returning LLM annotator."""

    model: str

    def fingerprint(self) -> dict[str, Any]:
        """Return cache-relevant client configuration for checkpoint keys."""
        ...

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> dict[str, Any]:
        """Return a parsed JSON object from an LLM call."""
        ...


class TextClient(Protocol):
    """Minimal protocol for a prose/text-returning LLM writer."""

    model: str

    def fingerprint(self) -> dict[str, Any]:
        """Return cache-relevant client configuration for checkpoint keys."""
        ...

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> str:
        """Return generated text from an LLM call."""
        ...


def resolve_api_key(
    api_key: str | None,
    *,
    base_url: str,
    env_var: str = "ANNOTATOR_API_KEY",
) -> str:
    """Resolve an API key from explicit arg, role-specific env var, or OpenAI fallback."""
    clean_url = base_url.rstrip("/")
    return (
        api_key
        or os.environ.get(env_var)
        or (os.environ.get("OPENAI_API_KEY") if clean_url == "https://api.openai.com/v1" else None)
        or "EMPTY"
    )


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strictly extract a JSON object from raw model output.

    Accepts plain JSON, Markdown fences, or surrounding explanatory text.
    Unwraps single-element `[ {...} ]` wrappers if returned by JSON mode.
    """
    text = raw_text.strip()
    if not text:
        raise ValueError("Empty response from annotator")

    def _as_dict(obj: Any) -> dict[str, Any] | None:
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
            return obj[0]
        return None

    # Decode the outer value once. Scanning again inside a broken object or
    # multi-item array can turn a partial annotation into a completed checkpoint.
    start = re.search(r"[\[{]", text)
    if start:
        value, end = json.JSONDecoder().raw_decode(text, start.start())
        parsed = _as_dict(value)
        if parsed is not None and not re.search(r"[\[\]{}]", text[end:]):
            return parsed

    raise ValueError(f"Could not parse a JSON object from response: {text[:240]!r}")


class OpenAICompatClient:
    """OpenAI-compatible `/chat/completions` client with strict JSON parsing & retries."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        api_key_env: str = "ANNOTATOR_API_KEY",
        temperature: float = 0.0,
        max_tokens: int = 8192,
        timeout_s: float = 300.0,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = resolve_api_key(api_key, base_url=self.base_url, env_var=api_key_env)
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s

    def fingerprint(self) -> dict[str, Any]:
        return {
            "client": "openai_compat",
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

    def _post_chat_once(
        self,
        messages: list[dict[str, str]],
        *,
        json_mode: bool,
    ) -> str:
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, json=payload, headers=headers)
            if resp.status_code == 400 and "response_format" in payload:
                # Some local OpenAI-compatible servers reject response_format; retry once without it.
                fallback_payload = dict(payload)
                fallback_payload.pop("response_format", None)
                resp = client.post(url, json=fallback_payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") != "stop":
            raise ValueError(f"Incomplete response: {choice.get('finish_reason')}")
        content = choice["message"].get("content") or ""
        if not content.strip():
            raise ValueError("Empty response from endpoint")
        return content

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                content = self._post_chat_once(messages, json_mode=True)
                return extract_json_object(content)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
        raise RuntimeError(
            f"Annotator call failed for {task_tag or 'request'} after {self.max_retries} attempts: {last_err}"
        ) from last_err

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
    ) -> str:
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                return self._post_chat_once(messages, json_mode=False)
            except Exception as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff_s * attempt)
        raise RuntimeError(
            f"Writer call failed for {task_tag or 'request'} after {self.max_retries} attempts: {last_err}"
        ) from last_err
