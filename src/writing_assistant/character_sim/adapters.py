"""Narrow actor-generation adapters taking RenderedPrompt only (never WorldLedger).

Enforces:
- Local-only endpoint guard on OpenAICompatAdapter (localhost, 127.0.0.1, ::1,
  minibox, *.ts.net) so Phase-1 runs never incur paid remote API spend.
- Official Qwen3 non-greedy defaults (thinking T=0.6/top_p=0.95/top_k=20;
  non-thinking T=0.7/top_p=0.8/top_k=20) and rejects greedy T<=0 on Qwen3 models.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable
from urllib.parse import urlparse

from writing_assistant.character_sim.observer import RenderedPrompt
from writing_assistant.character_sim.turn_parser import TURN_END_MARKER

LOCAL_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1", "minibox"})


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int | None = 20
    max_tokens: int = 512
    thinking: bool = False
    presence_penalty: float = 0.0
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def qwen3_thinking(cls, *, max_tokens: int = 512) -> SamplingConfig:
        return cls(temperature=0.6, top_p=0.95, top_k=20, max_tokens=max_tokens, thinking=True)

    @classmethod
    def qwen3_non_thinking(cls, *, max_tokens: int = 512) -> SamplingConfig:
        return cls(temperature=0.7, top_p=0.8, top_k=20, max_tokens=max_tokens, thinking=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "max_tokens": self.max_tokens,
            "thinking": self.thinking,
            "presence_penalty": self.presence_penalty,
            "extra_body": dict(self.extra_body),
        }

    def sampling_hash(self) -> str:
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class AdapterResponse:
    raw_text: str
    finish_reason: str | None = "stop"
    reasoning: str | None = None
    usage: dict[str, int] = field(default_factory=dict)


@runtime_checkable
class ActorAdapter(Protocol):
    model_id: str

    def generate(
        self,
        prompt: RenderedPrompt,
        sampling: SamplingConfig,
        seed: int,
    ) -> AdapterResponse: ...


def validate_local_url(base_url: str, *, allow_remote_test: bool = False) -> str:
    """Reject non-local endpoints unless allow_remote_test=True (unit tests only)."""
    parsed = urlparse(base_url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid endpoint URL: {base_url!r}")
    host = parsed.hostname.lower()
    is_local = host in LOCAL_HOSTS or host.endswith(".ts.net")
    if not is_local and not allow_remote_test:
        raise ValueError(
            f"Refusing non-local endpoint {base_url!r} (host={host!r}); "
            "only localhost, 127.0.0.1, ::1, minibox, or *.ts.net are allowed."
        )
    return base_url.rstrip("/")


def validate_sampling_for_model(model_id: str, sampling: SamplingConfig) -> None:
    """Enforce official Qwen3 non-greedy decoding defaults."""
    lower = model_id.lower()
    if ("qwen3" in lower or "qwen-3" in lower) and sampling.temperature <= 0.0:
        raise ValueError(
            f"Greedy decoding (temperature={sampling.temperature}) is rejected for {model_id!r}; "
            "use official non-greedy Qwen3 defaults (thinking T=0.6/top_p=0.95/top_k=20, "
            "non-thinking T=0.7/top_p=0.8/top_k=20)."
        )


class OpenAICompatAdapter:
    """OpenAI-compatible HTTP adapter supporting both /chat/completions and raw /completions."""

    def __init__(
        self,
        *,
        base_url: str,
        model_id: str,
        api_key: str = "EMPTY",
        timeout: float = 120.0,
        allow_remote_test: bool = False,
        http_client: Any = None,
    ) -> None:
        self.base_url = validate_local_url(base_url, allow_remote_test=allow_remote_test)
        self.model_id = model_id
        self.api_key = api_key
        self.timeout = timeout
        self._http_client = http_client

    def _build_payload(
        self,
        prompt: RenderedPrompt,
        sampling: SamplingConfig,
        seed: int,
    ) -> tuple[str, dict[str, Any]]:
        payload: dict[str, Any] = {
            "model": self.model_id,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "max_tokens": sampling.max_tokens,
            "seed": seed,
            "stop": list(prompt.stop_sequences),
        }
        if sampling.top_k is not None:
            payload["top_k"] = sampling.top_k
        if sampling.presence_penalty:
            payload["presence_penalty"] = sampling.presence_penalty
        if sampling.extra_body:
            payload.update(sampling.extra_body)

        if prompt.mode == "base":
            payload["prompt"] = prompt.prompt_text
            return f"{self.base_url}/completions", payload

        payload["messages"] = list(prompt.messages)
        if "qwen3" in self.model_id.lower() or "qwen-3" in self.model_id.lower():
            kwargs = dict(payload.get("chat_template_kwargs", {}))
            kwargs.setdefault("enable_thinking", sampling.thinking)
            payload["chat_template_kwargs"] = kwargs
        return f"{self.base_url}/chat/completions", payload

    def generate(
        self,
        prompt: RenderedPrompt,
        sampling: SamplingConfig,
        seed: int,
    ) -> AdapterResponse:
        validate_sampling_for_model(self.model_id, sampling)
        url, payload = self._build_payload(prompt, sampling, seed)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        if self._http_client is not None:
            resp = self._http_client.post(url, json=payload, headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            data = resp.json()
        else:
            import httpx

            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()

        choices = data.get("choices") or []
        if not choices:
            return AdapterResponse(raw_text="", finish_reason="empty", usage=dict(data.get("usage") or {}))

        choice = choices[0]
        finish_reason = choice.get("finish_reason")
        usage = {str(k): int(v) for k, v in (data.get("usage") or {}).items() if isinstance(v, int)}

        if prompt.mode == "base":
            raw_text = str(choice.get("text") or "")
            return AdapterResponse(raw_text=raw_text, finish_reason=finish_reason, reasoning=None, usage=usage)

        message = choice.get("message") or {}
        raw_text = str(message.get("content") or "")
        reasoning = message.get("reasoning_content") or message.get("reasoning")
        return AdapterResponse(
            raw_text=raw_text,
            finish_reason=finish_reason,
            reasoning=None if reasoning is None else str(reasoning),
            usage=usage,
        )


class ScriptedAdapter:
    """Deterministic CPU adapter driven by per-actor response queues or a callback."""

    def __init__(
        self,
        *,
        model_id: str = "scripted-test",
        responses: Mapping[str, Sequence[str | AdapterResponse]] | None = None,
        callback: Callable[[RenderedPrompt, SamplingConfig, int], str | AdapterResponse] | None = None,
    ) -> None:
        self.model_id = model_id
        self._queues: dict[str, list[str | AdapterResponse]] = {
            k: list(v) for k, v in (responses or {}).items()
        }
        self._callback = callback
        self.calls: list[tuple[RenderedPrompt, SamplingConfig, int]] = []

    def generate(
        self,
        prompt: RenderedPrompt,
        sampling: SamplingConfig,
        seed: int,
    ) -> AdapterResponse:
        self.calls.append((prompt, sampling, seed))
        if self._callback is not None:
            out = self._callback(prompt, sampling, seed)
        else:
            queue = self._queues.get(prompt.actor_id)
            if not queue:
                raise RuntimeError(f"ScriptedAdapter exhausted for actor_id={prompt.actor_id!r}")
            out = queue.pop(0)
        if isinstance(out, AdapterResponse):
            return out
        return AdapterResponse(raw_text=out, finish_reason="stop")


class MockAdapter:
    """Simple deterministic adapter returning valid single-speaker turns for CPU tests."""

    def __init__(self, *, model_id: str = "mock-local", template: str | None = None) -> None:
        self.model_id = model_id
        self.template = template
        self.calls: list[tuple[RenderedPrompt, SamplingConfig, int]] = []

    def generate(
        self,
        prompt: RenderedPrompt,
        sampling: SamplingConfig,
        seed: int,
    ) -> AdapterResponse:
        self.calls.append((prompt, sampling, seed))
        if self.template is not None:
            body = self.template.format(actor_name=prompt.actor_name, actor_id=prompt.actor_id, seed=seed)
        else:
            body = f"I hold my ground and watch the room carefully (seed={seed})."
        raw = f"{body}\n{TURN_END_MARKER}" if prompt.mode == "base" else (
            f"<<<TURN: {prompt.actor_name}>>>\n{body}\n{TURN_END_MARKER}"
        )
        return AdapterResponse(raw_text=raw, finish_reason="stop")
