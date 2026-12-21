"""Pluggable OpenAI-compatible JSON annotator client + deterministic CPU mock."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from typing import Any, Protocol

import httpx


class AnnotatorClient(Protocol):
    """Minimal protocol for a JSON-returning LLM annotator."""

    model: str

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Return a parsed JSON object from an LLM call."""
        ...


class TextClient(Protocol):
    """Minimal protocol for a prose/text-returning LLM writer."""

    model: str

    def complete_text(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> str:
        """Return generated text from an LLM call."""
        ...


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strictly extract a JSON object from raw model output.

    Tries:
    1. Direct json.loads
    2. Fenced ```json ... ``` block
    3. Balanced top-level `{ ... }` span scan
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

    # 1. Direct parse
    try:
        parsed = _as_dict(json.loads(text))
        if parsed is not None:
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown code fence
    for m in re.finditer(r"```(?:json)?\s*([\[{].*?[\]}])\s*```", text, re.DOTALL):
        try:
            parsed = _as_dict(json.loads(m.group(1)))
            if parsed is not None:
                return parsed
        except json.JSONDecodeError:
            continue

    # 3. Balanced brace scan respecting string literals
    start = text.find("{")
    while start != -1:
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : idx + 1]
                        try:
                            parsed = _as_dict(json.loads(candidate))
                            if parsed is not None:
                                return parsed
                        except json.JSONDecodeError:
                            break
                        break
        start = text.find("{", start + 1)

    raise ValueError(f"Could not parse a JSON object from response: {text[:240]!r}")


class OpenAICompatClient:
    """OpenAI-compatible `/chat/completions` JSON annotator with strict parsing & retries."""

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 8192,
        timeout_s: float = 300.0,
        max_retries: int = 3,
        retry_backoff_s: float = 2.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = (
            api_key
            or os.environ.get("ANNOTATOR_API_KEY")
            or (os.environ.get("OPENAI_API_KEY") if self.base_url == "https://api.openai.com/v1" else None)
            or "EMPTY"
        )
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s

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
        if choice.get("finish_reason") not in (None, "stop"):
            raise ValueError(f"Incomplete response: {choice['finish_reason']}")
        content = choice["message"].get("content") or ""
        if not content.strip():
            raise ValueError("Empty response from endpoint")
        return content

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        del expected_schema  # Schema guidance is already inside messages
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
        expected_schema: dict[str, Any] | None = None,
    ) -> str:
        del expected_schema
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


class MockAnnotatorClient:
    """Deterministic CPU-only mock annotator for offline testing of both harnesses.

    Uses `expected_schema` to return schema-valid StoryScope feature assignments or
    ConStory-Checker span-quoted consistency JSON without touching any GPU or network.
    """

    def __init__(self, *, model: str = "mock-cpu-annotator", inject_constory_error: bool = True) -> None:
        self.model = model
        self.inject_constory_error = inject_constory_error
        self.call_count = 0

    def _seed_int(self, key: str) -> int:
        return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        task_tag: str = "",
        expected_schema: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.call_count += 1
        user_text = "\n".join(m.get("content", "") for m in messages if m.get("role") == "user")
        schema = expected_schema or {}
        kind = schema.get("kind")

        if kind == "storyscope_dimension":
            out: dict[str, Any] = {}
            story_digest = hashlib.sha256(user_text.encode("utf-8")).hexdigest()[:12]
            for feat in schema["features"]:
                fid = feat["id"]
                ftype = feat["type"]
                allowed = [str(v) for v in feat.get("values", [])]
                h = self._seed_int(f"{story_digest}:{fid}")
                if not allowed:
                    out[fid] = "n/a"
                elif ftype == "multi_select":
                    pick = allowed[h % len(allowed)]
                    out[fid] = [pick]
                elif ftype == "scale":
                    val = allowed[h % len(allowed)]
                    m = re.match(r"^(\d+)", val)
                    out[fid] = int(m.group(1)) if m else val
                else:
                    out[fid] = allowed[h % len(allowed)]
            return out

        if kind == "constory_category":
            sub_keys: list[str] = list(schema["sub_criteria"])
            story_text: str = schema.get("story_text", "")
            category: str = schema.get("category", "")
            out = {k: [] for k in sub_keys}

            if self.inject_constory_error and category == "timeline_plot" and story_text:
                # Pick a real verbatim sentence from the late third of the story so
                # quote verification and positional tracking are exercised end-to-end.
                sentences = [
                    s.strip()
                    for s in re.split(r"(?<=[.!?])\s+", story_text.strip())
                    if len(s.strip()) >= 20
                ]
                if len(sentences) >= 2:
                    early_quote = sentences[0]
                    late_quote = sentences[-1]
                    # Deliberately return the upstream prompt alias `duration_contradictions`
                    # to verify alias normalization into `duration_timeline_contradictions`.
                    out.pop("duration_timeline_contradictions", None)
                    out["duration_contradictions"] = [
                        {
                            "exact_quote": late_quote,
                            "location": "Late section",
                            "contradiction_pair": early_quote,
                            "contradiction_location": "Opening section",
                            "error_element": "mock timeline span",
                            "error_category": "duration_error",
                            "context": "Synthetic mock contradiction for CPU verification.",
                        }
                    ]
            return out

        raise ValueError(f"MockAnnotatorClient received unsupported expected_schema={schema!r}")
