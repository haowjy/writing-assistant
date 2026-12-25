"""Free Tinker client shared by judge scoring and passage generation."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any


TINKER_FREE_MODEL_ID: str = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
DEFAULT_TINKER_ENV_PATH: Path = Path(__file__).resolve().parents[3] / ".env"


def assert_safe_tinker_free_model(model_id: str) -> str:
    """Fail-closed billing guard: allow ONLY ':free' Tinker SDK base_model IDs ($0)."""
    cleaned = (model_id or "").strip()
    lowered = cleaned.lower()
    if not cleaned:
        raise ValueError("Refusing empty Tinker model_id: tinker_free requires a ':free' model ID.")
    if "://" in cleaned or "fireworks" in lowered or "/v1" in lowered:
        raise ValueError(
            f"Refusing remote HTTP/Fireworks endpoint {model_id!r}: tinker_free uses Tinker Free SDK only."
        )
    if not cleaned.endswith(":free"):
        raise ValueError(
            f"Refusing non-free Tinker model {model_id!r}: tinker_free strictly requires a ':free' model ID."
        )
    return cleaned


def resolve_tinker_api_key(env_path: Path | None = None, *, fallback: Path = DEFAULT_TINKER_ENV_PATH) -> str:
    """Resolve TINKER_API_KEY from environment or repo `.env`."""
    existing = os.environ.get("TINKER_API_KEY", "").strip()
    if existing:
        return existing

    candidates = [env_path] if env_path is not None else [Path.cwd() / ".env", fallback]
    for path in candidates:
        if path is None or not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or not line.startswith("TINKER_API_KEY="):
                continue
            val = line.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                os.environ["TINKER_API_KEY"] = val
                return val

    raise RuntimeError(f"TINKER_API_KEY not found in environment or {env_path or fallback}.")


def extract_inkling_parsed_response(parsed_result: Any) -> tuple[str, str]:
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    for msg in getattr(parsed_result, "messages", ()) or ():
        content = getattr(msg, "content", None)
        if content is None:
            continue
        cls_name = type(content).__name__
        text_val = getattr(content, "text", None)
        if not isinstance(text_val, str):
            continue
        if cls_name == "Text":
            text_parts.append(text_val)
        elif cls_name == "Thinking":
            thinking_parts.append(text_val)
    return "\n".join(text_parts).strip(), "\n".join(thinking_parts).strip()


FATAL_HTTP_STATUS_CODES: frozenset[int] = frozenset({400, 401, 402, 403, 404, 422})


class InklingClient:
    temperature = 1.0
    env_fallback = DEFAULT_TINKER_ENV_PATH

    def __init__(self, *, model_id: str, effort: float) -> None:
        self.model_id = assert_safe_tinker_free_model(model_id)
        self.effort = float(effort)
        self._service_client: Any = None
        self._sampling_client: Any = None
        self._renderer: Any = None
        self._stop: Any = None

    async def initialize(self) -> None:
        model_id = assert_safe_tinker_free_model(self.model_id)
        if os.environ.get("TINKER_BASE_URL"):
            raise ValueError("Unset TINKER_BASE_URL: free sampling requires the default Tinker endpoint.")
        resolve_tinker_api_key(fallback=self.env_fallback)
        import tinker
        import tml_renderers.renderers as tr_renderers

        self._renderer = tr_renderers.Inkling2(effort=self.effort)
        self._stop = self._renderer.stop()
        self._service_client = tinker.ServiceClient()
        self._sampling_client = await self._service_client.create_sampling_client(base_model=model_id)

    async def _prepare_sample(
        self, messages: list[dict[str, str]], max_tokens: int
    ) -> tuple[Any, Any, Any]:
        if self._sampling_client is None or self._renderer is None:
            await self.initialize()

        import tinker
        import tml_renderers.chat as tr_chat
        import tml_renderers.tinker as tr_tinker

        tml_msgs = []
        for m in messages:
            role = m["role"]
            if role == "system":
                author = tr_chat.Author(tr_chat.AuthorKind.System)
            elif role == "user":
                author = tr_chat.Author(tr_chat.AuthorKind.User)
            else:
                raise ValueError(f"Unsupported role: {role!r}")
            tml_msgs.append(tr_chat.Message(tr_chat.Text(m["content"]), author))

        spans, parser = self._renderer.render_for_completion(tml_msgs)
        model_input = tr_tinker.token_spans_to_tinker_model_input(spans)
        params = tinker.types.SamplingParams(
            max_tokens=max_tokens,
            temperature=self.temperature,
            stop=self._stop,
        )
        return model_input, parser, params

    async def sample_text(self, messages: list[dict[str, str]], *, max_tokens: int = 4096, max_api_retries: int = 5) -> str:
        model_input, parser, params = await self._prepare_sample(messages, max_tokens)
        import tml_renderers.parse_errors as tr_parse_errors

        last_err: Exception | None = None
        for attempt in range(max_api_retries):
            try:
                resp = await self._sampling_client.sample(
                    prompt=model_input,
                    num_samples=1,
                    sampling_params=params,
                )
                tokens = list(resp.sequences[0].tokens)
                try:
                    parsed = parser.parse_tokens(tokens)
                    final_text, _ = extract_inkling_parsed_response(parsed)
                    return final_text
                except tr_parse_errors.ParseError:
                    return ""
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code in FATAL_HTTP_STATUS_CODES:
                    raise RuntimeError(f"Fatal Tinker HTTP {status_code}: {exc}") from exc
                last_err = exc
                if attempt + 1 < max_api_retries:
                    await asyncio.sleep(min(2.0**attempt, 16.0))
        raise RuntimeError(f"Tinker Free sample failed after {max_api_retries} attempts: {last_err!r}") from last_err
