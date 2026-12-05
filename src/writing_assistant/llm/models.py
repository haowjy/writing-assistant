"""PydanticAI models for the endpoints in models.toml."""

from __future__ import annotations

from contextlib import asynccontextmanager

from openai.types.chat import ChatCompletion
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, ModelResponse, repair_messages
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIStreamedResponse
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from writing_assistant.llm.client import ACCOUNT_STATUSES, TIMEOUT, AccountError, LLMClient


def _cost_details(response, details: dict | None) -> dict | None:
    # PydanticAI usage details accept integer counters, not provider USD costs or routing hosts.
    extra: dict[str, object] = {}
    usage = getattr(response, "usage", None)
    for field in ("estimated_cost", "cost"):
        cost = getattr(usage, field, None)
        if type(cost) in (int, float):
            extra["cost_usd"] = cost
            break
    provider = getattr(response, "provider", None)
    if isinstance(provider, str) and provider:
        extra["host"] = provider
    return {**(details or {}), **extra} if extra else details


class _CostedOpenAIStreamedResponse(OpenAIStreamedResponse):
    def _map_chunk_provider_details(self, chunk) -> dict | None:
        return _cost_details(chunk, super()._map_chunk_provider_details(chunk))


class _CostedOpenAIChatModel(OpenAIChatModel):
    _streamed_response_cls = _CostedOpenAIStreamedResponse

    def _process_provider_details(self, response: ChatCompletion) -> dict:
        return _cost_details(response, super()._process_provider_details(response)) or {}


class _EndpointModel(WrapperModel):
    def __init__(self, model: Model, client: LLMClient, endpoint: str) -> None:
        super().__init__(model)
        self.client, self.endpoint = client, endpoint

    @asynccontextmanager
    async def _request_slot(self):
        self.client._guard(self.endpoint)
        async with self.client._slot(self.endpoint):
            try:
                yield
            except ModelHTTPError as exc:
                if exc.status_code in ACCOUNT_STATUSES:
                    raise AccountError(f"HTTP {exc.status_code} from {self.endpoint}") from exc
                raise

    def _track(self, response: ModelResponse | StreamedResponse) -> None:
        if (cost := (response.provider_details or {}).get("cost_usd")) is not None:
            self.client.spent[self.endpoint] = self.client.spent.get(self.endpoint, 0.0) + cost
        if response.model_name:
            self.client.served.setdefault(self.endpoint, set()).add(response.model_name)

    async def request(self, messages, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters):
        # Leave the longer idle budget for requests that cannot send intermediate chunks.
        settings = {"timeout": TIMEOUT, **(self.settings or {}), **(model_settings or {})}
        async with self._request_slot():
            response = await super().request(messages, settings, model_request_parameters)
        self._track(response)
        return response

    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, run_context=None):
        async with self._request_slot():
            async with super().request_stream(messages, model_settings, model_request_parameters, run_context) as stream:
                yield stream
        self._track(stream)


def build_model(client: LLMClient, endpoint: str, *, seed: int | None = None) -> Model:
    """Build a session model; requests share the client's endpoint guard and concurrency cap."""
    ep = client._guard(endpoint)
    headers = client._headers(ep)
    settings = ModelSettings(max_retries=0, extra_body=ep.get("params", {}))
    if "timeout" in ep:
        settings["timeout"] = ep["timeout"]
    if ep["kind"] == "openai" and seed is not None:
        settings["seed"] = seed
    key = headers.get("Authorization", "").removeprefix("Bearer ") or headers.get("x-api-key")
    model = _adapter(ep, key, settings=settings, http_client=client.agent_http())
    return _EndpointModel(model, client, endpoint)


def _adapter(ep: dict, api_key: str | None, *, settings: ModelSettings | None = None, http_client=None) -> Model:
    profile = {"context_window": ep["context_window"]} if "context_window" in ep else {}
    match ep["kind"]:
        case "openai":
            provider = OpenAIProvider(base_url=ep["base_url"], api_key=api_key or "unused", http_client=http_client)
            profile["openai_chat_thinking_field"] = "reasoning_content"
            return _CostedOpenAIChatModel(ep["model"], provider=provider, settings=settings, profile=profile)
        case "anthropic":
            base_url = ep.get("base_url")
            provider = AnthropicProvider(
                base_url=base_url.rstrip("/").removesuffix("/v1") if base_url else None,
                api_key=api_key,
                http_client=http_client,
            )
            return AnthropicModel(ep["model"], provider=provider, settings=settings, profile=profile)
        case kind:
            raise ValueError(f"model {ep['model']!r} is kind {kind!r}, not a chat model")


def prepare_context(client: LLMClient, endpoint: str, history: list[ModelMessage]) -> list[ModelMessage]:
    """Run PydanticAI's preparation for display only, with no credentials or request."""
    model = _adapter(client._endpoint(endpoint), "unused")
    return repair_messages(model.prepare_messages(repair_messages(history)))


def agent_settings(
    client: LLMClient, endpoint: str, *, max_tokens: int, temperature: float, session_id: str | None = None,
) -> ModelSettings:
    """Sampling settings the endpoint supports."""
    ep = client.endpoints[endpoint]
    settings = ModelSettings(max_tokens=max_tokens)
    if ep["kind"] != "anthropic":
        settings["temperature"] = temperature
    if session_id and "openrouter.ai" in ep.get("base_url", ""):
        extra_body = dict(ep.get("params", {}))
        extra_body.setdefault("session_id", session_id)
        extra_body.setdefault("prompt_cache_key", session_id)
        settings["extra_body"] = extra_body
    return settings
