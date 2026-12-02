"""PydanticAI models for the endpoints in models.toml."""

from __future__ import annotations

from openai.types.chat import ChatCompletion
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage, repair_messages
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from writing_assistant.llm.client import ACCOUNT_STATUSES, TIMEOUT, AccountError, LLMClient


class _CostedOpenAIChatModel(OpenAIChatModel):
    def _process_provider_details(self, response: ChatCompletion) -> dict:
        details = super()._process_provider_details(response) or {}
        # PydanticAI usage details accept integer counters, not DeepInfra's USD estimate.
        cost = getattr(response.usage, "estimated_cost", None)
        if type(cost) in (int, float):
            details["cost_usd"] = cost
        return details


class _EndpointModel(WrapperModel):
    def __init__(self, model: Model, client: LLMClient, endpoint: str) -> None:
        super().__init__(model)
        self.client, self.endpoint = client, endpoint

    async def request(self, messages, model_settings: ModelSettings | None, model_request_parameters: ModelRequestParameters):
        self.client._guard(self.endpoint)
        async with self.client._slot(self.endpoint):
            try:
                response = await super().request(messages, model_settings, model_request_parameters)
            except ModelHTTPError as exc:
                if exc.status_code in ACCOUNT_STATUSES:
                    raise AccountError(f"HTTP {exc.status_code} from {self.endpoint}") from exc
                raise
        if (cost := (response.provider_details or {}).get("cost_usd")) is not None:
            self.client.spent[self.endpoint] = self.client.spent.get(self.endpoint, 0.0) + cost
        if response.model_name:
            self.client.served.setdefault(self.endpoint, set()).add(response.model_name)
        return response


def build_model(client: LLMClient, endpoint: str, *, seed: int | None = None) -> Model:
    """Build a session model; requests share the client's endpoint guard and concurrency cap."""
    ep = client._guard(endpoint)
    headers = client._headers(ep)
    settings = ModelSettings(timeout=ep.get("timeout", TIMEOUT), max_retries=0, extra_body=ep.get("params", {}))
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
            profile.update(openai_chat_thinking_field="reasoning_content", openai_chat_send_back_thinking_parts=False)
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
    model = _adapter(client._endpoint(endpoint), "unused", http_client=client.agent_http())
    return repair_messages(model.prepare_messages(repair_messages(history)))


def agent_settings(client: LLMClient, endpoint: str, *, max_tokens: int, temperature: float) -> ModelSettings:
    """Sampling settings the endpoint supports."""
    settings = ModelSettings(max_tokens=max_tokens)
    if client.endpoints[endpoint]["kind"] != "anthropic":
        settings["temperature"] = temperature
    return settings
