"""PydanticAI models for the endpoints in models.toml."""

from __future__ import annotations

from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.models import Model, ModelRequestParameters
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.wrapper import WrapperModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings

from writing_assistant.llm.client import ACCOUNT_STATUSES, TIMEOUT, AccountError, LLMClient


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
        if response.model_name:
            self.client.served.setdefault(self.endpoint, set()).add(response.model_name)
        return response


def build_model(client: LLMClient, endpoint: str, *, seed: int | None = None) -> Model:
    """Build a session model; requests share the client's endpoint guard and concurrency cap."""
    ep = client._guard(endpoint)
    headers = client._headers(ep)
    settings = ModelSettings(timeout=ep.get("timeout", TIMEOUT), max_retries=0, extra_body=ep.get("params", {}))
    profile = {"context_window": ep["context_window"]} if "context_window" in ep else {}
    match ep["kind"]:
        case "openai":
            if seed is not None:
                settings["seed"] = seed
            provider = OpenAIProvider(
                base_url=ep["base_url"],
                api_key=headers.get("Authorization", "").removeprefix("Bearer ") or "unused",
            )
            profile.update(openai_chat_thinking_field="reasoning_content", openai_chat_send_back_thinking_parts=False)
            model = OpenAIChatModel(ep["model"], provider=provider, settings=settings, profile=profile)
        case "anthropic":
            base_url = ep.get("base_url")
            provider = AnthropicProvider(
                base_url=base_url.rstrip("/").removesuffix("/v1") if base_url else None,
                api_key=headers.get("x-api-key"),
            )
            model = AnthropicModel(ep["model"], provider=provider, settings=settings, profile=profile)
        case kind:
            raise ValueError(f"endpoint {endpoint!r} is kind {kind!r}, not a chat endpoint")
    return _EndpointModel(model, client, endpoint)
