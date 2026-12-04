import tomllib
from pathlib import Path

MODELS = Path(__file__).resolve().parents[1] / "models.toml"
KINDS = {"openai", "openai-embeddings", "anthropic"}
EMBED_USES = {"embed_semantic", "embed_style"}


def test_models_toml_parses_and_judges_name_endpoints():
    cfg = tomllib.loads(MODELS.read_text())
    endpoints = cfg["endpoints"]
    for name, ep in endpoints.items():
        assert ep["kind"] in KINDS, name
        assert ep["model"], name
        assert ep["kind"] == "anthropic" or ep["base_url"], name
        assert ep.get("thinking") in (None, "trace", "summary"), name
    for profile, uses in cfg["judges"].items():
        for use, endpoint in uses.items():
            if use == "limits":
                continue
            assert endpoint in endpoints, f"judges.{profile}.{use} -> unknown endpoint {endpoint!r}"
            is_embed = endpoints[endpoint]["kind"] == "openai-embeddings"
            assert is_embed == (use in EMBED_USES), f"judges.{profile}.{use} -> {endpoint!r}"
    for name, cast in cfg["cast"].items():
        assert set(cast.values()) <= set(endpoints) and not {"subject", "scripted"} & set(cast), f"cast.{name}"
    for order in ("web", "papers"):
        for provider in cfg["search"][order]:
            assert provider in cfg["search"]["rates"], f"search.{order}: {provider!r} has no rate"


def test_nebius_reasoning_effort_reaches_chat_completions(monkeypatch):
    import asyncio
    import json

    import httpx
    import httpx2
    from pydantic_ai import Agent

    from writing_assistant.llm.client import LLMClient
    from writing_assistant.llm.models import agent_settings, build_model

    requests = []
    response = {
        "id": "stub", "object": "chat.completion", "created": 0, "model": "stub",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}],
    }

    def reply(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return response

    async def check():
        client = LLMClient(MODELS)
        client._agent_http = httpx2.AsyncClient(transport=httpx2.MockTransport(
            lambda req: httpx2.Response(200, json=reply(req))))
        client._http = httpx.AsyncClient(transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=reply(req))))
        try:
            for name in ("nebius-deepseek-v4-pro", "nebius-glm-5.4", "nebius-glm-5.3", "nebius-kimi-k3.1-pro"):
                client.endpoints[name]["base_url"] = "http://127.0.0.1/v1/"
                settings = agent_settings(client, name, max_tokens=200, temperature=0.7)
                result = await Agent(build_model(client, name), model_settings=settings).run("Build a world")
                assert result.output == "Done"
                await client.chat([{"role": "user", "content": "Build a world"}],
                                  endpoint=name, max_tokens=200, temperature=0.7)
        finally:
            await client.aclose()

    monkeypatch.setenv("NEBIUS_API_KEY", "stub")
    asyncio.run(check())
    assert len(requests) == 8
    assert [body.get("reasoning_effort") for body in requests] == ["medium"] * 8
    assert [body.get("stream", False) for body in requests] == [False, True] * 4
