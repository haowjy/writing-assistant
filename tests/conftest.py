"""Fakes shared by every package's tests: no network, no GPU.

- `fake_llm(replies, ...)` -> FakeLLM, the `LLMClient` surface (`config`, `endpoints`, `chat`,
  `embed`) over the repository's models.toml.
- `fake_provider(...)` -> FakeProvider, a search `Provider`.
- `fake_turn(replies, tools)` -> a `Turn` over the actor harness and a FakeLLM.
- `killed(*argv)` runs `wa-bench` until a scripted reply raises `killed.Killed`.
"""

from __future__ import annotations

import asyncio
import gc
import hashlib
import json
import tomllib
from collections.abc import Callable
from contextlib import asynccontextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from time import sleep
from typing import Any
from urllib.parse import parse_qs, urlsplit

from datetime import UTC, datetime

import numpy as np
import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ThinkingPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models import CompletedStreamedResponse
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.usage import RequestUsage


from writing_assistant import harness
from writing_assistant.episode import CallRecord
from writing_assistant.episode.tools import ToolFactory
from writing_assistant.llm.client import split_reasoning
from writing_assistant.run import Binding
from writing_assistant.suites import SUBJECT
from writing_assistant.search.providers import Doc, Hit

MODELS_TOML = Path(__file__).resolve().parents[1] / "models.toml"

# A scripted reply: plain text, or {"text": ..., "tool_calls": [{"name": ..., "arguments": {...}}],
# "finish": ...}, or a callable (messages, tools, endpoint) -> one of those. Text goes through the
# real client's reasoning split, so "<think>...</think>" lands in `reasoning`.
Reply = str | dict[str, Any] | Callable[[list[dict], list[dict] | None, str], Any]


class _ScriptedModel(FunctionModel):
    @asynccontextmanager
    async def request_stream(self, messages, model_settings, model_request_parameters, run_context=None):
        response = await self.request(messages, model_settings, model_request_parameters)
        yield CompletedStreamedResponse(response, model_request_parameters=model_request_parameters, replay_events=True)


class FakeLLM:
    """Scripted `LLMClient`. `replies` is one queue, or a dict endpoint -> queue."""

    def __init__(
        self,
        replies: list[Reply] | dict[str, list[Reply]] = (),
        *,
        vectors: dict[str, list[float]] | None = None,
        dim: int = 16,
    ) -> None:
        self.replies = {k: list(v) for k, v in replies.items()} if isinstance(replies, dict) else list(replies)
        self.vectors = vectors or {}
        self.dim = dim
        self.config = tomllib.loads(MODELS_TOML.read_text())
        self.endpoints = self.config["endpoints"]
        self.requests: list[dict[str, Any]] = []  # every chat() call, for prompt assertions
        self.spent: dict[str, float] = {}
        self.served: dict[str, set[str]] = {}

    async def aclose(self) -> None:
        pass

    def sharing(self) -> FakeLLM:
        return self

    def _next(self, endpoint: str) -> Reply:
        queue = self.replies[endpoint] if isinstance(self.replies, dict) else self.replies
        if not queue:
            raise AssertionError(f"FakeLLM ran out of scripted replies for {endpoint!r}")
        return queue.pop(0)

    async def chat(self, messages, tools=None, *, endpoint, temperature, max_tokens, seed=None, params=None) -> CallRecord:
        return self.replies_for_model(messages, tools, endpoint, {"temperature": temperature, "max_tokens": max_tokens})

    def replies_for_model(self, messages, tools, endpoint, settings) -> CallRecord:
        self.requests.append({"messages": list(messages), "tools": tools, "endpoint": endpoint,
                              "temperature": settings.get("temperature"), "max_tokens": settings.get("max_tokens")})
        reply = self._next(endpoint)
        if callable(reply):
            reply = reply(messages, tools, endpoint)
        if isinstance(reply, str):
            reply = {"text": reply}
        calls = [
            {"id": c.get("id", f"call_{i}"), "name": c["name"], "arguments": c.get("arguments", {})}
            for i, c in enumerate(reply.get("tool_calls", []))
        ]
        text, reasoning = split_reasoning(reply.get("text", ""))
        return CallRecord(
            endpoint=endpoint,
            response=text,
            tool_calls=calls,
            tools_advertised=[t["name"] for t in tools or []],
            usage={"input_tokens": sum(len(str(m.get("content") or "")) for m in messages), "output_tokens": len(text)},
            finish_reason=reply.get("finish", "tool_calls" if calls else "stop"),
            reasoning=reasoning,
        )

    def model(self, endpoint: str) -> FunctionModel:
        def complete(messages, info):
            settings = info.model_settings or {}
            sent = []
            for message in messages:
                for part in message.parts:
                    role = {"system-prompt": "system", "user-prompt": "user", "text": "assistant",
                            "tool-return": "tool", "retry-prompt": "tool"}.get(part.part_kind)
                    if role:
                        content = part.model_response_str() if isinstance(part, ToolReturnPart) else part.content
                        sent.append({"role": role, "content": content})
            tools = [{"name": t.name, "description": t.description, "parameters": t.parameters_json_schema}
                     for t in info.function_tools]
            rec = self.replies_for_model(sent, tools, endpoint, settings)
            parts = [ThinkingPart(rec.reasoning)] if rec.reasoning else []
            if rec.response or not rec.tool_calls:
                parts.append(TextPart(rec.response))
            parts += [ToolCallPart(c["name"], c["arguments"], c["id"]) for c in rec.tool_calls]
            return ModelResponse(
                parts=parts, finish_reason="tool_call" if rec.finish_reason == "tool_calls" else rec.finish_reason,
                usage=RequestUsage(input_tokens=rec.usage["input_tokens"], output_tokens=rec.usage["output_tokens"]),
                timestamp=datetime(2026, 1, 1, tzinfo=UTC),
            )
        return _ScriptedModel(complete, profile={"context_window": self.endpoints[endpoint].get("context_window", 131072)})

    async def embed(self, texts: list[str], *, endpoint: str) -> np.ndarray:
        """`vectors[text]` when given, else a unit vector seeded by (endpoint, text): same text, same vector."""
        rows = []
        for t in texts:
            if t in self.vectors:
                rows.append(np.asarray(self.vectors[t], dtype=np.float32))
                continue
            seed = int.from_bytes(hashlib.sha256(f"{endpoint}\0{t}".encode()).digest()[:8], "big")
            v = np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)
            rows.append(v / np.linalg.norm(v))
        return np.stack(rows) if rows else np.zeros((0, self.dim), dtype=np.float32)


class FakeProvider:
    """Scripted `Provider`. `fetch` returns None for unknown ids, as a blocked upstream does."""

    def __init__(
        self,
        name: str = "fake",
        kind: str = "web",
        *,
        hits: dict[str, list[Hit]] | None = None,
        docs: dict[str, Doc] | None = None,
        delay: float = 0.0,
    ) -> None:
        self.name, self.kind = name, kind
        self.hits, self.docs, self.delay = hits or {}, docs or {}, delay
        self.searches: list[tuple[str, dict]] = []  # upstream calls, for coalescing tests
        self.fetches: list[str] = []

    async def search(self, query: str, **facets: Any) -> list[Hit]:
        self.searches.append((query, facets))
        await asyncio.sleep(self.delay)
        return list(self.hits.get(query, []))

    async def fetch(self, canonical_id: str) -> Doc | None:
        self.fetches.append(canonical_id)
        await asyncio.sleep(self.delay)
        return self.docs.get(canonical_id)


@pytest.fixture
def fake_llm(monkeypatch):
    real_builder = harness.build_model

    def build(client, endpoint, *, seed=None):
        return client.model(endpoint) if isinstance(client, FakeLLM) else real_builder(client, endpoint, seed=seed)

    monkeypatch.setattr(harness, "build_model", build)
    return FakeLLM


@pytest.fixture
def fake_provider():
    return FakeProvider


@pytest.fixture
def fake_turn(fake_llm):
    def factory(replies, tools: ToolFactory | None = None, cast: dict[str, str] | None = None, **settings):
        llm = fake_llm(replies)
        for endpoint in ("subject-endpoint", *(cast or {}).values()):
            llm.endpoints[endpoint] = {"kind": "openai"}
        turn = Binding({SUBJECT: "subject-endpoint"} | (cast or {}), harness.Harness(llm, tools, **settings))
        turn.llm = llm
        return turn

    return factory


class Killed(BaseException):
    """Stands in for the process dying: nothing in `wa-bench` catches it."""


def _killed(*argv: str) -> None:
    """`wa-bench` with these arguments, killed part-way. What the dead invocation held is
    then let go as a dead process's is: its frames, kept alive by the exception, hold the
    open run.lock that tells the next `run` another one is alive."""
    from writing_assistant import cli

    try:
        cli.main(list(argv))
    except BaseException as e:
        assert isinstance(e, Killed) or e.subgroup(Killed), e
    else:
        raise AssertionError("the invocation was not killed")
    gc.collect()


_killed.Killed = Killed


@pytest.fixture
def killed():
    return _killed


@pytest.fixture
def search_server(monkeypatch):
    from writing_assistant.search import gateway

    requests = []
    statuses = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlsplit(self.path)
            requests.append((url.path, parse_qs(url.query), None))
            self.reply()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, body, self.headers.get("Authorization")))
            self.reply()

        def reply(self):
            status = statuses.pop(0) if statuses else 200
            if status is None:  # Stall before headers until the client times out.
                sleep(0.2)
                return
            self.send_response(status)
            self.end_headers()
            if status == 200:
                text = "Ships waited at low tide."
                hit = {"title": "Port history", "url": "https://example.org/port", "content": text}
                outsider = {"url": "https://unrelated.org/port", "title": "Another port", "content": text}
                blocked = {"url": "https://blocked.example.org/port", "title": "Blocked", "content": text}
                hits = [hit, hit, outsider, blocked]
                match urlsplit(self.path).path:
                    case "/v2/search":
                        data = {"success": True, "data": {"web": [r | {"description": text} for r in hits]}}
                    case "/v2/scrape":
                        data = {"success": True, "data": {"markdown": f"# Port history\n\n{text}"}}
                    case "/extract":
                        data = {"results": [{"url": hit["url"], "raw_content": text}], "failed_results": []}
                    case _:
                        data = {"results": hits}
                self.wfile.write(json.dumps(data).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        monkeypatch.setenv("NO_PROXY", "*")
        monkeypatch.setenv("SEARXNG_URL", f"{url}/searx?language=en")
        for env in ("TAVILY_API_KEY", "FIRECRAWL_API_KEY"):
            monkeypatch.setenv(env, "")
        for env in ("SEARCH_PROVIDERS", "FETCH_PROVIDERS"):
            monkeypatch.delenv(env, raising=False)
        monkeypatch.setattr(gateway, "TAVILY_URL", f"{url}/search")
        monkeypatch.setattr(gateway, "TAVILY_EXTRACT_URL", f"{url}/extract")
        monkeypatch.setattr(gateway, "FIRECRAWL_SEARCH_URL", f"{url}/v2/search")
        monkeypatch.setattr(gateway, "FIRECRAWL_SCRAPE_URL", f"{url}/v2/scrape")
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield requests, statuses
        finally:
            server.shutdown()
            worker.join()
