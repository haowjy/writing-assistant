import json
from pathlib import Path

import httpx
import pytest

from writing_assistant.llm.client import AccountError, LLMClient


class Stream(httpx.AsyncByteStream):
    def __init__(self, *events, fail=False):
        self.events = events
        self.fail = fail

    async def __aiter__(self):
        for event in self.events:
            data = event if isinstance(event, str) else json.dumps(event)
            yield f"data: {data}\n\n".encode()
        if self.fail:
            raise httpx.ReadTimeout("stream stalled")


async def test_chat_reassembles_sse_after_a_midstream_timeout(monkeypatch):
    from unittest.mock import AsyncMock
    from writing_assistant.llm import client as module

    sleep = AsyncMock()
    monkeypatch.setattr(module.asyncio, "sleep", sleep)
    requests = []
    streams = [
        Stream({"choices": [{"delta": {"content": "lost"}}]}, fail=True),
        Stream(
            {"model": "served", "choices": [{"delta": {"reasoning_content": "first"}}]},
            {"system_fingerprint": "fp", "choices": [{"delta": {"reasoning": " second"}}]},
            {"choices": [{"delta": {"content": "A "}}]},
            {"choices": [{"delta": {"content": "reply"}}]},
            {"choices": [{"delta": None, "finish_reason": "length"}]},
            {"choices": [], "usage": {"prompt_tokens": 8, "completion_tokens": 4, "estimated_cost": 0.03}},
            "[DONE]",
        ),
    ]

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=streams.pop(0))

    client = LLMClient(Path(__file__).resolve().parents[2] / "models.toml")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    try:
        record = await client.chat([], endpoint="inkling-2-mini", max_tokens=30, temperature=0.7)
    finally:
        await client.aclose()

    assert record.response == "A reply"
    assert record.reasoning == "first second"
    assert record.finish_reason == "length"
    assert record.usage == {"input_tokens": 8, "output_tokens": 4, "cost_usd": 0.03}
    assert client.served == {"inkling-2-mini": {"served fp"}}
    assert client.spent == {"inkling-2-mini": 0.03}
    assert requests[0] == requests[1]
    assert requests[0]["stream"] is True
    assert requests[0]["stream_options"] == {"include_usage": True}
    sleep.assert_awaited_once_with(2.0)


@pytest.mark.parametrize("status", [400, 401, 402, 403])
async def test_chat_rejects_client_errors_without_retrying(status):
    requests = []

    def reply(request):
        requests.append(request)
        return httpx.Response(status, json={"error": "rejected"})

    client = LLMClient(Path(__file__).resolve().parents[2] / "models.toml")
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(reply))
    try:
        with pytest.raises(AccountError if status != 400 else httpx.HTTPStatusError):
            await client.chat([], endpoint="inkling-2-mini", max_tokens=30, temperature=0.7)
    finally:
        await client.aclose()
    assert len(requests) == 1
