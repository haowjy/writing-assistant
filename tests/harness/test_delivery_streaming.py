import json
from pathlib import Path

import httpx2
import pytest
from tenacity import wait_none

from writing_assistant import harness
from writing_assistant.episode import Episode
from writing_assistant.harness import Harness
from writing_assistant.llm.client import AccountError, LLMClient

MODELS = Path(__file__).resolve().parents[2] / "models.toml"


class Stream(httpx2.AsyncByteStream):
    def __init__(self, *chunks, fail=False, usage=None):
        self.chunks = chunks
        self.fail = fail
        self.usage = usage or {"prompt_tokens": 10, "completion_tokens": 3, "estimated_cost": 0.02}

    async def __aiter__(self):
        for choice in self.chunks:
            data = {"id": "response", "model": "served-model", "created": 0,
                    "object": "chat.completion.chunk", "choices": [choice]}
            yield f"data: {json.dumps(data)}\n\n".encode()
        if self.fail:
            raise httpx2.RemoteProtocolError("stream dropped")
        yield f"data: {json.dumps({'choices': [], 'usage': self.usage})}\n\n".encode()
        yield b"data: [DONE]\n\n"


def choice(delta, finish=None):
    return {"index": 0, "delta": delta, "finish_reason": finish}


async def test_turn_retries_a_dropped_response_without_reexecuting_tools(monkeypatch):
    monkeypatch.setattr(harness, "wait_exponential", lambda **_: wait_none())
    requests = []
    streams = [
        Stream(choice({"content": "Lost first attempt"}, None), fail=True),
        Stream(
            choice({"reasoning_content": "I should write."}),
            choice({"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                    "function": {"name": "write", "arguments": '{"path":"note.md",'}}]}),
            choice({"tool_calls": [{"index": 0, "function": {"arguments": '"text":"Saved."}'}}]}, "tool_calls"),
        ),
        Stream(choice({"content": "Lost tool follow-up"}), fail=True),
        Stream(choice({"content": "Done."}, "stop")),
        Stream(choice({"content": "Another delivery."}, "stop")),
    ]

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=streams.pop(0))

    client = LLMClient(MODELS)
    client._agent_http = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
    ep = Episode(ep_id="streaming", suite="test", task_id="test", split="dev", actors={"subject": "subject"},
                 actor_tools={"subject": ["write"]})
    runner = Harness(client, None)
    try:
        session = runner.open(ep, "subject", "inkling-2-mini")
        ep.deliver("subject", "Write the note.")
        await runner.turn(session, "Write the note.")
        assert [call.response for call in ep.calls] == ["", "Done."]
        assert ep.calls[0].reasoning == "I should write."
        assert ep.calls[-1].usage == {"input_tokens": 10, "output_tokens": 3, "cost_usd": 0.02}
        assert ep.files == {"note.md": "Saved."}
        assert len([event for event in ep.events if event.kind == "file_write"]) == 1
        assert requests[0]["messages"] == requests[1]["messages"]
        assert requests[2]["messages"] == requests[3]["messages"]
        assert requests[3]["messages"][-1]["role"] == "tool"
        assert requests[3]["messages"][-2]["reasoning_content"] == "I should write."

        ep.deliver("subject", "Continue.")
        await runner.turn(session, "Continue.")
        assert all("reasoning_content" not in message for message in requests[4]["messages"])
        assert client.served == {"inkling-2-mini": {"served-model"}}
        assert client.spent == {"inkling-2-mini": 0.06}
    finally:
        await client.aclose()


async def test_follow_up_retries_without_executing_the_returned_tool(monkeypatch):
    monkeypatch.setattr(harness, "wait_exponential", lambda **_: wait_none())
    requests = []
    streams = [
        Stream(choice({"content": "Lost reply"}), fail=True),
        Stream(choice({"content": "Draft."}), choice({
            "tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                            "function": {"name": "write", "arguments": '{"path":"note.md","text":"No."}'}}],
        }, "tool_calls")),
    ]

    def reply(request):
        requests.append(json.loads(request.content))
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=streams.pop(0))

    client = LLMClient(MODELS)
    client._agent_http = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
    ep = Episode(ep_id="follow-up", suite="test", task_id="test", split="dev", actors={"subject": "subject"},
                 actor_tools={"subject": ["write"]})
    try:
        session = Harness(client, None).open(ep, "subject", "inkling-2-mini")
        assert await session.follow_up()("Draft a note.") == "Draft."
        assert requests[0] == requests[1]
        assert not (ep.calls or ep.events or ep.files)
    finally:
        await client.aclose()


async def test_turn_does_not_retry_a_rejected_account():
    requests = []

    def reply(request):
        requests.append(request)
        return httpx2.Response(402, json={"error": {"message": "Payment required"}})

    client = LLMClient(MODELS)
    client._agent_http = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
    ep = Episode(ep_id="account", suite="test", task_id="test", split="dev", actors={"subject": "subject"})
    runner = Harness(client, None)
    try:
        ep.deliver("subject", "Hello.")
        session = runner.open(ep, "subject", "inkling-2-mini")
        with pytest.raises(AccountError, match="HTTP 402"):
            await runner.turn(session, "Hello.")
        assert len(requests) == 1
        assert ep.calls == []
    finally:
        await client.aclose()


async def test_follow_up_compact_preserves_compaction_and_records_cache_tokens():
    streams = [
        Stream(
            choice({"content": "Curated."}),
            choice({"tool_calls": [{"index": 0, "id": "call-1", "type": "function",
                                    "function": {"name": "write", "arguments": '{"path":"note.md","text":"No."}'}}]},
                   "tool_calls"),
            usage={"prompt_tokens": 120, "completion_tokens": 15, "prompt_tokens_details": {"cached_tokens": 96}},
        ),
    ]

    def reply(request):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=streams.pop(0))

    client = LLMClient(MODELS)
    client._agent_http = httpx2.AsyncClient(transport=httpx2.MockTransport(reply))
    ep = Episode(ep_id="gm-compact", suite="test", task_id="test", split="dev", actors={"subject": "subject"},
                 actor_tools={"subject": ["write"]})
    recorded = []
    try:
        session = Harness(client, None).open(ep, "subject", "inkling-2-mini")
        ask = session.follow_up(compact=True, on_call=recorded.append)
        assert await ask("Curate next phase.") == "Curated."
        assert len(recorded) == 1
        assert recorded[0].usage["input_tokens"] == 120
        assert recorded[0].usage["cache_read_tokens"] == 96
        assert not (ep.calls or ep.events or ep.files)
    finally:
        await client.aclose()
