import pytest
from fastmcp import Client

from writing_assistant.episode import Episode
from writing_assistant.episode.tools import tool_server

TOOLS = ["read", "write", "edit", "grep"]


@pytest.mark.parametrize(("name", "args", "error"), [
    ("read", {"path": "../etc/passwd"}, "bad path"),
    ("read", {"path": "/etc/passwd"}, "bad path"),
    ("write", {"path": "a.md", "text": "x"}, "read a.md before writing it"),
    ("edit", {"path": "a.md", "old": "one", "new": "1"}, "read a.md before writing it"),
    ("edit", {"path": "a.md", "old": "zzz", "new": "1"}, "occurs 0 times"),
    ("edit", {"path": "a.md", "old": "o", "new": "1"}, "occurs 2 times"),
    ("grep", {"pattern": "("}, "bad pattern"),
])
async def test_refusals_return_errors_and_log_the_call(name, args, error):
    ep = Episode(ep_id="e", task_id="t", suite="1a", split="dev", files={"a.md": "one two"},
                 file_revs={"a.md": 2}, actor_tools={"w": TOOLS})
    async with Client(tool_server(ep, "w")) as client:
        if error.startswith("occurs"):
            await client.call_tool("read", {"path": "a.md"})
        result = (await client.call_tool(name, args)).data
    assert result["ok"] is False and error in result["error"]
    assert ep.files == {"a.md": "one two"} and ep.file_revs == {"a.md": 2}
    ev = ep.events[-1]
    assert (ev.kind, ev.actor, ev.data["name"], ev.data["result"], ev.visible_to) == ("tool", "w", name, result, {"w": "full"})
