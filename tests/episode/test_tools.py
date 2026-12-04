import pytest

from writing_assistant.episode import Episode
from writing_assistant.episode.tools import ToolRefused, Tools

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
def test_refusals_return_errors_and_log_the_call(name, args, error):
    ep = Episode(ep_id="e", task_id="t", suite="1a", split="dev", files={"a.md": "one two"},
                 file_revs={"a.md": 2}, actor_tools={"w": TOOLS})
    tools = Tools(ep, "w")
    if error.startswith("occurs"):
        tools.call("read", {"path": "a.md"})
    result = tools.call(name, args)
    assert result["ok"] is False and error in result["error"]
    assert ep.files == {"a.md": "one two"} and ep.file_revs == {"a.md": 2}
    ev = ep.events[-1]
    assert (ev.kind, ev.actor, ev.data["name"], ev.data["result"], ev.visible_to) == ("tool", "w", name, result, {"w": "full"})


def test_ls_scopes_visible_files_and_reports_access():
    files = {"kb/char.md": "Two words\nAnother line", "kb/place.txt": "", "kb-old/char.md": "",
             "kb/private.md": "private", "held/key.md": "answer"}
    ep = Episode("e", "t", "1a", "dev", files=files, file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"kb/private.md": ["other"], "held/key.md": ["w"]}},
                 actor_tools={"w": ["ls", "write"], "reader": ["ls"]})
    assert Tools(ep, "w").call("ls", {"path": "./kb", "glob": "*.md", "verbose": True}) == {
        "ok": True, "files": [{"path": "kb/char.md", "words": 4, "readonly": False, "lines": 2, "rev": 1}],
    }
    reader = Tools(ep, "reader")
    assert reader.call("ls", {"glob": "kb/*.md"})["files"] == [
        {"path": "kb/char.md", "words": 4, "readonly": True},
    ]
    assert Tools(ep, "w").call("ls", {"path": "held"})["files"] == []
    with pytest.raises(ToolRefused, match="Unknown tool"):
        reader.call("delete", {"path": "kb/char.md"})


def test_read_outline_does_not_authorize_edit_and_positions_keep_the_anchor():
    text = "# Chapter\nA bell.\n## First ###\nA bell.\n### End\nIt stops.\n"
    ep = Episode("e", "t", "1a", "dev", files={"a.md": text}, file_revs={"a.md": 1},
                 actor_tools={"w": ["read", "edit"]})
    call = Tools(ep, "w").call
    assert call("read", {"path": "a.md", "format": "outline"}) == {
        "ok": True, "path": "a.md", "outline": [
            {"heading": "Chapter", "level": 1, "line": 1, "words": 6},
            {"heading": "First", "level": 2, "line": 3, "words": 4},
            {"heading": "End", "level": 3, "line": 5, "words": 2},
        ],
    }
    edit = {"path": "a.md", "old": "A bell.", "new": "Then "}
    assert not call("edit", edit | {"position": "before", "all": True})["ok"]
    assert call("read", {"path": "a.md"})["text"] == text
    assert not call("edit", edit)["ok"]
    assert call("edit", edit | {"position": "before", "all": True})["ok"]
    assert call("edit", edit | {"old": "It stops.", "new": " Silence.", "position": "after"})["ok"]
    assert call("edit", edit | {"old": "A bell.", "new": "a gong.", "all": True})["ok"]
    assert ep.files["a.md"] == "# Chapter\nThen a gong.\n## First ###\nThen a gong.\n### End\nIt stops. Silence.\n"
    assert not call("edit", edit | {"old": "absent", "all": True})["ok"]


def test_move_and_delete_refuse_hidden_paths_without_mutating():
    files = {"a.md": "open", "secret/a.md": "mine", "other/a.md": "theirs", "held/key.md": "answer"}
    ep = Episode("e", "t", "1a", "dev", files=files.copy(), file_revs=dict.fromkeys(files, 1),
                 state={"file_acl": {"secret/": ["w"], "other/": ["other"], "held/": ["w"]}},
                 actor_tools={"w": ["move", "delete"]})
    call = Tools(ep, "w").call
    for path in ("./other/a.md", "x/../held/key.md"):
        with pytest.raises(ToolRefused, match="no such file"):
            call("move", {"src": path, "dst": "unused.md"})
        with pytest.raises(ToolRefused, match="no such file"):
            call("delete", {"path": path})
    for path in ("other/new.md", "held", "held/new.md", "secret/a.md"):
        with pytest.raises(ToolRefused, match="destination unavailable"):
            call("move", {"src": "a.md", "dst": path})
    with pytest.raises(ToolRefused, match="expose"):
        call("move", {"src": "secret/a.md", "dst": "public.md"})
    assert ep.files == files
    assert all(event.kind == "tool" and not event.data["result"]["ok"] for event in ep.events)
    assert call("move", {"src": "secret/a.md", "dst": "secret/renamed.md"})["ok"]
    assert call("delete", {"path": "secret/renamed.md"})["ok"]
    assert ep.files == {p: t for p, t in files.items() if p != "secret/a.md"}
