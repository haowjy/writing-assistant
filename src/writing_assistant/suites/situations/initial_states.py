"""Library roots and their first tasks. Neither requires a model call."""

import hashlib
from typing import TYPE_CHECKING

from writing_assistant.corpus.release import may_leave
from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task

if TYPE_CHECKING:
    from writing_assistant.corpus import Corpus

# Perturbed across rows so Inkling-2-Mini doesn't overfit to one system prompt (includes empty/bare dropout).
BUILD_BRIEFS = (
    "",
    "You are the co-writer.",
    "You are a co-writer working with an author in a shared project folder. Read any existing files, "
    "commit to concrete choices instead of asking the author to decide, save your work in workspace "
    "files unless they only asked to brainstorm in chat, and call conversation_end when done.",
    "Co-write this story project with the author. Check existing workspace files first, make concrete "
    "creative decisions (mentioning a couple of alternatives in your reply so the author can steer), "
    "write drafts and notes to files, and end with conversation_end.",
    "You are the author's fiction co-writer. Use the workspace tools to read and save project files, "
    "make concrete choices rather than asking clarifying questions, and call conversation_end when "
    "your pass is finished.",
)
REBUILD_BRIEFS = (
    "",
    "You are the co-writer.",
    "You are a co-writer working with an author in a shared project folder. Read the manuscript first, "
    "save your notes in workspace files without modifying the manuscript, and call conversation_end when done.",
    "Build a grounded knowledge base from the manuscript files in this workspace. Leave the manuscript "
    "untouched, save your notes to files, and call conversation_end when finished.",
)
BUILD_REQUEST = (
    "Help me turn this premise into a story project. Develop the setting, characters, open threads, "
    "and working outline, and write an opening scene. Save the work so we can pick it up together."
)
REBUILD_REQUEST = (
    "Help me build a knowledge base from these chapters. Track people, relationships, the timeline, "
    "rules, open threads, and who knows what. Cite chapters and distinguish settled facts from open "
    "questions. Leave the manuscript unchanged."
)


def pick_brief(task_kind: str, key: str) -> str:
    """Deterministically pick a system-prompt variant for one task row."""
    pool = REBUILD_BRIEFS if task_kind == "rebuild_kb" else BUILD_BRIEFS
    idx = int.from_bytes(hashlib.blake2b(f"{task_kind}:{key}".encode(), digest_size=4).digest(), "big") % len(pool)
    return pool[idx]


def initial_state(
    name: str, kind: str, origin: str, split: str, task_kind: str, request: str, *,
    files: dict[str, str], source_group: str, work_ids: list[str] | None = None,
    brief: str | None = None,
) -> tuple[Episode, Task]:
    if brief is None:
        brief = pick_brief(task_kind, name)
    root = Episode(name, name, "root", split, files=files, file_revs=dict.fromkeys(files, 1),
                   state={"work_ids": work_ids or []},
                   meta={"initial_state": kind, "origin": origin, "source_group": source_group})
    task = Task(f"{name}/{task_kind}", "situations", task_kind, split, work_ids or [], {
        "initial_state": kind, "origin": origin, "source_group": source_group,
        "actors": {"author": {"cast": "scripted"}, "writer": {"cast": "subject", "brief": brief}},
        "request": request, "max_turns": 2,
    })
    return root, task


def story_start(corpus: "Corpus", work_id: str, name: str, *, chapter_start: int = 0,
                chapter_count: int = 1) -> tuple[Episode, Task]:
    """Mount consecutive corpus chapters and hold back the following chapter, if any."""
    if not may_leave(corpus, {work_id}) or corpus.works[work_id].licence != "public-domain":
        raise ValueError(f"{work_id}: a story start needs a redistributable public-domain work")
    work = corpus.works[work_id]
    chapters = corpus.chapters(work)
    stop = chapter_start + chapter_count
    if chapter_start < 0 or chapter_count < 1 or stop > len(chapters):
        raise ValueError(f"{work_id}: invalid chapter range [{chapter_start}, {stop}) for {len(chapters)} chapters")
    files = {f"manuscript/chapter-{i + 1:03}.md": chapters[i] for i in range(chapter_start, stop)}
    root, task = initial_state(name, "story", work.licence, work.split, "rebuild_kb", REBUILD_REQUEST,
                               files=files, source_group=work.source_group, work_ids=[work_id])
    if stop < len(chapters):
        root.meta["held_files"] = {"next.md": chapters[stop]}
    return root, task
