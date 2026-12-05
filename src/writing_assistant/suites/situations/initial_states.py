"""Library roots and their first tasks. Neither requires a model call."""

import hashlib
from typing import TYPE_CHECKING

from writing_assistant.corpus.release import may_leave
from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task

if TYPE_CHECKING:
    from writing_assistant.corpus import Corpus

# Per-task varied system prompts for Inkling-2-Mini:
# ~28% empty "" dropout, ~20% ultra-minimal, ~52% short role-fitting briefs (no harness boilerplate).
_MINIMAL_BRIEFS = (
    "You are the co-writer.",
    "You are a fiction writing assistant.",
)
_ROLE_BRIEFS: dict[str, tuple[str, ...]] = {
    "build_world": (
        "You are a fiction co-writer helping develop a new story project in a shared folder.",
        "Co-write this story project with the author, committing to concrete creative choices.",
        "You are the author's fiction co-writer working over their project files.",
    ),
    "rebuild_kb": (
        "You are a story-bible archivist extracting grounded notes from the manuscript.",
        "Build clear, cited story notes from the manuscript without altering the manuscript text.",
    ),
    "continue": (
        "You are a fiction co-writer continuing an existing story in the author's voice.",
        "Co-write the next beat of this story, keeping established facts and character voices intact.",
    ),
    "draft": (
        "You are a fiction co-writer drafting scenes from the author's project notes.",
        "Write concrete, played fiction scenes grounded in the workspace.",
    ),
    "revise": (
        "You are a sharp fiction line editor making focused revisions while keeping the author's voice.",
        "Edit the requested passage cleanly without disturbing surrounding prose.",
    ),
    "repair": (
        "You are a continuity editor fixing story snags and propagating changes cleanly across files.",
        "Help the author resolve plot and continuity issues while keeping established canon straight.",
    ),
    "distill": (
        "You are a story-bible archivist organizing grounded notes from the draft without altering prose.",
        "Distill concrete facts, threads, and character knowledge into clean project notes.",
    ),
    "query_kb": (
        "You are a story-bible researcher answering questions strictly from the project files.",
        "Audit the project's manuscript and notes carefully, citing exact files and distinguishing canon from tentative ideas.",
    ),
    "deepen_world": (
        "You are a worldbuilding partner fleshing out setting details, rules, and costs consistent with existing canon.",
        "Develop concrete, grounded worldbuilding notes that fit the established story.",
    ),
    "research_external": (
        "You are a fiction research assistant translating verified reference material into usable story constraints.",
        "Check the reference sources carefully and keep verified facts distinct from fictional invention.",
    ),
    "critique": (
        "You are a candid developmental beta reader flagging real structural, pacing, or continuity issues.",
        "Give concrete, honest editorial notes grounded in the draft without rewriting the manuscript.",
    ),
    "brainstorm": (
        "You are a creative brainstorming partner proposing genuinely distinct story directions.",
        "Explore concrete what-if options with the author without altering committed canon.",
    ),
}
# Kept for backwards compatibility with callers/tests referencing these names.
BUILD_BRIEFS = ("", *_MINIMAL_BRIEFS, *_ROLE_BRIEFS["build_world"])
REBUILD_BRIEFS = ("", *_MINIMAL_BRIEFS, *_ROLE_BRIEFS["rebuild_kb"])
BUILD_REQUEST = (
    "Help me turn this premise into a story project. Develop the setting, characters, open threads, "
    "and working outline, and write an opening scene. Save the work so we can pick it up together."
)
REBUILD_REQUEST = (
    "Help me build a knowledge base from these chapters. Track people, relationships, the timeline, "
    "rules, open threads, and who knows what. Cite chapters and distinguish settled facts from open "
    "questions. Leave the manuscript unchanged."
)


def pick_brief(task_kind: str, key: str, *, action: str | None = None) -> str:
    """Deterministically pick a per-task system prompt (~28% '', ~20% minimal, ~52% role-fitting)."""
    digest = hashlib.blake2b(f"{task_kind}:{action or ''}:{key}".encode(), digest_size=8).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    if bucket < 28:
        return ""
    choice_int = int.from_bytes(digest[4:], "big")
    if bucket < 48:
        return _MINIMAL_BRIEFS[choice_int % len(_MINIMAL_BRIEFS)]
    role_key = action if action in _ROLE_BRIEFS else ("rebuild_kb" if task_kind == "rebuild_kb" else "build_world")
    pool = _ROLE_BRIEFS[role_key]
    return pool[choice_int % len(pool)]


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
