"""Library roots and their first tasks. Neither requires a model call."""

from typing import TYPE_CHECKING

from writing_assistant.corpus.release import may_leave
from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task

if TYPE_CHECKING:
    from writing_assistant.corpus import Corpus

BUILD_REQUEST = (
    "Help me turn this premise into a story project. Develop the setting, characters, open threads, "
    "and working outline, and write an opening scene. Save the work so we can pick it up together."
)
REBUILD_REQUEST = (
    "Help me build a knowledge base from these chapters. Track people, relationships, the timeline, "
    "rules, open threads, and who knows what. Cite chapters and distinguish settled facts from open "
    "questions. Leave the manuscript unchanged. Call conversation_end after saving the notes."
)

def initial_state(
    name: str, kind: str, origin: str, split: str, task_kind: str, request: str, *,
    files: dict[str, str], source_group: str, work_ids: list[str] | None = None,
) -> tuple[Episode, Task]:
    root = Episode(name, name, "root", split, files=files, file_revs=dict.fromkeys(files, 1),
                   state={"work_ids": work_ids or []},
                   meta={"initial_state": kind, "origin": origin, "source_group": source_group})
    task = Task(f"{name}/{task_kind}", "situations", task_kind, split, work_ids or [], {
        "initial_state": kind, "origin": origin, "source_group": source_group,
        "actors": {"author": {"cast": "scripted"}, "writer": {"cast": "subject", "brief": "You are the co-writer."}},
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
