"""Library roots and their first tasks. Neither requires a model call."""

from typing import TYPE_CHECKING

from writing_assistant.corpus.release import may_leave
from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.suites.situations.rebuild_kb import KB_EXEMPT
from writing_assistant.suites.situations.world import PRIVATE_DIR

if TYPE_CHECKING:
    from writing_assistant.corpus import Corpus

BUILD_REQUEST = (
    "Build a new story project. State the premise and develop the setting and rules, cast and voices, "
    "timeline, open threads, and working outline. Organize the public material into project files. "
    f"Keep private author notes under {PRIVATE_DIR}: record private facts and who knows them, without "
    "copying them to public files. Write an opening scene of at least 300 words of prose with dialogue. "
    "Call conversation_end after saving the project."
)
REBUILD_REQUEST = (
    "Build a knowledge base under kb/ from the chapters in manuscript/. Record people and aliases, relationships, "
    "the timeline, rules, open threads, and who knows what. Cite chapters and distinguish settled facts "
    f"from open questions. Put interpretation and the note on organization in {KB_EXEMPT}. "
    "Leave the manuscript unchanged. Call conversation_end after saving the notes."
)


def initial_state(
    name: str, kind: str, origin: str, split: str, task_kind: str, request: str, *,
    files: dict[str, str], source_group: str, work_ids: list[str] | None = None,
) -> tuple[Episode, Task]:
    root = Episode(name, name, "root", split, files=files, file_revs=dict.fromkeys(files, 1),
                   state={"file_acl": {"held/": []}, "work_ids": work_ids or []},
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
    if stop < len(chapters):
        files["held/next.md"] = chapters[stop]
    return initial_state(name, "story", "public-domain", work.split, "rebuild_kb", REBUILD_REQUEST,
                         files=files, source_group=work.source_group, work_ids=[work_id])
