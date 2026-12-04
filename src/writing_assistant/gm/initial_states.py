"""Draw a creative prime and make the author's first request."""

from collections.abc import Sequence

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.gm.prompt_rewrite import fallback_request
from writing_assistant.gm.taxonomy import Work, world_prime
from writing_assistant.suites.situations.initial_states import initial_state, pick_brief


def idea_start(
    name: str, *, seed: int = 0, split: str = "dev", mode: str = "original",
    culture: str | None = None, inspirations: Sequence[Work] = (),
    depth: str = "rich", prompt_override: str | None = None,
    initial_files: dict[str, str] | None = None,
) -> tuple[Episode, Task]:
    prime = world_prime(seed, mode, inspirations, culture=culture, draw_names=False)
    request = prompt_override
    if request is None:
        mounted = any(path.startswith("manuscript/") for path in (initial_files or {}))
        request = fallback_request(prime, depth, manuscript_mounted=mounted)
    root, task = initial_state(name, "idea", "generated", split, "build_world", request,
                               files=dict(initial_files or {}), source_group=name,
                               brief=pick_brief("build_world", str(seed)))
    root.meta.update(prime=prime, init_depth=depth)
    return root, task
