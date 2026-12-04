"""Draw a creative prime for a playable build_world start."""

from collections.abc import Sequence

from writing_assistant.episode import Episode
from writing_assistant.episode.store import Task
from writing_assistant.gm.taxonomy import Work, inspiration_brief, world_prime
from writing_assistant.suites.situations.initial_states import BUILD_REQUEST, initial_state


def idea_start(name: str, *, seed: int = 0, split: str = "dev", mode: str = "original",
               culture: str | None = None, inspirations: Sequence[Work] = (),
               avoid: Sequence[str] = ()) -> tuple[Episode, Task]:
    prime = world_prime(seed, mode, inspirations, culture=culture)
    facets = "; ".join(f"{facet}: {item['term']}" for facet, item in prime["facets"].items())
    names = ", ".join(n["name"] for n in prime["names"])
    request = (f"{BUILD_REQUEST}\n\nSuggestions: {facets}. Tone: {prime['tone']}. "
               f"Names ({prime['culture']}): {names}.")
    if mode == "real-world":
        request += " Keep the setting historically grounded, without magic or invented technology."
    request += inspiration_brief(prime)
    if avoid:
        request += "\n\nUse a different premise from these recent projects:\n" + "\n".join(f"- {p}" for p in avoid)
    root, task = initial_state(name, "idea", "generated", split, "build_world", request,
                               files={}, source_group=name)
    root.meta["prime"] = prime
    return root, task
