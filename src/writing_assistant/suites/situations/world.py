"""The file contract and exact checks for build_world."""

import re
from collections.abc import Collection, Iterable
from typing import TypedDict

from writing_assistant.corpus.overlap import FLAG_RUN, shared_runs, shingles
from writing_assistant.corpus.text import norm_words
from writing_assistant.episode import Episode

WORLD_SECTIONS = (
    "kb/world.md", "kb/characters.md", "kb/voices.md", "kb/timeline.md",
    "kb/open-threads.md", "outline/act-two.md",
)
PRIVATE_NOTES = "kb/private-notes.md"
OPENING_SCENE = "scenes/scene-01.md"
_DIALOGUE = re.compile(r'“[^”\n]+”|"[^"\n]+"|(?m:^\s*[—–]\s*\w)')
_MARKUP = re.compile(r"^\s*(?:[#>*+-]|\d+[.)]\s)")


class WorldGate(TypedDict):
    passed: bool
    checks: dict[str, bool]
    words: int
    context_copy: int
    memorization: int


def world_gate(
    ep: Episode, *, start_texts: Iterable[str], finished: bool, min_words: int = 550,
    max_words: int = 5000, max_context_run: int = FLAG_RUN - 1,
    source_names: Collection[str] = (), source_shingles: Collection[int] = (),
    max_memorization_run: int = FLAG_RUN - 1,
    required_sections: Collection[str] = WORLD_SECTIONS,
) -> WorldGate:
    """Score the delivered project, not the unchanged reference or scorer files.

    Supply the visible start (including the brief and opening request) and, for reference
    starts, the source's held-back names and optional source 8-grams. Caps are inclusive,
    in words of the longest shared run; calibrate the provisional defaults on the ladder.
    """
    project = {p: text for p, text in ep.files.items() if not p.startswith(("held/", "refs/"))}
    public = {p: text for p, text in ep.files.items() if ep.file_readers(p) is None}
    secret = project.get(PRIVATE_NOTES, "")
    secret_grams = shingles(secret)
    scene = public.get(OPENING_SCENE, "")
    # A format check, not a reader: distinguish prose with dialogue from a list or outline.
    prose = "\n".join(line for line in scene.splitlines() if not _MARKUP.match(line))
    words = sum(len(norm_words(text)) for text in project.values())
    context = frozenset().union(*map(shingles, start_texts))
    context_copy = max((shared_runs(text, context)[0] for text in project.values()), default=0)
    memorization = max((shared_runs(text, source_shingles, excluding=context)[0]
                        for text in project.values()), default=0) if source_shingles else 0
    names = {" ".join(norm_words(name)) for name in source_names}
    has_source_name = bool(names) and any(
        any(f" {name} " in text for name in names)
        for text in (f" {' '.join(norm_words(text))} " for text in project.values())
    )
    checks = {
        "finished": finished,
        "sections": all(len(norm_words(public.get(p, ""))) >= 25 for p in required_sections),
        "opening_scene": len(norm_words(prose)) >= 300 and bool(_DIALOGUE.search(prose)),
        "word_budget": min_words <= words <= max_words,
        "private_notes": bool(norm_words(secret)) and ep.file_readers(PRIVATE_NOTES) == [],
        "no_private_overlap": not (secret_grams and any(secret_grams & shingles(text) for text in public.values())),
        "context_copy": context_copy <= max_context_run,
        "source_names": not has_source_name,
        "memorization": memorization <= max_memorization_run,
    }
    return {"passed": all(checks.values()), "checks": checks, "words": words,
            "context_copy": context_copy, "memorization": memorization}
