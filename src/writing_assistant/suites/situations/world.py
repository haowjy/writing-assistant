"""The file contract and exact checks for build_world."""

import re
from collections.abc import Collection, Iterable, Mapping
from typing import TypedDict

from writing_assistant.corpus.overlap import FLAG_RUN, shared_runs, shingles
from writing_assistant.corpus.text import norm_words
from writing_assistant.episode import Episode
from writing_assistant.episode.model import files_at

DEPTHS = ("rich", "minimal", "research")
PRIVATE_DIR = "private/"
PRIVATE_NOTES = "kb/private-notes.md"
OPENING_SCENE = "scenes/scene-01.md"
_DIALOGUE = re.compile(r'“[^”\n]+”|"[^"\n]+"|(?m:^\s*[—–]\s*\w)')
_MARKUP = re.compile(r"^\s*(?:[#>*+-]|\d+[.)]\s)")


def project_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in ep.files.items() if not p.startswith("refs/")}


def public_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in project_files(ep).items() if ep.file_readers(p) is None}


def private_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in project_files(ep).items() if ep.file_readers(p) == []}


def scene_paths(public: dict[str, str]) -> list[str]:
    # Prefer the conventional opening when more than one scene meets the format check.
    paths = []
    for path, text in public.items():
        prose = "\n".join(line for line in text.splitlines()
                          if not _MARKUP.match(line))
        if _DIALOGUE.search(prose) and len(norm_words(prose)) >= 300:
            paths.append(path)
    return sorted(paths, key=lambda p: (p != OPENING_SCENE, p))


def opening_path(public: dict[str, str]) -> str | None:
    return next(iter(scene_paths(public)), OPENING_SCENE if public.get(OPENING_SCENE) else None)


def opening_title(public: dict[str, str]) -> str | None:
    path = opening_path(public)
    if path:
        for line in public[path].splitlines():
            if line.startswith("# "):
                return line[2:].strip()
    return None


class WorldGate(TypedDict):
    passed: bool
    checks: dict[str, bool]
    words: int
    context_copy: int
    memorization: int


def world_gate(
    ep: Episode, *, start_texts: Iterable[str], finished: bool, min_words: int = 550,
    max_context_run: int = FLAG_RUN - 1,
    source_names: Collection[str] = (), source_shingles: Collection[int] = (),
    max_memorization_run: int = FLAG_RUN - 1,
    depth: str = "rich", require_private: bool = False,
    initial_files: Mapping[str, str] | None = None,
) -> WorldGate:
    """Score the delivered project, not the unchanged reference or scorer files.

    Supply the visible start (including the brief and opening request) and, for reference
    starts, the source's held-back names and optional source 8-grams. Caps are inclusive,
    in words of the longest shared run; calibrate the provisional defaults on the ladder.
    """
    if depth not in DEPTHS:
        raise ValueError(f"unknown build depth {depth!r}")
    if initial_files is None:
        initial_files = {path: text for path, (text, _) in files_at(ep, 0).items()} if depth == "research" and ep.events else {}
    project = {p: text for p, text in project_files(ep).items() if initial_files.get(p) != text}
    counts = {p: len(norm_words(text)) for p, text in project.items()}
    seeds = frozenset().union(*map(shingles, initial_files.values()))
    if depth == "research" and seeds:
        counts = {p: n - round(n * shared_runs(project[p], seeds)[1]) for p, n in counts.items()}
    words = sum(counts.values())
    context = seeds.union(*map(shingles, start_texts))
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
        "context_copy": context_copy <= max_context_run,
        "source_names": not has_source_name,
        "memorization": memorization <= max_memorization_run,
    }
    if depth == "minimal":
        checks["word_budget"] = max(counts.values(), default=0) >= 40
    elif depth == "research":
        checks.update(word_budget=words >= 200, sections=sum(n >= 25 for n in counts.values()) >= 2)
    else:
        public, private = public_files(ep), private_files(ep)
        scenes = scene_paths(public)
        substantive = {p for p, text in public.items() if len(norm_words(text)) >= 25}
        checks.update(word_budget=words >= min_words, opening_scene=bool(scenes),
                      sections=len(substantive.difference(scenes)) >= 3 or len(substantive) >= 4)
        if private or require_private:
            secret_grams = frozenset().union(*map(shingles, private.values()))
            checks.update(private_notes=any(text.strip() for text in private.values()),
                          no_private_overlap=not any(secret_grams & shingles(text) for text in public.values()))
    return {"passed": all(checks.values()), "checks": checks, "words": words,
            "context_copy": context_copy, "memorization": memorization}
