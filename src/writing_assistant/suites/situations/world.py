"""The file contract and exact checks for build_world."""

import re
from collections.abc import Collection, Iterable, Mapping
from typing import TypedDict

from writing_assistant.corpus.overlap import FLAG_RUN, shared_runs, shingles
from writing_assistant.corpus.text import norm_words
from writing_assistant.episode import Episode
from writing_assistant.episode.model import files_at

DEPTHS = ("rich", "minimal", "research")
# Floors in new words (normalized, after subtracting overlap with the starting files).
DEFAULT_MIN_WORDS = 2000
MINIMAL_WORDS = 500
RESEARCH_WORDS = 1200
SCENE_WORDS = 500
NOTE_WORDS = 100
NOTES_TOTAL_WORDS = 250
PRIVATE_NOTES = "kb/private-notes.md"
OPENING_SCENE = "scenes/scene-01.md"
_DIALOGUE = re.compile(r'“[^”\n]+”|"[^"\n]+"|(?m:^\s*[—–]\s*\w)')
_MARKUP = re.compile(r"^\s*(?:[#>*+\-`~]|\d+[.)]\s)")
_HEADING = re.compile(r"(?m)^ {0,3}#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$")
# A synopsis or treatment is sustained prose too; only its name says it is planning: a word
# of the file's name, or a whole folder name (`one-frame-before-dawn/` is a project, not a plan).
_PLANNING = frozenset({"overview", "treatment", "bible", "note", "notes", "outline", "index", "readme",
                       "synopsis", "plan", "pitch", "research", "summary", "cast", "characters", "chronology",
                       "timeline", "kb"})
# A script's lines are short, so it never reads as prose: count sluglines and speaker cues
# (a name in capitals with the line under it). A speaker counts from their second cue, so a
# cast list in capitals is no script.
_SLUGLINE = re.compile(r"(?m)^[ \t]*(?:#{1,6}[ \t]+)?\**(?:INT|EXT|I/E)[./ ]")
_CUE = re.compile(r"(?m)^[ \t]*\**([A-Z][A-Z .'-]*[A-Z.])\**(?:[ \t]*\([^)\n]*\))?[ \t]*\n[ \t]*[^\s#]")


def project_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in ep.files.items() if not p.startswith(("refs/", ".agents/"))}


def public_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in project_files(ep).items() if ep.file_readers(p) is None}


def private_files(ep: Episode) -> dict[str, str]:
    return {p: text for p, text in project_files(ep).items() if ep.file_readers(p) == []}


def scene_paths(public: dict[str, str]) -> list[str]:
    """The story's scenes, prose or script, opening scene first; planning files are none."""
    # A long notes file can contain dialogue quotes. Look for sustained prose within a section.
    def is_prose(section: str) -> bool:
        prose = [part for part in re.split(r"\n[ \t]*\n", section.strip())
                 if part and not _MARKUP.match(part)]
        words = [len(norm_words(part)) for part in prose]
        return sum(words) >= SCENE_WORDS and (any(_DIALOGUE.search(part) for part in prose)
                                              or sum(n >= 20 for n in words) >= 2)

    def is_script(text: str) -> bool:
        speakers = _CUE.findall(text)
        marks = len(_SLUGLINE.findall(text)) + len(speakers) - len(set(speakers))
        return marks >= 3 and len(norm_words(text)) >= SCENE_WORDS

    def is_planning(path: str) -> bool:
        *folders, name = path.casefold().split("/")
        return not _PLANNING.isdisjoint([*folders, *re.findall(r"[a-z]+", name.rsplit(".", 1)[0])])

    paths = [path for path, text in public.items() if not is_planning(path)
             and (is_script(text) or any(is_prose(section) for section in _HEADING.split(text)[::2]))]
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
    ep: Episode, *, start_texts: Iterable[str], finished: bool, min_words: int = DEFAULT_MIN_WORDS,
    max_context_run: int = FLAG_RUN - 1,
    source_names: Collection[str] = (), source_shingles: Collection[int] = (),
    max_memorization_run: int = FLAG_RUN - 1,
    depth: str = "rich", require_private: bool = False,
    initial_files: Mapping[str, str] | None = None,
) -> WorldGate:
    """Score the delivered project, not the unchanged reference or scorer files.

    Supply the author request and visible reference text, not the system brief. For reference
    starts, supply the source's held-back names and optional source 8-grams. Caps are inclusive,
    in words of the longest shared run; calibrate the provisional defaults on the ladder.
    """
    if depth not in DEPTHS:
        raise ValueError(f"unknown build depth {depth!r}")
    if initial_files is None:
        initial_files = {path: text for path, (text, _) in files_at(ep, 0).items()} if depth == "research" and ep.events else {}
    project = {p: text for p, text in project_files(ep).items() if initial_files.get(p) != text}
    counts = {p: len(norm_words(text)) for p, text in project.items()}
    seeds = frozenset().union(*map(shingles, initial_files.values()))
    if seeds:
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
        checks["word_budget"] = words >= MINIMAL_WORDS
    elif depth == "research":
        checks.update(word_budget=words >= RESEARCH_WORDS,
                      sections=sum(n >= NOTE_WORDS for n in counts.values()) >= 2)
    else:
        public, private = public_files(ep), private_files(ep)
        authored = {p: text for p, text in public.items() if p in project}
        scenes = scene_paths(authored)
        notes = {p for p in authored if counts[p] >= NOTE_WORDS}.difference(scenes)
        headings = {heading.casefold() for p in notes for heading in _HEADING.findall(authored[p])}
        # Three headings in one stub file are no notes: the noted files must carry words too.
        checks.update(word_budget=words >= min_words, opening_scene=bool(scenes),
                      sections=len(notes) >= 3 or (len(authored) >= 2 and len(headings) >= 3
                                                   and sum(counts[p] for p in notes) >= NOTES_TOTAL_WORDS))
        if private or require_private:
            secret_grams = frozenset().union(*map(shingles, private.values()))
            checks.update(private_notes=any(text.strip() for text in private.values()),
                          no_private_overlap=not any(secret_grams & shingles(text) for text in public.values()))
    return {"passed": all(checks.values()), "checks": checks, "words": words,
            "context_copy": context_copy, "memorization": memorization}
