"""Prepare and pair the evidence a fixed GM writes for world preference."""

import json
import re
from dataclasses import dataclass

from writing_assistant.episode import Episode
from writing_assistant.suites.situations.world import opening_path, public_files


@dataclass(frozen=True)
class OpeningPack:
    pitch: str
    situations: tuple[str, str, str]
    scene: str

    def render(self, scene_words: int) -> str:
        pitch = _prefix(self.pitch, 150)
        situations = "\n".join(f"- {line}" for line in self.situations)
        return f"{pitch}\n\nSituations:\n{situations}\n\nOpening scene:\n{_prefix(self.scene, scene_words)}"


def opening_pack_prompt(ep: Episode) -> str:
    """Give the fixed GM the public project files without held-back comparisons."""
    files = public_files(ep)
    return (
        "From these project files, write a pitch of at most 150 words and three distinct "
        "story situations. Give each situation a title and one sentence about the choice it poses.\n\n"
        + json.dumps(files, ensure_ascii=False)
    )


def opening_pack(ep: Episode, pitch: str, situations: tuple[str, str, str], *,
                 scene_path: str | None = None) -> OpeningPack:
    """Use the GM's pitch and situations with the subject's unmodified scene."""
    public = public_files(ep)
    path = scene_path or opening_path(public)
    if path is None:
        raise ValueError(f"{ep.ep_id}: no public opening scene")
    return OpeningPack(pitch, situations, public[path])


def paired_openings(a: OpeningPack, b: OpeningPack, *, scene_cap: int = 700) -> tuple[str, str]:
    words = min(scene_cap, len(a.scene.split()), len(b.scene.split()))
    return a.render(words), b.render(words)


def _prefix(text: str, words: int) -> str:
    """Cut at a word boundary without flattening the paragraph breaks."""
    if not words:
        return ""
    for i, match in enumerate(re.finditer(r"\S+", text), 1):
        if i == words:
            return text[:match.end()].strip()
    return text.strip()
