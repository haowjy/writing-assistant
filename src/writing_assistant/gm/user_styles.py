"""Voices for an author's first message to a co-writer."""

import random
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class UserStyle:
    name: str
    length: Literal["short", "medium", "messy_notes"]
    voice: str
    casual_noise: bool = False
    weight: int = 1


# Weighted heavily toward rambling/messy notes (how authors actually brain-dump a world start).
USER_STYLES = (
    UserStyle(
        "messy brain-dump", "messy_notes",
        "rambling, half-finished thoughts typed fast; lowercase or casual punctuation, natural self-corrections or a short tangent",
        casual_noise=True, weight=35,
    ),
    UserStyle(
        "rough bullets", "messy_notes",
        "unordered bullet scraps and sentence fragments, some ideas tentative or in parentheses, with a short ask at the end",
        casual_noise=True, weight=20,
    ),
    UserStyle(
        "quick casual", "short",
        "blunt, low-effort chat message straight to the ask; no intro fluff or greeting",
        casual_noise=True, weight=15,
    ),
    UserStyle(
        "plain passthrough", "short",
        "plain, direct request close to the raw notes; minimal polish, no persona or filler",
        casual_noise=False, weight=10,
    ),
    UserStyle(
        "campaign prep", "messy_notes",
        "rough tabletop-RPG scratchpad notes: setting hooks, factions, tensions, or a weird rule to build outward from",
        casual_noise=True, weight=10,
    ),
    UserStyle(
        "moment first", "medium",
        "leads with one concrete image, scene beat, or 'X meets Y' hook and asks to build outward from it",
        casual_noise=False, weight=5,
    ),
    UserStyle(
        "research handoff", "medium",
        "brief note on what they dropped in or read, asking what story might be hiding in it",
        casual_noise=False, weight=5,
    ),
)

_WEIGHTS = tuple(style.weight for style in USER_STYLES)


def pick_user_style(seed: int, *, depth: str | None = None) -> UserStyle:
    pool = USER_STYLES if depth in {None, "research"} else tuple(s for s in USER_STYLES if s.name != "research handoff")
    weights = tuple(s.weight for s in pool)
    rng = random.Random(seed)
    style, = rng.choices(pool, weights=weights)
    return style
