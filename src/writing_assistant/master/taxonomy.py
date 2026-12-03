"""Draw creative prompts without replacement, balanced across the requested kinds."""

import csv
import math
import random
from collections.abc import Iterator, Sequence

from writing_assistant.episode.store import DATA

FACETS = (
    ("pressure", ("a closing window", "a missing resource", "an obligation comes due", "unexpected scrutiny")),
    ("tension", ("loyalty versus candor", "mercy versus duty", "certainty versus speed", "pride versus need")),
    ("dynamic", ("uneasy allies", "someone in another's debt", "rivals with a common goal", "a witness who needs protection")),
    ("complication", ("a promise comes back", "an interruption changes who is present", "evidence admits two readings",
                      "a small choice has an offstage cost")),
)
SOURCES = (
    ("dramatic situation", "plots/polti_propp_wikipedia.csv"),
    ("genre or form", "loc/lcgft_fiction_subtrees.csv"),
)


def draws(kinds: Sequence[str], count: int, seed: int, *, attempts: int = 1) -> Iterator[tuple[str, str]]:
    facets = [*FACETS, *((name, terms) for name, path in SOURCES if (terms := _terms(path)))]
    rng = random.Random(seed)
    # Sample product indices, not the Cartesian product (the on-disk lists can be large).
    space = math.prod(len(terms) for _, terms in facets)
    if (count + len(kinds) - 1) // len(kinds) * attempts > space:
        raise ValueError(f"at most {space // attempts * len(kinds)} situations for these kinds")
    # Each kind gets its own portion of a random deck. The order can rotate across batches.
    decks = [iter(rng.sample(range(space), len(range(i, count, len(kinds))) * attempts)) for i in range(len(kinds))]
    for i in range(count):
        k = i % len(kinds)
        for _ in range(attempts):
            choice = next(decks[k])
            hints = []
            for name, terms in facets:
                choice, j = divmod(choice, len(terms))
                hints.append(f"{name}: {terms[j]}")
            yield kinds[k], "; ".join(hints)


def _terms(relative: str) -> tuple[str, ...]:
    path = DATA / "taxonomy" / relative
    if not path.is_file():
        return ()
    with path.open(newline="", encoding="utf-8") as f:
        return tuple(sorted({term for row in csv.DictReader(f) if (term := (row.get("term") or "").strip())}))


def world_prime(seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    return {
        "genre": rng.choice(_terms("loc/lcgft_fiction_subtrees.csv") or
                            ("folkloric fantasy", "family drama", "social science fiction", "comedy of manners")),
        "trope": rng.choice(_terms("romance/mozaika_romance_tropes.csv") or
                            ("an inconvenient inheritance", "an enemy turned ally", "a favor comes due", "found family")),
        "tone": rng.choice(("restrained", "wry", "eerie", "tender", "feverish", "playful")),
        "conflict": rng.choice(_terms("plots/polti_propp_wikipedia.csv") or FACETS[1][1]),
    }
