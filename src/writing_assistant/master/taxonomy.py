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


def draws(kinds: Sequence[str], count: int, seed: int) -> Iterator[tuple[str, str]]:
    facets = list(FACETS)
    for name, rel in SOURCES:
        path = DATA / "taxonomy" / rel
        if path.is_file():
            with path.open(newline="", encoding="utf-8") as f:
                terms = tuple(sorted({r["term"].strip() for r in csv.DictReader(f) if r["term"].strip()}))
            if terms:
                facets.append((name, terms))
    rng = random.Random(seed)
    # Sample product indices, not the Cartesian product (the on-disk lists can be large).
    space = math.prod(len(terms) for _, terms in facets)
    if count > space * len(kinds):
        raise ValueError(f"at most {space * len(kinds)} distinct prompts for these kinds")
    # Each kind gets its own portion of a random deck. The order can rotate across batches.
    decks = [iter(rng.sample(range(space), len(range(i, count, len(kinds))))) for i in range(len(kinds))]
    for i in range(count):
        k = i % len(kinds)
        choice = next(decks[k])
        hints = []
        for name, terms in facets:
            choice, j = divmod(choice, len(terms))
            hints.append(f"{name}: {terms[j]}")
        yield kinds[k], "; ".join(hints)
