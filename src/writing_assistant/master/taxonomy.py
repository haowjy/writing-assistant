"""Creative prompts drawn from the tag, genre, trope, real-world and name vocabularies.

The vocabularies live under `DATA / "taxonomy"` and are read at run time: they are not in git
(their licences differ; see that directory's README). Each source is read as paths
`(branch, ..., term)`. A prime picks a source in its facet's pool, then a branch, then a term
in that branch, so a branch with thousands of terms does not drown out one with ten. A source
that is absent (tests, another machine) falls back to a few built-in paths.

`world_prime` primes a new world (`seed.py`); `draws` gives `propose` situation hints without
replacement. Both depend only on the seed and the files on disk.
"""

from __future__ import annotations

import csv
import math
import random
import re
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.episode.store import DATA

ROOT = DATA / "taxonomy"
TermPath = tuple[str, ...]


def _first(cell: str | None) -> str:
    return (cell or "").split(" | ")[0].strip()


def _nest(*parts: str | None) -> TermPath | None:
    """A path from the non-empty parts, a part equal to its parent dropped; None without a term."""
    if not (parts[-1] or "").strip():
        return None
    out: list[str] = []
    for part in parts:
        if (part := (part or "").strip()) and (not out or out[-1] != part):
            out.append(part)
    return tuple(out)


def _default(row: dict[str, str]) -> TermPath | None:
    # Every taxonomy CSV starts `source, term, type, group`; the name lists use `name, name_type`.
    return _nest(row.get("type") or row.get("name_type") or row.get("facet") or "terms",
                 _first(row.get("group")), row.get("term") or row.get("name"))


def _typed(*types: str) -> Callable[[dict[str, str]], TermPath | None]:
    return lambda row: _nest(row["type"], row["term"]) if row["type"] in types else None


# TV Tropes files every page under media, nationality and wiki-housekeeping indexes as well;
# keep the indexes that gather story devices.
_TROPE_INDEXES = {"Plots", "Narrative Devices", "Characters as Device", "Villains", "Settings", "Heroes"}
_NAME = re.compile(r"^[^\W\d_]+(?:['’-][^\W\d_]+)*$")


def _name(branch: str, name: str, fix_case: bool = False) -> TermPath | None:
    name = name.strip()
    if fix_case and name.isupper():
        name = name.title()
    return (branch or "unspecified", name) if len(name) > 2 and _NAME.match(name) else None


@dataclass(frozen=True)
class Source:
    path: str  # relative to ROOT; also the source's key, without `.csv`
    walk: Callable[[dict[str, str]], TermPath | None] = _default
    fallback: tuple[TermPath, ...] = ()
    top: int = 0  # keep the most-counted terms only (the name lists count every year and spelling)

    @property
    def key(self) -> str:
        return self.path.removesuffix(".csv")


SOURCES = {s.key: s for s in (
    Source("loc/lcgft_fiction_subtrees.csv", lambda r: _nest(r["group"], _first(r["parents"]), r["term"]),
           (("Fiction", "Fantasy fiction"), ("Fiction", "Domestic fiction"), ("Drama", "Comedies"),
            ("Fiction", "Science fiction", "Social science fiction"))),
    Source("goodreads/goodreads_genres_ucsd2017.csv", fallback=(("ucsd_fuzzy_genre", "mystery, thriller, crime"),)),
    Source("royalroad/royalroad_tags_hf2025.csv", _typed("tag"), (("tag", "Slice of Life"), ("tag", "Portal Fantasy"))),
    Source("novelupdates/novelupdates_tags_genres.csv", fallback=(("tag", "Hidden Identity"), ("genre", "Tragedy"))),
    Source("tvtropes/tvtropes_index_edges.csv",
           lambda r: _nest(r["index"], r["member"]) if "Trope" in r["index"] or r["index"] in _TROPE_INDEXES else None,
           (("Plots", "Fish out of Water"), ("Villains", "Evil Chancellor"), ("Love Tropes", "Secret Relationship"))),
    Source("romance/mozaika_romance_tropes.csv", lambda r: _nest(r["group"], r["term"]), fallback=(("plot-device", "Forced Proximity"),
                                                           ("relationship-dynamic", "Enemies to Lovers"))),
    Source("plots/big_list_of_rpg_plots_titles.csv", fallback=(("rpg_plot", "Better Late Than Never"),
                                                               ("rpg_plot", "Any Old Port in a Storm"))),
    Source("plots/polti_propp_wikipedia.csv", fallback=(("dramatic_situation", "Supplication"),
                                                        ("dramatic_situation", "Deliverance"),
                                                        ("dramatic_situation", "Rivalry of kinsmen"),
                                                        ("dramatic_situation", "Self-sacrifice for kin"))),
    *(Source(f"nonfiction/wikidata/wikidata_{name}.csv", lambda r: _nest(_first(r["group"]), _first(r["parent"]), r["term"]),
             fallback) for name, fallback in (
        ("historical_eras", (("historical period", "Meiji era"), ("historical period", "Hanseatic League"))),
        ("biomes_ecology", (("landform", "river delta"), ("biome", "taiga"))),
        ("crafts_materials", (("craft", "bookbinding"), ("material", "salt"))),
        ("governance_systems", (("form of government", "city-state"), ("legal system", "customary law"))),
        ("occupations", (("historical profession", "lamplighter"), ("profession", "surveyor"))),
    )),
    # Real people would end up in the fiction, so `People` is left out.
    Source("nonfiction/wikipedia/wikipedia_vital4.csv",
           lambda r: None if r["top_category"] == "People" else _nest(*r["group"].split(" > "), r["term"]),
           (("Technology", "Lighthouse"), ("Society and social sciences", "Inheritance"))),
    # An entry with sub-entries is one branch; a standalone entry is a branch of its own.
    Source("nonfiction/sep/sep_entries.csv", lambda r: _nest(r["parent"], r["term"]), (("trust",), ("promises",))),
    Source("nonfiction/openalex/openalex_topics.csv", lambda r: _nest(r["field"], r["subfield"], r["term"]),
           (("Agricultural and Biological Sciences", "Ecology", "Bird migration"),)),
    Source("names/normalized/ssa-baby-names.csv", lambda r: _name(r["gender_usage"], r["name"]),
           (("F", "Opal"), ("M", "Rufus"), ("F", "Winifred"), ("M", "Desmond")), top=5000),
    Source("names/normalized/ons-babynames-1996-2025.csv", lambda r: _name(r["gender_usage"], r["name"]),
           (("F", "Imogen"), ("M", "Callum")), top=5000),
    Source("names/normalized/wikidata-given-names.csv", lambda r: _name(r["culture_or_language"], r["name"]),
           (("Polish", "Bożena"), ("Japanese", "Haruki"))),
    Source("names/normalized/census-surnames-2000.csv", lambda r: _name("US", r["name"], fix_case=True),
           (("US", "Okafor"), ("US", "Lindqvist"), ("US", "Pereira"), ("US", "Hollis")), top=5000),
    Source("names/normalized/wikidata-family-names.csv", lambda r: _name(r["culture_or_language"], r["name"]),
           (("Danish", "Aabech"), ("Hungarian", "Kovács"))),
    Source("names/normalized/ai-slop-names.csv", lambda r: ("ai_slop", r["name"].strip().casefold()),
           tuple(("ai_slop", n) for n in ("elara", "kael", "vance", "thorne", "lyra", "seraphina", "silas"))),
)}

# A facet's pool: (source key, branches to keep or None for all).
_Pool = tuple[tuple[str, tuple[str, ...] | None], ...]
GENRE: _Pool = (("loc/lcgft_fiction_subtrees", None), ("goodreads/goodreads_genres_ucsd2017", None),
                ("royalroad/royalroad_tags_hf2025", None), ("novelupdates/novelupdates_tags_genres", ("genre",)))
TROPE: _Pool = (("tvtropes/tvtropes_index_edges", None), ("romance/mozaika_romance_tropes", None),
                ("novelupdates/novelupdates_tags_genres", ("tag",)))
CONFLICT: _Pool = (("plots/polti_propp_wikipedia", ("dramatic_situation",)), ("plots/big_list_of_rpg_plots_titles", None))
TEXTURE: dict[str, _Pool] = {
    "era": (("nonfiction/wikidata/wikidata_historical_eras", None),),
    "landscape": (("nonfiction/wikidata/wikidata_biomes_ecology", None),),
    "craft or material": (("nonfiction/wikidata/wikidata_crafts_materials", None),),
    "institution": (("nonfiction/wikidata/wikidata_governance_systems", None),),
    "occupation": (("nonfiction/wikidata/wikidata_occupations", None),),
    "concept": (("nonfiction/wikipedia/wikipedia_vital4", None), ("nonfiction/sep/sep_entries", None)),
}
TOPIC: _Pool = (*TEXTURE["concept"], ("nonfiction/openalex/openalex_topics", None))
GIVEN: _Pool = (("names/normalized/ssa-baby-names", None), ("names/normalized/ons-babynames-1996-2025", None),
                ("names/normalized/wikidata-given-names", None))
SURNAME: _Pool = (("names/normalized/census-surnames-2000", None), ("names/normalized/wikidata-family-names", None))
SLOP = "names/normalized/ai-slop-names"
TONES = ("restrained", "wry", "eerie", "tender", "feverish", "playful", "elegiac", "brisk", "sardonic", "hushed")
MODES = ("original", "real-world")
NAMES = 6


def discovered() -> dict[str, Source]:
    """Every source the explorer can browse: the registry, and any other CSV on disk read by `_default`."""
    found = {(s := Source(str(p.relative_to(ROOT)))).key: s for p in sorted(ROOT.rglob("*.csv"))
             if "raw" not in p.relative_to(ROOT).parts}
    return found | SOURCES


@cache
def paths(key: str) -> tuple[TermPath, ...]:
    """Sorted distinct paths of a source, or its fallback when the file is absent."""
    source = SOURCES.get(key) or Source(f"{key}.csv")
    file = ROOT / source.path
    if not file.is_file():
        return tuple(sorted(set(source.fallback)))
    counts: Counter[TermPath] = Counter()
    with file.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if path := source.walk(row):
                counts[path] += int(float(row.get("count") or 0)) if source.top else 1
    keep = (p for p, _ in counts.most_common(source.top)) if source.top else counts
    return tuple(sorted(keep))


def on_disk(key: str) -> bool:
    return (ROOT / (SOURCES.get(key) or Source(f"{key}.csv")).path).is_file()


@cache
def _branches(key: str, keep: tuple[str, ...] | None) -> dict[str, tuple[TermPath, ...]]:
    out: dict[str, list[TermPath]] = {}
    for path in paths(key):
        if keep is None or path[0] in keep:
            out.setdefault(path[0], []).append(path)
    return {b: tuple(ps) for b, ps in out.items()}


def terms(key: str, keep: tuple[str, ...] | None = None) -> tuple[str, ...]:
    return tuple(sorted({p[-1] for ps in _branches(key, keep).values() for p in ps}))


def sample(rng: random.Random, pool: _Pool) -> dict:
    """Source, then branch, then term: `{"term", "source", "path"}` (the path ends with the term)."""
    key, keep = rng.choice([entry for entry in pool if _branches(*entry)])
    branches = _branches(key, keep)
    path = rng.choice(branches[rng.choice(sorted(branches))])
    return {"term": path[-1], "source": key, "path": list(path)}


def names(rng: random.Random, count: int = NAMES) -> list[dict]:
    """Given name and surname from the name lists, none of either in the AI-slop list."""
    slop = set(terms(SLOP))
    out: list[dict] = []
    while len(out) < count:
        given, surname = sample(rng, GIVEN), sample(rng, SURNAME)
        full = f"{given['term']} {surname['term']}"
        if given["term"].casefold() in slop or surname["term"].casefold() in slop or any(n["name"] == full for n in out):
            continue
        out.append({"name": full, "given": given, "surname": surname})
    return out


class Work(BaseModel):
    """An inspiration (`--inspire`, `--inspire-file`) or a pre-existing world (`--world-premise`)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    title: str = Field(min_length=1)
    synopsis: str = ""
    tags: list[str] = Field(default_factory=list)


def world_prime(seed: int, mode: str = "original", inspirations: Sequence[Work] = (),
                pre_existing: Work | None = None) -> dict:
    """The creative prime of a new world.

    `original` mixes a fiction genre, trope and conflict with two real-world facets; `real-world`
    draws only real-world facets. Inspirations blend with those facets: more than two are a pool
    the seed draws one or two from. A pre-existing world replaces genre and setting: it gets a
    conflict and one real-world twist. Names are drawn for every mode.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if pre_existing and (inspirations or mode != "original"):
        raise ValueError("a pre-existing world sets its own setting: give it without inspirations or a mode")
    rng = random.Random(seed)
    if pre_existing:
        twist = rng.choice(sorted(TEXTURE))
        facets = {"conflict": sample(rng, CONFLICT), f"twist ({twist})": sample(rng, TEXTURE[twist])}
    elif mode == "real-world":
        facets = {name: sample(rng, pool) for name, pool in (
            ("era", TEXTURE["era"]), ("occupation", TEXTURE["occupation"]),
            ("craft or material", TEXTURE["craft or material"]), ("institution", TEXTURE["institution"]),
            ("topic", TOPIC), ("conflict", CONFLICT))}
    else:
        facets = {"genre": sample(rng, GENRE), "trope": sample(rng, TROPE), "conflict": sample(rng, CONFLICT)}
        facets |= {name: sample(rng, TEXTURE[name]) for name in rng.sample(sorted(TEXTURE), 2)}
    # Names and inspirations draw from streams of their own: changing the mode keeps the cast.
    prime = {"seed": seed, "mode": mode, "facets": facets, "tone": rng.choice(TONES),
             "names": names(random.Random(f"{seed}:names"))}
    works = list(inspirations)
    if len(works) > 2:
        pick = random.Random(f"{seed}:inspirations")
        works = pick.sample(works, pick.choice((1, 2)))
    prime["inspirations"] = [w.model_dump() for w in works]
    prime["premise"] = pre_existing.model_dump() if pre_existing else None
    return prime


FACETS = (
    ("pressure", ("a closing window", "a missing resource", "an obligation comes due", "unexpected scrutiny")),
    ("tension", ("loyalty versus candor", "mercy versus duty", "certainty versus speed", "pride versus need")),
    ("dynamic", ("uneasy allies", "someone in another's debt", "rivals with a common goal", "a witness who needs protection")),
    ("complication", ("a promise comes back", "an interruption changes who is present", "evidence admits two readings",
                      "a small choice has an offstage cost")),
)
DRAWN = (
    ("dramatic situation", "plots/polti_propp_wikipedia", ("dramatic_situation",)),
    ("plot hook", "plots/big_list_of_rpg_plots_titles", None),
    ("genre or form", "loc/lcgft_fiction_subtrees", None),
)


def draws(kinds: Sequence[str], count: int, seed: int, *, attempts: int = 1) -> Iterator[tuple[str, str]]:
    facets = [*FACETS, *((name, terms(key, keep)) for name, key, keep in DRAWN)]
    rng = random.Random(seed)
    # Sample product indices, not the Cartesian product (the on-disk lists can be large).
    space = math.prod(len(ts) for _, ts in facets)
    if (count + len(kinds) - 1) // len(kinds) * attempts > space:
        raise ValueError(f"at most {space // attempts * len(kinds)} situations for these kinds")
    # Each kind gets its own portion of a random deck. The order can rotate across batches.
    decks = [iter(rng.sample(range(space), len(range(i, count, len(kinds))) * attempts)) for i in range(len(kinds))]
    for i in range(count):
        k = i % len(kinds)
        for _ in range(attempts):
            choice = next(decks[k])
            hints = []
            for name, ts in facets:
                choice, j = divmod(choice, len(ts))
                hints.append(f"{name}: {ts[j]}")
            yield kinds[k], "; ".join(hints)


def read_works(file: Path) -> list[Work]:
    """`--inspire-file`: one JSON object per line with `title`, optional `synopsis` and `tags`."""
    with file.open(encoding="utf-8") as f:
        return [Work.model_validate_json(line) for line in f if line.strip()]
