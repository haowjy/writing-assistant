"""Creative prompts drawn from the story, world and name vocabularies.

The vocabularies live under `DATA / "taxonomy"` and are read at run time: they are not in git
(their licenses differ; see that directory's README). Each source is read as paths
`(branch, ..., term)`. A prime picks a source in its facet's pool, then a branch, then a term
in that branch, so a branch with thousands of terms does not drown out one with ten. A source
that is absent (tests, another machine) falls back to a few built-in paths.

That is the old arm, pinned for creative-priming comparisons (`priming/old_sampler_snapshot.json`;
change it only on purpose). The repaired arm (`arm=REPAIRED`) reads the same pools from the
canonical registry `priming/registry.py` builds, with the absent facet files replaced through
`REPAIRS`, and in strict mode raises `MissingSource` rather than fall back.

`world_prime` primes a new world (`seed.py`); `draws` gives the taxonomy preview situation hints without
replacement. Both depend only on the seed and the files on disk.

Names are indexed apart from the term paths, keeping culture, gender and meaning.
The standalone seeder can draw names from one culture or look them up with
`list_name_cultures` and `search_names`; idea starts leave naming to the builder. No name in `ai-slop-names.csv` is ever indexed.
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import cache
from itertools import zip_longest
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.episode.store import DATA

# WA_TAXONOMY_ROOT points the old arm at a pinned copy of its inputs (`CP/old-sampler/`, written
# by `priming.registry snapshot --write`), so later edits under `taxonomy/` cannot move it.
# Read once at import: every reader below is cached.
ROOT = Path(os.environ.get("WA_TAXONOMY_ROOT") or DATA / "taxonomy")
# The repaired arm's one table, written by `priming/registry.py`.
REGISTRY = DATA / "creative-priming" / "v0" / "registry" / "terms.jsonl"
TermPath = tuple[str, ...]


class Term(BaseModel):
    """One registry row: a term in one source's tree."""

    model_config = ConfigDict(extra="forbid")

    term_id: str  # "<source>:<the source's own id>", or a path hash where the source has none
    source: str  # registry source key, e.g. "scholarly/thompson", "loc/lcgft_fiction_subtrees"
    path: list[str]  # branch, ..., term: the source's own hierarchy, ending with `term`
    term: str
    gloss: str = ""
    parent_ids: list[str] = Field(default_factory=list)  # the path's parent first; resolved ids only
    licence: str
    purpose: dict[str, bool]


@dataclass(frozen=True)
class Arm:
    """Which vocabulary a draw reads. The old arm reads ROOT's files and falls back to built-in
    paths; the repaired arm reads the registry, through `REPAIRS`. `strict` raises on a missing or
    empty source instead of falling back (for the repaired arm: instead of the old arm's paths)."""

    repaired: bool = False
    strict: bool = False


OLD = Arm()
REPAIRED = Arm(repaired=True, strict=True)


class MissingSource(LookupError):
    pass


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


# Chapter headings only, not the catalogs' prose.
# Georges Polti, The Thirty-Six Dramatic Situations, tr. Lucile Ray (1921, public domain in the US).
# https://archive.org/details/thirtysixdramati00polt
_POLTI = (
    "Supplication", "Deliverance", "Crime pursued by vengeance",
    "Vengeance taken for kindred upon kindred", "Pursuit", "Disaster",
    "Falling prey to cruelty or misfortune", "Revolt", "Daring enterprise", "Abduction",
    "The enigma", "Obtaining", "Enmity of kinsmen", "Rivalry of kinsmen", "Murderous adultery",
    "Madness", "Fatal imprudence", "Involuntary crimes of love", "Slaying of a kinsman unrecognized",
    "Self-sacrificing for an ideal", "Self-sacrifice for kindred", "All sacrificed for a passion",
    "Necessity of sacrificing loved ones", "Rivalry of superior and inferior", "Adultery",
    "Crimes of love", "Discovery of the dishonor of a loved one", "Obstacles to love",
    "An enemy loved", "Ambition", "Conflict with a god", "Mistaken jealousy", "Erroneous judgment",
    "Remorse", "Recovery of a lost one", "Loss of loved ones",
)
# Stith Thompson's Motif-Index, chapter codes and headings adapted from Katja Mellmann,
# Thompson's Motif-Index as CSV File (2020), https://doi.org/10.17605/OSF.IO/XEB67
# CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); heading case normalized,
# "Tabu" respelled "Taboo" and "Z: Miscellaneous" omitted.
_THOMPSON = (
    ("A", "Mythological motifs"), ("B", "Animals"), ("C", "Taboo"), ("D", "Magic"),
    ("E", "The Dead"), ("F", "Marvels"), ("G", "Ogres"), ("H", "Tests"),
    ("J", "The wise and the foolish"), ("K", "Deceptions"), ("L", "Reversal of fortune"),
    ("M", "Ordaining the future"), ("N", "Chance and fate"), ("P", "Society"),
    ("Q", "Rewards and punishments"), ("R", "Captives and fugitives"),
    ("S", "Unnatural cruelty"), ("T", "Sex"), ("U", "The nature of life"), ("V", "Religion"),
    ("W", "Traits of character"), ("X", "Humor"),
)
TONES = ("restrained", "wry", "eerie", "tender", "feverish", "playful", "elegiac", "brisk", "sardonic", "hushed")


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
    Source("plots/polti.csv", fallback=tuple(("dramatic situation", term) for term in _POLTI)),
    Source("world/thompson_motif_index.csv", fallback=_THOMPSON),
    Source("story/tones.csv", fallback=tuple(("tone", term) for term in TONES)),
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
    Source("world/cultures.csv", fallback=(
        ("Baltic", "Hanseatic merchant towns"), ("Pacific", "Polynesian wayfinding traditions"),
        ("Northeast Asia", "Joseon-era Korean court life"), ("Andes", "Inca road and relay networks"),
        ("West Africa", "the book trade in medieval Timbuktu"),
        ("Mediterranean", "the multilingual port neighborhoods of Ottoman Salonica"),
    )),
    Source("world/myth_and_folklore.csv", fallback=(
        ("Greek", "Greek gods bound by a vow on the Styx"), ("Norse", "blood feuds in the Icelandic sagas"),
        ("Yoruba", "Yoruba oral traditions about the orisha"), ("Welsh", "the bargains of the Mabinogion"),
        ("Japanese", "yōkai stories about objects that come to life"),
        ("Irish", "Otherworld journeys in the immrama"),
    )),
    Source("world/fictional_traditions.csv", fallback=(
        ("invented", "a guild that adopts its apprentices as kin"),
        ("invented", "a city that retires its street names when the people they honor are forgotten"),
        ("invented", "a diaspora that sends the same set of wedding clothes from household to household"),
        ("fictional", "workaday civic institutions in Discworld"),
        ("fictional", "competing loyalties across public institutions in The Wire"),
        ("fictional", "a school and its hidden subculture, as in Harry Potter"),
    )),
    # Turn survey variables into tensions, not stock characters or claims about real populations.
    Source("world/social_friction.csv", fallback=(
        ("objective class", "an advanced degree that brings status but not a living"),
        ("objective class", "a trade that pays better than the professions that look down on it"),
        ("subjective class", "new money and an old working-class allegiance"),
        ("subjective class", "middle-class pride on an income that no longer covers rent"),
        ("property", "renters and homeowners sharing the cost of a flood"),
        ("property", "an inherited house nobody can afford to keep"),
        ("labor relation", "the same job done for a union wage and for a subcontractor"),
        ("labor relation", "a family firm that depends on relatives working unpaid"),
        ("race and origin", "neighbors who disagree about when a newcomer becomes a local"),
        ("race and origin", "a census category that splits a family across official identities"),
        ("language", "a child interpreting for a parent at a public hearing"),
        ("language", "a trade conducted in one language and licensed in another"),
        ("religion", "regular attendance without belief"),
        ("religion", "one congregation split over what counts as keeping the faith"),
        ("politics", "a lifelong party voter at odds with the local party"),
        ("politics", "neighbors who agree on the work but not on whose plan it was"),
        ("place", "a commuter town that needs a train the city wants to cut"),
        ("place", "a college town divided between term-time and year-round residents"),
        ("household", "three generations negotiating who gets the one spare room"),
        ("household", "a household built on care with no legal tie between its members"),
        ("trust", "neighbors who trust each other but won't call a public official"),
        ("trust", "a bank with a better reputation than the town council"),
        ("moral culture", "duty to family pulling against the right to leave"),
        ("moral culture", "the gap between what is fair and what keeps everyone fed"),
    )),
    Source("names/normalized/ssa-baby-names.csv", lambda r: _name(r["gender_usage"], r["name"]),
           (("F", "Opal"), ("M", "Rufus"), ("F", "Winifred"), ("M", "Desmond")), top=5000),
    Source("names/normalized/ons-babynames-1996-2025.csv", lambda r: _name(r["gender_usage"], r["name"]),
           (("F", "Imogen"), ("M", "Callum")), top=5000),
    # The Wikidata fallbacks are whole casts: `names` needs a culture with given names and surnames.
    Source("names/normalized/wikidata-given-names.csv", lambda r: _name(r["culture_or_language"], r["name"]),
           tuple((culture, n) for culture, ns in (
               ("Polish", ("Bożena", "Tomasz", "Agnieszka", "Jerzy", "Halina", "Wojciech")),
               ("Japanese", ("Haruki", "Aiko", "Ren", "Chiyo", "Isamu", "Michiko")),
               ("Danish", ("Mette", "Søren", "Ingrid", "Anders", "Karen", "Niels"))) for n in ns)),
    Source("names/normalized/census-surnames-2000.csv", lambda r: _name("US", r["name"], fix_case=True),
           (("US", "Okafor"), ("US", "Lindqvist"), ("US", "Pereira"), ("US", "Hollis")), top=5000),
    Source("names/normalized/wikidata-family-names.csv", lambda r: _name(r["culture_or_language"], r["name"]),
           tuple((culture, n) for culture, ns in (
               ("Polish", ("Nowak", "Kowalczyk", "Wójcik", "Mazur", "Zając", "Krawczyk")),
               ("Japanese", ("Tanaka", "Mori", "Ishikawa", "Fujita", "Okada", "Nakamura")),
               ("Danish", ("Aabech", "Lund", "Kjær", "Holm", "Thomsen", "Dahl"))) for n in ns)),
    Source("names/normalized/wiktionary-names.csv", lambda r: _name(r["culture_or_language"], r["name"])),
    Source("names/normalized/ai-slop-names.csv", lambda r: ("ai_slop", r["name"].strip().casefold()),
           tuple(("ai_slop", n) for n in ("elara", "kael", "vance", "thorne", "lyra", "seraphina", "silas"))),
)}

# A facet's pool: (source key, branches to keep or None for all).
_Pool = tuple[tuple[str, tuple[str, ...] | None], ...]
GENRE: _Pool = (("loc/lcgft_fiction_subtrees", None), ("goodreads/goodreads_genres_ucsd2017", None),
                ("royalroad/royalroad_tags_hf2025", None), ("novelupdates/novelupdates_tags_genres", ("genre",)))
TROPE: _Pool = (("tvtropes/tvtropes_index_edges", None), ("romance/mozaika_romance_tropes", None),
                ("novelupdates/novelupdates_tags_genres", ("tag",)))
POLTI: _Pool = (("plots/polti", None),)
PLOT_HOOK: _Pool = (("plots/big_list_of_rpg_plots_titles", None),)
CONFLICT = POLTI + PLOT_HOOK
WORLD_POOLS: dict[str, _Pool] = {
    "culture": (("world/cultures", None), ("nonfiction/wikidata/wikidata_historical_eras", None)),
    "myth or folklore": (("world/myth_and_folklore", None),),
    "fictional tradition": (("world/fictional_traditions", None),),
    "social friction": (("world/social_friction", None),),
    "world detail": (
        ("nonfiction/wikidata/wikidata_biomes_ecology", None),
        ("nonfiction/wikidata/wikidata_crafts_materials", None),
        ("nonfiction/wikidata/wikidata_governance_systems", None),
        ("nonfiction/wikidata/wikidata_occupations", None),
        ("nonfiction/wikipedia/wikipedia_vital4", None),
        ("nonfiction/sep/sep_entries", None),
        ("nonfiction/openalex/openalex_topics", None),
    ),
}
STORY_POOLS: dict[str, _Pool] = {
    "motif": (("world/thompson_motif_index", None),),
    "polti": POLTI,
    "conflict": PLOT_HOOK,
    "tone": (("story/tones", None),),
    "genre": GENRE,
    "trope": TROPE,
}
_ROLL_POOLS = STORY_POOLS | {
    "culture": WORLD_POOLS["culture"],
    "social_friction": WORLD_POOLS["social friction"],
    "conflict": CONFLICT,
}
_ANY_POOLS = (*WORLD_POOLS.items(), *STORY_POOLS.items())

# AFS Ethnographic Thesaurus branches that describe practices, not peoples: the repaired culture
# facet draws customs and periods from sourced trees instead of national labels.
AFS_CULTURE = ("foodways", "ritual", "belief", "social dynamics", "migration and settlement",
               "verbal arts and literature", "performance", "dance", "transmission", "work")
# The repaired arm: the registry sources that stand in for an old source (absent files whose
# fallbacks were the only terms). Any other source is read from the registry under its own key.
REPAIRS: dict[str, _Pool] = {
    "world/thompson_motif_index": (("scholarly/thompson", None),),
    "world/myth_and_folklore": (("scholarly/atu", None), ("scholarly/thompson", ("A. Mythological motifs",))),
    "world/cultures": (("scholarly/periodo", None), ("scholarly/afs", AFS_CULTURE)),
    "world/fictional_traditions": (("editorial/fictional_traditions", None),),
    "world/social_friction": (("editorial/social_friction", None),),
    "plots/polti": (("editorial/polti", None),),
    "story/tones": (("editorial/tones", None),),
}
# Name tables with a culture per name; the counted lists (US, England and Wales) add the common
# modern names. A cast is drawn from the cultured tables unless `culture` names another.
CULTURED = ("names/normalized/wikidata-given-names", "names/normalized/wikidata-family-names",
            "names/normalized/wiktionary-names")
COUNTED = ("names/normalized/ssa-baby-names", "names/normalized/ons-babynames-1996-2025",
           "names/normalized/census-surnames-2000")
SLOP = "names/normalized/ai-slop-names"
NAME_KINDS = ("given", "surname")
FAMILY_FIRST = ("Chinese", "Hungarian", "Japanese", "Korean", "Vietnamese")
MODES = ("original", "real-world")
NAMES = 6


@cache
def discovered() -> dict[str, Source]:
    """Every source the explorer can browse: the registry, and any other CSV on disk read by `_default`."""
    found = {(s := Source(str(p.relative_to(ROOT)))).key: s for p in sorted(ROOT.rglob("*.csv"))
             if "raw" not in p.relative_to(ROOT).parts}
    return found | SOURCES


@cache
def registry() -> dict[str, tuple[TermPath, ...]]:
    """The registry's sorted distinct paths by source; empty when it has not been built."""
    if not REGISTRY.is_file():
        return {}
    out: dict[str, set[TermPath]] = defaultdict(set)
    with REGISTRY.open(encoding="utf-8") as f:
        for line in f:
            term = Term.model_validate_json(line)
            out[term.source].add(tuple(term.path))
    return {k: tuple(sorted(v)) for k, v in out.items()}


@cache
def paths(key: str, arm: Arm = OLD) -> tuple[TermPath, ...]:
    """Sorted distinct paths of a source, or its fallback when the file is absent.

    The repaired arm reads `key` from the registry and, lenient, falls back to the old arm's
    paths; a strict arm raises `MissingSource` wherever another would fall back.
    """
    if arm.repaired:
        if found := registry().get(key, ()):
            return found
        if arm.strict:
            raise MissingSource(f"{key}: no terms in {REGISTRY}")
        return paths(key)
    source = SOURCES.get(key) or Source(f"{key}.csv")
    file = ROOT / source.path
    if not file.is_file():
        if arm.strict:
            raise MissingSource(f"{key}: {file} is absent")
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
def _branches(key: str, keep: tuple[str, ...] | None, arm: Arm = OLD) -> dict[str, tuple[TermPath, ...]]:
    out: dict[str, list[TermPath]] = {}
    for path in paths(key, arm):
        if keep is None or path[0] in keep:
            out.setdefault(path[0], []).append(path)
    if arm.strict and not out:
        raise MissingSource(f"{key}: none of the branches {keep}")
    return {b: tuple(ps) for b, ps in out.items()}


def entries(pool: _Pool, arm: Arm = OLD) -> tuple[tuple[str, tuple[str, ...] | None], ...]:
    """The (source, branches) a pool reads in an arm; the old arm reads the pool as written.

    A lenient repaired arm keeps an old entry whose repair found nothing, and `paths` then
    gives it the old arm's terms.
    """
    if not arm.repaired:
        return pool
    out = []
    for key, keep in pool:
        repaired = REPAIRS.get(key, ((key, keep),))
        if arm.strict or any(_branches(*e, arm) for e in repaired):
            out += repaired
        else:
            out.append((key, keep))
    return tuple(out)


def preflight(arm: Arm) -> list[str]:
    """Every source a facet would draw from that is missing or empty in `arm`, read strictly."""
    strict = Arm(arm.repaired, strict=True)
    problems = []
    for pool in (*WORLD_POOLS.values(), *_ROLL_POOLS.values(), *((e[1:],) for e in DRAWN)):
        for entry in entries(pool, strict):
            try:
                _branches(*entry, strict)
            except MissingSource as e:
                problems.append(str(e))
    return sorted(set(problems))


def terms(key: str, keep: tuple[str, ...] | None = None, arm: Arm = OLD) -> tuple[str, ...]:
    """Every term a pool entry offers; in the repaired arm, from every source that repairs it."""
    return tuple(sorted({p[-1] for e in entries(((key, keep),), arm)
                         for ps in _branches(*e, arm).values() for p in ps}))


def sample(rng: random.Random, pool: _Pool, arm: Arm = OLD) -> dict:
    """Source, then branch, then term: `{"term", "source", "path"}` (the path ends with the term)."""
    key, keep = rng.choice([entry for entry in entries(pool, arm) if _branches(*entry, arm)])
    branches = _branches(key, keep, arm)
    path = rng.choice(branches[rng.choice(sorted(branches))])
    return {"term": path[-1], "source": key, "path": list(path)}


def roll_inspiration(kind: str = "any", count: int = 3, arm: Arm = OLD) -> dict:
    """Roll 1–6 optional ideas. Keep, drop, or remix them; they aren't canon.

    Kinds: any, culture, social_friction, motif (Thompson), polti (dramatic situations),
    conflict, tone, genre, trope.
    """
    if kind != "any" and kind not in _ROLL_POOLS:
        return {"ok": False, "error": f"kind must be one of any, {', '.join(_ROLL_POOLS)}"}
    if not 1 <= count <= 6:
        return {"ok": False, "error": "count must be from 1 to 6"}
    pool_items = _ANY_POOLS if kind == "any" else ((kind, _ROLL_POOLS[kind]),)
    rng = random.Random()
    seen: set[str] = set()
    picked: list[dict[str, str]] = []
    for _ in range(count * 8):
        if len(picked) >= count:
            break
        item_kind, pool = rng.choice(pool_items)
        draw = sample(rng, pool, arm)
        term = str(draw["term"])
        key = term.casefold()
        if key in seen:
            continue
        seen.add(key)
        picked.append({"kind": item_kind, "term": term})
    return {"ok": True, "kind": kind, "inspirations": picked}


@dataclass(frozen=True)
class Name:
    name: str
    kind: str  # given | surname
    culture: str  # as the table has it, may list several ("English, German"); "" when unknown
    gender: str = ""  # M, F or M/F
    meaning: str = ""
    count: int = 0

    def cultures(self) -> list[str]:
        return self.culture.split(", ") if self.culture else []

    def card(self) -> dict:
        """The non-empty fields a reader sees (the tools, the prime)."""
        meaning = self.meaning if len(self.meaning) <= 240 else self.meaning[:239] + "…"
        out = {"name": self.name, "kind": self.kind, "culture": self.culture, "gender": self.gender, "meaning": meaning}
        return {k: v for k, v in out.items() if v}


# Wikidata describes most names only by kind; that says nothing of meaning, sometimes the gender.
_GENERIC = re.compile(r"(?:(male|female|unisex) )?(?:given name|family name|surname|first name)", re.I)
_GENDER = {"m": "M", "f": "F", "m/f": "M/F", "male,female": "M/F", "male": "M", "female": "F", "unisex": "M/F"}
# Wiktionary's "AI-slop check" rows were fetched to vet candidate slop names: not a culture.
_SKIP_CULTURE, _NO_CULTURE = "ai-slop check", "multiple languages"


@cache
def _names_in(key: str) -> tuple[Name, ...]:
    """One name table, AI-slop names dropped; a counted list keeps its most-counted names."""
    source = SOURCES[key]
    kind = "surname" if "family" in key or "surname" in key else "given"
    if not on_disk(key):
        return () if key in COUNTED else tuple(Name(p[-1], kind, p[0]) for p in paths(key))
    # Rows are summed per distinct name first: the SSA list has two million (a name per year).
    raw: Counter[tuple[str, ...]] = Counter()
    with (ROOT / source.path).open(newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        header = next(rows)
        cols = [header.index(c) for c in ("name", "name_type", "culture_or_language", "gender_usage",
                                          "meaning_or_etymology", "count")]
        for row in rows:
            name, name_type, culture, gender, meaning, count = (row[i] for i in cols)
            # The counted lists' meaning column holds ranks and census shares, not meanings.
            meaning = "" if source.top else meaning.strip()
            raw[name, name_type, culture.strip(), gender.strip(), meaning] += int(float(count or 0))
    slop = set(terms(SLOP))
    counts: Counter[tuple[str, str, str, str]] = Counter()
    meanings: dict[tuple[str, str, str, str], str] = {}
    for (name, name_type, culture, gender, meaning), count in raw.items():
        path = source.walk({"name": name, "culture_or_language": culture, "gender_usage": gender})
        if name_type not in NAME_KINDS or not path or path[-1].casefold() in slop or culture.casefold() == _SKIP_CULTURE:
            continue
        gender = _GENDER.get(gender.casefold(), "")
        if generic := _GENERIC.fullmatch(meaning):
            meaning = ""
            gender = gender or _GENDER.get((generic[1] or "").casefold(), "")
        culture = ", ".join(c for c in (part.strip() for part in culture.split(",")) if c.casefold() != _NO_CULTURE)
        k = (path[-1], name_type, culture, gender)
        counts[k] += count
        meanings[k] = meanings.get(k) or meaning
    return tuple(Name(*k, meanings.get(k, ""), c) for k, c in counts.most_common(source.top or None))


@cache
def name_index() -> tuple[Name, ...]:
    """Every indexed name; the first call reads the counted lists (seconds)."""
    return tuple(n for key in (*CULTURED, *COUNTED) for n in _names_in(key))


def _by_culture(index: Sequence[Name]) -> dict[str, dict[str, dict[str, Name]]]:
    """culture -> kind -> distinct name -> its most-counted record."""
    out: dict[str, dict[str, dict[str, Name]]] = defaultdict(lambda: {k: {} for k in NAME_KINDS})
    for n in index:
        for culture in n.cultures():
            best = out[culture][n.kind].setdefault(n.name, n)
            if n.count > best.count:
                out[culture][n.kind][n.name] = n
    return out


def list_name_cultures(query: str = "", limit: int = 40) -> list[dict]:
    """Cultures and languages matching `query`, with their numbers of given names and surnames."""
    q = query.strip().casefold()
    rows = [{"culture": c, "given": len(k["given"]), "surname": len(k["surname"])}
            for c, k in _by_culture(name_index()).items() if q in c.casefold()]
    return sorted(rows, key=lambda r: (-r["given"] - r["surname"], r["culture"]))[:limit]


def _latin(name: str) -> bool:
    return all(unicodedata.name(c, "").startswith("LATIN") for c in name if c.isalpha())


def _plain(name: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", name.casefold()) if c.isalpha())


def search_names(*, culture: str = "", kind: str = "", query: str = "", similar_to: str = "",
                 limit: int = 20, seed: int | None = None) -> list[dict]:
    """Names by culture substring, kind (given, surname), and `query` in the name or its meaning.

    `similar_to` ranks by spelling similarity to that name (variants, siblings), the name itself
    left out. Otherwise `seed` samples reproducibly; without one the most-counted names come
    first, alternating across cultures.
    """
    if kind not in ("", *NAME_KINDS):
        raise ValueError(f"kind must be one of {', '.join(NAME_KINDS)} or empty")
    c, q = culture.strip().casefold(), query.strip().casefold()
    seen: set[tuple[str, str, str]] = set()
    found: list[Name] = []
    for n in name_index():
        if ((not c or c in n.culture.casefold()) and (not kind or n.kind == kind)
                and (not q or q in n.name.casefold() or q in n.meaning.casefold())
                and (key := (n.name, n.kind, n.culture)) not in seen):
            seen.add(key)
            found.append(n)
    if target := _plain(similar_to):
        matcher = SequenceMatcher(b=target, autojunk=False)
        scored = []
        for n in found:
            if (plain := _plain(n.name)) != target:
                matcher.set_seq1(plain)
                if matcher.real_quick_ratio() >= 0.6 and matcher.quick_ratio() >= 0.6 and (r := matcher.ratio()) >= 0.6:
                    scored.append((-r, -n.count, n))
        found = [n for *_, n in sorted(scored, key=lambda t: t[:2])]
    elif seed is not None:
        found = random.Random(seed).sample(found, min(limit, len(found)))
    else:
        groups: dict[str, list[Name]] = defaultdict(list)
        for n in sorted(found, key=lambda n: -n.count):
            groups[n.culture].append(n)
        found = [n for rank in zip_longest(*groups.values()) for n in rank if n]
    return [n.card() for n in found[:limit]]


def names(seed: int, n: int = NAMES, culture: str | None = None) -> list[dict]:
    """`n` full names from one culture: `culture` (the best match for it) or one the seed picks.

    A picked culture has `n` given names and surnames in the cultured tables; a named one is
    looked up in every table and gives at most one name per given name it has. Names are in
    Latin script, as the prompts are: Wiktionary lists Russian or Greek names in their own.
    """
    rng = random.Random(f"{seed}:names")
    by = _by_culture([m for m in (name_index() if culture else (m for key in CULTURED for m in _names_in(key)))
                      if _latin(m.name)])
    whole = {c: k for c, k in by.items() if k["given"] and k["surname"]}
    if culture:
        q = culture.strip().casefold()
        matches = [c for c in whole if q in c.casefold()]
        if not matches:
            raise ValueError(f"no culture matching {culture!r} has both given names and surnames in Latin script")
        chosen = next((c for c in matches if c.casefold() == q),
                      max(matches, key=lambda c: (len(whole[c]["given"]) + len(whole[c]["surname"]), c)))
    else:
        chosen = rng.choice(sorted(c for c, k in whole.items() if min(len(k["given"]), len(k["surname"])) >= n))
    given, surnames = sorted(whole[chosen]["given"].values(), key=lambda m: m.name), sorted(whole[chosen]["surname"])
    out = []
    for g in rng.sample(given, min(n, len(given))):
        s = whole[chosen]["surname"][rng.choice(surnames)]
        full = f"{s.name} {g.name}" if chosen in FAMILY_FIRST else f"{g.name} {s.name}"
        out.append({"name": full, "culture": chosen, "given": g.card(), "surname": s.card()})
    return out


class Work(BaseModel):
    """An inspiration (`--inspire`, `--inspire-file`) or a pre-existing world (`--world-premise`)."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="ignore")

    title: str = Field(min_length=1)
    synopsis: str = ""
    tags: list[str] = Field(default_factory=list)


def world_prime(seed: int, mode: str = "original", inspirations: Sequence[Work] = (),
                pre_existing: Work | None = None, culture: str | None = None, *,
                draw_names: bool = True, arm: Arm = OLD) -> dict:
    """Draw up to six distinct hints, allowing several from the same facet.

    Modes keep their labels for callers. They draw from the same pools; even a grounded story
    can borrow from folklore or fiction. The standalone seeder still expects name suggestions.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if pre_existing and (inspirations or mode != "original"):
        raise ValueError("a pre-existing world sets its own setting: give it without inspirations or a mode")
    rng = random.Random(seed)
    story = STORY_POOLS
    if pre_existing:
        story = {facet: pool for facet, pool in story.items() if facet not in {"genre", "trope"}}
    pools = WORLD_POOLS | story
    count, = rng.choices(range(1, 7), weights=(5, 6, 4, 3, 2, 2))
    facets = []
    buckets = tuple(pools)
    seen: set[str] = set()
    # Redraw duplicate terms without turning this sparse sample into a scan of the sources.
    while len(facets) < count:
        facet = rng.choice(buckets)
        item = sample(rng, pools[facet], arm)
        term = item["term"].casefold()
        if term not in seen:
            seen.add(term)
            facets.append({"facet": facet, **item})

    reference_rng = random.Random(f"{seed}:inspirations")
    reference_count, = reference_rng.choices(range(3), weights=(1, 4, 3))
    works = reference_rng.sample(list(inspirations), min(reference_count, len(inspirations)))
    cast = names(seed, culture=culture) if draw_names else []
    chosen_culture = (cast[0]["culture"] if cast else culture) if draw_names else None
    return {"seed": seed, "mode": mode, "facets": facets,
            "culture": chosen_culture, "names": cast,
            "inspirations": [w.model_dump() for w in works],
            "premise": pre_existing.model_dump() if pre_existing else None}


def inspiration_brief(prime: dict) -> str:
    works = prime["inspirations"]
    if not works:
        return ""
    listed = " and ".join(w["title"] + (f" ({w['synopsis']})" if w["synopsis"] else "")
                         + (f" [tags: {', '.join(w['tags'])}]" if w["tags"] else "") for w in works)
    return (f" Take inspiration from {listed}: detail, structure or atmosphere, blended with the prompts; "
            "do not reuse their characters, names or plots. End kb/world.md with an Inspirations section "
            "saying what each one contributed.")


FACETS = (
    ("pressure", ("a closing window", "a missing resource", "an obligation comes due", "unexpected scrutiny")),
    ("tension", ("loyalty versus candor", "mercy versus duty", "certainty versus speed", "pride versus need")),
    ("dynamic", ("uneasy allies", "someone in another's debt", "rivals with a common goal", "a witness who needs protection")),
    ("complication", ("a promise comes back", "an interruption changes who is present", "evidence admits two readings",
                      "a small choice has an offstage cost")),
)
DRAWN = (
    ("dramatic situation", *POLTI[0]),
    ("plot hook", "plots/big_list_of_rpg_plots_titles", None),
    ("genre or form", "loc/lcgft_fiction_subtrees", None),
)


def draws(kinds: Sequence[str], count: int, seed: int, *, attempts: int = 1,
          arm: Arm = OLD) -> Iterator[tuple[str, str]]:
    facets = [*FACETS, *((name, terms(key, keep, arm)) for name, key, keep in DRAWN)]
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
