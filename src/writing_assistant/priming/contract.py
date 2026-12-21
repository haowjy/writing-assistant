"""The data contract every creative-priming module shares.

Design: the work item `creative-priming`, `portfolio.md` and `reviews/data-and-synthetic-plan.md`
(split and lineage contract). Outputs live under `CP` and never in git.

- Text is compared by `norm_sha256(text)`, the same function for every source, so the same
  prompt pasted into two sources matches exactly. `raw_sha256` keeps the bytes as received.
- Groups, never rows, are assigned to splits. `rank(group_id)` is the only random input:
  fixed counts are taken by sorting a stratum by rank, proportions by `split_by_edges`.
  Protected priority (curated test first, reserved test before dev, conflicting train groups
  removed) is applied by the manifest before ranking. Changing `SALT` moves rows between
  splits: a new manifest version, never an edit.
- A group's id is the upstream group id of its highest-priority member, fixed before dedup
  merges components, so adding a source never renames a group; a merged component takes the
  most protected split among its members.
- A derived row inherits its parent's split and subrole (`allowed_ancestor`), so checking each
  row's direct parents covers all its ancestors.
- A generated row's id is its `cache_key` (input, recipe, seed, sample), never its content:
  identical generations stay separate rows, which is the collapse signal.
- Persisted hashes are SHA-256. Python's `hash()` is salted per process and is never stored.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from writing_assistant.episode.store import DATA

VERSION = "v0"
CP = DATA / "creative-priming" / VERSION
SALT = "creative-priming/v0"

Split = Literal["train", "loop-dev", "audit-dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "loop-dev", "audit-dev", "test")
# Train subroles; every train row has one, no other row does. cal-check and label-holdout
# validate what fit and cal-fit produced, so nothing flows between subroles. reward-ref holds
# what a reward compares against (PG-19 reward-reference books), kept apart from what a model
# is fitted on so a trained model is never rewarded for copying its own training text.
Subrole = Literal["fit", "cal-fit", "cal-check", "label-holdout", "reward-ref", ""]
SUBROLES: tuple[Subrole, ...] = ("fit", "cal-fit", "cal-check", "label-holdout", "reward-ref")
# Who may read a split: loops and trainers see train and loop-dev; the auditor sees the rest.
LOOP_SPLITS = frozenset({"train", "loop-dev"})
AUDIT_SPLITS = frozenset({"audit-dev", "test"})


# --- normalization and hashes ------------------------------------------------------------

_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"', "\u00ab": '"', "\u00bb": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\u2060": "", "\u00ad": "",
    "\ufeff": "",
})
_SPACE = re.compile(r"\s+")
# WritingPrompts' leading flags, a closed list, stripped whatever the source (people paste
# [WP] prompts into chats).
_WP_FLAGS = re.compile(r"^(?:\s*[\[(]\s*(?:WP|EU|CW|IP|PI|TT|MP|OT|RF|FF|SP|PM|NSFW)\s*[\])]\s*)+", re.I)


def normalize(text: str) -> str:
    """WP flags, HTML entities (until stable), NFKC, unified punctuation, casefold, spaces."""
    while (unescaped := html.unescape(text)) != text:
        text = unescaped
    text = unicodedata.normalize("NFKC", _WP_FLAGS.sub("", text)).translate(_PUNCT)
    return _SPACE.sub(" ", text.casefold()).strip()


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def raw_sha256(text: str) -> str:
    return sha256(text)


def norm_sha256(text: str) -> str:
    return sha256(normalize(text))


def rank(group_id: str, salt: str = SALT) -> str:
    """A group's stable random rank (hex); sort a stratum by it to take fixed counts."""
    return sha256(f"{salt}:{group_id}")


def bucket(group_id: str, salt: str = SALT, n: int = 1000) -> int:
    """A group's bucket in [0, n), from its rank."""
    return int(rank(group_id, salt)[:16], 16) % n


def split_by_edges(group_id: str, edges: dict[str, tuple[int, int]], salt: str = SALT) -> str:
    """The name whose half-open per-mille range [lo, hi) holds the group's bucket.

    The edges must tile [0, 1000), e.g. `TAG_EDGES`.
    """
    spans = sorted(edges.values())
    if spans[0][0] != 0 or spans[-1][1] != 1000 or any(a[1] != b[0] for a, b in zip(spans, spans[1:])):
        raise ValueError(f"edges do not tile [0, 1000): {edges}")
    b = bucket(group_id, salt)
    return next(name for name, (lo, hi) in edges.items() if lo <= b < hi)


TAG_EDGES = {"train": (0, 800), "loop-dev": (800, 900), "audit-dev": (900, 1000)}


# --- lineage -----------------------------------------------------------------------------

def allowed_ancestor(child: tuple[str, str], parent: tuple[str, str]) -> bool:
    """May a row in (split, subrole) `child` descend from a row in `parent`? Only its own.

    A cross-split or cross-subrole flow would let audit or test rows derive from what a loop
    or trainer saw, or calibration checks from what was fitted. If a real exception appears,
    name it here.
    """
    return tuple(child) == tuple(parent)


# --- schemas -----------------------------------------------------------------------------

class Receipt(BaseModel):
    """What one source import took in: enough to rebuild it and to decide its release later."""

    model_config = ConfigDict(extra="forbid")

    source: str
    url: str
    revision: str  # pinned revision, dump date or file version
    fetched_at: str
    files: dict[str, dict[str, Any]]  # name -> {"bytes": int, "sha256": str}
    licence: str
    attribution: str = ""
    importer: str  # module and git commit
    schema_version: str = "1"
    counts: dict[str, int] = Field(default_factory=dict)  # input, accepted, skipped:<reason>, ...
    # Allowed purposes. Training use is cleared per source by Jimmy (Dec 16); release is not.
    # `local`: never leaves this machine (private tasks, restricted dumps).
    purpose: dict[str, bool] = Field(
        default_factory=lambda: {"eval": True, "train": True, "release": False, "local": False})
    private: bool = False
    notes: str = ""


class Term(BaseModel):
    """One canonical registry row: a term in one source's tree."""

    model_config = ConfigDict(extra="forbid")

    term_id: str  # "<source>:<the source's own id>", or a path hash where the source has none
    source: str  # registry source key, e.g. "scholarly/thompson", "loc/lcgft_fiction_subtrees"
    path: list[str]  # branch, ..., term: the source's own hierarchy, ending with `term`
    term: str
    gloss: str = ""
    parent_ids: list[str] = Field(default_factory=list)  # the path's parent first; resolved ids only
    licence: str
    purpose: dict[str, bool]


class Row(BaseModel):
    """One prompt, text or generated item in the manifest."""

    model_config = ConfigDict(extra="forbid")

    row_id: str  # "<source>:<source_id>" for imported rows; `cache_key(...)` for generated ones
    source: str
    source_id: str
    group_id: str  # what the split is assigned by (conversation, post cluster, work, author ...)
    raw_sha256: str
    norm_sha256: str
    split: Split
    subrole: Subrole = ""
    parents: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _subrole_matches_split(self) -> Row:
        if (self.split == "train") != (self.subrole != ""):
            raise ValueError(f"{self.row_id}: train rows need a subrole, other rows none "
                             f"(split={self.split}, subrole={self.subrole!r})")
        return self


class Decoder(BaseModel):
    """Sampling settings. Typed so 1 and 1.0 key the same."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    temperature: float = 0.7
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    max_tokens: int = 1024


class Recipe(BaseModel):
    """Everything that changes what a generation is, and nothing else (metric and harness
    versions sit on score records, so a metric fix keeps the cached generations).

    Anything that changes the writer's distribution (a fine-tune, an adapter, logit mixing, a
    decoding-time sampler such as Antislop) is a `writer_variant` other than "stock"; `is_stock`
    is the one test every reward and training reader uses.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    writer: str  # pinned checkpoint, "<repo>@<revision>"
    writer_variant: str = "stock"
    writer_quant: str = ""
    sampler: str = ""  # decoding-time sampler (e.g. "antislop@<rev>:<list sha>"); needs a variant
    primer: str = ""  # "" for no primer; else "<repo>@<revision>" or an untrained arm id
    primer_quant: str = ""
    template: str = ""  # template id and its sha256
    thinking: bool = False
    decoder: Decoder = Decoder()

    @model_validator(mode="after")
    def _pinned_and_tagged(self) -> Recipe:
        if "@" not in self.writer:
            raise ValueError(f"writer must be pinned as <repo>@<revision>: {self.writer!r}")
        if self.sampler and self.writer_variant == "stock":
            raise ValueError("a decoding-time sampler changes the writer: set writer_variant")
        return self

    @property
    def is_stock(self) -> bool:
        return self.writer_variant == "stock" and not self.sampler

    def key(self) -> str:
        return sha256(json.dumps(self.model_dump(), sort_keys=True))


def cache_key(recipe: Recipe, input_norm_sha256: str, seed: int, sample: int) -> str:
    """One generation's identity, its cache and resume key, and its row id."""
    return sha256(f"{recipe.key()}:{input_norm_sha256}:{seed}:{sample}")


class Generation(BaseModel):
    """One generation: its row, how it was made, and what it is for."""

    model_config = ConfigDict(extra="forbid")

    row: Row  # row_id == cache_key(...); parents name the input row (and primer output, if any)
    recipe: Recipe
    seed: int
    sample: int
    track: str
    role: Literal["writer", "primer"] = "writer"
    response: str = ""
    tokens: int = 0
    seconds: float = 0.0
