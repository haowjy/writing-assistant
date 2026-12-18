"""The data contract every creative-priming module shares.

Design: the work item `creative-priming`, `portfolio.md` and `reviews/data-and-synthetic-plan.md`
(split and lineage contract). Outputs live under `CP` and never in git.

- Text is compared by `norm_sha256(text)`; `raw_sha256` keeps the bytes as received.
- Groups, never rows, are assigned to splits, by `bucket(group_id)` under the manifest's salt.
  Changing `SALT` or the edges moves rows between splits: a new manifest version, never an edit.
- A row names its parents; `allowed_ancestor` says which splits and subroles may feed which.
- Persisted hashes are SHA-256. Python's `hash()` is salted per process and is never stored.
"""

from __future__ import annotations

import hashlib
import html
import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from writing_assistant.episode.store import DATA

VERSION = "v0"
CP = DATA / "creative-priming" / VERSION
SALT = "creative-priming/v0"

Split = Literal["train", "loop-dev", "audit-dev", "test"]
SPLITS: tuple[Split, ...] = ("train", "loop-dev", "audit-dev", "test")
# Train subroles. cal-check and label-holdout validate what fit/cal-fit produced, so neither
# may be an ancestor of a fit row.
Subrole = Literal["fit", "cal-fit", "cal-check", "label-holdout", ""]
SUBROLES: tuple[str, ...] = ("fit", "cal-fit", "cal-check", "label-holdout")
# Who may read a split: loops and trainers see train and loop-dev; the auditor sees the rest.
LOOP_SPLITS = frozenset({"train", "loop-dev"})
AUDIT_SPLITS = frozenset({"audit-dev", "test"})


# --- normalization and hashes ------------------------------------------------------------

_PUNCT = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u201f": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
    "\u2026": "...", "\u00a0": " ", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
})
_SPACE = re.compile(r"\s+")
# WritingPrompts' leading flags: [WP], [ WP ], (WP), [EU], [CW] ... possibly several.
_WP_FLAGS = re.compile(r"^(?:\s*[\[(]\s*[A-Za-z]{1,4}\s*[\])]\s*)+")


def strip_wrappers(text: str, source: str = "") -> str:
    """Remove a source's known wrapper (only known ones; never arbitrary text)."""
    if source.startswith("writingprompts"):
        return _WP_FLAGS.sub("", text)
    return text


def normalize(text: str, source: str = "") -> str:
    """Wrapper strip, HTML entities, NFKC, unified punctuation, casefold, collapsed spaces."""
    text = html.unescape(strip_wrappers(text, source))
    text = unicodedata.normalize("NFKC", text).translate(_PUNCT)
    return _SPACE.sub(" ", text.casefold()).strip()


def sha256(data: str | bytes) -> str:
    return hashlib.sha256(data.encode("utf-8") if isinstance(data, str) else data).hexdigest()


def raw_sha256(text: str) -> str:
    return sha256(text)


def norm_sha256(text: str, source: str = "") -> str:
    return sha256(normalize(text, source))


def bucket(group_id: str, salt: str = SALT, n: int = 1000) -> int:
    """A group's stable bucket in [0, n): the only input to split assignment."""
    return int(sha256(f"{salt}:{group_id}")[:16], 16) % n


def split_by_edges(group_id: str, edges: dict[str, tuple[int, int]], salt: str = SALT) -> str:
    """The name whose half-open bucket range [lo, hi) holds the group (per-mille buckets).

    e.g. tag works 80/10/10: {"train": (0, 800), "loop-dev": (800, 900), "audit-dev": (900, 1000)}.
    """
    b = bucket(group_id, salt)
    for name, (lo, hi) in edges.items():
        if lo <= b < hi:
            return name
    raise ValueError(f"bucket {b} of {group_id!r} is outside {edges}")


TAG_EDGES = {"train": (0, 800), "loop-dev": (800, 900), "audit-dev": (900, 1000)}


# --- lineage -----------------------------------------------------------------------------

def allowed_ancestor(child: tuple[str, str], parent: tuple[str, str]) -> bool:
    """May a row in (split, subrole) `child` descend from a row in `parent`?

    A row never descends from a more protected split than its own; train rows descend only
    from train rows; a fit row never descends from cal-check or label-holdout.
    """
    (c_split, c_sub), (p_split, p_sub) = child, parent
    rank = {"train": 0, "loop-dev": 1, "audit-dev": 2, "test": 3}
    if c_split == "train":
        if p_split != "train":
            return False
        if c_sub in ("fit", "cal-fit") and p_sub in ("cal-check", "label-holdout"):
            return False
        return True
    return rank[p_split] <= rank[c_split]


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
    purpose: dict[str, bool] = Field(default_factory=lambda: {"eval": True, "train": True, "release": False})
    private: bool = False
    notes: str = ""


class Row(BaseModel):
    """One prompt, text or synthetic item in the manifest."""

    model_config = ConfigDict(extra="forbid")

    row_id: str  # "<source>:<source_id>" for imported rows; a content hash for synthetic ones
    source: str
    source_id: str
    group_id: str  # what the split is assigned by (conversation, post cluster, work, author ...)
    raw_sha256: str
    norm_sha256: str
    split: Split
    subrole: Subrole = ""
    parents: list[str] = Field(default_factory=list)
    meta: dict[str, Any] = Field(default_factory=dict)


class Recipe(BaseModel):
    """Everything that makes a generation what it is. Its hash is a cache key: a different
    writer variant, quantization, template or decoder never hits another recipe's entry."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    writer: str  # checkpoint id, e.g. "Qwen/Qwen3-8B@<rev>"
    writer_variant: str = "stock"  # anything else is a Track 7/10 variant, never a primer reward
    writer_quant: str = ""
    primer: str = ""  # "" for no primer
    primer_quant: str = ""
    template: str = ""  # template id and its sha256
    thinking: bool = False
    decoder: dict[str, Any] = Field(default_factory=dict)  # temperature, top_p, max_tokens, sampler ...
    harness_version: str = ""

    def key(self) -> str:
        return sha256(self.model_dump_json())
