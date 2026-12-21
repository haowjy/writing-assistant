"""PG-19 author and book roles for Track 10 (data plan, "Split and lineage contract" 6).

Roles go to whole works (every edition listed with a work shares its group), before any
passage is cut. Seen authors: the conditioning books are train/fit; one reward-reference is
train/reward-ref, so a lineage check keeps what a model fits on out of what its reward compares
against; one loop-reference and one loop-target are loop-dev, for Track 10 to iterate on
without touching audit books; one audit-reference and one audit-target are audit-dev. Unseen
authors are audit-dev entirely (an exemplar, an audit-reference, audit-targets), so no fit or
loop sees them. Every other
PG-19 book whose title matches a panel author's alias pattern (pen names, coauthors,
misspellings, titles without `" by "`; matching is deliberately loose) is `locked` in audit-dev: no fit or reward
may use it, which also covers anthologies and collections that repeat a panel work.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

from writing_assistant.episode.store import DATA
from writing_assistant.priming.contract import Receipt, normalize, rank, sha256
from writing_assistant.priming.sources import Item, file_sha256, importer, local_file

ROOT = DATA / "raw" / "research" / "pg19"

# author -> (panel, alias pattern over the normalized author line, {work: [PG ids, editions]})
PANEL: dict[str, tuple[str, str, dict[str, list[str]]]] = {
    "austen": ("seen", r"\bausten\b|\ba lady\b", {
        "pride-and-prejudice": ["1342", "42671"], "sense-and-sensibility": ["161", "21839"], "emma": ["158"],
        "persuasion": ["105"], "mansfield-park": ["141"], "northanger-abbey": ["121"]}),
    "hardy": ("seen", r"\bhardy\b", {
        "far-from-the-madding-crowd": ["107"], "mayor-of-casterbridge": ["143"], "return-of-the-native": ["122"],
        "tess-of-the-durbervilles": ["110"], "the-woodlanders": ["482"], "jude-the-obscure": ["153"]}),
    "dickens": ("seen", r"\bdickens\b|\bboz\b", {
        "great-expectations": ["1400"], "a-tale-of-two-cities": ["98"],
        "oliver-twist": ["730", "46675", "47529", "47530", "47531"], "david-copperfield": ["766", "43111"],
        "little-dorrit": ["963"], "our-mutual-friend": ["883"], "bleak-house": ["1023"]}),
    "twain": ("seen", r"\btwain\b|\bclemens\b", {
        "huckleberry-finn": ["76", "32325"], "the-prince-and-the-pauper": ["1837"], "puddnhead-wilson": ["102"],
        "the-american-claimant": ["3179"], "tom-sawyer-abroad": ["91"], "tom-sawyer-detective": ["93"]}),
    "gaskell": ("unseen", r"\bgaskel+\b", {
        "north-and-south": ["4276"], "wives-and-daughters": ["4274"], "ruth": ["4275"], "mary-barton": ["2153"],
        "cranford": ["57539"], "cousin-phillis": ["4268"]}),
    "alcott": ("unseen", r"\balcott\b|\ba\. ?m\. barnard\b", {
        "little-women": ["514", "37106"], "little-men": ["2788", "52900"], "jos-boys": ["3499"],
        "eight-cousins": ["38567", "2726"], "rose-in-bloom": ["2804", "41127"], "under-the-lilacs": ["3795"]}),
    "eliot": ("unseen", r"\beliot\b|\bmary ann(e)? evans\b|\bmarian evans\b", {
        "middlemarch": ["145"], "adam-bede": ["507"], "the-mill-on-the-floss": ["6688"], "silas-marner": ["550"],
        "daniel-deronda": ["7469"], "felix-holt": ["40882"]}),
    "stevenson": ("unseen", r"\bstevenson\b|\br\. ?l\. ?s\b", {
        "treasure-island": ["120"], "kidnapped": ["421", "56562"], "the-black-arrow": ["848", "32954"],
        "jekyll-and-hyde": ["43", "42"]}),
}
# Works in rank order take these roles; the first three kept their books when the loop roles
# were added (manifest m6).
SEEN_ROLES = ("reward-reference", "audit-reference", "audit-target", "loop-reference", "loop-target")  # rest: conditioning
UNSEEN_ROLES = ("exemplar", "audit-reference")  # the rest: audit-target
MIN_WORKS = {"seen": len(SEEN_ROLES) + 1, "unseen": len(UNSEEN_ROLES) + 1}
ROLE_SPLIT = {"conditioning": ("train", "fit"), "reward-reference": ("train", "reward-ref"),
              "loop-reference": ("loop-dev", ""), "loop-target": ("loop-dev", "")}  # the rest: audit-dev


def author_line(title_by_author: str) -> str:
    return normalize(title_by_author.rsplit(" by ", 1)[1]) if " by " in title_by_author else ""


def allocate(metadata: list[dict], panel=PANEL) -> tuple[list[dict], dict[str, int]]:
    """Role records {pg_id, author, panel, work, role, split, subrole} for every PG-19 book of
    a panel author, panel works first. Raises if a panel work is missing or misattributed."""
    by_id = {m["id"]: m for m in metadata}
    out, counts, placed = [], {"input": len(metadata)}, set()
    for author, (which, pattern, works) in panel.items():
        alias = re.compile(pattern)
        if len(works) < MIN_WORKS[which]:
            raise ValueError(f"{author}: {len(works)} works, need {MIN_WORKS[which]}")
        order = sorted(works, key=lambda w: rank(f"pg19:{author}:{w}"))
        fixed = SEEN_ROLES if which == "seen" else UNSEEN_ROLES
        rest = "conditioning" if which == "seen" else "audit-target"
        for i, work in enumerate(order):
            role = fixed[i] if i < len(fixed) else rest
            split, subrole = ROLE_SPLIT.get(role, ("audit-dev", ""))
            for pg in works[work]:
                m = by_id.get(pg)
                if m is None or not alias.search(author_line(m["title"])):
                    raise ValueError(f"{author}/{work}: PG {pg} missing or not by {author}: {m}")
                out.append({"pg_id": pg, "author": author, "panel": which, "work": work, "role": role,
                            "split": split, "subrole": subrole, "title": m["title"]})
                placed.add(pg)
            counts[f"works:{which}"] = counts.get(f"works:{which}", 0) + 1
    for m in metadata:
        if m["id"] in placed:
            continue
        title = normalize(m["title"])
        hit = [a for a, (_, pattern, _) in panel.items() if re.search(pattern, title)]
        if hit:
            out.append({"pg_id": m["id"], "author": "+".join(hit), "panel": "locked", "work": f"locked-{m['id']}",
                        "role": "locked", "split": "audit-dev", "subrole": "", "title": m["title"]})
            counts["locked"] = counts.get("locked", 0) + 1
    counts["accepted"] = len(out)
    return out, counts


def read_metadata(root: Path) -> list[dict]:
    with (root / "metadata.csv").open(newline="") as f:
        return [{"id": r[0], "title": r[1], "year": r[2], "url": r[3]} for r in csv.reader(f)]


def load(root: Path, pg: Path = ROOT) -> tuple[Receipt, list[Item]]:
    records, counts = allocate(read_metadata(pg))
    items = []
    for r in records:
        book = pg / "train" / f"{r['pg_id']}.txt"
        if not book.exists() and r["role"] == "locked":  # PG-19 validation/test: not downloaded
            counts["skipped:locked-not-downloaded"] = counts.get("skipped:locked-not-downloaded", 0) + 1
            continue
        text = book.read_text(encoding="utf-8")
        items.append(Item(
            source="pg19", source_id=r["pg_id"], upstream=f"pg19:{r['author']}:{r['work']}",
            raw_sha256=file_sha256(book), norm_sha256=sha256(normalize(text)),
            split=r["split"], subrole=r["subrole"],
            meta={k: r[k] for k in ("author", "panel", "work", "role", "title")},
        ))
    counts["accepted"] = len(items)
    files = {name: local_file(pg / name) for name in ("metadata.csv", "revision.json")}
    return Receipt(
        source="pg19", url="https://huggingface.co/datasets/deepmind/pg19",
        revision="4d28bd77e66947ad3835cf78ed7aaeb4dd87ad8b", fetched_at=files["revision.json"]["mtime"],
        files={k: {"bytes": v["bytes"], "sha256": v["sha256"]} for k, v in files.items()},
        licence="PG-19 packaging Apache 2.0; books US public domain (Project Gutenberg, pre-1919)",
        attribution="Rae et al. 2020 (PG-19); Project Gutenberg",
        importer=importer(__name__), counts=counts,
        notes="roles by whole work; book file sha256 per row; no passages extracted",
    ), items
