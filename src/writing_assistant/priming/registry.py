"""The canonical term registry: one normalized table under `CP/registry/`.

    uv run python -m writing_assistant.priming.registry fetch      # pinned game vocabularies (network)
    uv run python -m writing_assistant.priming.registry snapshot   # the old sampler still draws as pinned
    uv run python -m writing_assistant.priming.registry pin        # copy its inputs to CP/old-sampler/
    uv run python -m writing_assistant.priming.registry build      # terms.jsonl, receipts, coverage
    WA_TAXONOMY_ROOT=$CP/old-sampler ...                           # run the old arm from that copy
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import cache
from pathlib import Path

from writing_assistant.makers import taxonomy as t
from writing_assistant.makers.taxonomy import Term
from writing_assistant.priming import games
from writing_assistant.priming.contract import CP, Receipt, normalize, sha256

REG = CP / "registry"
# A pinned copy of the old arm's inputs: WA_TAXONOMY_ROOT=<this> restores the old arm.
OLD_ROOT = CP / "old-sampler"


SNAPSHOT = Path(__file__).with_name("old_sampler_snapshot.json")
# The last commit that changed makers/taxonomy.py before the repaired arm: the old arm's code.
OLD_ARM_COMMIT = "8bd322279971c7d8f7a5504c82832108989b3009"


def old_arm_snapshot() -> dict:
    """What pins the old sampler: its code commit, every input file's SHA-256 ("absent" when the
    sampler falls back), a digest of each source's paths, and draws for fixed seeds."""
    inputs = {s.path: sha256((t.ROOT / s.path).read_bytes()) if (t.ROOT / s.path).is_file() else "absent"
              for s in sorted(t.SOURCES.values(), key=lambda s: s.path)}
    pools = dict(t._ANY_POOLS) | t._ROLL_POOLS
    return {
        "taxonomy_commit": OLD_ARM_COMMIT,
        "inputs": inputs,
        # Every path each source offers (file or fallback): a change no fixed draw happens to hit.
        "paths": {key: sha256(json.dumps(t.paths(key), ensure_ascii=False)) for key in sorted(t.SOURCES)},
        "world_prime": [t.world_prime(seed) for seed in range(6)],
        "sample": {facet: [t.sample(random.Random(f"snapshot:{facet}:{i}"), pool) for i in range(4)]
                   for facet, pool in sorted(pools.items())},
        "draws": list(t.draws(("a", "b"), 4, seed=7)),
    }


def pin_old_inputs(log) -> None:
    """Copy every file the old arm reads to OLD_ROOT (the SSA list included: names are part of
    the arm), checked against the snapshot's hashes. A copy already matching is left alone."""
    pinned = json.loads(SNAPSHOT.read_text())["inputs"]
    for rel, digest in pinned.items():
        dest = OLD_ROOT / rel
        if digest == "absent" or (dest.is_file() and sha256(dest.read_bytes()) == digest):
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        shutil.copyfile(t.ROOT / rel, tmp)
        if sha256(tmp.read_bytes()) != digest:
            tmp.unlink()
            raise ValueError(f"{t.ROOT / rel} no longer matches the snapshot: the old arm has moved")
        tmp.replace(dest)
        log(f"pinned {rel}")
    (OLD_ROOT / "inputs.json").write_text(json.dumps(pinned, indent=1) + "\n")
    log(f"old-sampler: {sum(d != 'absent' for d in pinned.values())} files, "
        f"{sum(d == 'absent' for d in pinned.values())} absent")


def old_arm_moved() -> list[str]:
    """What of the pinned snapshot the old sampler no longer reproduces; empty when it holds."""
    # Through JSON so tuples compare as the lists the file holds.
    pinned, now = json.loads(SNAPSHOT.read_text()), json.loads(json.dumps(old_arm_snapshot()))
    moved = [f"inputs:{f}" for f in pinned["inputs"] if pinned["inputs"][f] != now["inputs"].get(f)]
    return moved + [k for k in pinned if k != "inputs" and pinned[k] != now[k]]


# --- the registry --------------------------------------------------------------------------

# Scholarly trees under taxonomy/scholarly/: directory -> (file, licence). IDs and edges kept;
# no synonymy inferred.
SCHOLARLY = {
    "thompson": ("thompson/thompson_motif_index.csv",
                 "CC BY 4.0 (Mellmann 2020 encoding); 1955-58 edition PD-US; attribute Mellmann and Thompson"),
    "aarne": ("aarne/aarne_1910.csv", "Public domain (Aarne 1910)"),
    "atu": ("atu/wikidata_atu.csv", "CC0 1.0 (Wikidata)"),
    "afs": ("afs/afs_ethnographic_thesaurus.csv", "AFS Ethnographic Thesaurus via LoC Linked Data Service; keep upstream notice"),
    "lcc": ("lcc/lcc_outline.csv", "US government work, public domain"),
    "lcsh": ("lcsh/lcsh_texture_slice.csv", "US government work, public domain"),
    "getty": ("getty/aat.csv", "ODC-By 1.0 (J. Paul Getty Trust)"),
    "periodo": ("periodo/periodo_periods.csv", "CC0 1.0 (PeriodO)"),
    "iconclass": ("iconclass/iconclass.csv", "CC0 1.0 (Iconclass)"),
    "tgm": ("tgm/tgm.csv", "US government work, public domain"),
    "glottolog": ("glottolog/glottolog_languoids.csv", "CC BY 4.0 (Glottolog)"),
}
# The old sampler's vocabularies (taxonomy/README.md and nonfiction/README.md). Names stay out:
# they are indexed apart from term paths and the repaired arm uses the old arm's name tables.
OLD_LICENCES = {
    "loc/lcgft_fiction_subtrees": "US government work, public domain",
    "goodreads/goodreads_genres_ucsd2017": "UCSD Book Graph: academic use only, no redistribution",
    "royalroad/royalroad_tags_hf2025": "MIT (dataset packaging); Royal Road content belongs to authors",
    "novelupdates/novelupdates_tags_genres": "MIT (dataset card); scraped from novelupdates.com",
    "tvtropes/tvtropes_index_edges": "CC BY-NC-SA 3.0 (TV Tropes)",
    "romance/mozaika_romance_tropes": "CC BY 4.0 (Mozaika Publications)",
    "plots/big_list_of_rpg_plots_titles": "(c) S. John Ross; titles only",
    "nonfiction/wikipedia/wikipedia_vital4": "CC BY-SA 4.0 (Wikipedia); CC0 (Wikidata)",
    "nonfiction/sep/sep_entries": "(c) Stanford Encyclopedia of Philosophy; titles only",
    "nonfiction/openalex/openalex_topics": "CC0 1.0 (OpenAlex)",
    **{f"nonfiction/wikidata/wikidata_{n}": "CC0 1.0 (Wikidata)" for n in
       ("historical_eras", "biomes_ecology", "crafts_materials", "governance_systems", "occupations")},
}
EDITORIAL_LICENCE = "Project editorial entries (original), frozen with source ids"
POLTI_LICENCE = "Public domain in the US (Polti, tr. Lucile Ray 1921); headings only"
TERMS = REG / "terms.jsonl"
PURPOSE = {"eval": True, "train": True, "release": False, "local": False}


_XREF = re.compile(r"(?:\s*\((?:Cf|See|Type|Motif)\b[^)]*\)\.?)+$")


def _scholarly(name: str, skipped: Counter) -> list[Term]:
    """One scholarly tree. The parent is the row whose path is this path's prefix; the `parent`
    column's other labels (`a | b`, several broader terms) resolve where the label is unique."""
    rel, licence = SCHOLARLY[name]
    source = f"scholarly/{name}"
    with (t.ROOT / "scholarly" / rel).open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_path: dict[str, str] = {}
    by_label: dict[str, set[str]] = defaultdict(set)
    kept = []
    for r in rows:
        sid, term = r["source_id"].strip(), r["term"].strip()
        if not sid or not term:
            skipped[f"{source}:no id or term"] += 1
            continue
        if r.get("language", "en") != "en":  # PeriodO labels periods in the authority's language
            skipped[f"{source}:label not in English"] += 1
            continue
        tid = f"{source}:{sid}"
        kept.append((tid, r))
        by_path.setdefault(r["path"], tid)
        by_label[r["path"].split(" > ")[-1]].add(tid)
    out, seen = [], set()
    for tid, r in kept:
        if tid in seen:
            skipped[f"{source}:duplicate id"] += 1
            continue
        seen.add(tid)
        sid, term, path = r["source_id"].strip(), r["term"].strip(), r["path"].split(" > ")
        # Thompson writes its code into the heading and cross-references after it.
        term = _XREF.sub("", term.removeprefix(f"{sid}. ")).rstrip(".") or term
        parents = [p] if (p := by_path.get(" > ".join(path[:-1]))) else []
        for label in (s.strip() for s in r.get("parent", "").split(" | ")):
            if label and len(ids := by_label.get(label, ())) == 1 and (p := next(iter(ids))) not in parents and p != tid:
                parents.append(p)
        gloss = r.get("description", "").strip()
        if name == "periodo":
            gloss = "; ".join(x for x in (r["spatial"].strip(), "-".join(y for y in (r["start"], r["stop"]) if y)) if x)
        out.append(Term(term_id=tid, source=source, path=[*path[:-1], term], term=term, gloss=gloss,
                        parent_ids=parents, licence=licence, purpose=PURPOSE))
    return out


def _old_sources(skipped: Counter) -> list[Term]:
    """The old sampler's vocabularies with files, read through each source's own walk, so a
    registry source holds exactly the paths the old arm draws from that file."""
    out = []
    for key, licence in OLD_LICENCES.items():
        source = t.SOURCES[key]
        info: dict[tuple, dict] = {}
        with (t.ROOT / source.path).open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                if not (path := source.walk(row)):
                    skipped[f"{key}:filtered by the source's walk"] += 1
                    continue
                entry = info.setdefault(path, {"ids": set(), "gloss": ""})
                if sid := (row.get("source_id") or "").strip():
                    entry["ids"].add(sid)
                entry["gloss"] = entry["gloss"] or (row.get("description") or "").strip()
        owners = Counter(sid for e in info.values() for sid in e["ids"])
        for path, e in sorted(info.items()):
            sid = next(iter(e["ids"])) if len(e["ids"]) == 1 else ""
            tid = f"{key}:{sid}" if sid and owners[sid] == 1 else f"{key}:p{sha256(json.dumps(path))[:12]}"
            out.append(Term(term_id=tid, source=key, path=list(path), term=path[-1], gloss=e["gloss"],
                            licence=licence, purpose=PURPOSE))
    return out


def _editorial() -> list[Term]:
    """Polti's 36 headings (numbered as Polti numbers them), the ten tones, and the frozen
    fictional-tradition and social-friction entries, each with a content-derived id."""
    out = [Term(term_id=f"editorial/polti:{i:02d}", source="editorial/polti", path=["dramatic situation", h],
                term=h, licence=POLTI_LICENCE, purpose=PURPOSE) for i, h in enumerate(t._POLTI, 1)]
    out += [Term(term_id=f"editorial/tones:{tone}", source="editorial/tones", path=["tone", tone], term=tone,
                 licence=EDITORIAL_LICENCE, purpose=PURPOSE) for tone in t.TONES]
    for name in ("fictional_traditions", "social_friction"):
        out += [Term(term_id=f"editorial/{name}:{sha256(normalize(p[-1]))[:12]}", source=f"editorial/{name}",
                     path=list(p), term=p[-1], licence=EDITORIAL_LICENCE, purpose=PURPOSE)
                for p in t.SOURCES[f"world/{name}"].fallback]
    return out


def build(log) -> dict:
    """Write TERMS (whole, atomically), a receipt per local source family and the coverage report."""
    skipped: Counter = Counter()
    terms: list[Term] = []
    for name in SCHOLARLY:
        terms += _scholarly(name, skipped)
    terms += _old_sources(skipped)
    terms += _editorial()
    for name, reader in (("wikidata-games", games.wikidata_terms), ("ifdb", games.ifdb_terms),
                         ("wikipedia-vg-genres", games.wikipedia_terms)):
        if not games.receipt(name):
            log(f"{name}: absent (run fetch)")
            continue
        got, sk = reader()
        terms += got
        skipped += sk
    for reader in (games.bgg_terms, games.steam_terms):
        got, sk = reader(log)
        terms += got
        skipped += sk
    ids = Counter(x.term_id for x in terms)
    if dup := [i for i, n in ids.items() if n > 1]:
        raise ValueError(f"{len(dup)} duplicate term ids, e.g. {dup[:3]}")
    known = set(ids)
    dangling = sum(p not in known for x in terms for p in x.parent_ids)
    if dangling:
        raise ValueError(f"{dangling} parent ids name no term")
    tmp = TERMS.with_name(TERMS.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for x in terms:
            f.write(x.model_dump_json() + "\n")
    tmp.replace(TERMS)
    log(f"terms: {len(terms)} -> {TERMS}")
    _local_receipts(terms, skipped)
    for fn in (t.registry, t.paths, t._branches):
        fn.cache_clear()
    report = coverage(terms, skipped)
    (REG / "coverage.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    (REG / "coverage.md").write_text(_coverage_md(report))
    for src, c in report["sources"].items():
        log(f"{src}: {c['terms']} terms, {c['branches']} branches, {c['edges']} edges, {c['roots']} roots"
            + "".join(f", skipped {n} ({r})" for r, n in c["skipped"].items()))
    log(f"preflight repaired strict: {'pass' if not report['preflight']['repaired'] else report['preflight']['repaired']}")
    return report


def _local_receipts(terms: list[Term], skipped: Counter) -> None:
    """A receipt per source read from the local taxonomy tree or code (the fetched and inbox
    sources write their own)."""
    n = Counter(x.source for x in terms)
    now = datetime.now(UTC).isoformat(timespec="seconds")

    def counts(src: str) -> dict[str, int]:
        return {"accepted": n[src], **{f"skipped:{k.split(':', 1)[1]}": v for k, v in skipped.items()
                                        if k.split(":", 1)[0] == src}}

    for name, (rel, licence) in SCHOLARLY.items():
        f = t.ROOT / "scholarly" / rel
        games.write_receipt(Receipt(source=f"scholarly-{name}", url=f"file://{f}", revision="collected 2026-12-16",
                         fetched_at=now, files={f.name: {"bytes": f.stat().st_size, "sha256": sha256(f.read_bytes())}},
                         licence=licence, importer=games.importer(), counts=counts(f"scholarly/{name}"),
                         notes="Upstream source and terms: taxonomy/scholarly/README.md"))
    for key, licence in OLD_LICENCES.items():
        f = t.ROOT / t.SOURCES[key].path
        games.write_receipt(Receipt(source=key.replace("/", "-"), url=f"file://{f}", revision="collected 2026-11-26",
                         fetched_at=now, files={f.name: {"bytes": f.stat().st_size, "sha256": sha256(f.read_bytes())}},
                         licence=licence, importer=games.importer(), counts=counts(key),
                         notes="Read through the old sampler's walk; upstream in taxonomy/README.md"))
    games.write_receipt(Receipt(source="editorial", url="code:writing_assistant.makers.taxonomy", revision=OLD_ARM_COMMIT,
                     fetched_at=now, files={}, licence=f"{EDITORIAL_LICENCE}; Polti: {POLTI_LICENCE}",
                     importer=games.importer(), counts={s: n[s] for s in n if s.startswith("editorial/")},
                     notes="Polti from the 1921 translation's headings; tones, traditions, frictions from taxonomy.py"))


def _ontology_notes(terms: list[Term]) -> list[dict]:
    """Note curated external ontologies in the registry that contain terms unseen in the
    corresponding tag matrix's train split (including held-out-only terms), and confirm
    IFDB folksonomy terms are train-only."""
    tags_root = CP / "tags-v2" if (CP / "tags-v2").is_dir() else CP / "tags"
    specs = [
        ("ifdb/tags", tags_root / "games/ifdb", "folksonomy",
         "Built from IFDB train-split games only (no held-out-only folksonomy terms)."),
        ("tvtropes/tvtropes_index_edges", tags_root / "tvtropes", "curated ontology",
         "Curated external TV Tropes index; contains held-out-only tropes not seen in TV Tropes train. "
         "Disclose if evaluating unseen-tag recall on models that read the registry."),
        ("wikidata/vg_genre", tags_root / "games/wikidata", "curated ontology",
         "Curated external Wikidata genre ontology; contains held-out-only genres not seen in Wikidata train. "
         "Disclose if evaluating unseen-tag recall on models that read the registry."),
    ]
    by_src: dict[str, list[Term]] = defaultdict(list)
    for x in terms:
        by_src[x.source].append(x)
    notes = []
    for src, mat_dir, kind, note in specs:
        entry: dict = {"source": src, "kind": kind, "note": note}
        all_vocab_p = mat_dir / "vocab.json"
        train_vocab_p = mat_dir / "train" / "vocab.json"
        if all_vocab_p.is_file() and train_vocab_p.is_file():
            all_vocab = json.loads(all_vocab_p.read_text(encoding="utf-8"))
            train_vocab = json.loads(train_vocab_p.read_text(encoding="utf-8"))
            heldout_only_ids = set(all_vocab) - set(train_vocab)
            heldout_only_names = {normalize(all_vocab[k]["term"]) for k in heldout_only_ids}
            if src == "wikidata/vg_genre":
                reg_ids = {x.term_id.rsplit(":", 1)[-1] for x in by_src[src]}
                overlap = len(reg_ids & heldout_only_ids)
            elif src == "tvtropes/tvtropes_index_edges":
                reg_names = {normalize(x.term) for x in by_src[src]}
                overlap = len(reg_names & heldout_only_names)
            else:
                reg_names = {normalize(x.term) for x in by_src[src]}
                overlap = len(reg_names & heldout_only_names)
            entry["tags_root"] = tags_root.name
            entry["heldout_only_in_matrix"] = len(heldout_only_ids)
            entry["heldout_only_in_registry"] = overlap
        notes.append(entry)
    return notes


def coverage(terms: list[Term], skipped: Counter) -> dict:
    """Per source: terms, branches, edges, skipped by reason. Per sampler facet in the repaired
    arm: the sources it reads and their terms. Preflight: what a strict arm would refuse."""
    sources: dict[str, dict] = {}
    for x in terms:
        c = sources.setdefault(x.source, {"terms": 0, "branches": set(), "edges": 0, "roots": 0, "skipped": {}})
        c["terms"] += 1
        c["branches"].add(x.path[0])
        c["edges"] += len(x.parent_ids)
        c["roots"] += not x.parent_ids  # includes terms whose parent is a heading with no row
    for key, n in skipped.items():
        src, reason = key.split(":", 1)
        sources.setdefault(src, {"terms": 0, "branches": set(), "edges": 0, "roots": 0, "skipped": {}})["skipped"][reason] = n
    for c in sources.values():
        c["branches"] = len(c["branches"])
    facets = {}
    prime = t.WORLD_POOLS | t.STORY_POOLS  # world_prime's facets; roll_inspiration kinds that differ
    pools = prime | {f"roll:{k}": p for k, p in t._ROLL_POOLS.items() if prime.get(k) != p}
    for facet, pool in pools.items():
        facets[facet] = {key + (f" [{', '.join(keep)}]" if keep else ""): {
            "terms": sum(map(len, b.values())), "branches": len(b)}
            for key, keep in t.entries(pool, t.REPAIRED) for b in (t._branches(key, keep, t.REPAIRED),)}
    return {"built_at": datetime.now(UTC).isoformat(timespec="seconds"), "importer": commit(),
            "terms": len(terms), "sources": dict(sorted(sources.items())), "facets": facets,
            "ontology_notes": _ontology_notes(terms),
            "preflight": {"repaired": t.preflight(t.REPAIRED), "old": t.preflight(t.OLD)}}


def _coverage_md(r: dict) -> str:
    lines = [f"# Registry coverage ({r['built_at']}, {r['importer']})", "",
             f"{r['terms']} terms. Preflight, repaired arm strict: "
             + ("pass" if not r["preflight"]["repaired"] else "FAIL: " + "; ".join(r["preflight"]["repaired"])),
             "", "Old arm strict would refuse: " + ("; ".join(r["preflight"]["old"]) or "nothing"), "",
             "## Held-out term policy (folksonomy vs curated ontologies)", ""]
    for n in r.get("ontology_notes", ()):
        extra = (f" ({n['heldout_only_in_registry']} of {n['heldout_only_in_matrix']} held-out-only matrix terms "
                 f"present in registry, checked against `{n['tags_root']}`)") if "heldout_only_in_registry" in n else ""
        lines.append(f"- **`{n['source']}`** ({n['kind']}): {n['note']}{extra}")
    lines += ["", "## Sources", "", "Roots: terms with no parent id (a tree's top, or a parent that is a heading with no",
              "row of its own, as in Thompson's ranges and PeriodO's authorities).", "",
              "| Source | Terms | Branches | Edges | Roots | Skipped |", "|---|---:|---:|---:|---:|---|"]
    lines += [f"| {s} | {c['terms']} | {c['branches']} | {c['edges']} | {c['roots']} | "
              + "; ".join(f"{k}: {v}" for k, v in c["skipped"].items()) + " |" for s, c in r["sources"].items()]
    lines += ["", "## Sampler facets (repaired arm)", "", "| Facet | Source | Terms | Branches |", "|---|---|---:|---:|"]
    lines += [f"| {f} | {s} | {c['terms']} | {c['branches']} |" for f, ss in r["facets"].items() for s, c in ss.items()]
    return "\n".join(lines) + "\n"


@cache
def commit() -> str:
    """This checkout's HEAD, `+dirty` when the working tree differs from it."""
    repo = Path(__file__).resolve().parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                           capture_output=True, text=True, check=True).stdout.strip()
    return head + ("+dirty" if dirty else "")


def _logger(name: str):
    REG.mkdir(parents=True, exist_ok=True)
    path = REG / f"{name}.log"

    def log(msg: str) -> None:
        line = f"{datetime.now(UTC).isoformat(timespec='seconds')} {msg}"
        print(line, flush=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m writing_assistant.priming.registry")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="fetch and pin the game vocabularies (skips what has a receipt)")
    snap = sub.add_parser("snapshot", help="compare the old sampler with its pinned snapshot")
    snap.add_argument("--write", action="store_true", help="record the snapshot instead (only before a repair)")
    sub.add_parser("pin", help=f"copy the old arm's inputs to {OLD_ROOT}")
    sub.add_parser("build", help=f"write {TERMS} and the coverage report")
    args = p.parse_args(argv)
    if args.cmd == "snapshot":
        if args.write:
            SNAPSHOT.write_text(json.dumps(old_arm_snapshot(), indent=1, ensure_ascii=False) + "\n")
            print(f"wrote {SNAPSHOT}")
            return 0
        moved = old_arm_moved()
        print(f"old arm moved: {', '.join(moved)}" if moved else "old arm: ok")
        return 1 if moved else 0
    if args.cmd == "build":
        report = build(_logger("build"))
        return 1 if report["preflight"]["repaired"] else 0
    if args.cmd == "pin":
        pin_old_inputs(_logger("pin"))
    if args.cmd == "fetch":
            games.fetch(_logger("fetch"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
