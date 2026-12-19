"""Work baskets and grouped validation for the revised Track 2 comparison."""
from collections import Counter
import csv
import fcntl
import gzip
import heapq
import json
from pathlib import Path
import re
import sys

import numpy as np

from ..contract import DATA, sha256
from . import eval as evaluation
from .baskets import Baskets
from .jepa import EVALUATOR, SOURCES, _pin
from .jepa_bands import _mask_metadata
from .matrix import file_stamp, log, read_rows, write_json

VAL_LIMIT = 5000
TV_FORMAT = re.compile(
    r"^(?:index of .+|.+ index|.+ demographic|films? of (?:the )?\d.*|"
    r"(?:anime|animation|comic books|literature|films?|video games|webcomics) of the \d.*|"
    r".+(?: anime & manga| literature| webcomics))$", re.I
)
TV_META = frozenset(term.casefold() for term in (
    "Horror Films", "Light Novels", "Title Drop", "Stock Footage", "Died During Production",
    "Schedule Slip", "Continuity Nod", "What Happened to the Mouse?", "Author Appeal",
    "End-of-Series Awareness", "Exactly What It Says on the Tin", "Mind Screw",
))
IF_ENGINE = re.compile(r"^(?:adrift|alan|choicescript|hugo|ink|inform|quest|ren'py|tads|twine|zcode)(?:[ -]?\d+)?$", re.I)
IF_EVENT = re.compile(
    r"\b(?:ifcomp|if comp|ectocomp|spring thing|xyzzy|parsercomp|speed-if|inkjam|neo-twiny jam|"
    r"clubfloyd|shufflecomp)\b|^(?:winner|finalist|entrant) (?:of|in) a comp$", re.I
)
IF_META = frozenset((
    "parser", "two-word parser", "walkthrough", "cover art", "graphics", "source available", "sound",
    "commercial", "adrift", "music", "word count limit", "built-in hints", "transcript", "beta",
    "demo", "hypertext", "choice-based", "cyoa", "easter eggs", "download", "web-based",
))


def _kind(source, term, tag, index):
    if source == "tvtropes":
        if tag in index or TV_FORMAT.fullmatch(term):
            return "media or index"
        if term.casefold() in TV_META:
            return "production or editorial"
    elif source == "ifdb":
        if IF_ENGINE.fullmatch(term) or term.casefold() in IF_META:
            return "engine or publication"
        if IF_EVENT.search(term):
            return "contest or community"
    return None


def _surface(path):
    return {str(p.relative_to(path)): [p.stat().st_size, p.stat().st_mtime_ns]
            for split in ("train", "loop-dev") for p in (path / split).iterdir() if p.is_file()}


def project(matrix, out, source, index_csv):
    if source not in ("ifdb", "tvtropes"):
        return matrix
    out.mkdir(parents=True, exist_ok=True)
    data = {"surface": _surface(matrix), "rules": file_stamp(Path(__file__))["sha256"]}
    blocked_indexes = set()
    if source == "tvtropes":
        data["tvtropes_index_inventory"] = file_stamp(index_csv)
        with index_csv.open(newline="") as f:
            blocked_indexes = {r["source_id"] for r in csv.DictReader(f) if r["type"] == "index"}
    _pin(out / "inputs.json", data)
    ready = out / "projection.json"
    if ready.exists():
        return out
    removed, totals = {}, {}
    for split in ("train", "loop-dev"):
        (out / split).mkdir(exist_ok=True)
        vocab = json.loads((matrix / split / "vocab.json").read_text())
        kinds = {t: k for t, v in vocab.items() if (k := _kind(source, v["term"], t, blocked_indexes))}
        removed[split] = {t: {"term": vocab[t]["term"], "why": k} for t, k in kinds.items()}
        counts = Counter()
        for shard in sorted((matrix / split).glob("*.jsonl.gz")):
            new = out / split / shard.name
            stamp = new.with_suffix(".counts.json")
            if stamp.exists():
                counts.update(json.loads(stamp.read_text()))
                continue
            tally = Counter()
            with gzip.open(shard, "rt") as f, gzip.open(new.with_suffix(".tmp"), "wt", compresslevel=1) as w:
                for line in f:
                    r = json.loads(line)
                    tally["works"] += 1
                    tally["tags_before"] += len(r["tags"])
                    before = r["tags"]
                    r["tags"] = [t for t in before if t not in kinds]
                    tally["tags_after"] += len(r["tags"])
                    tally["lost_mask_eligibility"] += len(before) >= 2 and len(r["tags"]) < 2
                    for t in before:
                        if t in kinds:
                            tally[kinds[t]] += 1
                    r["tag_sha256"] = sha256(json.dumps(r["tags"]))
                    w.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
            new.with_suffix(".tmp").replace(new)
            write_json(stamp, tally)
            counts.update(tally)
            log(out, split=split, shard=shard.name, **tally)
        write_json(out / split / "vocab.json", {t: v for t, v in vocab.items() if t not in kinds})
        totals[split] = counts
    write_json(ready, {"parent": str(matrix), "counts": totals, "removed": removed})
    return out


def validation(group):
    return int(sha256("track2-work-validation-v1:" + group)[:8], 16) % 5 == 0


def work_sample(matrix, limit):
    kept, largest = {}, []
    for r in read_rows(matrix, "train"):
        group = r["group"]
        if not r["tags"] or validation(group):
            continue
        if group not in kept:
            rank = int(sha256("track2-fit-v0:" + group)[:16], 16)
            if len(largest) == limit:
                if rank >= -largest[0][0]:
                    continue
                del kept[heapq.heappop(largest)[1]]
            heapq.heappush(largest, (-rank, group))
            kept[group] = []
        kept[group].append(tuple(map(sys.intern, r["tags"])))
    count = Counter(tag for group in kept.values() for work in group for tag in work)
    ordered = sorted(count, key=lambda t: (-count[t], t))
    ids = {t: i for i, t in enumerate(ordered, 1)}
    rows = [work for g in sorted(kept) for work in kept[g]]
    lengths = np.array([len(work) for work in rows])
    values = np.fromiter((ids[t] for work in rows for t in work), dtype=np.int32, count=int(lengths.sum()))
    return np.array(ordered), Baskets(values, np.r_[0, lengths.cumsum()]), np.array([count[t] for t in ordered]), len(kept)


def prepare(source, root, matrix_root, groups, *, index_csv=DATA / "taxonomy/tvtropes/tvtropes_pages.csv"):
    out = root / source / str(groups)
    out.mkdir(parents=True, exist_ok=True)
    base = matrix_root / SOURCES[source]
    if file_stamp(Path(evaluation.__file__))["sha256"] != EVALUATOR:
        raise ValueError("frozen evaluator changed")
    with (out / "inputs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _pin(out / "data.json", {"surface": _surface(base), "cap": groups, "validation_limit": VAL_LIMIT,
                                "evaluator": EVALUATOR, "code": file_stamp(Path(__file__))["sha256"]})
        matrix = project(base, out / "matrix", source, index_csv)
        sample, val_file = out / "sample.npz", out / "validation.json.gz"
        if not sample.exists():
            ids, baskets, support, kept = work_sample(matrix, groups)
            with sample.with_suffix(".tmp").open("wb") as f:
                np.savez(f, ids=ids, values=baskets.values, offsets=baskets.offsets, support=support)
            sample.with_suffix(".tmp").replace(sample)
            L = baskets.lengths
            log(out, fit_groups=kept, fit_works=len(L), train_tags=len(ids), tag_uses=int(L.sum()),
                max_tags=int(L.max()), work_pairs=int((L * (L - 1) // 2).sum()))
        if not val_file.exists():
            rows = _mask_metadata(matrix, "train", include=validation, limit=VAL_LIMIT)
            with gzip.open(val_file.with_suffix(".tmp"), "wt", compresslevel=1) as f:
                json.dump(rows, f)
            val_file.with_suffix(".tmp").replace(val_file)
            log(out, validation_groups=len(rows), validation_targets=sum(len(r["masked"]) for r in rows))
    with np.load(sample) as data, gzip.open(val_file, "rt") as f:
        return matrix, out, (data["ids"], Baskets(data["values"], data["offsets"]), data["support"]), json.load(f)
