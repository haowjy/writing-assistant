"""The immutable, lineage-aware split manifest and its two read surfaces.

`build(name, parent="latest")` imports every source, dedups the prompt texts, assigns groups to
splits and subroles, and writes `CP/manifest/<name>/` once (a built name is never rewritten;
`check` rebuilds it elsewhere with the same parent and compares bytes). Work in progress lives in
`CP/manifest/.build-<name>/stage/`, so a killed build resumes from the sources it finished.

Assignment (data plan, "Split and lineage contract" 2-4, 7):

- Items whose upstream group, normalized text or a verified near duplicate connect form one
  group.
- When a parent manifest is named (default: the highest-numbered `m<N>` manifest under
  `CP/manifest/`), parent assignments are the primary input: for each merged group, parent
  `(split, subrole)` assignments are collected over every member before any claim drop.
  If any member has a parent assignment, the strictest parent `(split, subrole)` wins
  (`test` > `audit-dev` > `loop-dev` > `train/label-holdout` > `train/cal-check` >
  `train/cal-fit` > `train/fit`), every member with a differing parent assignment is dropped
  as `parent_conflict`, and the group keeps its parent `group_id` and `subrole`. New members
  joining an inherited group are dropped if their claim is stricter than the inherited split
  (`parent_conflict:new_<claim>><split>`) or looser than the surviving parent's claim
  (`conflict:<claim><<parent_claim>`).
- Claim priority (`test` > `dev` > `train`) and fresh assignment apply only to groups with no
  parent members: `test` groups are test; `dev` groups (NoveltyBench WildChat) alternate
  loop-dev / audit-dev in rank order within fiction x length strata; WritingPrompts-only train
  groups top up the 600-group reserve by rank within tag x year strata, interleaved 2:5:5 into
  test, loop-dev and audit-dev; every other new group is train, with a subrole by `SUBROLE_EDGES`.
- Sources that fix their own split (bench tasks, PG-19 roles) are not compared by dedup. If a
  textless row's source `(split, subrole)` disagrees with its parent assignment, it is dropped
  as `parent_conflict` rather than silently overridden.

Readers get a surface, never the manifest: `CP/surface/loop/` (train and loop-dev rows, tag
shards for those splits) and `CP/surface/audit/` (audit-dev and test). `read("audit")`
needs `auditor=True` and logs each use (queue job, splits read) to `CP/audit-uses.jsonl`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from writing_assistant.episode.store import append_jsonl
from writing_assistant.priming import contract
from writing_assistant.priming.contract import (
    AUDIT_SPLITS, CP, LOOP_SPLITS, SALT, Receipt, Row, allowed_ancestor, normalize, rank, split_by_edges,
)
from writing_assistant.priming.dedup import (
    RULES, Components, Edge, exact_heldout_edges, near_duplicates, tokens, wildchat_template_edges,
)
from writing_assistant.priming.sources import (
    FICTION_RULE, PRIORITY, Item, bench_tasks, importer, infinite_chats, noveltybench, pg19, writingprompts,
)

NAME = "m6"
# Strictest (most protected) (split, subrole) wins when a merged component spans multiple parent
# assignments; rows from looser parent assignments are dropped so no row ever moves.
SPLIT_PRIORITY: dict[str, int] = {"test": 0, "audit-dev": 1, "loop-dev": 2, "train": 3}
SUBROLE_PRIORITY: dict[str, int] = {"": 0, "label-holdout": 1, "cal-check": 2, "reward-ref": 3, "cal-fit": 4, "fit": 5}
PARENT_CONFLICT_RULE = "strictest_split_drops_looser"
# Sources whose own (split, subrole) replaces the parent's in one named build, with why that is
# safe. Applies to that manifest only: the next build inherits the result like any other.
REASSIGN: dict[str, dict[str, str]] = {
    "m6": {"pg19": "PG-19 roles gain a reward-ref subrole and loop-dev books; through m5 no PG-19 book "
                   "was trained on or used as a training reward (preflight probes scored some; the "
                   "records reader quarantines those generations as moved)"},
}
_MANIFEST_NAME = re.compile(r"m(\d+)")
SOURCES: dict[str, Callable[[Path], tuple[Receipt, list[Item]]]] = {
    "infinite-chats": infinite_chats.load,
    "noveltybench": noveltybench.load,
    "writingprompts": writingprompts.load,
    "bench-1a": bench_tasks.load,
    "pg19": pg19.load,
}
SUBROLE_EDGES = {"fit": (0, 850), "cal-fit": (850, 900), "cal-check": (900, 950), "label-holdout": (950, 1000)}
SUBROLE_SALT = f"{SALT}:subrole"
# WritingPrompts reserve, interleaved in rank order: 2 test, 5 loop-dev, 5 audit-dev per 12.
WP_RESERVE = 600
WP_PATTERN = ("test", "loop-dev", "audit-dev", "loop-dev", "audit-dev", "loop-dev",
              "test", "audit-dev", "loop-dev", "audit-dev", "loop-dev", "audit-dev")
LENGTHS = (20, 60)  # token edges of short / medium / long, for dev strata
log = logging.getLogger(__name__)


class Forbidden(Exception):
    """A row may not be read or exported where it was asked for."""


# --- assignment (pure) -------------------------------------------------------------------

def _split_rank(split: str, subrole: str) -> tuple[int, int]:
    return (SPLIT_PRIORITY[split], SUBROLE_PRIORITY[subrole])


def _split_label(split: str, subrole: str) -> str:
    return f"{split}/{subrole}" if subrole else split


def _claim_stricter_than_split(claim: str, split: str) -> bool:
    if claim == "test":
        return split != "test"
    if claim == "dev":
        return split == "train"
    return False


@dataclass(frozen=True)
class ParentSplits:
    """Split, subrole, and group-id assignments loaded from a parent manifest."""

    name: str
    by_row: dict[str, str]
    by_group: dict[str, str]
    subrole_by_row: dict[str, str] = field(default_factory=dict)
    subrole_by_group: dict[str, str] = field(default_factory=dict)
    group_by_row: dict[str, str] = field(default_factory=dict)

    def split_of_item(self, item: Item) -> str | None:
        if (s := self.by_row.get(item.row_id)) is not None:
            return s
        return self.by_group.get(item.upstream)

    def row_assignment(self, item: Item) -> tuple[str, str, str] | None:
        """Return `(split, subrole, group_id)` if `item.row_id` was in the parent manifest."""
        if (split := self.by_row.get(item.row_id)) is None:
            return None
        gid = self.group_by_row.get(item.row_id, item.upstream)
        if split == "train":
            subrole = (
                self.subrole_by_row.get(item.row_id)
                or self.subrole_by_group.get(gid)
                or split_by_edges(gid, SUBROLE_EDGES, SUBROLE_SALT)
            )
        else:
            subrole = ""
        return (split, subrole, gid)

    def group_assignment(self, item: Item) -> tuple[str, str, str] | None:
        """Return `(split, subrole, group_id)` if `item.upstream` was a group in the parent."""
        if (split := self.by_group.get(item.upstream)) is None:
            return None
        gid = item.upstream
        if split == "train":
            subrole = self.subrole_by_group.get(gid) or split_by_edges(gid, SUBROLE_EDGES, SUBROLE_SALT)
        else:
            subrole = ""
        return (split, subrole, gid)


def load_parent(name: str, root: Path = CP) -> ParentSplits:
    """Load row and group split/subrole assignments from an existing built manifest."""
    path = root / "manifest" / name / "rows.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"parent manifest {name!r} not found at {path}")
    by_row: dict[str, str] = {}
    by_group: dict[str, str] = {}
    subrole_by_row: dict[str, str] = {}
    subrole_by_group: dict[str, str] = {}
    group_by_row: dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            rid, gid, split, subrole = d["row_id"], d["group_id"], d["split"], d.get("subrole", "")
            if (prev := by_group.get(gid)) is not None and (prev, subrole_by_group.get(gid, "")) != (split, subrole):
                raise ValueError(
                    f"parent manifest {name!r} has conflicting assignments for group {gid!r}: "
                    f"{_split_label(prev, subrole_by_group.get(gid, ''))} vs {_split_label(split, subrole)}"
                )
            by_row[rid] = split
            by_group[gid] = split
            group_by_row[rid] = gid
            if subrole:
                subrole_by_row[rid] = subrole
                subrole_by_group[gid] = subrole
    return ParentSplits(
        name=name,
        by_row=by_row,
        by_group=by_group,
        subrole_by_row=subrole_by_row,
        subrole_by_group=subrole_by_group,
        group_by_row=group_by_row,
    )


def latest_manifest(root: Path = CP, *, exclude: str | None = None) -> str | None:
    """Highest-numbered built `m<N>` manifest under `root/manifest/`, or None if none exist."""
    base = root / "manifest"
    if not base.is_dir():
        return None
    built = [
        (int(m.group(1)), d.name)
        for d in base.iterdir()
        if d.is_dir() and d.name != exclude and (m := _MANIFEST_NAME.fullmatch(d.name)) and (d / "MANIFEST.json").is_file()
    ]
    return max(built)[1] if built else None


@dataclass
class Assignment:
    rows: list[Row]
    dropped: list[dict]
    overlap: list[dict]
    report: dict = field(default_factory=dict)


def _length(norm: str) -> str:
    n = len(tokens(norm))
    return "short" if n < LENGTHS[0] else "medium" if n < LENGTHS[1] else "long"


def _largest_remainder(sizes: dict[tuple, int], total: int) -> dict[tuple, int]:
    whole = sum(sizes.values())
    quota = {k: total * v / whole for k, v in sizes.items()}
    out = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (-(quota[k] - out[k]), k))[: total - sum(out.values())]:
        out[k] += 1
    return out


def assign(items: list[Item], edges: list[Edge], *, parent: ParentSplits | None = None,
           reassign: Mapping[str, str] | None = None) -> Assignment:
    """Groups, splits and subroles for imported items, given the near-duplicate edges between
    their normalized texts (keyed by norm_sha256) and an optional parent manifest whose splits
    are preserved, except for textless rows of a source in `reassign` (source -> reason), which
    take their source's assignment and are counted in the report."""
    reassign = reassign or {}
    reassigned: Counter[str] = Counter()
    ids = Counter(i.row_id for i in items)
    if dupes := [k for k, n in ids.items() if n > 1]:
        raise ValueError(f"duplicate row ids: {dupes[:5]}")
    texts = [i for i in items if i.text is not None]
    cc = Components()
    for it in texts:
        cc.union(f"u:{it.upstream}", f"n:{it.norm_sha256}")
    for e in edges:
        cc.union(f"n:{e.a}", f"n:{e.b}")
    members: dict[str, list[Item]] = defaultdict(list)
    for it in texts:
        members[cc.find(f"n:{it.norm_sha256}")].append(it)

    rows: list[Row] = []
    dropped: list[dict] = []
    kept: dict[str, list[Item]] = {}  # group id -> kept members, representative first
    split_of: dict[str, str] = {}
    subrole_of: dict[str, str] = {}
    inherited_gids: set[str] = set()

    # Stage 1: resolve each text component with parent assignments as the primary input.
    # Components are collected before finalizing group_ids so an un-merged parent group never
    # collides on its parent group_id.
    pending: list[tuple[tuple, str, list[Item], list[tuple[Item, str]], tuple[str, str] | None]] = []
    for group in members.values():
        parent_info = {i.row_id: parent.row_assignment(i) for i in group} if parent is not None else {}
        if parent is not None and not any(parent_info.values()):
            parent_info = {i.row_id: parent.group_assignment(i) for i in group}
        parent_members = [(i, info) for i in group if (info := parent_info.get(i.row_id)) is not None]

        if parent_members:
            win_split, win_subrole = min(
                ((s, sr) for _, (s, sr, _) in parent_members),
                key=lambda pair: _split_rank(*pair),
            )
            win_label = _split_label(win_split, win_subrole)
            surviving_parent = sorted(
                ((i, pgid) for i, (s, sr, pgid) in parent_members if (s, sr) == (win_split, win_subrole)),
                key=lambda pair: (PRIORITY[pair[0].claim], pair[1], pair[0].upstream, pair[0].row_id),
            )
            rep, rep_pgid = surviving_parent[0]
            top_parent_claim = rep.claim

            comp_drops: list[tuple[Item, str]] = [
                (i, f"parent_conflict:{_split_label(s, sr)}<{win_label}")
                for i, (s, sr, _) in parent_members
                if (s, sr) != (win_split, win_subrole)
            ]
            surviving_new: list[Item] = []
            for it in sorted((i for i in group if parent_info.get(i.row_id) is None),
                             key=lambda i: (PRIORITY[i.claim], i.upstream, i.row_id)):
                if _claim_stricter_than_split(it.claim, win_split):
                    comp_drops.append((it, f"parent_conflict:new_{it.claim}>{win_label}"))
                elif PRIORITY[it.claim] > PRIORITY[top_parent_claim]:
                    comp_drops.append((it, f"conflict:{it.claim}<{top_parent_claim}"))
                else:
                    surviving_new.append(it)
            surviving = [i for i, _ in surviving_parent] + surviving_new
            sort_key = (0 if rep.upstream == rep_pgid else 1, rep_pgid, rep.upstream, rep.row_id)
            pending.append((sort_key, rep_pgid, surviving, comp_drops, (win_split, win_subrole)))
        else:
            group.sort(key=lambda i: (PRIORITY[i.claim], i.upstream, i.row_id))
            top_claim = group[0].claim
            surviving = [i for i in group if i.claim == top_claim]
            comp_drops = [(i, f"conflict:{i.claim}<{top_claim}") for i in group if i.claim != top_claim]
            rep = surviving[0]
            sort_key = (2, rep.upstream, rep.upstream, rep.row_id)
            pending.append((sort_key, rep.upstream, surviving, comp_drops, None))

    used_gids: set[str] = set()
    for _, pref_gid, surviving, comp_drops, inherited in sorted(pending, key=lambda t: t[0]):
        rep = surviving[0]
        gid = pref_gid if pref_gid not in used_gids else rep.upstream
        used_gids.add(gid)
        for it, reason in comp_drops:
            dropped.append({"row_id": it.row_id, "group_id": gid, "reason": reason, "by": rep.row_id})
        kept[gid] = surviving
        if inherited is not None:
            split_of[gid], subrole_of[gid] = inherited
            inherited_gids.add(gid)

    norm_of = {i.norm_sha256: normalize(i.text) for i in texts}

    def head(gid: str) -> Item:
        return kept[gid][0]

    dev = [g for g in kept if g not in split_of and head(g).claim == "dev"]
    order = sorted(dev, key=lambda g: (head(g).meta.get("fiction", False), _length(norm_of[head(g).norm_sha256]), rank(g)))
    for n, g in enumerate(order):
        split_of[g] = ("loop-dev", "audit-dev")[n % 2]
    for g in kept:
        if g not in split_of and head(g).claim == "test":
            split_of[g] = "test"

    already_reserved = sum(
        1 for g, s in split_of.items()
        if s != "train" and head(g).claim == "train" and head(g).source == "writingprompts"
    )
    wp_need = max(0, WP_RESERVE - already_reserved)
    pool = [g for g in kept if g not in split_of and head(g).claim == "train"
            and all(i.source == "writingprompts" for i in kept[g])]
    if wp_need and pool:
        strata: dict[tuple, list[str]] = defaultdict(list)
        for g in pool:
            strata[(head(g).meta["tag"], head(g).meta["year"])].append(g)
        take = _largest_remainder({k: len(v) for k, v in strata.items()}, min(wp_need, len(pool)))
        chosen = sorted((k, rank(g), g) for k, gs in strata.items() for g in sorted(gs, key=rank)[: take[k]])
        for n, (_, _, g) in enumerate(chosen):
            split_of[g] = WP_PATTERN[n % len(WP_PATTERN)]

    for gid, group in sorted(kept.items()):
        split = split_of.get(gid, "train")
        if gid in subrole_of:
            subrole = subrole_of[gid]
        else:
            subrole = split_by_edges(gid, SUBROLE_EDGES, SUBROLE_SALT) if split == "train" else ""
        rep = group[0].row_id
        for it in group:
            meta = {**it.meta, "text": it.text}
            if it.row_id != rep:
                meta["dup_of"] = rep
            rows.append(Row(row_id=it.row_id, source=it.source, source_id=it.source_id, group_id=gid,
                            raw_sha256=it.raw_sha256, norm_sha256=it.norm_sha256, split=split, subrole=subrole,
                            meta=meta))
    for it in items:
        if it.text is None:
            if parent is not None and (pa := parent.row_assignment(it) or parent.group_assignment(it)) is not None:
                p_split, p_subrole, p_gid = pa
                if (it.split, it.subrole) != (p_split, p_subrole) and it.source in reassign:
                    reassigned[f"{it.source}:{_split_label(p_split, p_subrole)}->{_split_label(it.split, it.subrole)}"] += 1
                elif (it.split, it.subrole) != (p_split, p_subrole):
                    dropped.append({
                        "row_id": it.row_id,
                        "group_id": p_gid,
                        "reason": f"parent_conflict:{_split_label(p_split, p_subrole)}!={_split_label(it.split, it.subrole)}",
                        "by": "parent",
                    })
                    continue
                gid = p_gid
            else:
                gid = it.upstream
            rows.append(Row(row_id=it.row_id, source=it.source, source_id=it.source_id, group_id=gid,
                            raw_sha256=it.raw_sha256, norm_sha256=it.norm_sha256, split=it.split,
                            subrole=it.subrole, meta=it.meta))
    rows.sort(key=lambda r: r.row_id)
    dropped.sort(key=lambda d: d["row_id"])
    overlap = _overlap(texts, edges, members, cc)
    report = _report(items, rows, dropped, edges, overlap, members, len(norm_of),
                     parent=parent, inherited_groups=len(inherited_gids), new_groups=len(kept) - len(inherited_gids))
    report["lineage"]["reassigned"] = {"reasons": dict(reassign), "rows": dict(sorted(reassigned.items()))}
    return Assignment(rows, dropped, overlap, report)


def _overlap(texts: list[Item], edges: list[Edge], members: dict, cc: Components) -> list[dict]:
    """For every NoveltyBench prompt: what in the other sources matches it, and how."""
    by_norm: dict[str, list[Item]] = defaultdict(list)
    for it in texts:
        by_norm[it.norm_sha256].append(it)
    near: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    for e in edges:
        near[e.a].append((e.b, e.rule, e.score))
        near[e.b].append((e.a, e.rule, e.score))
    by_upstream: dict[str, list[Item]] = defaultdict(list)
    for it in texts:
        by_upstream[it.upstream].append(it)
    out = []
    for nb in (i for i in texts if i.source == "noveltybench"):
        rec: dict = {"row_id": nb.row_id, "part": nb.meta["part"], "fiction": nb.meta["fiction"]}
        for src in ("infinite-chats", "writingprompts"):
            exact = sorted(i.row_id for i in by_norm[nb.norm_sha256] if i.source == src)
            close = sorted({(i.row_id, rule, score) for h, rule, score in near[nb.norm_sha256]
                            for i in by_norm[h] if i.source == src})
            same_id = sorted(i.row_id for i in by_upstream[nb.upstream] if i.source == src)
            group = sorted(i.row_id for i in members[cc.find(f"n:{nb.norm_sha256}")] if i.source == src)
            rec[src] = {"exact": exact, "near": [list(c) for c in close], "same_id": same_id, "group": group}
        out.append(rec)
    return out


def _report(items, rows, dropped, edges, overlap, members, unique, *,
            parent: ParentSplits | None = None, inherited_groups: int = 0, new_groups: int = 0) -> dict:
    texts = [i for i in items if i.text is not None]
    norm_count = Counter(i.norm_sha256 for i in texts)
    by_row = {i.row_id: i for i in items}
    missing_by_split: dict[str, int] = (
        dict(sorted(Counter(split for rid, split in parent.by_row.items() if rid not in by_row).items()))
        if parent is not None else {}
    )
    report: dict = {
        "parent": parent.name if parent is not None else None,
        "lineage": {
            "parent": parent.name if parent is not None else None,
            "conflict_rule": PARENT_CONFLICT_RULE,
            "inherited_groups": inherited_groups,
            "new_groups": new_groups,
            "parent_conflict_dropped": sum(1 for d in dropped if d["reason"].startswith("parent_conflict:")),
            "missing_parent_rows": sum(missing_by_split.values()),
            "missing_parent_rows_by_split": missing_by_split,
        },
        "rules": RULES, "fiction_rule": FICTION_RULE, "subrole_edges": SUBROLE_EDGES, "wp_reserve": WP_RESERVE,
        "dedup": {
            "text_items": len(texts), "unique_norm_texts": unique,
            "items_sharing_exact_text": sum(n for n in norm_count.values() if n > 1),
            "near_edges_by_rule": dict(sorted(Counter(e.rule for e in edges).items())),
            "groups": len(members), "groups_with_2plus": sum(len(m) > 1 for m in members.values()),
            "cross_source_groups": sum(len({i.source for i in m}) > 1 for m in members.values()),
            "dup_rows_by_split": dict(sorted(Counter(r.split for r in rows if "dup_of" in r.meta).items())),
        },
        "dropped": dict(sorted(Counter(f"{by_row[d['row_id']].source}:{d['reason']}" for d in dropped).items())),
        "rows": dict(sorted(Counter(f"{r.source}/{r.split}/{r.subrole or '-'}" for r in rows).items())),
        "groups": dict(sorted(Counter(f"{src}/{split}" for src, split, _ in
                                      {(r.source, r.split, r.group_id) for r in rows}).items())),
        "fiction": dict(sorted(Counter(f"{r.source}/{r.split}/{'fiction' if r.meta.get('fiction') else 'nonfiction'}"
                                       for r in rows if "fiction" in r.meta).items())),
    }
    nb: Counter = Counter()
    for rec in overlap:
        for src in ("infinite-chats", "writingprompts"):
            for kind in ("exact", "near", "same_id", "group"):
                if rec[src][kind]:
                    nb[f"{rec['part']}/{src}/{kind}"] += 1
                    nb[f"{rec['part']}/{src}/{kind}/{'fiction' if rec['fiction'] else 'nonfiction'}"] += 1
    report["noveltybench_overlap"] = {"prompts": dict(Counter(r["part"] for r in overlap)), **dict(sorted(nb.items()))}
    return report


# --- lineage -----------------------------------------------------------------------------

def check_lineage(rows: Iterable[Row], known: Mapping[str, Row], target: tuple[str, str]) -> None:
    """Refuse unless each row and every ancestor, walked to the roots, may feed `target`
    (split, subrole). An ancestor that `known` cannot name is refused too."""
    for row in rows:
        stack, seen = [row], set()
        while stack:
            r = stack.pop()
            if r.row_id in seen:
                continue
            seen.add(r.row_id)
            if not allowed_ancestor(target, (r.split, r.subrole)):
                raise Forbidden(f"{row.row_id}: ancestor {r.row_id} is {r.split}/{r.subrole or '-'}, "
                                f"not allowed for {target[0]}/{target[1] or '-'}")
            for p in r.parents:
                if p not in known:
                    raise Forbidden(f"{row.row_id}: ancestor {p} is not in the manifest or the given rows")
                stack.append(known[p])


# --- build -------------------------------------------------------------------------------

def _dump(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _write(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for line in lines:
            f.write(line + "\n")
    tmp.replace(path)


def _stage_source(stage: Path, name: str, load, root: Path) -> tuple[Receipt, list[Item]]:
    items_path, receipt_path = stage / f"{name}.items.jsonl", stage / f"{name}.receipt.json"
    if receipt_path.exists() and Receipt.model_validate_json(receipt_path.read_text()).importer != importer(load.__module__):
        receipt_path.unlink()  # staged by other code: import again
    if not receipt_path.exists():
        receipt, items = load(root)
        _write(items_path, (i.dump() for i in items))
        _write(receipt_path, [receipt.model_dump_json()])
        log.info("import %s %s", name, _dump(receipt.counts))
    else:
        log.info("import %s staged", name)
    receipt = Receipt.model_validate_json(receipt_path.read_text())
    items = [Item(**json.loads(line)) for line in items_path.read_text(encoding="utf-8").splitlines()]
    return receipt, items


def _wildchat_keys(items: list[Item]) -> frozenset[str]:
    return frozenset(
        i.norm_sha256 for i in items
        if i.text is not None and (i.source == "infinite-chats" or (i.source == "noveltybench" and i.meta.get("part") == "wildchat"))
    )


def _merge_edges(base: list[Edge], extra: Iterable[Edge]) -> list[Edge]:
    by_pair: dict[tuple[str, str], Edge] = {(e.a, e.b): e for e in base}
    for e in extra:
        by_pair.setdefault((e.a, e.b), e)
    return sorted(by_pair.values())


def assign_verified(items: list[Item], edges: list[Edge], *, parent: ParentSplits | None = None,
                    reassign: Mapping[str, str] | None = None, max_passes: int = 5) -> tuple[Assignment, list[Edge]]:
    """Run `assign` and verify every held-out prompt against train with an exact inverted index
    (no LSH blind spot), re-assigning if any new near-duplicate or WildChat template edge is found."""
    wc_keys = _wildchat_keys(items)
    cur_edges = list(edges)
    added = 0
    for passes in range(1, max_passes + 1):
        a = assign(items, cur_edges, parent=parent, reassign=reassign)
        heldout = {r.norm_sha256: normalize(r.meta["text"]) for r in a.rows if r.split != "train" and "text" in r.meta}
        train = {r.norm_sha256: normalize(r.meta["text"]) for r in a.rows if r.split == "train" and "text" in r.meta}
        found = exact_heldout_edges(heldout, train, wildchat_keys=wc_keys)
        existing = {(e.a, e.b) for e in cur_edges}
        new = [e for e in found if (e.a, e.b) not in existing]
        if not new:
            a.report["heldout_exact_check"] = {
                "passes": passes, "added_edges": added,
                "heldout_checked": len(heldout), "train_checked": len(train), "leaks_remaining": 0,
            }
            return a, cur_edges
        added += len(new)
        cur_edges = _merge_edges(cur_edges, new)
        log.info("heldout exact check pass=%d added=%d", passes, len(new))
    raise RuntimeError(f"held-out exact check did not converge after {max_passes} passes")


def _stage_edges(stage: Path, items: list[Item]) -> list[Edge]:
    path = stage / "edges.jsonl"
    if not path.exists():
        texts = {i.norm_sha256: normalize(i.text) for i in items if i.text is not None}
        edges = near_duplicates(texts)
        wc_keys = _wildchat_keys(items)
        wc_edges = wildchat_template_edges({k: texts[k] for k in wc_keys if k in texts})
        edges = _merge_edges(edges, wc_edges)
        _write(path, (_dump([e.a, e.b, e.rule, e.score]) for e in edges))
        log.info("dedup texts=%d edges=%s", len(texts), _dump(Counter(e.rule for e in edges)))
    return [Edge(*json.loads(line)) for line in path.read_text().splitlines()]


def _setup_log(root: Path, name: str) -> None:
    (root / "manifest").mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(root / "manifest" / f"{name}.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(process)d %(message)s"))
    log.handlers[:] = [handler, logging.StreamHandler(sys.stderr)]
    log.setLevel(logging.INFO)


def _resolve_parent(parent: str | None, root: Path, *, exclude: str) -> ParentSplits | None:
    if parent == "latest":
        name = latest_manifest(root, exclude=exclude)
    elif parent in (None, "", "none"):
        name = None
    else:
        name = parent
    return load_parent(name, root) if name is not None else None


def build(name: str = NAME, root: Path = CP, *, parent: str | None = "latest", into: str | None = None) -> Path:
    """Build manifest `name` into `root/manifest/<into or name>/`; resumes a killed build.

    `parent` names an existing manifest whose split assignments are preserved: `"latest"`
    (default) picks the highest-numbered built `m<N>` manifest under `root/manifest/`; `None` /
    `"none"` builds a fresh root manifest with no parent.
    """
    out_name = into or name
    final = root / "manifest" / out_name
    if final.exists():
        raise FileExistsError(f"{final} exists; a built manifest is never rewritten")
    parent_splits = _resolve_parent(parent, root, exclude=out_name)
    _setup_log(root, out_name)
    if parent_splits is not None:
        log.info("parent %s rows=%d groups=%d", parent_splits.name, len(parent_splits.by_row), len(parent_splits.by_group))
    work = root / "manifest" / f".build-{out_name}"
    stage, out = work / "stage", work / "out"
    stage.mkdir(parents=True, exist_ok=True)
    receipts, items = {}, []
    for src, load in SOURCES.items():
        receipts[src], got = _stage_source(stage, src, load, root)
        items += got
    edges = _stage_edges(stage, items)
    a, edges = assign_verified(items, edges, parent=parent_splits, reassign=REASSIGN.get(name))
    if out.exists():
        shutil.rmtree(out)
    _write(out / "rows.jsonl", (r.model_dump_json() for r in a.rows))
    _write(out / "dropped.jsonl", (_dump(d) for d in a.dropped))
    _write(out / "edges.jsonl", (_dump([e.a, e.b, e.rule, e.score]) for e in edges))
    _write(out / "overlap.jsonl", (_dump(o) for o in a.overlap))
    for src, receipt in receipts.items():
        _write(out / "receipts" / f"{src}.json", [_dump(receipt.model_dump())])
    _write(out / "report.json", [json.dumps(a.report, sort_keys=True, indent=1)])
    files = {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": _file_hash(p)}
             for p in sorted(out.rglob("*")) if p.is_file()}
    _write(out / "MANIFEST.json", [json.dumps({
        "name": name, "parent": parent_splits.name if parent_splits is not None else None,
        "contract": contract.VERSION, "salt": SALT, "files": files,
    }, sort_keys=True, indent=1)])
    out.rename(final)
    shutil.rmtree(work)
    log.info("built %s parent=%s rows=%d dropped=%d %s", final,
             parent_splits.name if parent_splits is not None else None, len(a.rows), len(a.dropped),
             _dump(Counter(r.split for r in a.rows)))
    return final


def _file_hash(p: Path) -> str:
    from writing_assistant.priming.sources import file_sha256

    return file_sha256(p)


def check(name: str = NAME, root: Path = CP) -> list[str]:
    """Rebuild `name` beside itself with its recorded parent and list the files whose bytes differ."""
    built = json.loads((root / "manifest" / name / "MANIFEST.json").read_text())
    probe = build(name, root, parent=built.get("parent"), into=f".check-{name}")
    try:
        again = json.loads((probe / "MANIFEST.json").read_text())
        names = sorted(set(built["files"]) | set(again["files"]))
        return [f for f in names if built["files"].get(f) != again["files"].get(f)]
    finally:
        shutil.rmtree(probe)
        (root / "manifest" / f".check-{name}.log").unlink(missing_ok=True)


# --- read surfaces -----------------------------------------------------------------------

Surface = Literal["loop", "audit"]
SURFACE_SPLITS: dict[str, frozenset[str]] = {"loop": LOOP_SPLITS, "audit": AUDIT_SPLITS}


def _link_tree(src: Path, dest: Path) -> None:
    for p in sorted(src.rglob("*")):
        if p.is_file():
            target = dest / p.relative_to(src)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(p, target)
            except OSError:
                shutil.copy2(p, target)


def surfaces(name: str = NAME, root: Path = CP, *, tags_dir: str | None = None) -> dict[str, dict[str, int]]:
    """(Re)write `root/surface/{loop,audit}/` from manifest `name` and the tag shards under
    `root/<tags_dir>/<source>/<split>/` (defaulting to `tags-v2` when present, else `tags`).
    Each surface is replaced whole."""
    manifest = root / "manifest" / name
    rows = [Row.model_validate_json(line) for line in (manifest / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    tags = root / tags_dir if tags_dir else (root / "tags-v2" if (root / "tags-v2").is_dir() else root / "tags")
    counts = {}
    for which, splits in SURFACE_SPLITS.items():
        new = root / "surface" / f".{which}-new"
        if new.exists():
            shutil.rmtree(new)
        keep = [r for r in rows if r.split in splits]
        _write(new / "rows.jsonl", (r.model_dump_json() for r in keep))
        # A source is any directory holding split shards, at any depth (games nest one deeper).
        # A dot-named directory is a build in progress and `pilot-*` a trial snapshot: neither
        # is a source.
        shards = sorted(d for d in tags.rglob("*")
                        if d.is_dir() and d.name in splits
                        and not any(p.startswith(".") or p.startswith("pilot-") for p in d.relative_to(tags).parts))
        for d in shards:
            _link_tree(d, new / "tags" / d.relative_to(tags))
        meta = json.loads((manifest / "MANIFEST.json").read_text())
        _write(new / "SURFACE.json", [json.dumps({"manifest": name, "rows_sha256": meta["files"]["rows.jsonl"]["sha256"],
                                                  "splits": sorted(splits), "tags_root": tags.name,
                                                  "tags": [str(d.relative_to(tags)) for d in shards]}, indent=1)])
        dest = root / "surface" / which
        old = root / "surface" / f".{which}-old"
        if dest.exists():
            dest.rename(old)
        new.rename(dest)
        if old.exists():
            shutil.rmtree(old)
        counts[which] = dict(sorted(Counter(r.split for r in keep).items()), tag_shards=len(shards))
    log.info("surfaces %s", _dump(counts))
    return counts


def read(surface: Surface, *, auditor: bool = False, purpose: str = "", splits: Iterable[str] = (),
         root: Path = CP) -> list[Row]:
    """The rows one surface holds, only those in `splits` if given. The audit surface is the
    auditor's only, and every read of it is logged with the queue job that made it (if any)
    and the splits it read."""
    path = root / "surface" / surface / "rows.jsonl"
    if surface == "audit":
        if not auditor or not purpose:
            raise Forbidden("the audit surface is the auditor's: pass auditor=True and a purpose")
    elif surface != "loop":
        raise ValueError(f"no surface {surface!r}")
    rows = [Row.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if splits := frozenset(splits):
        rows = [r for r in rows if r.split in splits]
    if surface == "audit":
        append_jsonl(root / "audit-uses.jsonl", [{
            "at": datetime.now(UTC).isoformat(timespec="seconds"), "pid": os.getpid(),
            "job": os.environ.get("CP_JOB_ID", ""), "argv": sys.argv, "purpose": purpose,
            "splits": sorted({r.split for r in rows})}])
    return rows
