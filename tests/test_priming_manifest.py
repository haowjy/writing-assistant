"""Leakage fixtures for the creative-priming manifest: each must fail closed."""

import json

import pytest

from writing_assistant.priming import manifest
from writing_assistant.priming.contract import Recipe, Row, cache_key, normalize, split_by_edges
from writing_assistant.priming.dedup import Edge, near_duplicates
from writing_assistant.priming.sources import Item, bench_tasks, pg19, text_hashes


def _item(source, sid, upstream, text, claim="train", **meta):
    raw, norm = text_hashes(text)
    return Item(source=source, source_id=sid, upstream=upstream, raw_sha256=raw, norm_sha256=norm,
                claim=claim, text=text, meta={"fiction": True, "tag": "WP", "year": "2016", **meta})


def _assign(items):
    texts = {i.norm_sha256: normalize(i.text) for i in items}
    a, _ = manifest.assign_verified(items, near_duplicates(texts))
    return a


def test_unicode_and_repost_matches_never_cross_splits():
    prompt = "Tell me a story about a lost dog who finds its way home across a frozen river at night."
    items = [
        _item("noveltybench", "curated-1", "nb-curated:curated-1", prompt, claim="test", part="curated"),
        # Same prompt behind a [WP] flag, curly quotes, an entity, a no-break space and capitals.
        _item("writingprompts", "a1", "wp:a1", "[WP] Tell me a STORY about a lost dog who finds its way home "
                                               "across a frozen river at\u00a0night&#46;"),
        # A repost of that post with one word changed.
        _item("writingprompts", "a2", "wp:a2", "[WP] Tell me a story about a lost dog who finds its way home "
                                               "across a frozen river at dusk."),
        # A chat that NoveltyBench's WildChat half also took, under other text.
        _item("noveltybench", "WildChat-abc", "wildchat:abc", "Write a poem about rain.", claim="dev", part="wildchat"),
        _item("infinite-chats", "abc", "wildchat:abc", "write a poem about rain please, in five lines"),
        # A two-typo edit that breaks 5-shingles must still be caught and dropped from train.
        _item("noveltybench", "WildChat-cth", "wildchat:cth1",
              "Could you run me a text adventure version of Call of Cthulhu?", claim="dev", part="wildchat"),
        _item("infinite-chats", "cth2", "wildchat:cth2",
              "could you run me a text aventure version of call of cthulu?"),
        # A WildChat same-user template family must not span dev and train.
        _item("noveltybench", "WildChat-mar1", "wildchat:mar1",
              "Create a completely different origin for Elixir from Marvel Comics. Include key years, such as birth and death years.",
              claim="dev", part="wildchat"),
        _item("infinite-chats", "mar2", "wildchat:mar2",
              "Create a completely different origin for Mimic from Marvel Comics. Include key years, such as birth and death years."),
        _item("writingprompts", "z9", "wp:z9", "An unrelated premise about a lighthouse keeper's last night on duty."),
    ]
    a = _assign(items)
    split = {r.row_id: r.split for r in a.rows}
    assert split["noveltybench:curated-1"] == "test"
    assert {d["row_id"] for d in a.dropped} == {
        "writingprompts:a1", "writingprompts:a2", "infinite-chats:abc",
        "infinite-chats:cth2", "infinite-chats:mar2",
    }
    assert split["noveltybench:WildChat-abc"] in ("loop-dev", "audit-dev")
    assert a.report["heldout_exact_check"]["leaks_remaining"] == 0
    nb = {o["row_id"]: o for o in a.overlap}["noveltybench:curated-1"]["writingprompts"]
    assert nb["exact"] == ["writingprompts:a1"] and nb["group"] == ["writingprompts:a1", "writingprompts:a2"]


@pytest.mark.parametrize(("target", "ancestor"), [
    (("train", "fit"), ("train", "cal-check")),
    (("test", ""), ("train", "fit")),
    (("train", "cal-check"), ("train", "fit")),
])
def test_export_refuses_a_forbidden_ancestor_anywhere_in_the_lineage(target, ancestor):
    def row(rid, split, subrole, parents=()):
        return Row(row_id=rid, source="gen", source_id=rid, group_id="g", raw_sha256="0", norm_sha256="0",
                   split=split, subrole=subrole, parents=list(parents))

    root = row("root", *ancestor)
    mid = row("mid", *target, parents=["root"])  # labelled as the target, so only a walk finds root
    leaf = row("leaf", *target, parents=["mid"])
    known = {r.row_id: r for r in (root, mid, leaf)}
    with pytest.raises(manifest.Forbidden, match="ancestor root"):
        manifest.check_lineage([leaf], known, target)
    with pytest.raises(manifest.Forbidden, match="not in the manifest"):
        manifest.check_lineage([leaf], {"leaf": leaf}, target)
    clean = row("clean", *target, parents=["mid2"])
    manifest.check_lineage([clean], {"clean": clean, "mid2": row("mid2", *target)}, target)


def test_an_author_under_an_alias_is_kept_out_of_every_fit():
    panel = {
        "dickens": ("seen", r"\bdickens\b|\bboz\b", {f"w{i}": [str(i)] for i in range(1, 7)}),
        "eliot": ("unseen", r"\beliot\b|\bmary ann(e)? evans\b", {f"v{i}": [str(10 + i)] for i in range(1, 5)}),
    }
    meta = [{"id": str(i), "title": f"Novel {i} by Charles Dickens"} for i in range(1, 7)]
    meta += [{"id": str(10 + i), "title": f"Book {i} by George Eliot"} for i in range(1, 5)]
    meta += [{"id": "90", "title": "Scenes of Clerical Life by Mary Ann Evans"},
             {"id": "91", "title": "Sketches by Boz"},
             {"id": "92", "title": "No Thoroughfare by Charles Dickens and Wilkie Collins"},
             {"id": "93", "title": "Essays of George Eliot"},
             {"id": "94", "title": "Dickens' Stories About Children Every Child Can Read"},
             {"id": "99", "title": "Unrelated by Someone Else"}]
    records, _ = pg19.allocate(meta, panel)
    by_id = {r["pg_id"]: r for r in records}
    assert {by_id[i]["split"] for i in ("90", "91", "92", "93", "94")} == {"audit-dev"}
    assert all(r["split"] == "audit-dev" for r in records if "eliot" in r["author"])
    assert "99" not in by_id
    # The book a reward compares against is never one a model fits on, and Track 10 has loop-dev books.
    roles = {(r["split"], r["subrole"]) for r in records if r["author"] == "dickens"}
    assert {("train", "fit"), ("train", "reward-ref"), ("loop-dev", "")} <= roles
    assert not manifest.allowed_ancestor(("train", "fit"), ("train", "reward-ref"))


def test_same_world_sibling_tasks_share_a_split():
    rows = []
    for fam in ("a", "b", "c", "d", "e"):
        for seed in (0, 1, 2):
            for pov in ("x", "y"):
                rows.append({"task_id": f"1a:pov_write:{fam}:{seed}:{pov}", "split": "dev", "kind": "pov_write",
                             "payload": {"template": fam, "world_seed": seed}})
    rows.append({"task_id": "1a:pov_write:a:9:z", "split": "train", "kind": "pov_write",
                 "payload": {"template": "a", "world_seed": 9}})
    items, _ = bench_tasks.allocate(rows)
    split_of = {}
    for it in items:
        assert split_of.setdefault(it.meta["template"], it.split) == it.split
    assert sorted(split_of.values()) == ["audit-dev", "audit-dev", "loop-dev", "loop-dev"]
    assert all(it.source_id != "1a:pov_write:a:9:z" for it in items)


def test_a_cached_generation_never_hits_under_another_writer_recipe():
    stock = Recipe(writer="Qwen/Qwen3-8B@abc")
    cache = {cache_key(stock, "n" * 64, 0, 0): "cached text"}
    for other in (stock.model_copy(update={"writer_variant": "ftpo-1"}),
                  stock.model_copy(update={"writer_quant": "q4_k_m"}),
                  Recipe(writer="Qwen/Qwen3-8B@abc", writer_variant="antislop", sampler="antislop@1:ff"),
                  Recipe(writer="Qwen/Qwen3-8B@def")):
        assert cache_key(other, "n" * 64, 0, 0) not in cache
    assert not Recipe(writer="Qwen/Qwen3-8B@abc", writer_variant="antislop", sampler="antislop@1:ff").is_stock


def test_surfaces_split_rows_and_tag_shards_and_audit_reads_are_logged(tmp_path):
    m = tmp_path / "manifest" / "m"
    m.mkdir(parents=True)
    rows = [Row(row_id=f"s:{s}", source="s", source_id=s, group_id=s, raw_sha256="0", norm_sha256="0", split=s,
                subrole="fit" if s == "train" else "") for s in ("train", "loop-dev", "audit-dev", "test")]
    (m / "rows.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rows))
    (m / "MANIFEST.json").write_text(json.dumps({"files": {"rows.jsonl": {"sha256": "x"}}}))
    # games nest one level deeper; a pilot snapshot is not a source
    for source in ("ao3", "games/ifdb", "games/steam/pilot-181"):
        for split in ("train", "loop-dev", "audit-dev"):
            (tmp_path / "tags" / source / split).mkdir(parents=True)
            (tmp_path / "tags" / source / split / "works.jsonl").write_text(split)
    (tmp_path / "tags" / "ao3" / "vocab.jsonl").write_text("all splits")

    manifest.surfaces("m", tmp_path)
    assert {r.split for r in manifest.read("loop", root=tmp_path)} == {"train", "loop-dev"}
    loop_files = sorted(str(p.relative_to(tmp_path / "surface" / "loop")) for p in (tmp_path / "surface" / "loop").rglob("*") if p.is_file())
    assert loop_files == ["SURFACE.json", "rows.jsonl", "tags/ao3/loop-dev/works.jsonl", "tags/ao3/train/works.jsonl",
                          "tags/games/ifdb/loop-dev/works.jsonl", "tags/games/ifdb/train/works.jsonl"]
    assert (tmp_path / "surface" / "audit" / "tags" / "ao3" / "audit-dev" / "works.jsonl").exists()
    assert not (tmp_path / "surface" / "audit" / "tags" / "ao3" / "vocab.jsonl").exists()

    with pytest.raises(manifest.Forbidden):
        manifest.read("audit", root=tmp_path)
    assert not (tmp_path / "audit-uses.jsonl").exists()
    assert {r.split for r in manifest.read("audit", auditor=True, purpose="t", root=tmp_path)} == {"audit-dev", "test"}
    assert json.loads((tmp_path / "audit-uses.jsonl").read_text())["purpose"] == "t"


def test_parent_inheritance_preserves_splits_subroles_and_drops_conflicts():
    def it(src, sid, up, norm, claim="train", **meta):
        base = {"tag": "WP", "year": "2015"} if src == "writingprompts" else {"fiction": True, "part": "wildchat"}
        return Item(source=src, source_id=sid, upstream=up, raw_sha256=norm, norm_sha256=norm,
                    claim=claim, text=f"text {norm}", meta={**base, **meta})

    # Case A: parent test WP (claim train) + new NB dev -> WP stays test, NB stays in test (never loop-dev).
    wp_a = it("writingprompts", "w1", "wp:w1", "n1", "train")
    nb_a = it("noveltybench", "nb1", "nb:1", "n2", "dev")
    p_a = manifest.ParentSplits("m3", by_row={"writingprompts:w1": "test"}, by_group={"wp:w1": "test"})
    a = manifest.assign([wp_a, nb_a], [Edge("n1", "n2", "seq", 0.9)], parent=p_a)
    assert {r.row_id: (r.split, r.group_id) for r in a.rows} == {
        "writingprompts:w1": ("test", "wp:w1"),
        "noveltybench:nb1": ("test", "wp:w1"),
    }
    assert a.dropped == []

    # Case B: parent train IC + new NB dev -> IC stays train with its subrole; NB dev drops as parent_conflict.
    ic_b = it("infinite-chats", "c1", "ic:1", "n3", "train")
    nb_b = it("noveltybench", "nb2", "nb:2", "n4", "dev")
    p_b = manifest.ParentSplits("m3", by_row={"infinite-chats:c1": "train"}, by_group={"ic:1": "train"},
                                subrole_by_row={"infinite-chats:c1": "cal-fit"})
    b = manifest.assign([ic_b, nb_b], [Edge("n3", "n4", "seq", 0.9)], parent=p_b)
    assert [(r.row_id, r.split, r.subrole, r.group_id) for r in b.rows] == [
        ("infinite-chats:c1", "train", "cal-fit", "ic:1"),
    ]
    assert len(b.dropped) == 1 and b.dropped[0]["row_id"] == "noveltybench:nb2"
    assert b.dropped[0]["reason"] == "parent_conflict:new_dev>train/cal-fit"
    assert b.report["lineage"]["parent_conflict_dropped"] == 1

    # Case C: parent test WP (claim train) + parent loop-dev NB (claim dev) -> test wins, NB drops as parent_conflict.
    wp_c = it("writingprompts", "w3", "wp:w3", "n5", "train")
    nb_c = it("noveltybench", "nb3", "nb:3", "n6", "dev")
    p_c = manifest.ParentSplits(
        "m3",
        by_row={"writingprompts:w3": "test", "noveltybench:nb3": "loop-dev"},
        by_group={"wp:w3": "test", "nb:3": "loop-dev"},
    )
    c = manifest.assign([wp_c, nb_c], [Edge("n5", "n6", "seq", 0.9)], parent=p_c)
    assert [(r.row_id, r.split, r.group_id) for r in c.rows] == [("writingprompts:w3", "test", "wp:w3")]
    assert len(c.dropped) == 1 and c.dropped[0]["row_id"] == "noveltybench:nb3"
    assert c.dropped[0]["reason"] == "parent_conflict:loop-dev<test"
    assert c.report["lineage"]["parent_conflict_dropped"] == 1

    # Case D: three-split chain train - loop-dev - test -> test survives, looser two drop as parent_conflict.
    d1, d2, d3 = it("writingprompts", "a", "wp:a", "na"), it("writingprompts", "b", "wp:b", "nb"), it("writingprompts", "c", "wp:c", "nc")
    p_d = manifest.ParentSplits(
        "m3",
        by_row={"writingprompts:a": "train", "writingprompts:b": "loop-dev", "writingprompts:c": "test"},
        by_group={"wp:a": "train", "wp:b": "loop-dev", "wp:c": "test"},
        subrole_by_row={"writingprompts:a": "fit"},
    )
    d = manifest.assign([d1, d2, d3], [Edge("na", "nb", "seq", 0.9), Edge("nb", "nc", "seq", 0.9)], parent=p_d)
    assert [(r.row_id, r.split) for r in d.rows] == [("writingprompts:c", "test")]
    assert {x["row_id"]: x["reason"] for x in d.dropped} == {
        "writingprompts:a": "parent_conflict:train/fit<test",
        "writingprompts:b": "parent_conflict:loop-dev<test",
    }
    assert d.report["lineage"]["parent_conflict_dropped"] == 2

    # Case E: new train member with smaller upstream joins parent train row -> parent group_id and subrole stay fixed.
    old_e = it("writingprompts", "zz", "wp:zz", "nz")
    sr_old = split_by_edges("wp:zz", manifest.SUBROLE_EDGES, manifest.SUBROLE_SALT)
    other_up = next(f"wp:aa{k}" for k in range(200)
                    if split_by_edges(f"wp:aa{k}", manifest.SUBROLE_EDGES, manifest.SUBROLE_SALT) != sr_old)
    new_e = it("writingprompts", other_up.split(":")[1], other_up, "nn")
    p_e = manifest.ParentSplits("m3", by_row={"writingprompts:zz": "train"}, by_group={"wp:zz": "train"},
                                subrole_by_row={"writingprompts:zz": sr_old})
    e = manifest.assign([old_e, new_e], [Edge("nz", "nn", "seq", 0.9)], parent=p_e)
    assert {r.row_id: (r.split, r.subrole, r.group_id) for r in e.rows} == {
        "writingprompts:zz": ("train", sr_old, "wp:zz"),
        new_e.row_id: ("train", sr_old, "wp:zz"),
    }

    # Case F: textless PG-19 row whose source split disagrees with parent -> dropped with record, never silently overridden.
    pg_f = Item(source="pg19", source_id="999", upstream="pg19:gaskell:ruth", raw_sha256="x", norm_sha256="x",
                split="audit-dev", subrole="", meta={"role": "audit-target"})
    p_f = manifest.ParentSplits("m3", by_row={"pg19:999": "train"}, by_group={"pg19:gaskell:ruth": "train"},
                                subrole_by_row={"pg19:999": "fit"})
    f = manifest.assign([pg_f], [], parent=p_f)
    assert f.rows == []
    assert len(f.dropped) == 1 and f.dropped[0]["row_id"] == "pg19:999"
    assert f.dropped[0]["reason"] == "parent_conflict:train/fit!=audit-dev"
    assert f.report["lineage"]["parent_conflict_dropped"] == 1
    # ... unless the build names the source as reassigned (m6's PG-19 roles): then it moves, and is counted.
    f2 = manifest.assign([pg_f], [], parent=p_f, reassign={"pg19": "why"})
    assert [(r.split, r.group_id) for r in f2.rows] == [("audit-dev", "pg19:gaskell:ruth")]
    assert f2.report["lineage"]["reassigned"]["rows"] == {"pg19:train/fit->audit-dev": 1}

    # Subrole merge: parent train/fit merged with parent train/label-holdout -> label-holdout wins, fit drops.
    fit_id = next(f"f{k}" for k in range(1000)
                  if split_by_edges(f"wp:f{k}", manifest.SUBROLE_EDGES, manifest.SUBROLE_SALT) == "fit")
    hold_id = next(f"h{k}" for k in range(1000)
                   if split_by_edges(f"wp:h{k}", manifest.SUBROLE_EDGES, manifest.SUBROLE_SALT) == "label-holdout")
    p_sr = manifest.ParentSplits(
        "m3",
        by_row={f"writingprompts:{fit_id}": "train", f"writingprompts:{hold_id}": "train"},
        by_group={f"wp:{fit_id}": "train", f"wp:{hold_id}": "train"},
        subrole_by_row={f"writingprompts:{fit_id}": "fit", f"writingprompts:{hold_id}": "label-holdout"},
    )
    sr_res = manifest.assign(
        [it("writingprompts", fit_id, f"wp:{fit_id}", "x1"), it("writingprompts", hold_id, f"wp:{hold_id}", "x2")],
        [Edge("x1", "x2", "seq", 0.9)],
        parent=p_sr,
    )
    assert [(r.row_id, r.split, r.subrole, r.group_id) for r in sr_res.rows] == [
        (f"writingprompts:{hold_id}", "train", "label-holdout", f"wp:{hold_id}"),
    ]
    assert len(sr_res.dropped) == 1 and sr_res.dropped[0]["row_id"] == f"writingprompts:{fit_id}"
    assert sr_res.dropped[0]["reason"] == "parent_conflict:train/fit<train/label-holdout"
    assert sr_res.report["lineage"]["parent_conflict_dropped"] == 1

    # Disappeared parent rows are counted by split in report.lineage.
    p_miss = manifest.ParentSplits(
        "m3",
        by_row={"writingprompts:w1": "test", "noveltybench:gone1": "audit-dev", "writingprompts:gone2": "train"},
        by_group={"wp:w1": "test", "nb:gone1": "audit-dev", "wp:gone2": "train"},
    )
    miss = manifest.assign([wp_a], [], parent=p_miss)
    assert miss.report["lineage"]["missing_parent_rows"] == 2
    assert miss.report["lineage"]["missing_parent_rows_by_split"] == {"audit-dev": 1, "train": 1}

    # Un-merged parent group: two rows sharing a parent group_id without an edge both keep their parent split/subrole.
    u1, u2 = it("writingprompts", "u1", "wp:u1", "nu1"), it("writingprompts", "u2", "wp:u2", "nu2")
    p_un = manifest.ParentSplits(
        "m3",
        by_row={"writingprompts:u1": "train", "writingprompts:u2": "train"},
        by_group={"wp:u1": "train"},
        subrole_by_row={"writingprompts:u1": "cal-check", "writingprompts:u2": "cal-check"},
        group_by_row={"writingprompts:u1": "wp:u1", "writingprompts:u2": "wp:u1"},
    )
    un = manifest.assign([u1, u2], [], parent=p_un)
    assert {r.row_id: (r.split, r.subrole, r.group_id) for r in un.rows} == {
        "writingprompts:u1": ("train", "cal-check", "wp:u1"),
        "writingprompts:u2": ("train", "cal-check", "wp:u2"),
    }


def test_latest_manifest_picks_highest_m_number_not_mtime(tmp_path):
    import os

    for name, mtime in (("m2", 3000), ("m10", 1000), ("m9", 2000), ("diag-build", 9000)):
        d = tmp_path / "manifest" / name
        d.mkdir(parents=True)
        mf = d / "MANIFEST.json"
        mf.write_text("{}\n")
        os.utime(mf, (mtime, mtime))

    assert manifest.latest_manifest(tmp_path) == "m10"
    assert manifest.latest_manifest(tmp_path, exclude="m10") == "m9"
