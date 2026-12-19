"""Leakage fixtures for the creative-priming manifest: each must fail closed."""

import json

import pytest

from writing_assistant.priming import manifest
from writing_assistant.priming.contract import Recipe, Row, cache_key, normalize
from writing_assistant.priming.dedup import near_duplicates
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
        "dickens": ("seen", r"\bdickens\b|\bboz\b", {f"w{i}": [str(i)] for i in range(1, 5)}),
        "eliot": ("unseen", r"\beliot\b|\bmary ann(e)? evans\b", {f"v{i}": [str(10 + i)] for i in range(1, 5)}),
    }
    meta = [{"id": str(i), "title": f"Novel {i} by Charles Dickens"} for i in range(1, 5)]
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
