"""Unit tests for QLever Wikidata pop-culture fetcher and concept basket builder."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from writing_assistant.priming.contract import TAG_EDGES, split_by_edges
from writing_assistant.priming.tags.qlever_popculture import (
    build_edges_query,
    build_popculture_dataset,
    build_series_query,
    build_tag_meta_query,
    build_years_query,
    extract_pid,
    extract_qid,
    format_tag_description,
    parse_media_arg,
    parse_sparql_json,
    parse_sparql_literal,
    parse_sparql_response,
    parse_sparql_tsv,
    parse_year,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_qid_for_split(target_split: str, start: int = 1) -> str:
    i = start
    while True:
        qid = f"Q{i}"
        if split_by_edges(f"wikidata_pop:{qid}", TAG_EDGES) == target_split:
            return qid
        i += 1


def _read_jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_parsers_tsv_and_json_and_qid_validation():
    tsv = (
        "?work\t?prop\t?tag\n"
        "<http://www.wikidata.org/entity/Q101>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q157443>\n"
        "<http://www.wikidata.org/entity/Q101>\t<http://www.wikidata.org/prop/direct/P921>\t\"not-a-qid\"\n"
    )
    tsv_rows = parse_sparql_response(tsv)
    assert len(tsv_rows) == 2
    assert extract_qid(tsv_rows[0]["work"]) == "Q101"
    assert extract_pid(tsv_rows[0]["prop"]) == "P136"
    assert extract_qid(tsv_rows[0]["tag"]) == "Q157443"
    assert extract_qid(tsv_rows[1]["tag"]) is None

    sparql_json = json.dumps({
        "head": {"vars": ["tag", "label", "desc"]},
        "results": {
            "bindings": [
                {
                    "tag": {"type": "uri", "value": "http://www.wikidata.org/entity/Q157443"},
                    "label": {"type": "literal", "xml:lang": "en", "value": "comedy film"},
                    "desc": {"type": "literal", "xml:lang": "en", "value": "film genre emphasizing humor"},
                },
                {
                    "tag": {"type": "uri", "value": "http://www.wikidata.org/entity/Q471839"},
                    "label": {"type": "literal", "xml:lang": "en", "value": "science fiction film"},
                },
            ]
        },
    })
    json_rows = parse_sparql_response(sparql_json)
    assert json_rows == parse_sparql_json(sparql_json)
    assert len(json_rows) == 2
    assert extract_qid(json_rows[0]["tag"]) == "Q157443"
    assert parse_sparql_literal(json_rows[0]["label"]) == "comedy film"
    assert json_rows[1]["desc"] == ""

    assert parse_sparql_literal('"Furiosa: \\"Mad Max\\""@en') == 'Furiosa: "Mad Max"'
    assert parse_sparql_literal('"2025-07-11T00:00:00Z"^^<http://www.w3.org/2001/XMLSchema#dateTime>') == "2025-07-11T00:00:00Z"
    assert parse_year("2025-07-11T00:00:00Z") == 2025
    assert parse_year('"2024"^^<http://www.w3.org/2001/XMLSchema#integer>') == 2024
    assert parse_year("not-a-year") is None
    assert format_tag_description("comedy film", "film genre") == "comedy film: film genre"
    assert format_tag_description("comedy film", "") == "comedy film"
    assert format_tag_description("", "") == ""
    assert parse_media_arg("film, tv, anime") == ("film", "tv", "anime")
    with pytest.raises(ValueError, match="Unknown media type"):
        parse_media_arg("podcast")


def test_series_p179_grouping_keeps_sequels_in_same_split(tmp_path: Path):
    # Pick three work QIDs whose solo splits differ so P179 union must unify them.
    w_train = _find_qid_for_split("train", start=10)
    w_loop = _find_qid_for_split("loop-dev", start=10)
    w_audit = _find_qid_for_split("audit-dev", start=10)
    assert len({
        split_by_edges(f"wikidata_pop:{w}", TAG_EDGES)
        for w in (w_train, w_loop, w_audit)
    }) == 3

    edges_tsv = "\n".join([
        "?work\t?prop\t?tag",
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q1001>",
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q1002>",
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q1001>",
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/prop/direct/P840>\t<http://www.wikidata.org/entity/Q1003>",
        f"<http://www.wikidata.org/entity/{w_audit}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q1001>",
        f"<http://www.wikidata.org/entity/{w_audit}>\t<http://www.wikidata.org/prop/direct/P135>\t<http://www.wikidata.org/entity/Q1004>",
    ])
    # Link w_train and w_loop to series S1; link w_loop and w_audit to series S2 (transitive chain).
    series_tsv = "\n".join([
        "?work\t?series",
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/entity/Q90001>",
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/entity/Q90001>",
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/entity/Q90002>",
        f"<http://www.wikidata.org/entity/{w_audit}>\t<http://www.wikidata.org/entity/Q90002>",
    ])

    out_dir = tmp_path / "pop"
    receipt = build_popculture_dataset(
        out_dir,
        media_edges={"film": parse_sparql_tsv(edges_tsv)},
        media_series={"film": parse_sparql_tsv(series_tsv)},
    )

    all_rows = []
    for split in ("train", "loop-dev", "audit-dev"):
        all_rows.extend(_read_jsonl_gz(out_dir / split / "00000.jsonl.gz"))
    assert len(all_rows) == 3
    groups = {r["group"] for r in all_rows}
    splits = {r["split"] for r in all_rows}
    assert len(groups) == 1
    assert len(splits) == 1
    expected_root = min(w_train, w_loop, w_audit)
    assert groups == {f"wikidata_pop:{expected_root}"}
    assert receipt["counts"]["total_groups"] == 1


def test_filtering_dedup_and_zero_audit_leakage(tmp_path: Path):
    w_train = _find_qid_for_split("train", start=100)
    w_loop = _find_qid_for_split("loop-dev", start=100)
    w_audit = _find_qid_for_split("audit-dev", start=100)
    w_single_tag = _find_qid_for_split("train", start=500)
    w_old = _find_qid_for_split("train", start=700)

    edges_film = parse_sparql_tsv("\n".join([
        "?work\t?prop\t?tag",
        # Train work with duplicate tag across properties + valid tags
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>",
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q10>",
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P840>\t<http://www.wikidata.org/entity/Q11>",
        # Invalid QID row (should be ignored)
        f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P136>\tnot_a_qid",
        # Loop-dev work with a loop-dev-only tag Q20
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>",
        f"<http://www.wikidata.org/entity/{w_loop}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q20>",
        # Audit-dev work with an audit-only tag Q30 (MUST NOT LEAK)
        f"<http://www.wikidata.org/entity/{w_audit}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>",
        f"<http://www.wikidata.org/entity/{w_audit}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q30>",
        # Single-tag work (filtered out by min_tags=2)
        f"<http://www.wikidata.org/entity/{w_single_tag}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>",
        # Old work (filtered out by min_year=2000)
        f"<http://www.wikidata.org/entity/{w_old}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>",
        f"<http://www.wikidata.org/entity/{w_old}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q11>",
    ]))
    years_film = parse_sparql_tsv("\n".join([
        "?work\t?year",
        f"<http://www.wikidata.org/entity/{w_train}>\t2025",
        f"<http://www.wikidata.org/entity/{w_loop}>\t2024",
        f"<http://www.wikidata.org/entity/{w_audit}>\t2026",
        f"<http://www.wikidata.org/entity/{w_single_tag}>\t2025",
        f"<http://www.wikidata.org/entity/{w_old}>\t1985",
    ]))
    tag_meta = parse_sparql_tsv("\n".join([
        "?tag\t?label\t?desc",
        '<http://www.wikidata.org/entity/Q10>\t"sci-fi"@en\t"speculative fiction genre"@en',
        '<http://www.wikidata.org/entity/Q11>\t"Mars"@en\t"fourth planet from the Sun"@en',
        '<http://www.wikidata.org/entity/Q20>\t"cyberpunk"@en\t"high tech and low life"@en',
        '<http://www.wikidata.org/entity/Q30>\t"SECRET AUDIT TAG"@en\t"must never leak"@en',
    ]))

    out_dir = tmp_path / "pop"
    receipt = build_popculture_dataset(
        out_dir,
        media_edges={"film": edges_film},
        media_series={"film": []},
        media_years={"film": years_film},
        tag_meta_rows=tag_meta,
        min_tags=2,
        min_year=2000,
    )

    assert receipt["counts"]["accepted_works"] == 3
    assert receipt["counts"]["recent_2024_2026_works"] == 3
    assert receipt["counts"]["skipped"]["too_few_tags"] == 1
    assert receipt["counts"]["skipped"]["before_min_year"] == 1
    assert receipt["counts"]["invalid_edge_rows"] == 1
    assert receipt["counts"]["audit_only_tags"] == 1

    # No root vocab.json written.
    assert not (out_dir / "vocab.json").exists()

    train_vocab = json.loads((out_dir / "train" / "vocab.json").read_text(encoding="utf-8"))
    loop_vocab = json.loads((out_dir / "loop-dev" / "vocab.json").read_text(encoding="utf-8"))
    descs = json.loads((out_dir / "descriptions.json").read_text(encoding="utf-8"))

    assert set(train_vocab.keys()) == {"Q10", "Q11"}
    assert set(loop_vocab.keys()) == {"Q10", "Q11", "Q20"}
    assert loop_vocab["Q20"]["train_support"] == 0
    assert loop_vocab["Q20"]["rarity"] == "unseen"

    # Zero audit-dev leakage!
    assert "Q30" not in train_vocab
    assert "Q30" not in loop_vocab
    assert "Q30" not in descs["descriptions"]
    assert set(descs["descriptions"].keys()) == {"Q10", "Q11", "Q20"}
    assert descs["descriptions"]["Q10"] == "sci-fi: speculative fiction genre"

    # Verify deduplicated tags on train row.
    train_rows = _read_jsonl_gz(out_dir / "train" / "00000.jsonl.gz")
    assert len(train_rows) == 1
    assert train_rows[0]["tags"] == ["Q10", "Q11"]
    assert train_rows[0]["work_meta"] == {"media": ["film"], "year": 2025}


def test_round_trip_with_pack_track2_v3_bundle(tmp_path: Path):
    pack_mod = _load_script("scripts/priming/pack_track2_v3_bundle.py", "pack_track2_v3_bundle")

    # 1. Build a tiny synthetic TV Tropes matrix.
    tv_dir = tmp_path / "tv_matrix"
    for split, rows in (
        ("train", [{"work": "Film/A", "group": "tv:A", "split": "train", "tags": ["Main/Hero", "Main/Villain"]}]),
        ("loop-dev", [{"work": "Film/B", "group": "tv:B", "split": "loop-dev", "tags": ["Main/Hero", "Main/Twist"]}]),
    ):
        split_dir = tv_dir / split
        split_dir.mkdir(parents=True)
        with gzip.open(split_dir / "00000.jsonl.gz", "wt", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        vocab = {t: {"term": t.split("/")[-1], "train_support": 1 if split == "train" else 0} for r in rows for t in r["tags"]}
        (split_dir / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")

    # 2. Build our wikidata_pop basket directory with train, loop-dev, and audit-dev works.
    w_train = _find_qid_for_split("train", start=200)
    w_loop = _find_qid_for_split("loop-dev", start=200)
    w_audit = _find_qid_for_split("audit-dev", start=200)
    pop_dir = tmp_path / "wikidata-popculture"
    build_popculture_dataset(
        pop_dir,
        media_edges={
            "film": [
                {"work": w_train, "prop": "P136", "tag": "Q10"},
                {"work": w_train, "prop": "P921", "tag": "Q11"},
                {"work": w_loop, "prop": "P136", "tag": "Q10"},
                {"work": w_loop, "prop": "P921", "tag": "Q20"},
                {"work": w_audit, "prop": "P136", "tag": "Q30"},
                {"work": w_audit, "prop": "P921", "tag": "Q31"},
            ]
        },
        media_series={"film": []},
        tag_meta_rows=[
            {"tag": "Q10", "label": "sci-fi", "desc": "speculative fiction"},
            {"tag": "Q11", "label": "time travel", "desc": "moving between points in time"},
            {"tag": "Q20", "label": "dystopia", "desc": "undesirable society"},
            {"tag": "Q30", "label": "audit-only-1", "desc": "should not enter bundle"},
            {"tag": "Q31", "label": "audit-only-2", "desc": "should not enter bundle"},
        ],
    )

    # 3. Pack with pack_track2_v3_bundle.py (dry-run).
    spec = pack_mod.parse_extra_source(f"wikidata_pop={pop_dir}")
    manifest = pack_mod.pack_v3_bundle(
        tv_dir,
        tmp_path / "bundle.tar.gz",
        extra_sources=[spec],
        extra_descriptions={"wikidata_pop": pop_dir / "descriptions.json"},
        dry_run=True,
    )
    assert manifest["multi_source"] is True
    assert manifest["sources"]["wikidata_pop"]["train_works"] == 1
    assert manifest["sources"]["wikidata_pop"]["loop_dev_works"] == 1
    assert manifest["sources"]["wikidata_pop"]["train_tags"] == 2
    # Only the 2 wikidata_pop train tags have descriptions (TV Tropes descriptions not passed).
    assert manifest["description_coverage"]["with_description"] == 2


def test_fetch_and_build_resumable_cache(tmp_path: Path):
    fetch_mod = _load_script("scripts/priming/fetch_qlever_popculture.py", "fetch_qlever_popculture")
    w_train = _find_qid_for_split("train", start=300)
    calls: list[str] = []

    def fake_query(sparql: str) -> bytes:
        calls.append(sparql)
        if "SELECT DISTINCT ?work ?prop ?tag" in sparql:
            return (
                "?work\t?prop\t?tag\n"
                f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P136>\t<http://www.wikidata.org/entity/Q10>\n"
                f"<http://www.wikidata.org/entity/{w_train}>\t<http://www.wikidata.org/prop/direct/P921>\t<http://www.wikidata.org/entity/Q11>\n"
            ).encode("utf-8")
        if "SELECT DISTINCT ?work ?series" in sparql:
            return b"?work\t?series\n"
        if "MIN(YEAR(?date))" in sparql:
            return f"?work\t?year\n<http://www.wikidata.org/entity/{w_train}>\t2025\n".encode("utf-8")
        if "SELECT ?tag ?label ?desc" in sparql:
            return (
                "?tag\t?label\t?desc\n"
                '<http://www.wikidata.org/entity/Q10>\t"action"@en\t"action genre"@en\n'
                '<http://www.wikidata.org/entity/Q11>\t"heist"@en\t"robbery plot"@en\n'
            ).encode("utf-8")
        raise AssertionError(f"Unexpected query: {sparql}")

    out_dir = tmp_path / "out"
    cache_dir = tmp_path / "cache"
    receipt1 = fetch_mod.fetch_and_build(
        out_dir,
        cache_dir=cache_dir,
        media=("film",),
        request_delay_s=0.0,
        query_fn=fake_query,
        log_fn=lambda _: None,
    )
    assert len(calls) == 4
    assert receipt1["counts"]["accepted_works"] == 1

    # Second run reuses cache: zero queries executed.
    calls.clear()
    receipt2 = fetch_mod.fetch_and_build(
        out_dir,
        cache_dir=cache_dir,
        media=("film",),
        query_fn=fake_query,
        log_fn=lambda _: None,
    )
    assert len(calls) == 0
    assert receipt2["counts"]["accepted_works"] == 1


def test_query_builders_valid_sparql():
    assert "wd:Q11424" in build_edges_query(("Q11424",), limit=10, offset=20)
    assert "LIMIT 10 OFFSET 20" in build_edges_query(("Q11424",), limit=10, offset=20)
    assert "wdt:P179" in build_series_query(("Q11424",))
    assert "wdt:P577" in build_years_query(("Q11424",))
    assert "schema:description" in build_tag_meta_query(("Q1107", "Q63952888"))


def test_series_is_itself_a_work_across_media(tmp_path: Path):
    child = _find_qid_for_split("train")
    parent = _find_qid_for_split("audit-dev")
    edges = {
        media: [{"work": work, "prop": "P136", "tag": "Q12"}]
        for media, work in (("anime", child), ("tv", parent))
    }
    receipt = build_popculture_dataset(
        tmp_path, media_edges=edges, min_tags=1,
        media_series={"anime": [{"work": child, "series": parent}]},
    )
    assert receipt["counts"]["accepted_works"] == 2
    assert receipt["counts"]["total_groups"] == 1


def test_decode_literals_once_at_wire_boundary():
    tsv = r'?label' + '\n' + r'"called "Crystal Palace" in \u00c9ire"@en'
    assert parse_sparql_response(tsv) == [{"label": 'called "Crystal Palace" in Éire'}]
    quoted = '"quoted"'
    payload = {"head": {"vars": ["label"]}, "results": {"bindings": [{"label": {"value": quoted}}]}}
    assert parse_sparql_response(json.dumps(payload)) == [{"label": quoted}]


def test_only_wikidata_ids_enter_queries():
    assert extract_qid("https://example.com/Q1") is None
    assert extract_pid("P０") is None
    for query in (build_edges_query, build_tag_meta_query):
        with pytest.raises(ValueError):
            query(("Q1",), properties=("oops",))


@pytest.mark.parametrize("payload", [b'{"exception":"failed"}', b"?work\t?series\nQ1", b"error"])
def test_invalid_response_does_not_replace_cache(tmp_path, payload):
    from writing_assistant.priming.tags.qlever_popculture import fetch_cached_query

    path = tmp_path / "series.tsv"
    valid = b"?work\t?series\nQ1\tQ2\n"
    path.write_bytes(valid)
    with pytest.raises(ValueError):
        fetch_cached_query(path, "query", columns=("work", "series"), force=True, query_fn=lambda _: payload)
    assert path.read_bytes() == valid


@pytest.mark.parametrize("header", ["10", "Thu, 01 Jan 1970 00:00:10 GMT"])
def test_retry_after(monkeypatch, header):
    from io import BytesIO
    from urllib.error import HTTPError
    from writing_assistant.priming.tags import qlever_popculture as q

    delays = []

    def respond(req, timeout):
        if not delays:
            raise HTTPError(req.full_url, 429, "busy", {"Retry-After": header}, None)
        return BytesIO(b"ok")

    monkeypatch.setattr(q, "urlopen", respond)
    monkeypatch.setattr(q.time, "time", lambda: 0)
    assert q.query_qlever("query", sleep_fn=delays.append) == b"ok"
    assert delays == [10]
