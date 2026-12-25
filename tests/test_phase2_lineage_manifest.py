import importlib
import json
import sys

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from writing_assistant.phase2.identity_graph import (
    build_identity_graph,
    read_arcane,
    read_tvtropes_2012,
    read_wikiplots,
)
from writing_assistant.phase2.lineage import DATASET_LINEAGE_REGISTRY as DATA
from writing_assistant.phase2.lineage import (
    DOUBAO,
    LineageViolationError,
    check_transitive_eligibility,
)
from writing_assistant.phase2.manifest_v1 import PHASE2_EDGES, freeze_manifest_v1


def derived(key, parent):
    return DATA["en/arcane"].model_copy(
        update={
            "artifact_id": key,
            "source_id": key,
            "parent_lineage_ids": (parent.artifact_id,),
        }
    )


@pytest.mark.parametrize(
    "source,open_ok,research_ok",
    [
        (DATA["en/wikiplots"], True, True),
        (DATA["en/moviesum"], False, True),
        (DATA["ja/pixiv-dic-202506"], False, False),
        (DATA["zh/50-chinese-novel-characters"], False, False),
        (
            DATA["en/arcane"].model_copy(update={"source_id": "tvtropes-2023"}),
            False,
            True,
        ),
        (
            DATA["en/arcane"].model_copy(update={"extractor_provenance": DOUBAO}),
            False,
            True,
        ),
    ],
)
def test_transitive(source, open_ok, research_ok):
    assert len(DATA) == 16
    alias = derived("aliases", source)
    checkpoint = derived("checkpoint", alias)
    parents = {alias.artifact_id: alias, source.artifact_id: source}
    for track, allowed in (("v5-open", open_ok), ("v5-research", research_ok)):
        if allowed:
            check_transitive_eligibility(checkpoint, parents, track)
        else:
            with pytest.raises(LineageViolationError):
                check_transitive_eligibility(checkpoint, parents, track)
    with pytest.raises(LineageViolationError, match="missing ancestor"):
        check_transitive_eligibility(checkpoint, {"aliases": alias}, "v5-research")


def test_research_no_commercial_output():
    with pytest.raises(LineageViolationError, match="commercial"):
        check_transitive_eligibility(
            DATA["en/arcane"].model_copy(
                update={"permitted_uses": frozenset({"commercial_release"})}
            ),
            {},
            "v5-research",
        )


def test_wikiplots_empty_slots(tmp_path):
    (tmp_path / "titles").write_text("A\nB\nC\n")
    (tmp_path / "plots").write_text("a\n<EOS>\n<EOS>\nc\n<EOS>\n")
    assert [(r["title"], r["plot"]) for r in read_wikiplots(tmp_path)] == [
        ("A", "a"),
        ("C", "c"),
    ]


def test_redirects_and_open_isolation(tmp_path):
    ko = tmp_path / "ko/namuwiki-20210301"
    ko.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "title": ["alias", "target", "news"],
                "text": ["#redirect target", "[[분류:소설]]", "[[분류:정치]]"],
            }
        ),
        ko / "namuwiki_20210301.parquet",
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph)
    assert pq.read_table(graph)["title"].to_pylist() == ["target"]
    assert pq.read_table(tmp_path / "redirect_aliases.parquet").to_pylist() == [
        {"alias": "alias", "target": "target"}
    ]
    with pytest.raises(LineageViolationError):
        freeze_manifest_v1(graph, build_track="v5-open", out_dir=tmp_path)


def test_character_separation_and_spans(tmp_path):
    tv = tmp_path / "en/tvtropes-june2012/Characters"
    tv.mkdir(parents=True)
    (tv / "Characters.Book@action=source").write_text(
        "<body>[[folder: Ann]]<br/>one [[spoiler: two]] [[spoiler: three]]<br/>!!Ben<br/>four</body>"
    )
    ann, ben = read_tvtropes_2012(tv)
    assert [ann["character"], ben["character"]] == ["Ann", "Ben"]
    assert "spoiler" not in ann["text"]
    assert [
        ann["text"][s["start"] : s["end"]]
        for s in ann["spoiler_spans"]
        if s["is_spoiler"]
    ] == [
        "two",
        "three",
    ]
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-open")
    a, b = pq.read_table(graph).to_pylist()
    assert a["work_id"] == b["work_id"]
    assert a["character_entity_id"] != b["character_entity_id"]
    assert a["franchise_component_id"] == b["franchise_component_id"]


def test_arcane(tmp_path):
    arc = tmp_path / "en/arcane"
    (arc / "sft").mkdir(parents=True)
    for i, split in enumerate(("train", "test")):
        meta = {
            "character": "Anne",
            "anchor_phase_idx": 0,
            "phase_idx": i,
            "scenario": "choice",
            "gt_action": "A",
            "gt_speech": "B",
            "gt_thought": "C",
            "gt_typicality": "D",
        }
        pq.write_table(
            pa.table({"source": ["Book"], "meta_data": [meta]}),
            arc / "sft" / f"{split}.parquet",
        )
    probe, event = read_arcane(arc)
    assert (
        probe["event_type"] == "counterfactual" and event["event_type"] == "canonical"
    )
    assert event["evidence"] == {"scenario": "choice"}
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph)
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    rows = pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    assert len(rows) == 2 and rows[0]["split"] == rows[1]["split"]


def row(key, work=None, status="verified"):
    return {
        "source_id": "en/lifechoice",
        "franchise_component_id": key,
        "work_id": work or key,
        "status": status,
    }


def test_conflicts_and_uncertain_links(tmp_path):
    rows = [
        row("inherited", "a"),
        row("merged", "b"),
        row("merged", "c"),
        row("uncertain", "d", "candidate"),
        row("unknown", "e", "unresolved"),
    ]
    freeze_manifest_v1(
        rows,
        out_dir=tmp_path,
        build_track="v5-open",
        m6_splits={
            "a": "test",
            "b": "train",
            "c": "audit-dev",
            "d": "test",
            "e": "audit-dev",
        },
    )
    a, b, c, d, e = pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    assert a["split"] == "test" and not a["excluded_from_clean_eval"]
    assert b["split"] == c["split"] == "train"
    for item in [b, c, d, e]:
        assert item["excluded_from_clean_eval"] and item["split"] not in {
            "test",
            "audit-dev",
        }


@pytest.mark.parametrize(
    "n,expected", [(19, "Small-N Diagnostic ONLY"), (20, "Primary Promotion Gate")]
)
def test_freeze(tmp_path, n, expected):
    assert list(PHASE2_EDGES.values()) == [
        (0, 700),
        (700, 800),
        (800, 900),
        (900, 1000),
    ]
    m6 = {f"{s}/{i}": s for s in ("audit-dev", "test") for i in range(n)}
    rows = [row(k) for k in m6] * 2

    def freeze(items):
        return freeze_manifest_v1(
            items, out_dir=tmp_path, build_track="v5-research", m6_splits=m6
        )

    a, b = freeze(rows), freeze(reversed(rows))
    assert a["sha256"] == b["sha256"] and len(a["sha256"]) == 64
    assert "commercial_release" not in a["lineage"]["permitted_uses"]
    table = json.loads((tmp_path / "feasibility_table.json").read_text())
    assert table["Suite 2a"] == table["en/lifechoice"]
    assert table["Suite 2a"]["classification"] == expected
    assert table["Suite 2a"]["test"] == n


def test_reception_columns(tmp_path):
    folder = tmp_path / "ja/jawiki-fiction-2025-06"
    folder.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": [1],
                "title": ["Book"],
                "text": ["あらすじ"],
                "categories": ["1999年の小説 | 日本の小説"],
            }
        ),
        folder / "jawiki-fiction.parquet",
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph)
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    for path in [graph, tmp_path / "phase2_manifest_v1.parquet"]:
        (node,) = pq.read_table(path).to_pylist()
        assert node["release_year"] == node["publication_year"] == 1999
        assert node["source_wiki_language"] == "ja" and node["origin_countries"] == [
            "JP"
        ]
        assert node["culture_lang"] is None
        assert node["reception_proxy"] is node["reception_proxy_metric"] is None
        assert node["is_synthetic"] is False


def test_transitive_graph_freeze(tmp_path):
    rows = [row("a"), row("b")]
    rows[1]["extractor_provenance"] = DOUBAO
    with pytest.raises(LineageViolationError):
        freeze_manifest_v1(rows, out_dir=tmp_path, build_track="v5-open")
    rows[1].pop("extractor_provenance")
    table = pa.Table.from_pylist(rows).replace_schema_metadata(
        {"build_track": "v5-research"}
    )
    with pytest.raises(LineageViolationError):
        freeze_manifest_v1(table, out_dir=tmp_path, build_track="v5-open")


def _write_lifechoice(root, items):
    lc = root / "en/lifechoice"
    lc.mkdir(parents=True, exist_ok=True)
    payload = [
        [
            {
                "book": book,
                "character_name": char,
                "input_text": "context",
                "Character's Choice": "A",
                "Multiple Choice Question": {
                    "Motivations": "M",
                    "Correct Answer": "A",
                },
            }
            for book, char in items
        ]
    ]
    (lc / "data.json").write_text(json.dumps(payload))


def test_c2_dune_franchise_same_component_and_split(tmp_path):
    _write_lifechoice(
        tmp_path,
        [
            ("Dune", "Paul Atreides"),
            ("Dune Messiah", "Paul Atreides"),
            ("God Emperor of Dune", "Leto Atreides"),
            ("Pride and Prejudice", "Elizabeth Bennet"),
        ],
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    rows = {
        r["title"]: r
        for r in pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    }
    dune_ids = {
        rows[t]["franchise_component_id"]
        for t in ("Dune", "Dune Messiah", "God Emperor of Dune")
    }
    dune_splits = {
        rows[t]["split"] for t in ("Dune", "Dune Messiah", "God Emperor of Dune")
    }
    assert len(dune_ids) == 1
    assert len(dune_splits) == 1
    assert rows["Pride and Prejudice"]["franchise_component_id"] not in dune_ids
    for title in ("Dune", "Dune Messiah", "God Emperor of Dune"):
        assert rows[title]["status"] == "candidate"
        assert rows[title]["excluded_from_clean_eval"] is True
        assert rows[title]["split"] not in {"audit-dev", "test"}


def test_h1_cross_source_character_link_quarantines_both_endpoints(tmp_path):
    _write_lifechoice(
        tmp_path,
        [
            ("A Little Life", "Willem Ragnarsson"),
            ("Unrelated Novel Alpha", "Cassandra"),
        ],
    )
    arc = tmp_path / "en/arcane/sft"
    arc.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "source": ["Synthetic Little Life Spin", "Unrelated Novel Beta"],
                "meta_data": [
                    {
                        "character": "Willem Ragnarsson",
                        "anchor_phase_idx": 0,
                        "phase_idx": 0,
                        "scenario": "s1",
                    },
                    {
                        "character": "Cassandra",
                        "anchor_phase_idx": 0,
                        "phase_idx": 0,
                        "scenario": "s2",
                    },
                ],
            }
        ),
        arc / "train.parquet",
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    graph_rows = pq.read_table(graph).to_pylist()
    by_title = {r["title"]: r for r in graph_rows}

    # Multi-word character link (Willem Ragnarsson) marks both endpoints candidate
    assert by_title["A Little Life"]["status"] == "candidate"
    assert by_title["Synthetic Little Life Spin"]["status"] == "candidate"
    # Single-word cross-source character link (Cassandra) does NOT union franchises
    # but STILL marks BOTH endpoints candidate before 200-pair sampling
    assert (
        by_title["Unrelated Novel Alpha"]["franchise_component_id"]
        != by_title["Unrelated Novel Beta"]["franchise_component_id"]
    )
    assert by_title["Unrelated Novel Alpha"]["status"] == "candidate"
    assert by_title["Unrelated Novel Beta"]["status"] == "candidate"

    # Even if m6_splits tries to place any of these works in audit-dev/test,
    # freeze_manifest_v1 quarantines them out of formal eval.
    m6 = {
        by_title["A Little Life"]["work_id"]: "test",
        by_title["Synthetic Little Life Spin"]["work_id"]: "audit-dev",
        by_title["Unrelated Novel Alpha"]["work_id"]: "test",
        by_title["Unrelated Novel Beta"]["work_id"]: "audit-dev",
    }
    freeze_manifest_v1(
        graph, out_dir=tmp_path, build_track="v5-research", m6_splits=m6
    )
    frozen = {
        r["title"]: r
        for r in pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    }
    for title in (
        "A Little Life",
        "Synthetic Little Life Spin",
        "Unrelated Novel Alpha",
        "Unrelated Novel Beta",
    ):
        assert frozen[title]["excluded_from_clean_eval"] is True
        assert frozen[title]["split"] not in {"audit-dev", "test"}


def test_c2_murderbot_single_token_character_same_component_and_split(tmp_path):
    _write_lifechoice(
        tmp_path,
        [
            ("All Systems Red", "Murderbot"),
            ("Artificial Condition", "Murderbot"),
            ("Pride and Prejudice", "Elizabeth Bennet"),
        ],
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    rows = {
        r["title"]: r
        for r in pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    }
    assert (
        rows["All Systems Red"]["franchise_component_id"]
        == rows["Artificial Condition"]["franchise_component_id"]
    )
    assert rows["All Systems Red"]["split"] == rows["Artificial Condition"]["split"]
    assert (
        rows["Pride and Prejudice"]["franchise_component_id"]
        != rows["All Systems Red"]["franchise_component_id"]
    )
    for title in ("All Systems Red", "Artificial Condition"):
        assert rows[title]["status"] == "candidate"
        assert rows[title]["excluded_from_clean_eval"] is True
        assert rows[title]["split"] not in {"audit-dev", "test"}


def test_h1_three_works_sharing_character_mark_all_three_candidate(tmp_path):
    _write_lifechoice(
        tmp_path,
        [
            ("Same Source Novel One", "Cassandra"),
            ("Same Source Novel Two", "Cassandra"),
        ],
    )
    arc = tmp_path / "en/arcane/sft"
    arc.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "source": ["Cross Source Novel Three"],
                "meta_data": [
                    {
                        "character": "Cassandra",
                        "anchor_phase_idx": 0,
                        "phase_idx": 0,
                        "scenario": "s3",
                    },
                ],
            }
        ),
        arc / "train.parquet",
    )
    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    by_title = {r["title"]: r for r in pq.read_table(graph).to_pylist()}
    for title in (
        "Same Source Novel One",
        "Same Source Novel Two",
        "Cross Source Novel Three",
    ):
        assert by_title[title]["status"] == "candidate"


def test_wiki_namespaces_disambiguation_and_generic_headings_excluded(tmp_path):
    moe = tmp_path / "zh/moegirlpedia-clean-2025-10"
    moe.mkdir(parents=True)
    moe_rows = [
        {"title": "User talk：Matteo123456", "text": "discussion"},
        {"title": "User talk：Sansaji", "text": "discussion"},
        {"title": "Template：YoutubeLink", "text": "template"},
        {"title": "Template：YoutubeLink／doc", "text": "template doc"},
        {"title": "Category：××", "text": "category"},
        {"title": "Category：习习配音角色", "text": "category"},
        {"title": "For you_多义词1", "text": "disambig"},
        {"title": "Only for you_多义词1", "text": "disambig"},
    ]
    (moe / "clean.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in moe_rows) + "\n")

    ko = tmp_path / "ko/namuwiki-20210301"
    ko.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "title": ["애니메이션", "애니메이션/1998년 7월"],
                "text": ["[[분류:애니메이션]]", "[[분류:애니메이션]]"],
            }
        ),
        ko / "namuwiki_20210301.parquet",
    )

    tv = tmp_path / "en/tvtropes-june2012/Characters"
    tv.mkdir(parents=True)
    (tv / "Characters.TheSopranos@action=source").write_text(
        "<body>[[folder: FBI]]<br/>agents<br/>[[folder: Allies]]<br/>friends<br/>[[folder: USER]]<br/>u</body>"
    )
    (tv / "Characters.TwinPeaks@action=source").write_text(
        "<body>[[folder: FBI]]<br/>agents<br/>[[folder: Allies]]<br/>friends<br/>[[folder: Anon]]<br/>a</body>"
    )
    (tv / "Characters.DisneyHeroes@action=source").write_text(
        "<body>[[folder: Jim Hawkins]]<br/>   </body>"
    )
    (tv / "Characters.TreasureIsland@action=source").write_text(
        "<body>[[folder: Jim Hawkins]]<br/>Cabin boy protagonist.</body>"
    )

    graph = tmp_path / "identity_graph.parquet"
    info = build_identity_graph(tmp_path, graph, build_track="v5-research")
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    assert edges == []
    assert info["verified_edge_count"] == 0
    assert (tmp_path / "identity_audit_200.jsonl").read_text().strip() == ""


def test_local_redirects_never_leak_across_wikis(tmp_path):
    ko = tmp_path / "ko/namuwiki-20210301"
    ko.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "title": [
                    "RA",
                    "RomanticallyApocalyptic",
                    "로맨티컬리 아포칼립틱",
                    "VILA",
                    "Cranky",
                ],
                "text": [
                    "#redirect 로맨티컬리 아포칼립틱",
                    "#redirect 로맨티컬리 아포칼립틱",
                    "[[분류:만화]]",
                    "#redirect Cranky",
                    "[[분류:게임]]",
                ],
            }
        ),
        ko / "namuwiki_20210301.parquet",
    )

    moe = tmp_path / "zh/moegirlpedia-clean-2025-10"
    moe.mkdir(parents=True)
    (moe / "clean.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"title": "RA", "text": "Rare Atom esports club"}),
                json.dumps({"title": "Vila", "text": "Chinese voice actor"}),
            ]
        )
        + "\n"
    )

    tv = tmp_path / "en/tvtropes-june2012/Characters"
    tv.mkdir(parents=True)
    (tv / "Characters.RomanticallyApocalyptic@action=source").write_text(
        "<body>[[folder: Zee Captain]]<br/>post-apocalyptic comic</body>"
    )
    (tv / "Characters.Cranky@action=source").write_text(
        "<body>[[folder: Composer]]<br/>music</body>"
    )

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    rows = {
        (r["source_id"], r["title"]): r
        for r in pq.read_table(graph).to_pylist()
    }
    assert (
        rows[("zh/moegirlpedia-clean-2025-10", "RA")]["franchise_component_id"]
        != rows[("en/tvtropes-june2012", "RomanticallyApocalyptic")]["franchise_component_id"]
    )
    assert (
        rows[("zh/moegirlpedia-clean-2025-10", "RA")]["franchise_component_id"]
        != rows[("ko/namuwiki-20210301", "로맨티컬리 아포칼립틱")]["franchise_component_id"]
    )
    assert (
        rows[("zh/moegirlpedia-clean-2025-10", "Vila")]["franchise_component_id"]
        != rows[("en/tvtropes-june2012", "Cranky")]["franchise_component_id"]
    )
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    assert edges == []


def test_year_number_and_prefix_collisions_excluded_from_verified_positives(tmp_path):
    wp = tmp_path / "en/wikiplots"
    wp.mkdir(parents=True)
    titles = [
        "2002 (film)",
        "Swept Away (2002 film)",
        "1920 (film)",
        "The Woman and the Puppet (1920 film)",
        "Absolute 100",
        "Absolute 5",
        "Rule 18",
        "Rule 34",
        "Jackie",
        "Jackie Brown",
    ]
    (wp / "titles").write_text("\n".join(titles) + "\n")
    (wp / "plots").write_text("\n".join(f"Plot for {t}.\n<EOS>" for t in titles) + "\n")

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-open")
    by_title = {r["title"]: r for r in pq.read_table(graph).to_pylist()}
    assert (
        by_title["2002 (film)"]["franchise_component_id"]
        != by_title["Swept Away (2002 film)"]["franchise_component_id"]
    )
    assert (
        by_title["1920 (film)"]["franchise_component_id"]
        != by_title["The Woman and the Puppet (1920 film)"]["franchise_component_id"]
    )
    assert (
        by_title["Absolute 100"]["franchise_component_id"]
        != by_title["Absolute 5"]["franchise_component_id"]
    )
    assert (
        by_title["Rule 18"]["franchise_component_id"]
        != by_title["Rule 34"]["franchise_component_id"]
    )
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    assert edges == []


def test_character_verified_edges_require_same_verified_work_and_no_first_name_collisions(tmp_path):
    _write_lifechoice(
        tmp_path,
        [
            ("Great Expectations", "Estella"),
            ("Tom Lake", "Emily Nelson"),
            ("Pride and Prejudice", "Elizabeth Bennet"),
            ("Pride and Prejudice", "Elizabeth Bennet"),
        ],
    )
    arc = tmp_path / "en/arcane/sft"
    arc.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "source": ["SuikodenIII", "A Simple Favor", "Pride and Prejudice", "Pride and Prejudice"],
                "meta_data": [
                    {"character": "Estella", "anchor_phase_idx": 0, "phase_idx": 0, "scenario": "s1"},
                    {"character": "Emily Nelson", "anchor_phase_idx": 0, "phase_idx": 0, "scenario": "s2"},
                    {"character": "Elizabeth Bennet", "anchor_phase_idx": 0, "phase_idx": 0, "scenario": "s3"},
                    {"character": "Elizabeth Bennet", "anchor_phase_idx": 0, "phase_idx": 1, "scenario": "s4"},
                ],
            }
        ),
        arc / "train.parquet",
    )

    graph = tmp_path / "identity_graph.parquet"
    info = build_identity_graph(tmp_path, graph, build_track="v5-open")
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    assert len(edges) == 2
    assert info["verified_edge_count"] == 2

    work_edges = [e for e in edges if e["level"] == "work"]
    char_edges = [e for e in edges if e["level"] == "character"]
    assert len(work_edges) == 1
    assert work_edges[0]["left_title"] == work_edges[0]["right_title"] == "Pride and Prejudice"
    assert work_edges[0]["evidence_rule"] == "exact_compatible_work_title"
    assert len(char_edges) == 1
    assert char_edges[0]["left_character"] == char_edges[0]["right_character"] == "Elizabeth Bennet"
    assert char_edges[0]["evidence_rule"] == "same_verified_work_exact_character"
    assert (
        char_edges[0]["left_franchise_component_id"]
        == char_edges[0]["right_franchise_component_id"]
    )

    audit_rows = [
        json.loads(line)
        for line in (tmp_path / "identity_audit_200.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert len(audit_rows) == 2
    assert all(r["status"] == "verified" for r in audit_rows)


def test_suite4_feasibility_measures_real_verified_xling_counts_and_gates(tmp_path):
    # 1. End-to-end: strictly reciprocal JA-ZH interwiki produces a verified work edge
    #    (reported in the diagnostic row, never unlocking Suite 4), while a one-way
    #    interwiki link stays a split-protection candidate (never in verified_positive_edges).
    wp = tmp_path / "en/wikiplots"
    wp.mkdir(parents=True)
    (wp / "titles").write_text("Princess Mononoke\n")
    (wp / "plots").write_text("Ashitaka travels west.\n<EOS>\n")

    ja = tmp_path / "ja/jawiki-fiction-2025-06"
    ja.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": [1, 2],
                "title": ["千と千尋の神隠し", "もののけ姫"],
                "text": [
                    "あらすじ [[zh:千与千寻]]",
                    "あらすじ [[en:Princess Mononoke]]",
                ],
                "categories": [
                    "2001年の映画 | 日本のアニメ映画",
                    "1997年の映画 | 日本のアニメ映画",
                ],
            }
        ),
        ja / "jawiki-fiction.parquet",
    )

    moe = tmp_path / "zh/moegirlpedia-clean-2025-10"
    moe.mkdir(parents=True)
    (moe / "clean.jsonl").write_text(
        json.dumps(
            {"title": "千与千寻", "text": "宫崎骏动画电影 [[ja:千と千尋の神隠し]]"},
            ensure_ascii=False,
        )
        + "\n"
    )

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    assert len(edges) == 1
    assert edges[0]["lang_pair"] == "ja-zh"
    assert edges[0]["evidence_rule"] == "verified_interwiki"
    assert edges[0]["level"] == "work"

    # One-way interwiki (もののけ姫 -> Princess Mononoke) is NOT verified, but shares component as candidate.
    graph_by_title = {r["title"]: r for r in pq.read_table(graph).to_pylist()}
    assert (
        graph_by_title["もののけ姫"]["franchise_component_id"]
        == graph_by_title["Princess Mononoke"]["franchise_component_id"]
    )
    assert graph_by_title["もののけ姫"]["status"] == "candidate"
    assert graph_by_title["Princess Mononoke"]["status"] == "candidate"

    out_e2e = tmp_path / "e2e_out"
    manifest_info = freeze_manifest_v1(graph, out_dir=out_e2e, build_track="v5-research")
    assert manifest_info["verified_edge_count"] == 1
    assert manifest_info["verified_xling_edge_count"] == 1
    assert manifest_info["verified_xling_character_edge_count"] == 0
    ft_e2e = json.loads((out_e2e / "feasibility_table.json").read_text())
    # Work-only cross-lingual edges must not count toward Suite 4's character-pair gate,
    # and appear transparently in the diagnostic row.
    assert sum(ft_e2e["Suite 4"][s] for s in PHASE2_EDGES) == 0
    assert ft_e2e["Suite 4"]["classification"] == "BLOCKED (verified_pairs < 30)"
    assert sum(ft_e2e["Verified Work Links (diagnostic, not Suite 4)"][s] for s in PHASE2_EDGES) == 1
    assert "BLOCKED (verified_pairs < 30)" in (out_e2e / "feasibility_table.md").read_text()

    # 2. Enforce endpoint validation, uncertainty exclusion in ANY split,
    #    and BOTH >= 30 verified character pairs/split AND >= 95% audit precision.
    m6 = {f"fc-{s}-{i}": s for s in ("audit-dev", "test") for i in range(30)}
    m6["fc-train-uncertain"] = "train"
    m6["fc-loop-uncertain"] = "loop-dev"
    synth_rows = []
    for fc in m6:
        status = "candidate" if "uncertain" in fc else "verified"
        synth_rows.append(
            {
                "source_id": "en/wikiplots",
                "source_record_id": f"en:{fc}",
                "franchise_component_id": fc,
                "work_id": f"en:{fc}",
                "character_entity_id": f"char:en:{fc}",
                "status": status,
            }
        )
        synth_rows.append(
            {
                "source_id": "ja/jawiki-fiction-2025-06",
                "source_record_id": f"ja:{fc}",
                "franchise_component_id": fc,
                "work_id": f"ja:{fc}",
                "character_entity_id": f"char:ja:{fc}",
                "status": status,
            }
        )
    eval_fcs = [fc for fc in m6 if "uncertain" not in fc]
    work_only_edges = [
        {
            "left_record_id": f"en:{fc}",
            "right_record_id": f"ja:{fc}",
            "left_source_id": "en/wikiplots",
            "right_source_id": "ja/jawiki-fiction-2025-06",
            "left_lang": "en",
            "right_lang": "ja",
            "lang_pair": "en-ja",
            "left_franchise_component_id": fc,
            "right_franchise_component_id": fc,
            "level": "work",
            "evidence_rule": "verified_interwiki",
            "status": "verified",
            "confidence": 0.98,
        }
        for fc in eval_fcs
    ]
    work_only_dir = tmp_path / "gate_work_only"
    freeze_manifest_v1(
        synth_rows,
        m6_splits=m6,
        out_dir=work_only_dir,
        build_track="v5-open",
        verified_edges=work_only_edges,
        audit_precision=0.99,
    )
    ft_work = json.loads((work_only_dir / "feasibility_table.json").read_text())
    assert ft_work["Suite 4"]["audit-dev"] == 0
    assert ft_work["Suite 4"]["test"] == 0
    assert ft_work["Suite 4"]["classification"] == "BLOCKED (verified_pairs < 30)"
    assert ft_work["Verified Work Links (diagnostic, not Suite 4)"]["audit-dev"] == 30
    assert ft_work["Verified Work Links (diagnostic, not Suite 4)"]["test"] == 30

    synth_edges = [
        {
            "left_record_id": f"en:{fc}",
            "right_record_id": f"ja:{fc}",
            "left_source_id": "en/wikiplots",
            "right_source_id": "ja/jawiki-fiction-2025-06",
            "left_lang": "en",
            "right_lang": "ja",
            "lang_pair": "en-ja",
            "left_franchise_component_id": fc,
            "right_franchise_component_id": fc,
            "level": "character",
            "evidence_rule": "shared_character_qid",
            "status": "verified",
            "confidence": 1.0,
        }
        for fc in eval_fcs
    ]
    # Add invalid edges that MUST be rejected by endpoint validation & uncertainty exclusion:
    # - forged record ID not present in frozen manifest
    # - uncertain components in train and loop-dev (excluded_from_clean_eval=True in ANY split)
    invalid_edges = [
        {
            "left_record_id": "en:nonexistent",
            "right_record_id": "ja:fc-test-0",
            "left_source_id": "en/wikiplots",
            "right_source_id": "ja/jawiki-fiction-2025-06",
            "left_lang": "en",
            "right_lang": "ja",
            "lang_pair": "en-ja",
            "left_franchise_component_id": "fc-test-0",
            "right_franchise_component_id": "fc-test-0",
            "level": "character",
            "evidence_rule": "shared_character_qid",
            "status": "verified",
            "confidence": 1.0,
        },
        {
            "left_record_id": "en:fc-train-uncertain",
            "right_record_id": "ja:fc-train-uncertain",
            "left_source_id": "en/wikiplots",
            "right_source_id": "ja/jawiki-fiction-2025-06",
            "left_lang": "en",
            "right_lang": "ja",
            "lang_pair": "en-ja",
            "left_franchise_component_id": "fc-train-uncertain",
            "right_franchise_component_id": "fc-train-uncertain",
            "level": "character",
            "evidence_rule": "shared_character_qid",
            "status": "verified",
            "confidence": 1.0,
        },
        {
            "left_record_id": "en:fc-loop-uncertain",
            "right_record_id": "ja:fc-loop-uncertain",
            "left_source_id": "en/wikiplots",
            "right_source_id": "ja/jawiki-fiction-2025-06",
            "left_lang": "en",
            "right_lang": "ja",
            "lang_pair": "en-ja",
            "left_franchise_component_id": "fc-loop-uncertain",
            "right_franchise_component_id": "fc-loop-uncertain",
            "level": "character",
            "evidence_rule": "shared_character_qid",
            "status": "verified",
            "confidence": 1.0,
        },
    ]

    for precision, expected_gate in (
        (None, "BLOCKED (audit_pending)"),
        (0.94, "BLOCKED (audit_precision < 0.95)"),
        (0.95, "FEASIBLE (Primary Promotion Gate)"),
    ):
        case_dir = tmp_path / f"gate_{precision}"
        freeze_manifest_v1(
            synth_rows,
            m6_splits=m6,
            out_dir=case_dir,
            build_track="v5-open",
            verified_edges=synth_edges + invalid_edges,
            audit_precision=precision,
        )
        ft = json.loads((case_dir / "feasibility_table.json").read_text())
        assert ft["Suite 4"]["train"] == 0
        assert ft["Suite 4"]["loop-dev"] == 0
        assert ft["Suite 4"]["audit-dev"] == 30
        assert ft["Suite 4"]["test"] == 30
        assert ft["Suite 4"]["classification"] == expected_gate
        assert ft["Suite 4 (en-ja)"]["classification"] == expected_gate

    # Fewer than 30 in test stays BLOCKED even with 0.99 precision.
    short_dir = tmp_path / "gate_short"
    freeze_manifest_v1(
        synth_rows,
        m6_splits=m6,
        out_dir=short_dir,
        build_track="v5-open",
        verified_edges=synth_edges[:-1],
        audit_precision=0.99,
    )
    ft_short = json.loads((short_dir / "feasibility_table.json").read_text())
    assert ft_short["Suite 4"]["audit-dev"] == 30
    assert ft_short["Suite 4"]["test"] == 29
    assert ft_short["Suite 4"]["classification"] == "BLOCKED (verified_pairs < 30)"

    # C1 negative test: 30 level=="character" edges whose endpoints have null character_entity_id
    # MUST produce 0 Suite 4 count (BLOCKED), and cross-franchise character edges are rejected.
    null_char_rows = [
        {**r, "character_entity_id": None}
        for r in synth_rows
    ]
    null_char_dir = tmp_path / "gate_null_char"
    freeze_manifest_v1(
        null_char_rows,
        m6_splits=m6,
        out_dir=null_char_dir,
        build_track="v5-open",
        verified_edges=synth_edges,
        audit_precision=0.99,
    )
    ft_null = json.loads((null_char_dir / "feasibility_table.json").read_text())
    assert ft_null["Suite 4"]["audit-dev"] == 0
    assert ft_null["Suite 4"]["test"] == 0
    assert ft_null["Suite 4"]["classification"] == "BLOCKED (verified_pairs < 30)"

    # Cross-franchise character edges and duplicate (left_char_id, right_char_id) across distinct records
    cross_fc_edge = {
        "left_record_id": "en:fc-test-0",
        "right_record_id": "ja:fc-test-1",
        "left_source_id": "en/wikiplots",
        "right_source_id": "ja/jawiki-fiction-2025-06",
        "left_lang": "en",
        "right_lang": "ja",
        "lang_pair": "en-ja",
        "level": "character",
        "evidence_rule": "shared_character_qid",
        "status": "verified",
        "confidence": 1.0,
    }
    dup_char_rows = synth_rows + [
        {
            "source_id": "en/wikiplots",
            "source_record_id": "en:fc-test-0:dup",
            "franchise_component_id": "fc-test-0",
            "work_id": "en:fc-test-0",
            "character_entity_id": "char:en:fc-test-0",
            "status": "verified",
        }
    ]
    dup_char_edge = {
        "left_record_id": "en:fc-test-0:dup",
        "right_record_id": "ja:fc-test-0",
        "left_source_id": "en/wikiplots",
        "right_source_id": "ja/jawiki-fiction-2025-06",
        "left_lang": "en",
        "right_lang": "ja",
        "lang_pair": "en-ja",
        "left_franchise_component_id": "fc-test-0",
        "right_franchise_component_id": "fc-test-0",
        "level": "character",
        "evidence_rule": "shared_character_qid",
        "status": "verified",
        "confidence": 1.0,
    }
    dedup_dir = tmp_path / "gate_dedup"
    freeze_manifest_v1(
        dup_char_rows,
        m6_splits=m6,
        out_dir=dedup_dir,
        build_track="v5-open",
        verified_edges=synth_edges + [cross_fc_edge, dup_char_edge],
        audit_precision=0.99,
    )
    ft_dedup = json.loads((dedup_dir / "feasibility_table.json").read_text())
    assert ft_dedup["Suite 4"]["audit-dev"] == 30
    assert ft_dedup["Suite 4"]["test"] == 30


def test_c2_short_and_generic_film_titles_same_component_and_split(tmp_path):
    wp = tmp_path / "en/wikiplots"
    wp.mkdir(parents=True)
    wp_titles = [
        "M (1931 film)",
        "Pan (2015 film)",
        "Life (1999 film)",
        "Echo",
    ]
    (wp / "titles").write_text("\n".join(wp_titles) + "\n")
    (wp / "plots").write_text("\n".join(f"Plot for {t}.\n<EOS>" for t in wp_titles) + "\n")

    ms = tmp_path / "en/moviesum"
    ms.mkdir(parents=True)
    ms_rows = [
        {"movie_name": "M_1931", "imdb_id": "tt0022100", "script": "<scene><dialogue>M</dialogue></scene>"},
        {"movie_name": "Pan_2015", "imdb_id": "tt3332064", "script": "<scene><dialogue>Pan</dialogue></scene>"},
        {"movie_name": "Life_1999", "imdb_id": "tt0123964", "script": "<scene><dialogue>Life</dialogue></scene>"},
        {"movie_name": "Echo_2014", "imdb_id": "tt2183034", "script": "<scene><dialogue>Echo</dialogue></scene>"},
    ]
    (ms / "train.jsonl").write_text("\n".join(json.dumps(r) for r in ms_rows) + "\n")

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    rows = {
        (r["source_id"], r["title"]): r
        for r in pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    }
    for wp_title, ms_title in (
        ("M (1931 film)", "M"),
        ("Pan (2015 film)", "Pan"),
        ("Life (1999 film)", "Life"),
    ):
        left = rows[("en/wikiplots", wp_title)]
        right = rows[("en/moviesum", ms_title)]
        assert left["franchise_component_id"] == right["franchise_component_id"]
        assert left["split"] == right["split"]

    # Ambiguous short-title collision where one side has medium=None/year=None:
    # neither endpoint may sit in clean audit-dev/test.
    for key in (("en/wikiplots", "Echo"), ("en/moviesum", "Echo")):
        assert rows[key]["status"] == "candidate"
        assert rows[key]["excluded_from_clean_eval"] is True
        assert rows[key]["split"] not in {"audit-dev", "test"}


def test_h4_cross_language_title_medium_none_talk_archive_and_redirects_excluded(tmp_path):
    _write_lifechoice(tmp_path, [("The Long Way Home", "Clara Morrow")])

    wp = tmp_path / "en/wikiplots"
    wp.mkdir(parents=True)
    (wp / "titles").write_text("The Long Way Home\nBatman\n")
    (wp / "plots").write_text("Plot A.\n<EOS>\nBruce Wayne.\n<EOS>\n")

    ms = tmp_path / "en/moviesum"
    ms.mkdir(parents=True)
    (ms / "train.jsonl").write_text(
        json.dumps(
            {
                "movie_name": "Just Friends_2005",
                "imdb_id": "tt0433400",
                "script": "<scene><dialogue>Hi</dialogue></scene>",
            }
        )
        + "\n"
    )

    ja = tmp_path / "ja/jawiki-fiction-2025-06"
    ja.mkdir(parents=True)
    pq.write_table(
        pa.table(
            {
                "id": [1, 2],
                "title": ["The Long Way Home", "Myself ; Yourself"],
                "text": ["あらすじ", "あらすじ [[zh:Myself Yourself]]"],
                "categories": ["2007年の小説", "2007年のゲーム"],
            }
        ),
        ja / "jawiki-fiction.parquet",
    )

    moe = tmp_path / "zh/moegirlpedia-clean-2025-10"
    moe.mkdir(parents=True)
    moe_rows = [
        {"title": "Just Friends", "text": "VOCALOID song"},
        {"title": "萌娘百科 talk：讨论版／提问求助／存档／2022年07月", "text": "help [[en:Batman]]"},
        {"title": "Myself Yourself", "text": "#REDIRECT [[Myself Yourself(初音未来)]] [[ja:Myself ; Yourself]]"},
        {"title": "Signal-MD", "text": "#重定向 [[SIGNAL.MD]]"},
    ]
    (moe / "clean.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in moe_rows) + "\n"
    )

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    edges = pq.read_table(tmp_path / "verified_positive_edges.parquet").to_pylist()
    # None of these may produce verified edges:
    # - en/wikiplots (medium=None) vs en/lifechoice (medium=novel) -> medium=None not compatible
    # - en/lifechoice (en) vs ja/jawiki (ja) -> cross-language title-only stays candidate
    # - en/moviesum vs zh/moegirlpedia -> cross-language + medium=None stays candidate
    # - 萌娘百科 talk：讨论版… -> talk/archive excluded from interwiki extraction
    # - Myself Yourself -> redirect excluded from interwiki extraction & verified matching
    assert edges == []

    by_source_title = {
        (r["source_id"], r["title"]): r for r in pq.read_table(graph).to_pylist()
    }
    # Cross-language title-only match still gets split protection as candidate.
    assert (
        by_source_title[("en/lifechoice", "The Long Way Home")]["franchise_component_id"]
        == by_source_title[("ja/jawiki-fiction-2025-06", "The Long Way Home")]["franchise_component_id"]
    )
    assert by_source_title[("en/lifechoice", "The Long Way Home")]["status"] == "candidate"
    assert by_source_title[("ja/jawiki-fiction-2025-06", "The Long Way Home")]["status"] == "candidate"


def test_c2_affirmative_genre_titled_films_share_component_and_split(tmp_path):
    wp = tmp_path / "en/wikiplots"
    wp.mkdir(parents=True)
    wp_titles = ["Anime (2011 film)", "Movie (2011 film)"]
    (wp / "titles").write_text("\n".join(wp_titles) + "\n")
    (wp / "plots").write_text("\n".join(f"Plot for {t}.\n<EOS>" for t in wp_titles) + "\n")

    ms = tmp_path / "en/moviesum"
    ms.mkdir(parents=True)
    ms_rows = [
        {"movie_name": "Anime_2011", "imdb_id": "tt1234565", "script": "<scene><dialogue>Anime</dialogue></scene>"},
        {"movie_name": "Movie_2011", "imdb_id": "tt1234568", "script": "<scene><dialogue>Movie</dialogue></scene>"},
    ]
    (ms / "train.jsonl").write_text("\n".join(json.dumps(r) for r in ms_rows) + "\n")

    graph = tmp_path / "identity_graph.parquet"
    build_identity_graph(tmp_path, graph, build_track="v5-research")
    freeze_manifest_v1(graph, out_dir=tmp_path, build_track="v5-research")
    rows = {
        (r["source_id"], r["title"]): r
        for r in pq.read_table(tmp_path / "phase2_manifest_v1.parquet").to_pylist()
    }
    for wp_title, ms_title in (
        ("Anime (2011 film)", "Anime"),
        ("Movie (2011 film)", "Movie"),
    ):
        left = rows[("en/wikiplots", wp_title)]
        right = rows[("en/moviesum", ms_title)]
        assert left["franchise_component_id"] == right["franchise_component_id"]
        assert left["split"] == right["split"]


def test_m10_import_identity_graph_succeeds_without_torch(monkeypatch: pytest.MonkeyPatch):
    # Block torch and clear cached phase2 modules so importing identity_graph tests phase2/__init__.py
    monkeypatch.setitem(sys.modules, "torch", None)
    for mod_name in list(sys.modules):
        if mod_name == "writing_assistant.phase2" or mod_name.startswith("writing_assistant.phase2."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    ig = importlib.import_module("writing_assistant.phase2.identity_graph")
    assert hasattr(ig, "read_wikiplots")
