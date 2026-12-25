import json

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
