"""Tests for Layer 1/2/3 concept-space basket builders and Track 2 v3 packer round-trip."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

import pytest

from writing_assistant.priming.contract import TAG_EDGES, split_by_edges
from writing_assistant.priming.tags.concept_baskets import (
    BasketRow,
    build_openalex_topic_baskets,
    build_thompson_atu_registry_baskets,
    build_wikidata_entity_baskets,
    fetch_openalex_works,
    parse_folklore_table,
    parse_openalex_works,
    parse_wikidata_sparql_rows,
    write_split_baskets,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts/priming/build_concept_baskets.py"
PACKER_V3_SCRIPT = REPO_ROOT / "scripts/priming/pack_track2_v3_bundle.py"


def _find_groups_for_splits(prefix: str, counts: dict[str, int]) -> dict[str, list[str]]:
    """Deterministically find group IDs landing in each requested split."""
    found: dict[str, list[str]] = {s: [] for s in counts}
    idx = 0
    while any(len(found[s]) < counts[s] for s in counts):
        gid = f"{prefix}:{idx:04d}"
        split = split_by_edges(gid, TAG_EDGES)
        if split in found and len(found[split]) < counts[split]:
            found[split].append(gid)
        idx += 1
    return found


def _read_gz_jsonl(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_write_split_baskets_leak_safety_dedup_and_determinism(tmp_path: Path) -> None:
    groups = _find_groups_for_splits("testgrp", {"train": 3, "loop-dev": 2, "audit-dev": 2})

    rows = [
        # Train works (with duplicate tag + single-tag work to be filtered)
        BasketRow(work="w:t0", group=groups["train"][0], tags=("T_SHARED", "T_TRAIN_ONLY", "T_SHARED")),
        BasketRow(work="w:t1", group=groups["train"][1], tags=("T_SHARED", "T_TRAIN_2")),
        BasketRow(work="w:t2_drop", group=groups["train"][2], tags=("T_DROPPED_SINGLE", "T_DROPPED_SINGLE")),
        # Loop-dev works (introduces T_DEV_ONLY)
        BasketRow(work="w:d0", group=groups["loop-dev"][0], tags=("T_SHARED", "T_DEV_ONLY")),
        BasketRow(work="w:d1", group=groups["loop-dev"][1], tags=("T_DEV_ONLY", "T_TRAIN_2")),
        # Audit-dev works (introduces T_AUDIT_SECRET — must NEVER leak!)
        BasketRow(work="w:a0", group=groups["audit-dev"][0], tags=("T_SHARED", "T_AUDIT_SECRET")),
        BasketRow(work="w:a1", group=groups["audit-dev"][1], tags=("T_AUDIT_SECRET", "T_AUDIT_SECRET_2")),
    ]
    descriptions = {
        "T_SHARED": "Shared concept appearing across splits.",
        "T_TRAIN_ONLY": "Train only concept.",
        "T_TRAIN_2": "Second train concept.",
        "T_DEV_ONLY": "Loop dev unseen concept.",
        "T_AUDIT_SECRET": "Secret audit-only concept that must never leak.",
        "T_AUDIT_SECRET_2": "Second secret audit-only concept.",
        "T_DROPPED_SINGLE": "Dropped single tag concept.",
    }

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    r1 = write_split_baskets(out1, "synth", rows, descriptions)
    r2 = write_split_baskets(out2, "synth", rows, descriptions)

    # No source-root vocab.json
    assert not (out1 / "vocab.json").exists()

    # Check counts and filtering
    assert r1["counts"]["accepted_works"] == 6
    assert r1["counts"]["skipped"] == {"too_few_tags": 1}
    assert r1["counts"]["splits"]["train"]["works"] == 2
    assert r1["counts"]["splits"]["loop-dev"]["works"] == 2
    assert r1["counts"]["splits"]["audit-dev"]["works"] == 2

    # Anti-leakage checks
    train_vocab = json.loads((out1 / "train/vocab.json").read_text(encoding="utf-8"))
    dev_vocab = json.loads((out1 / "loop-dev/vocab.json").read_text(encoding="utf-8"))
    top_descs = json.loads((out1 / "descriptions.json").read_text(encoding="utf-8"))
    audit_descs = json.loads((out1 / "audit-dev/descriptions.json").read_text(encoding="utf-8"))

    assert set(train_vocab) == {"T_SHARED", "T_TRAIN_ONLY", "T_TRAIN_2"}
    assert set(dev_vocab) == {"T_SHARED", "T_TRAIN_ONLY", "T_TRAIN_2", "T_DEV_ONLY"}
    assert dev_vocab["T_DEV_ONLY"]["train_support"] == 0
    assert dev_vocab["T_DEV_ONLY"]["rarity"] == "unseen"

    for secret in ("T_AUDIT_SECRET", "T_AUDIT_SECRET_2", "T_DROPPED_SINGLE"):
        assert secret not in train_vocab
        assert secret not in dev_vocab
        assert secret not in top_descs["descriptions"]

    assert set(audit_descs["descriptions"]) == {"T_AUDIT_SECRET", "T_AUDIT_SECRET_2"}

    # Verify shard contents match split_by_edges and tags are deduplicated & sorted
    for split in TAG_EDGES:
        shard_rows = _read_gz_jsonl(out1 / split / "00000.jsonl.gz")
        for row in shard_rows:
            assert row["split"] == split
            assert split_by_edges(row["group"], TAG_EDGES) == split
            assert len(row["tags"]) >= 2
            assert row["tags"] == sorted(set(row["tags"]))

    # Verify receipt SHA-256 hashes and byte-for-byte determinism
    assert r1["files"] == r2["files"]
    for rel, info in r1["files"].items():
        raw = (out1 / rel).read_bytes()
        assert len(raw) == info["bytes"]
        assert hashlib.sha256(raw).hexdigest() == info["sha256"]
        assert raw == (out2 / rel).read_bytes()

    # Conflicting work -> different group raises ValueError
    with pytest.raises(ValueError, match="conflicting groups"):
        write_split_baskets(
            tmp_path / "conflict",
            "synth",
            [
                BasketRow(work="w:dup", group="g:1", tags=("A", "B")),
                BasketRow(work="w:dup", group="g:2", tags=("C", "D")),
            ],
            {},
        )


def test_openalex_parser_and_resumable_fetcher(tmp_path: Path) -> None:
    # 1. Test resumable cursor pagination without network
    pages = {
        "*": {
            "meta": {"next_cursor": "cursor_page_2"},
            "results": [
                {"id": "https://openalex.org/W1", "topics": [{"id": "https://openalex.org/T1", "display_name": "Alpha", "score": 0.9}, {"id": "https://openalex.org/T2", "display_name": "Beta", "score": 0.5}]},
                {"id": "https://openalex.org/W2", "topics": [{"id": "https://openalex.org/T1", "display_name": "Alpha", "score": 0.8}, {"id": "https://openalex.org/T3", "display_name": "Gamma", "score": 0.4}]},
            ],
        },
        "cursor_page_2": {
            "meta": {"next_cursor": None},
            "results": [
                {"id": "https://openalex.org/W3", "topics": [{"id": "https://openalex.org/T2", "display_name": "Beta", "score": 0.7}, {"id": "https://openalex.org/T3", "display_name": "Gamma", "score": 0.6}]},
            ],
        },
    }
    calls: list[str] = []

    def fake_fetch(url: str) -> dict:
        calls.append(url)
        from urllib.parse import parse_qs, urlparse

        cursor = parse_qs(urlparse(url).query)["cursor"][0]
        return pages[cursor]

    raw_jsonl = tmp_path / "raw_openalex.jsonl"
    state_file = tmp_path / "raw_openalex.state.json"

    # First run capped at 2 works (1 page)
    st1 = fetch_openalex_works(
        raw_jsonl,
        max_works=2,
        per_page=2,
        sleep_s=0.0,
        state_path=state_file,
        fetch_page=fake_fetch,
    )
    assert st1["fetched"] == 2
    assert st1["pages"] == 1
    assert len(calls) == 1

    with raw_jsonl.open("ab") as f:
        f.write(b'{"id":"duplicate"}\n{"partial":')
    st2 = fetch_openalex_works(
        raw_jsonl,
        max_works=3,
        per_page=2,
        sleep_s=0.0,
        state_path=state_file,
        fetch_page=fake_fetch,
    )
    assert st2["fetched"] == 3
    assert st2["pages"] == 2
    assert st2["complete"] is True
    assert len(calls) == 2
    assert [json.loads(line)["id"] for line in raw_jsonl.read_text().splitlines()] == [
        f"https://openalex.org/W{i}" for i in (1, 2, 3)
    ]
    with pytest.raises(ValueError, match="query"):
        fetch_openalex_works(raw_jsonl, max_works=3, filter_expr="different", fetch_page=fake_fetch)

    # 2. Test parser with score threshold + registry gloss join
    reg_path = tmp_path / "terms.jsonl"
    reg_path.write_text(
        json.dumps({
            "term_id": "nonfiction/openalex/openalex_topics:T1",
            "source": "nonfiction/openalex/openalex_topics",
            "term": "Alpha Studies",
            "path": ["Physics", "Quantum Mechanics", "Alpha Studies"],
            "gloss": "Investigates alpha particle dynamics in stellar cores.",
        }) + "\n",
        encoding="utf-8",
    )

    works_gz = tmp_path / "works.jsonl.gz"
    with gzip.open(works_gz, "wt", encoding="utf-8") as f:
        # Work with 2 passing topics + 1 low-score noise topic
        f.write(json.dumps({
            "id": "https://openalex.org/W100",
            "primary_topic": {
                "id": "https://openalex.org/T1",
                "display_name": "Alpha Studies",
                "score": 0.95,
                "subfield": {"display_name": "Quantum Mechanics"},
                "field": {"display_name": "Physics"},
            },
            "topics": [
                {"id": "https://openalex.org/T1", "display_name": "Alpha Studies", "score": 0.95},
                {
                    "id": "https://openalex.org/T2",
                    "display_name": "Beta Theory",
                    "score": 0.35,
                    "subfield": {"display_name": "Applied Math"},
                    "field": {"display_name": "Mathematics"},
                },
                {"id": "https://openalex.org/T_NOISE", "display_name": "Low Score", "score": 0.12},
            ],
        }) + "\n")
        # Work with only 1 topic above threshold -> filtered out
        f.write(json.dumps({
            "id": "https://openalex.org/W101",
            "topics": [
                {"id": "https://openalex.org/T1", "display_name": "Alpha Studies", "score": 0.8},
                {"id": "https://openalex.org/T_NOISE", "display_name": "Low Score", "score": 0.2},
            ],
        }) + "\n")

    rows, descs, labels = parse_openalex_works([works_gz], min_topic_score=0.3, registry_terms_path=reg_path)
    assert len(rows) == 1
    assert rows[0].work == "openalex:W100"
    assert rows[0].group == "openalex:W100"
    assert rows[0].tags == ("T1", "T2")
    assert "T_NOISE" not in descs
    assert labels["T1"] == "Alpha Studies"
    assert "Alpha Studies (Quantum Mechanics / Physics): Investigates alpha particle" in descs["T1"]
    assert descs["T2"] == "Beta Theory (Applied Math / Mathematics)"


def test_wikidata_sparql_and_entity_jsonl_parsers(tmp_path: Path) -> None:
    sparql_json = tmp_path / "sparql.json"
    sparql_json.write_text(
        json.dumps({
            "results": {
                "bindings": [
                    {
                        "work": {"value": "http://www.wikidata.org/entity/Q10"},
                        "tag": {"value": "http://www.wikidata.org/entity/Q100"},
                        "tagLabel": {"value": "cyberpunk"},
                        "tagDescription": {"value": "subgenre of science fiction in a dystopian futuristic setting"},
                    },
                    {
                        "work": {"value": "http://www.wikidata.org/entity/Q10"},
                        "tag": {"value": "http://www.wikidata.org/entity/Q101"},
                        "tagLabel": {"value": "noir"},
                        "tagDescription": {"value": "stylized crime drama with cynical atmosphere"},
                    },
                    # Single-tag work -> must be filtered out
                    {
                        "work": {"value": "http://www.wikidata.org/entity/Q11"},
                        "tag": {"value": "http://www.wikidata.org/entity/Q100"},
                        "tagLabel": {"value": "cyberpunk"},
                    },
                ]
            }
        }),
        encoding="utf-8",
    )

    entity_jsonl = tmp_path / "entities.jsonl"
    entity_jsonl.write_text(
        "\n".join([
            json.dumps({
                "id": "Q20",
                "claims": {
                    "P136": [{"mainsnak": {"datavalue": {"value": {"id": "Q100"}}}}],
                    "P921": [{"mainsnak": {"datavalue": {"value": {"id": "Q200"}}}}],
                    "P999": [{"mainsnak": {"datavalue": {"value": {"id": "Q_IGNORED"}}}}],
                },
            }),
            json.dumps({
                "id": "Q200",
                "labels": {"en": {"value": "artificial intelligence"}},
                "descriptions": {"en": {"value": "intelligence demonstrated by machines"}},
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    rows, descs, labels = parse_wikidata_sparql_rows([sparql_json, entity_jsonl])
    by_work = {r.work: r for r in rows}
    assert set(by_work) == {"wikidata:Q10", "wikidata:Q20"}
    assert by_work["wikidata:Q10"].tags == ("Q100", "Q101")
    assert by_work["wikidata:Q20"].tags == ("Q100", "Q200")
    assert "Q_IGNORED" not in descs
    assert labels["Q100"] == "cyberpunk"
    assert descs["Q100"] == "cyberpunk: subgenre of science fiction in a dystopian futuristic setting"
    assert descs["Q200"] == "artificial intelligence: intelligence demonstrated by machines"


def test_folklore_registry_and_table_parsers(tmp_path: Path) -> None:
    # 1. Synthetic registry/terms.jsonl with Thompson decimal hierarchy + ATU
    reg_path = tmp_path / "terms.jsonl"
    reg_rows = [
        {
            "term_id": "scholarly/thompson:A0",
            "source": "scholarly/thompson",
            "path": ["A. Mythological motifs", "A0-A99. Creator", "Creator"],
            "term": "Creator",
            "gloss": "",
            "parent_ids": [],
        },
        {
            "term_id": "scholarly/thompson:A1",
            "source": "scholarly/thompson",
            "path": ["A. Mythological motifs", "A0-A99. Creator", "A0. Creator", "Identity of creator"],
            "term": "Identity of creator",
            "gloss": "",
            "parent_ids": ["scholarly/thompson:A0"],
        },
        {
            "term_id": "scholarly/thompson:A1.1",
            "source": "scholarly/thompson",
            "path": [
                "A. Mythological motifs",
                "A0-A99. Creator. Very long verbose note " + " ".join(f"note{i}" for i in range(60)),
                "A0. Creator",
                "Sun-god as creator",
            ],
            "term": "Sun-god as creator",
            "gloss": "",
            "parent_ids": ["scholarly/thompson:A0"],
        },
        {
            "term_id": "scholarly/thompson:A1.2",
            "source": "scholarly/thompson",
            "path": ["A. Mythological motifs", "A0-A99. Creator", "A0. Creator", "Grandfather as creator"],
            "term": "Grandfather as creator",
            "gloss": "",
            "parent_ids": ["scholarly/thompson:A0"],
        },
        {
            "term_id": "scholarly/atu:Q1",
            "source": "scholarly/atu",
            "path": ["Tales of magic", "Cinderella"],
            "term": "Cinderella",
            "gloss": "Persecuted heroine attains royal marriage via magical aid.",
            "parent_ids": [],
        },
        {
            "term_id": "scholarly/atu:Q2",
            "source": "scholarly/atu",
            "path": ["Tales of magic", "Snow White"],
            "term": "Snow White",
            "gloss": "Jealous stepmother plots against maiden sheltered by dwarfs.",
            "parent_ids": [],
        },
        {
            "term_id": "scholarly/atu:Q3",
            "source": "scholarly/atu",
            "path": ["Tales of magic", "Sleeping Beauty"],
            "term": "Sleeping Beauty",
            "gloss": "Cursed princess sleeps a hundred years until awakened.",
            "parent_ids": [],
        },
    ]
    reg_path.write_text("\n".join(json.dumps(r) for r in reg_rows) + "\n", encoding="utf-8")

    baskets, _, _ = build_thompson_atu_registry_baskets(reg_path, max_basket_size=2)
    chunks = {b.work for b in baskets}
    assert {"thompson:code:A1:c000", "atu:tales_of_magic:c000"} <= chunks
    assert all(len(b.tags) == 2 for b in baskets)
    baskets_full, descs_full, _ = build_thompson_atu_registry_baskets(reg_path, max_basket_size=10)
    by_work_full = {b.work: b for b in baskets_full}
    assert "thompson:code:A1" in by_work_full
    assert set(by_work_full["thompson:code:A1"].tags) == {
        "scholarly/thompson:A1",
        "scholarly/thompson:A1.1",
        "scholarly/thompson:A1.2",
    }
    assert "thompson:parent:A0" in by_work_full
    assert "atu:tales_of_magic" in by_work_full
    # Motif term appears FIRST even when middle path has a 60-word note!
    assert descs_full["scholarly/thompson:A1.1"].startswith("Sun-god as creator (A. Mythological motifs > A0. Creator)")
    assert "Cinderella (Tales of magic): Persecuted heroine" in descs_full["scholarly/atu:Q1"]

    # 2. Long/delimited Hagedorn/ATU-style TSV
    long_tsv = tmp_path / "hagedorn.tsv"
    long_tsv.write_text(
        "tale_id\tatu_type\tmotifs\n"
        "grimm_21\tATU510A\tA1.1; A1.2\n"
        "grimm_53\tATU709\tA1.1\n",
        encoding="utf-8",
    )
    rows_long, descs_long, labels_long = parse_folklore_table(long_tsv, registry_terms_path=reg_path)
    assert len(rows_long) == 1
    assert rows_long[0].work == "folklore:grimm_21"
    assert rows_long[0].group == "folklore:ATU510A"
    assert rows_long[0].tags == ("A1.1", "A1.2")
    assert labels_long["A1.1"] == "Sun-god as creator"
    assert "Sun-god as creator" in descs_long["A1.1"]

    # 3. Berezkin-style binary society x motif CSV matrix
    bin_csv = tmp_path / "berezkin.csv"
    bin_csv.write_text(
        "society,A1.1,A1.2,M99\n"
        "ainu,1,1,0\n"
        "sami,1,0,0\n"
        "maori,1,1,1\n",
        encoding="utf-8",
    )
    rows_bin, descs_bin, _ = parse_folklore_table(
        bin_csv,
        registry_terms_path=reg_path,
        motif_descriptions={"M99": "Trickster steals fire from sky spirits."},
    )
    by_soc = {r.work: r for r in rows_bin}
    assert set(by_soc) == {"folklore:ainu", "folklore:maori"}  # sami dropped (<2 motifs)
    assert by_soc["folklore:maori"].tags == ("A1.1", "A1.2", "M99")
    assert descs_bin["M99"] == "Trickster steals fire from sky spirits."


def test_pack_track2_v3_bundle_round_trip_with_concept_baskets(tmp_path: Path) -> None:
    """End-to-end: build OpenAlex + Wikidata baskets and pack them with pack_track2_v3_bundle.py."""
    # 1. Minimal synthetic TV Tropes matrix + descriptions
    tv_dir = tmp_path / "tvtropes"
    for sub in ("train", "loop-dev"):
        (tv_dir / sub).mkdir(parents=True, exist_ok=True)
    with gzip.open(tv_dir / "train/00000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"work": "Film/A", "group": "tv:g1", "split": "train", "tags": ["Main/Hero", "Main/Mentor"]}) + "\n")
    with gzip.open(tv_dir / "loop-dev/00000.jsonl.gz", "wt", encoding="utf-8") as f:
        f.write(json.dumps({"work": "Film/B", "group": "tv:g2", "split": "loop-dev", "tags": ["Main/Hero", "Main/Villain"]}) + "\n")
    (tv_dir / "train/vocab.json").write_text(json.dumps({"Main/Hero": {"term": "Hero", "train_support": 1}, "Main/Mentor": {"term": "Mentor", "train_support": 1}}), encoding="utf-8")
    (tv_dir / "loop-dev/vocab.json").write_text(json.dumps({"Main/Hero": {"term": "Hero", "train_support": 1}, "Main/Mentor": {"term": "Mentor", "train_support": 1}, "Main/Villain": {"term": "Villain", "train_support": 0}}), encoding="utf-8")
    tv_desc = tmp_path / "tv_desc.json"
    tv_desc.write_text(json.dumps({"max_words": 40, "descriptions": {"Main/Hero": "Protagonist", "Main/Mentor": "Guide"}}), encoding="utf-8")

    # 2. Build OpenAlex baskets with explicit train, loop-dev, and audit-dev works
    oa_groups = _find_groups_for_splits("openalex", {"train": 2, "loop-dev": 1, "audit-dev": 1})
    oa_raw = tmp_path / "oa.jsonl"
    oa_works = [
        {"id": oa_groups["train"][0].split(":", 1)[1], "topics": [{"id": "T10", "display_name": "Ecology", "score": 0.9}, {"id": "T11", "display_name": "Botany", "score": 0.8}]},
        {"id": oa_groups["train"][1].split(":", 1)[1], "topics": [{"id": "T11", "display_name": "Botany", "score": 0.85}, {"id": "T12", "display_name": "Forestry", "score": 0.7}]},
        {"id": oa_groups["loop-dev"][0].split(":", 1)[1], "topics": [{"id": "T10", "display_name": "Ecology", "score": 0.9}, {"id": "T13_DEV", "display_name": "Mycology", "score": 0.8}]},
        {"id": oa_groups["audit-dev"][0].split(":", 1)[1], "topics": [{"id": "T_AUDIT_LEAK", "display_name": "Secret Audit Topic", "score": 0.9}, {"id": "T10", "display_name": "Ecology", "score": 0.8}]},
    ]
    oa_raw.write_text("\n".join(json.dumps(w) for w in oa_works) + "\n", encoding="utf-8")
    oa_out = tmp_path / "baskets/openalex"
    subprocess.run(
        [
            sys.executable,
            str(BUILD_SCRIPT),
            "openalex",
            "--input",
            str(oa_raw),
            "--no-registry-terms",
            "--out",
            str(oa_out),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # 3. Build Wikidata baskets with explicit train, loop-dev, and audit-dev works
    wd_groups = _find_groups_for_splits("wikidata", {"train": 2, "loop-dev": 1, "audit-dev": 1})
    wd_raw = tmp_path / "wd.json"
    wd_bindings = [
        {"work": {"value": wd_groups["train"][0].split(":", 1)[1]}, "tag": {"value": "Q1"}, "tagLabel": {"value": "Sci-Fi"}, "tagDescription": {"value": "Speculative fiction"}},
        {"work": {"value": wd_groups["train"][0].split(":", 1)[1]}, "tag": {"value": "Q2"}, "tagLabel": {"value": "Mystery"}, "tagDescription": {"value": "Detective fiction"}},
        {"work": {"value": wd_groups["train"][1].split(":", 1)[1]}, "tag": {"value": "Q2"}, "tagLabel": {"value": "Mystery"}, "tagDescription": {"value": "Detective fiction"}},
        {"work": {"value": wd_groups["train"][1].split(":", 1)[1]}, "tag": {"value": "Q3"}, "tagLabel": {"value": "Thriller"}, "tagDescription": {"value": "Suspense fiction"}},
        {"work": {"value": wd_groups["loop-dev"][0].split(":", 1)[1]}, "tag": {"value": "Q1"}, "tagLabel": {"value": "Sci-Fi"}, "tagDescription": {"value": "Speculative fiction"}},
        {"work": {"value": wd_groups["loop-dev"][0].split(":", 1)[1]}, "tag": {"value": "Q4_DEV"}, "tagLabel": {"value": "Noir"}, "tagDescription": {"value": "Dark crime"}},
        {"work": {"value": wd_groups["audit-dev"][0].split(":", 1)[1]}, "tag": {"value": "Q_AUDIT_LEAK"}, "tagLabel": {"value": "Audit Genre"}, "tagDescription": {"value": "Must not leak"}},
        {"work": {"value": wd_groups["audit-dev"][0].split(":", 1)[1]}, "tag": {"value": "Q1"}, "tagLabel": {"value": "Sci-Fi"}, "tagDescription": {"value": "Speculative fiction"}},
    ]
    wd_raw.write_text(json.dumps({"results": {"bindings": wd_bindings}}), encoding="utf-8")
    wd_out = tmp_path / "baskets/wikidata"
    build_wikidata_entity_baskets([wd_raw], wd_out)

    # 4. Minimal synthetic idea-panel + pack with pack_track2_v3_bundle.py CLI
    panel_dir = tmp_path / "idea-panel"
    panel_dir.mkdir(parents=True, exist_ok=True)
    (panel_dir / "labels.tsv").write_text("id\tterm\tlabel\n1\tHero\tidea\n", encoding="utf-8")
    (panel_dir / "design.json").write_text(json.dumps({"ids": {"1": "Main/Hero"}}), encoding="utf-8")
    (panel_dir / "result.json").write_text(json.dumps({"labelling": {"idea": 1}}), encoding="utf-8")
    (panel_dir / "README.md").write_text("# Synthetic panel\n", encoding="utf-8")

    bundle_path = tmp_path / "bundle.tar.gz"
    subprocess.run(
        [
            sys.executable,
            str(PACKER_V3_SCRIPT),
            "--tvtropes-matrix",
            str(tv_dir),
            "--descriptions",
            str(tv_desc),
            "--idea-panel",
            str(panel_dir),
            "--extra-source",
            f"openalex={oa_out}",
            "--extra-descriptions",
            f"openalex={oa_out / 'descriptions.json'}",
            "--extra-source",
            f"wikidata={wd_out}",
            "--extra-descriptions",
            f"wikidata={wd_out / 'descriptions.json'}",
            "--out",
            str(bundle_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with tarfile.open(bundle_path, "r:gz") as tf:
        manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))

    assert manifest["multi_source"] is True
    assert manifest["description_coverage"]["coverage_ratio"] == 1.0

    with tarfile.open(bundle_path, "r:gz") as tf:
        train_vocab = json.loads(tf.extractfile("train_vocab.json").read().decode("utf-8"))
        dev_vocab = json.loads(tf.extractfile("loop_dev_vocab.json").read().decode("utf-8"))
        packed_descs = json.loads(tf.extractfile("descriptions.json").read().decode("utf-8"))["descriptions"]
        ids = json.loads(tf.extractfile("ids.json").read().decode("utf-8"))
        train_rows = [
            json.loads(line)
            for line in gzip.decompress(tf.extractfile("matrix/train/00000.jsonl.gz").read()).decode("utf-8").splitlines()
            if line.strip()
        ]
        dev_rows = [
            json.loads(line)
            for line in gzip.decompress(tf.extractfile("matrix/loop-dev/00000.jsonl.gz").read()).decode("utf-8").splitlines()
            if line.strip()
        ]

    # Every packed row has strictly allowed split
    assert all(r["split"] == "train" for r in train_rows)
    assert all(r["split"] == "loop-dev" for r in dev_rows)

    # Zero audit-dev leakage anywhere in packed bundle
    for leak_tag in ("openalex:T_AUDIT_LEAK", "wikidata:Q_AUDIT_LEAK"):
        assert leak_tag not in ids
        assert leak_tag not in train_vocab
        assert leak_tag not in dev_vocab
        assert leak_tag not in packed_descs

    # Extra-source tags and descriptions are cleanly namespaced and aligned
    assert "openalex:T10" in train_vocab
    assert "openalex:T13_DEV" in dev_vocab and "openalex:T13_DEV" not in train_vocab
    assert "wikidata:Q1" in train_vocab
    assert "wikidata:Q4_DEV" in dev_vocab and "wikidata:Q4_DEV" not in train_vocab
    assert "openalex:T10" in packed_descs
    assert "wikidata:Q1" in packed_descs
    assert "openalex:T13_DEV" in packed_descs
    assert "wikidata:Q4_DEV" in packed_descs


def test_openalex_retry_after(tmp_path, monkeypatch):
    from io import BytesIO
    import time
    from urllib import request
    from urllib.error import HTTPError

    waits = []

    def respond(req, timeout):
        if not waits:
            raise HTTPError(req.full_url, 429, "busy", {"Retry-After": "12"}, None)
        return BytesIO(b'{"results":[]}')

    monkeypatch.setattr(time, "sleep", waits.append)
    monkeypatch.setattr(request, "urlopen", respond)
    raw = tmp_path / "empty.jsonl"
    fetch_openalex_works(raw, max_works=1)
    assert waits == [12]
    assert raw.read_bytes() == b""


def test_shared_tags_ignore_audit_metadata(tmp_path):
    groups = _find_groups_for_splits("openalex", {"train": 1, "audit-dev": 1})
    works = [
        {"id": groups[split][0].split(":")[1], "topics": [
            {"id": "shared", "display_name": label, "description": label},
            {"id": "other"},
        ]}
        for split, label in (("audit-dev", "SECRET"), ("train", "public"))
    ]
    build_openalex_topic_baskets(works, tmp_path)
    for path in ("train/vocab.json", "loop-dev/vocab.json", "descriptions.json"):
        text = (tmp_path / path).read_text()
        assert "SECRET" not in text and "public" in text


def test_binding_rows_preserve_group_integrity(tmp_path):
    bindings = [{"work": {"value": "Q1"}, "tag": {"value": t}} for t in ("Q2", "Q3")]
    rows, _, _ = parse_wikidata_sparql_rows(bindings)
    assert rows == [BasketRow("wikidata:Q1", "wikidata:Q1", ("Q2", "Q3"))]
    bindings[1]["group"] = {"value": "Q4"}
    with pytest.raises(ValueError, match="conflicting groups"):
        parse_wikidata_sparql_rows(bindings)

    table = tmp_path / "long.csv"
    table.write_text("id,group,motif\nb,x,A\nb,y,B\n")
    with pytest.raises(ValueError, match="conflicting groups"):
        parse_folklore_table(table)


def test_folklore_matrix_validates_all_cells_and_headers(tmp_path):
    path = tmp_path / "matrix.csv"
    path.write_text("id,A,B,C\none,1,,x\n")
    rows, _, _ = parse_folklore_table(path)
    assert rows[0].tags == ("A", "C")
    for text in ("id,A,\na,1,1", "id,A,A\na,1,1", "id,A,B\na,1", "id,A,B\n" + "a,1,1\n" * 20 + "b,1,typo"):
        path.write_text(text)
        with pytest.raises(ValueError):
            parse_folklore_table(path)


def test_rebuild_does_not_leave_untracked_inputs(tmp_path):
    group = _find_groups_for_splits("g", {"audit-dev": 1})["audit-dev"][0]
    write_split_baskets(tmp_path, "source", [BasketRow("x", group, ("a", "b"))], {"a": "hidden"})
    write_split_baskets(tmp_path, "source", [], {})
    assert not (tmp_path / "audit-dev/descriptions.json").exists()
    (tmp_path / "train/old.jsonl").write_text("{}")
    with pytest.raises(ValueError, match="Unexpected shard"):
        write_split_baskets(tmp_path, "source", [], {})
