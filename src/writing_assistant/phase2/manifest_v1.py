import argparse
import hashlib
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import get_args

import pyarrow as pa
import pyarrow.parquet as pq

from writing_assistant.priming.contract import split_by_edges

from .identity_graph import build_identity_graph
from .lineage import (
    DATASET_LINEAGE_REGISTRY,
    DOUBAO,
    BuildTrack,
    LineageViolationError,
    receipt,
)

PHASE2_SALT = "phase2-manifest-v1"
PHASE2_EDGES = {
    "train": (0, 700),
    "loop-dev": (700, 800),
    "audit-dev": (800, 900),
    "test": (900, 1000),
}
_SUITES = {
    "en/wikiplots": ("1", "1-Ext", "3a"),
    "ja/jawiki-fiction-2025-06": ("1", "1-Ext", "3a"),
    "en/tvtropes-june2012": ("1", "1-Ext"),
    "en/lifechoice": ("2a",),
    "en/arcane": ("2b",),
    "zh/charactereval": ("2c",),
    "en/moviesum": ("3b",),
    "ko/namuwiki-20210301": ("1-Ext",),
    "zh/moegirlpedia-raw-2026-12": ("1-Ext",),
    "zh/moegirlpedia-clean-2025-10": ("1-Ext",),
    "zh/moe-girl-wiki-moegirlpedia-wikitext": ("1-Ext",),
}


def _feasibility(groups, assignments, out_dir):
    table = {}
    lines = [
        "| Suite / dataset | train | loop-dev | audit-dev | test | Count gate |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, ids in sorted(groups.items()):
        counts = Counter(assignments[k][0] for k in ids)
        role = (
            "Primary Promotion Gate"
            if min(counts["audit-dev"], counts["test"]) >= 20
            else "Small-N Diagnostic ONLY"
        )
        values = {k: counts[k] for k in PHASE2_EDGES}
        table[name] = dict(**values, classification=role)
        lines.append("| " + " | ".join([name, *map(str, values.values()), role]) + " |")
    (out_dir / "feasibility_table.json").write_text(json.dumps(table, indent=2))
    (out_dir / "feasibility_table.md").write_text("\n".join(lines) + "\n")


def _table(data):
    if isinstance(data, pa.Table):
        return data
    if hasattr(data, "to_arrow"):
        return data.to_arrow()
    if hasattr(data, "columns"):
        return pa.Table.from_pandas(data, preserve_index=False)
    rows = [r.model_dump() if hasattr(r, "model_dump") else r for r in data]
    # Arrow's from_pylist silently discards fields absent in the first row.
    columns = dict.fromkeys(k for row in rows for k in row)
    return pa.table({k: [row.get(k) for row in rows] for k in columns})


def freeze_manifest_v1(
    identity_df_or_rows,
    *,
    m6_splits: dict[str, str] | None = None,
    out_dir: Path,
    build_track: BuildTrack,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    m6 = m6_splits or {}
    if not set(m6.values()) <= PHASE2_EDGES.keys():
        raise ValueError("unknown m6 split")
    data = identity_df_or_rows
    sources = set()
    graph_digest = None
    if isinstance(data, Path):
        with data.open("rb") as file:
            graph_digest = hashlib.file_digest(file, "sha256").hexdigest()
        graph = pq.ParquetFile(data)
        schema = graph.schema_arrow

        def batches():
            return graph.iter_batches(batch_size=8192)
    else:
        table = _table(data)
        schema = table.schema

        def batches():
            return table.to_batches(max_chunksize=8192)

    metadata = schema.metadata or {}
    if b"build_track" in metadata and metadata[b"build_track"].decode() != build_track:
        raise LineageViolationError("wrong identity graph track")
    sources.update(json.loads(metadata.get(b"sources", b"[]")))

    groups = defaultdict(set)
    groups["Suite 4"] = set()  # Disabled until cross-language audit passes.
    inherited = defaultdict(set)
    uncertain = set()
    components = set()
    for batch in batches():
        for row in batch.to_pylist():
            key = row["franchise_component_id"]
            source = row["source_id"]
            if not key or source not in DATASET_LINEAGE_REGISTRY:
                raise LineageViolationError(
                    f"invalid identity source/component: {source}/{key}"
                )
            if row.get("license_tier") == "C_quarantine" or (
                build_track == "v5-open"
                and row.get("license_tier") == "B_noncommercial"
            ):
                raise LineageViolationError(source)
            sources.add(source)
            components.add(key)
            groups[source].add(key)
            for suite in _SUITES.get(source, ()):
                if suite != "1-Ext" or build_track == "v5-research":
                    groups["Suite " + suite].add(key)
            for old in (key, row["work_id"]):
                if old in m6:
                    inherited[key].add(m6[old])
            if row.get("status") in ("candidate", "unresolved"):
                uncertain.add(key)
            if build_track == "v5-open" and row.get("extractor_provenance") == DOUBAO:
                raise LineageViolationError(DOUBAO)

    if not components:
        raise ValueError("empty graph")
    assignments = {}
    digest = hashlib.sha256()
    for key in sorted(components):
        prior = inherited.get(key, set())
        excluded = len(prior) > 1 or key in uncertain
        split = next((k for k in PHASE2_EDGES if k in prior), None) or split_by_edges(
            key, PHASE2_EDGES, PHASE2_SALT
        )
        if excluded and split in ("audit-dev", "test"):
            # Keep inherited held-out works out of training even if their join fails.
            split = None if prior else "train"
        assignments[key] = (split, excluded)
        digest.update(
            (json.dumps([key, split, excluded], separators=(",", ":")) + "\n").encode()
        )
    info = receipt(
        PHASE2_SALT, digest.hexdigest(), sources, build_track, graph_digest=graph_digest
    )
    info.update(
        sha256=digest.hexdigest(),
        salt=PHASE2_SALT,
        edges=PHASE2_EDGES,
        components=len(assignments),
        m6_matches=len(inherited),
    )
    output = out_dir / "phase2_manifest_v1.parquet"
    schema = schema.append(pa.field("split", pa.string())).append(
        pa.field("excluded_from_clean_eval", pa.bool_())
    )
    with pq.ParquetWriter(output, schema) as writer:
        for batch in batches():
            assigned = [
                assignments[key]
                for key in batch.column("franchise_component_id").to_pylist()
            ]
            split, excluded = zip(*assigned)
            writer.write_batch(
                pa.RecordBatch.from_arrays(
                    [
                        *batch.columns,
                        pa.array(split, type=pa.string()),
                        pa.array(excluded),
                    ],
                    schema=schema,
                )
            )
    _feasibility(groups, assignments, out_dir)
    (out_dir / "manifest_receipt.json").write_text(json.dumps(info, indent=2))
    return info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--build-track", choices=get_args(BuildTrack), required=True)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse the completed identity graph after an interrupted freeze",
    )
    parser.add_argument(
        "--m6-splits",
        type=Path,
        help="JSON mapping of work or component IDs to existing splits",
    )
    parser.add_argument("--max-rows-per-source", type=int)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    graph = args.out_dir / "identity_graph.parquet"
    if args.resume:
        saved = json.loads((args.out_dir / "lineage_receipt.json").read_text())
        with graph.open("rb") as file:
            if (
                saved["lineage"]["source_revision"]
                != hashlib.file_digest(file, "sha256").hexdigest()
                or saved["max_rows_per_source"] != args.max_rows_per_source
            ):
                raise ValueError("graph does not match completed build")
    else:
        build_identity_graph(
            args.data_root,
            graph,
            build_track=args.build_track,
            max_rows_per_source=args.max_rows_per_source,
        )
    if not args.m6_splits:
        logging.getLogger(__name__).warning("No m6 mapping: exploratory split only")
    frozen = freeze_manifest_v1(
        graph,
        out_dir=args.out_dir,
        build_track=args.build_track,
        m6_splits=json.loads(args.m6_splits.read_text()) if args.m6_splits else None,
    )
    logging.getLogger(__name__).info(
        "%s components: %s", frozen["components"], frozen["sha256"]
    )


if __name__ == "__main__":
    main()
