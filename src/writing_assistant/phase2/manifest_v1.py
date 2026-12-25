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
    file_sha256,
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


SUITE4_MIN_VERIFIED_PAIRS_PER_SPLIT = 30
SUITE4_MIN_AUDIT_PRECISION = 0.95


def _edge_langs(edge: dict) -> tuple[str, str]:
    left = edge.get("left_lang") or str(edge.get("left_source_id", "")).partition("/")[0]
    right = edge.get("right_lang") or str(edge.get("right_source_id", "")).partition("/")[0]
    return left, right


def _is_xling_edge(edge: dict) -> bool:
    left, right = _edge_langs(edge)
    return bool(left and right and left != right)


def _suite4_classification(counts: Counter, audit_precision: float | None) -> str:
    if min(counts["audit-dev"], counts["test"]) < SUITE4_MIN_VERIFIED_PAIRS_PER_SPLIT:
        return "BLOCKED (verified_pairs < 30)"
    if audit_precision is None:
        return "BLOCKED (audit_pending)"
    if audit_precision < SUITE4_MIN_AUDIT_PRECISION:
        return "BLOCKED (audit_precision < 0.95)"
    return "FEASIBLE (Primary Promotion Gate)"


def _load_verified_edges(verified_edges, identity_source) -> list[dict]:
    src = verified_edges
    if src is None and isinstance(identity_source, Path):
        candidate = identity_source.parent / "verified_positive_edges.parquet"
        if candidate.exists():
            src = candidate
    if src is None:
        return []
    if isinstance(src, Path):
        return pq.read_table(src).to_pylist()
    if isinstance(src, pa.Table):
        return src.to_pylist()
    return [r.model_dump() if hasattr(r, "model_dump") else dict(r) for r in src]


def _feasibility(
    groups,
    assignments,
    out_dir,
    *,
    verified_edges: list[dict] | None = None,
    record_meta: dict[str, tuple[str, str, str | None]] | None = None,
    audit_precision: float | None = None,
):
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

    # Measure actual verified cross-lingual character pairs per language pair and split
    # (04 §1.2 & §2: Suite 4 gates strictly on verified character_entity_id matches, never work-only edges).
    # Validate BOTH endpoints against the frozen manifest records and reject any edge whose
    # component is excluded_from_clean_eval=True in ANY split.
    suite4_overall: Counter = Counter()
    suite4_by_lang: dict[str, Counter] = defaultdict(Counter)
    work_xling_overall: Counter = Counter()
    seen_suite4_pairs: set[tuple[str, str]] = set()
    seen_work_xling_pairs: set[tuple[str, str]] = set()
    for edge in verified_edges or ():
        if edge.get("status") != "verified":
            continue
        level = edge.get("level")
        if level not in ("character", "work"):
            continue
        left_id = edge.get("left_record_id")
        right_id = edge.get("right_record_id")
        if not left_id or not right_id:
            continue
        left_id, right_id = str(left_id), str(right_id)
        if left_id == right_id:
            continue
        if record_meta is None or left_id not in record_meta or right_id not in record_meta:
            continue
        left_fc, left_source, left_char_id = record_meta[left_id]
        right_fc, right_source, right_char_id = record_meta[right_id]
        edge_lfc = edge.get("left_franchise_component_id")
        edge_rfc = edge.get("right_franchise_component_id")
        if (edge_lfc and edge_lfc != left_fc) or (edge_rfc and edge_rfc != right_fc):
            continue
        left_lang = left_source.partition("/")[0]
        right_lang = right_source.partition("/")[0]
        if not left_lang or not right_lang or left_lang == right_lang:
            continue
        if left_fc not in assignments or right_fc not in assignments:
            continue
        l_split, l_excl = assignments[left_fc]
        r_split, r_excl = assignments[right_fc]
        if l_split is None or l_split != r_split:
            continue
        if l_excl or r_excl:
            continue
        if level == "character":
            if not left_char_id or not right_char_id:
                continue
            if left_fc != right_fc:
                continue
            char_pair_key = (
                (left_char_id, right_char_id)
                if left_char_id < right_char_id
                else (right_char_id, left_char_id)
            )
            if char_pair_key in seen_suite4_pairs:
                continue
            seen_suite4_pairs.add(char_pair_key)
            lang_pair = "-".join(sorted((left_lang, right_lang)))
            suite4_overall[l_split] += 1
            suite4_by_lang[lang_pair][l_split] += 1
        else:
            pair_key = (left_id, right_id) if left_id < right_id else (right_id, left_id)
            if pair_key in seen_work_xling_pairs:
                continue
            seen_work_xling_pairs.add(pair_key)
            work_xling_overall[l_split] += 1

    overall_role = _suite4_classification(suite4_overall, audit_precision)
    overall_values = {k: suite4_overall[k] for k in PHASE2_EDGES}
    table["Suite 4"] = dict(
        **overall_values,
        classification=overall_role,
        audit_precision=audit_precision,
    )
    lines.append(
        "| " + " | ".join(["Suite 4", *map(str, overall_values.values()), overall_role]) + " |"
    )
    for lang_pair in sorted(suite4_by_lang):
        lp_counts = suite4_by_lang[lang_pair]
        lp_role = _suite4_classification(lp_counts, audit_precision)
        lp_values = {k: lp_counts[k] for k in PHASE2_EDGES}
        lp_name = f"Suite 4 ({lang_pair})"
        table[lp_name] = dict(
            **lp_values,
            classification=lp_role,
            audit_precision=audit_precision,
        )
        lines.append(
            "| " + " | ".join([lp_name, *map(str, lp_values.values()), lp_role]) + " |"
        )

    work_diag_name = "Verified Work Links (diagnostic, not Suite 4)"
    work_diag_role = "Diagnostic ONLY (not Suite 4)"
    work_diag_values = {k: work_xling_overall[k] for k in PHASE2_EDGES}
    table[work_diag_name] = dict(**work_diag_values, classification=work_diag_role)
    lines.append(
        "| " + " | ".join([work_diag_name, *map(str, work_diag_values.values()), work_diag_role]) + " |"
    )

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
    verified_edges=None,
    audit_precision: float | None = None,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    m6 = m6_splits or {}
    if not set(m6.values()) <= PHASE2_EDGES.keys():
        raise ValueError("unknown m6 split")
    data = identity_df_or_rows
    sources = set()
    graph_digest = None
    if isinstance(data, Path):
        graph_digest = file_sha256(data)
        graph = pq.ParquetFile(data)
        schema = graph.schema_arrow
        if audit_precision is None:
            receipt_path = data.parent / "lineage_receipt.json"
            if receipt_path.exists():
                audit_precision = json.loads(receipt_path.read_text()).get(
                    "audit_precision"
                )

        def batches():
            return graph.iter_batches(batch_size=8192)
    else:
        table = _table(data)
        schema = table.schema

        def batches():
            return table.to_batches(max_chunksize=8192)

    loaded_verified_edges = _load_verified_edges(verified_edges, data)
    metadata = schema.metadata or {}
    if b"build_track" in metadata and metadata[b"build_track"].decode() != build_track:
        raise LineageViolationError("wrong identity graph track")
    sources.update(json.loads(metadata.get(b"sources", b"[]")))

    edge_record_ids = {
        str(rid)
        for edge in loaded_verified_edges
        if edge.get("status") == "verified"
        for rid in (edge.get("left_record_id"), edge.get("right_record_id"))
        if rid
    }
    record_meta: dict[str, tuple[str, str, str | None]] = {}
    groups = defaultdict(set)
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
            rec_id = row.get("source_record_id")
            if rec_id is not None and str(rec_id) in edge_record_ids:
                raw_char_id = row.get("character_entity_id")
                char_id = str(raw_char_id).strip() if raw_char_id is not None else ""
                record_meta[str(rec_id)] = (key, source, char_id or None)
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
    verified_only = [e for e in loaded_verified_edges if e.get("status") == "verified"]
    verified_xling = [e for e in verified_only if _is_xling_edge(e)]
    verified_xling_chars = [e for e in verified_xling if e.get("level") == "character"]
    info = receipt(
        PHASE2_SALT, digest.hexdigest(), sources, build_track, graph_digest=graph_digest
    )
    info.update(
        sha256=digest.hexdigest(),
        salt=PHASE2_SALT,
        edges=PHASE2_EDGES,
        components=len(assignments),
        m6_matches=len(inherited),
        verified_edge_count=len(verified_only),
        verified_xling_edge_count=len(verified_xling),
        verified_xling_character_edge_count=len(verified_xling_chars),
        audit_precision=audit_precision,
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
    _feasibility(
        groups,
        assignments,
        out_dir,
        verified_edges=loaded_verified_edges,
        record_meta=record_meta,
        audit_precision=audit_precision,
    )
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
        if (
            saved["lineage"]["source_revision"] != file_sha256(graph)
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
