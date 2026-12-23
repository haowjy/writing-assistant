#!/usr/bin/env python3
"""Pack a leak-safe single- or multi-source Track 2 v3 bundle for Colab GPU training.

Default mode packs uncapped TV Tropes (all train & loop-dev groups) with full
descriptions and read-only idea-panel files. Multi-source mode adds extra
``tags-v2`` or Layer 2/3 JSONL basket sources via ``--extra-source name=path[:max_groups]``.

Anti-leakage guarantees:
- Never reads source-root ``vocab.json`` (only split ``train/vocab.json`` and
  ``loop-dev/vocab.json``).
- Never includes ``audit-dev/`` or ``test/``.
- Asserts every packed row has ``split in {"train", "loop-dev"}``.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import gzip
import hashlib
import heapq
import io
import json
import os
from pathlib import Path
import shlex
import tarfile
from typing import Any

PROTOCOL_VERSION = "tag-reconstruction-v0"
ALLOWED_SPLITS = frozenset({"train", "loop-dev"})
SCHEMA_VERSION = "track2-v3"

DATA_ROOT = Path(os.environ.get("WA_DATA", "/data/jimyao/research/writing-assistant"))
PROTOCOL_FIX_ROOT = DATA_ROOT / "creative-priming/v0/tracks/t2/protocol-fix"
DEFAULT_TVTROPES_MATRIX = PROTOCOL_FIX_ROOT / "tvtropes/20000/matrix"
DEFAULT_IDEA_PANEL = PROTOCOL_FIX_ROOT / "idea-panel"
DEFAULT_ARCHIVE_NAME = "track2_v3_bundle.tar.gz"
DRIVE_BUNDLE_DIR = "MyDrive/writing-assistant/track2-jepa/bundle"


@dataclass(frozen=True)
class SourceSpec:
    name: str
    path: Path
    max_groups: int | None = None


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _gzip_bytes(payload: bytes) -> bytes:
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, compresslevel=6, mtime=0) as gz:
        gz.write(payload)
    return buf.getvalue()


def parse_extra_source(spec: str) -> SourceSpec:
    """Parse ``name=path[:max_groups]`` into a SourceSpec."""
    if "=" not in spec:
        raise ValueError(f"Expected name=path[:max_groups], got: {spec!r}")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if not name or ":" in name or "/" in name:
        raise ValueError(f"Invalid source name: {name!r}")
    max_groups: int | None = None
    path_str = rest
    if ":" in rest:
        head, tail = rest.rsplit(":", 1)
        if tail.isdigit():
            path_str = head
            max_groups = int(tail)
            if max_groups <= 0:
                raise ValueError(f"max_groups must be positive, got {max_groups} for {name!r}")
    return SourceSpec(name=name, path=Path(path_str).expanduser().resolve(), max_groups=max_groups)


def parse_named_path(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected name=path, got: {spec!r}")
    name, path_str = spec.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Empty source name in {spec!r}")
    return name, Path(path_str).expanduser().resolve()


def _iter_jsonl_rows(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object at {path}:{line_no}")
            yield row


def _read_source_rows(spec: SourceSpec) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
    """Read leak-checked train & loop-dev rows plus split-only term labels."""
    train_rows: list[dict[str, Any]] = []
    dev_rows: list[dict[str, Any]] = []
    term_labels: dict[str, str] = {}

    if spec.path.is_file():
        for row in _iter_jsonl_rows(spec.path):
            split = row.get("split")
            if split not in ALLOWED_SPLITS:
                raise ValueError(
                    f"Anti-leakage violation in {spec.name} ({spec.path}): "
                    f"row for work={row.get('work')!r} has disallowed split={split!r}"
                )
            if split == "train":
                train_rows.append(row)
            else:
                dev_rows.append(row)
        return train_rows, dev_rows, term_labels

    if not spec.path.is_dir():
        raise FileNotFoundError(f"Source path not found for {spec.name!r}: {spec.path}")

    # Only read split directories ("train", "loop-dev"); never source-root vocab.json or audit-dev/test.
    for split, bucket in (("train", train_rows), ("loop-dev", dev_rows)):
        split_dir = spec.path / split
        if not split_dir.is_dir():
            if split == "train":
                raise FileNotFoundError(f"Missing required train/ directory for {spec.name!r}: {split_dir}")
            continue
        shards = sorted(split_dir.glob("*.jsonl.gz")) + sorted(split_dir.glob("*.jsonl"))
        if split == "train" and not shards:
            raise FileNotFoundError(f"No .jsonl or .jsonl.gz shards found in {split_dir}")
        for shard in shards:
            for row in _iter_jsonl_rows(shard):
                row_split = row.get("split")
                if row_split != split:
                    raise ValueError(
                        f"Anti-leakage violation in {spec.name} ({shard}): "
                        f"expected split={split!r}, got split={row_split!r}"
                    )
                bucket.append(row)
        vocab_path = split_dir / "vocab.json"
        if vocab_path.is_file():
            vocab_data = json.loads(vocab_path.read_text(encoding="utf-8"))
            for tag_id, meta in vocab_data.items():
                if isinstance(meta, dict) and meta.get("term"):
                    term_labels[tag_id] = str(meta["term"])

    return train_rows, dev_rows, term_labels


def _load_descriptions_map(path: Path) -> tuple[dict[str, str], int]:
    """Load tag -> description text from descriptions.json or registry/terms.jsonl."""
    if not path.is_file():
        raise FileNotFoundError(f"Descriptions file not found: {path}")
    if path.name.endswith(".jsonl"):
        out: dict[str, str] = {}
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                tid = str(row.get("term_id") or "")
                gloss = str(row.get("gloss") or "").strip()
                if tid and gloss:
                    out[tid] = gloss
        return out, 40
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("descriptions"), dict):
        return (
            {str(k): str(v) for k, v in payload["descriptions"].items() if str(v).strip()},
            int(payload.get("max_words", 40)),
        )
    if isinstance(payload, dict):
        return ({str(k): str(v) for k, v in payload.items() if isinstance(v, str) and v.strip()}, 40)
    raise ValueError(f"Unsupported descriptions format: {path}")


def _filter_train_groups(rows: list[dict[str, Any]], max_groups: int | None) -> list[dict[str, Any]]:
    if max_groups is None:
        return rows
    groups = sorted({str(r["group"]) for r in rows})
    if len(groups) <= max_groups:
        return rows
    keep = set(
        heapq.nsmallest(
            max_groups,
            groups,
            key=lambda g: _sha256_hex(f"{PROTOCOL_VERSION}:train-group:{g}"),
        )
    )
    return [r for r in rows if str(r["group"]) in keep]


def _default_term(tag: str) -> str:
    return tag.split("/", 1)[1] if "/" in tag else tag


def pack_v3_bundle(
    tvtropes_matrix: Path,
    out_path: Path,
    *,
    descriptions_path: Path | None = None,
    idea_panel_dir: Path | None = None,
    tvtropes_max_groups: int | None = None,
    extra_sources: list[SourceSpec] | None = None,
    extra_descriptions: dict[str, Path] | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Collect, validate, and pack a Track 2 v3 bundle."""
    extra_sources = list(extra_sources or [])
    extra_descriptions = dict(extra_descriptions or {})

    seen_names = {"tvtropes"}
    for spec in extra_sources:
        if spec.name in seen_names:
            raise ValueError(f"Duplicate source name: {spec.name!r}")
        seen_names.add(spec.name)

    all_sources = [SourceSpec("tvtropes", tvtropes_matrix, tvtropes_max_groups)] + extra_sources
    multi_source = len(all_sources) > 1
    tvtropes_tag_prefix = "tvtropes:" if multi_source else ""

    def _ns_tag(source_name: str, tag: str) -> str:
        return f"{source_name}:{tag}" if multi_source else tag

    def _ns_group(source_name: str, group: str) -> str:
        if not multi_source or source_name == "tvtropes":
            return group
        prefix = f"{source_name}:"
        return group if group.startswith(prefix) else f"{prefix}{group}"

    def _ns_work(source_name: str, work: str) -> str:
        if not multi_source or source_name == "tvtropes":
            return work
        prefix = f"{source_name}:"
        return work if work.startswith(prefix) else f"{prefix}{work}"

    packed_train_rows: list[dict[str, Any]] = []
    packed_dev_rows: list[dict[str, Any]] = []
    train_support: Counter[str] = Counter()
    tag_source: dict[str, str] = {}
    tag_term: dict[str, str] = {}
    dev_only_tags: set[str] = set()
    source_stats: dict[str, dict[str, Any]] = {}

    for spec in all_sources:
        raw_train, raw_dev, labels = _read_source_rows(spec)
        selected_train = _filter_train_groups(raw_train, spec.max_groups)

        src_train_groups: set[str] = set()
        src_dev_groups: set[str] = set()
        src_train_tags: set[str] = set()

        for row in selected_train:
            if row.get("split") != "train":
                raise ValueError(f"Unexpected split in train row: {row.get('split')!r}")
            tags = sorted({_ns_tag(spec.name, str(t)) for t in row.get("tags", [])})
            if not tags:
                continue
            grp = _ns_group(spec.name, str(row["group"]))
            wrk = _ns_work(spec.name, str(row["work"]))
            src_train_groups.add(grp)
            for raw_t in set(row.get("tags", [])):
                ns_t = _ns_tag(spec.name, str(raw_t))
                train_support[ns_t] += 1
                src_train_tags.add(ns_t)
                tag_source[ns_t] = spec.name
                if ns_t not in tag_term:
                    tag_term[ns_t] = labels.get(str(raw_t), _default_term(str(raw_t)))
            packed_train_rows.append({
                "source": spec.name,
                "work": wrk,
                "group": grp,
                "split": "train",
                "tags": tags,
            })

        for row in raw_dev:
            if row.get("split") != "loop-dev":
                raise ValueError(f"Unexpected split in loop-dev row: {row.get('split')!r}")
            tags = sorted({_ns_tag(spec.name, str(t)) for t in row.get("tags", [])})
            if not tags:
                continue
            grp = _ns_group(spec.name, str(row["group"]))
            wrk = _ns_work(spec.name, str(row["work"]))
            src_dev_groups.add(grp)
            for raw_t in set(row.get("tags", [])):
                ns_t = _ns_tag(spec.name, str(raw_t))
                if ns_t not in tag_source:
                    tag_source[ns_t] = spec.name
                if ns_t not in tag_term:
                    tag_term[ns_t] = labels.get(str(raw_t), _default_term(str(raw_t)))
                if ns_t not in train_support:
                    dev_only_tags.add(ns_t)
            packed_dev_rows.append({
                "source": spec.name,
                "work": wrk,
                "group": grp,
                "split": "loop-dev",
                "tags": tags,
            })

        source_stats[spec.name] = {
            "train_groups": len(src_train_groups),
            "train_works": sum(1 for r in packed_train_rows if r["source"] == spec.name),
            "loop_dev_groups": len(src_dev_groups),
            "loop_dev_works": sum(1 for r in packed_dev_rows if r["source"] == spec.name),
            "train_tags": len(src_train_tags),
            "max_groups": spec.max_groups,
        }

    # Final anti-leakage assertion across every packed row
    for row in packed_train_rows:
        if row["split"] != "train":
            raise ValueError(f"Non-train row in packed train rows: {row['split']!r}")
    for row in packed_dev_rows:
        if row["split"] != "loop-dev":
            raise ValueError(f"Non-loop-dev row in packed loop-dev rows: {row['split']!r}")

    # Deterministic ordering of ids.json: train_support desc, tag_id asc
    ranked_ids = [t for t, _ in sorted(train_support.items(), key=lambda kv: (-kv[1], kv[0]))]
    if not ranked_ids:
        raise ValueError("No training tags found across packed sources")

    train_vocab = {
        tag: {
            "term": tag_term.get(tag, _default_term(tag)),
            "train_support": int(train_support[tag]),
            "rarity": "rare" if train_support[tag] < 5 else "common",
            "source": tag_source[tag],
        }
        for tag in sorted(ranked_ids)
    }
    loop_dev_vocab = dict(train_vocab)
    for tag in sorted(dev_only_tags):
        loop_dev_vocab[tag] = {
            "term": tag_term.get(tag, _default_term(tag)),
            "train_support": 0,
            "rarity": "unseen",
            "source": tag_source[tag],
        }

    # Load and align descriptions
    aligned_descriptions: dict[str, str] = {}
    max_words = 40
    all_packed_tags = set(loop_dev_vocab.keys())

    if descriptions_path is not None:
        raw_desc, max_words = _load_descriptions_map(descriptions_path)
        for raw_tag, text in raw_desc.items():
            ns_t = _ns_tag("tvtropes", raw_tag)
            if ns_t in all_packed_tags:
                aligned_descriptions[ns_t] = text

    for src_name, desc_path in sorted(extra_descriptions.items()):
        if src_name not in seen_names:
            raise ValueError(f"--extra-descriptions refers to unknown source {src_name!r}")
        raw_desc, _ = _load_descriptions_map(desc_path)
        for raw_tag, text in raw_desc.items():
            ns_t = _ns_tag(src_name, raw_tag)
            if ns_t in all_packed_tags:
                aligned_descriptions[ns_t] = text

    aligned_descriptions = dict(sorted(aligned_descriptions.items()))
    train_with_desc = sum(1 for t in ranked_ids if t in aligned_descriptions)
    desc_payload = {
        "max_words": max_words,
        "counts": {
            "train_tags": len(ranked_ids),
            "train_with_description": train_with_desc,
            "train_coverage": round(train_with_desc / len(ranked_ids), 6),
            "total_descriptions": len(aligned_descriptions),
        },
        "descriptions": aligned_descriptions,
    }

    # Serialize deterministic virtual entries
    train_jsonl = "".join(
        json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n"
        for r in packed_train_rows
    ).encode("utf-8")
    dev_jsonl = "".join(
        json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n"
        for r in packed_dev_rows
    ).encode("utf-8")

    virtual_entries: dict[str, bytes] = {
        "matrix/train/00000.jsonl.gz": _gzip_bytes(train_jsonl),
        "matrix/loop-dev/00000.jsonl.gz": _gzip_bytes(dev_jsonl),
        "ids.json": (json.dumps(ranked_ids, ensure_ascii=False) + "\n").encode("utf-8"),
        "train_vocab.json": (json.dumps(train_vocab, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
        "loop_dev_vocab.json": (json.dumps(loop_dev_vocab, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
        "descriptions.json": (json.dumps(desc_payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8"),
    }

    disk_entries: list[tuple[str, Path]] = []
    if idea_panel_dir is not None:
        for name in ("labels.tsv", "design.json", "result.json", "README.md"):
            p = idea_panel_dir / name
            if not p.is_file():
                raise FileNotFoundError(f"Missing required idea-panel file: {p}")
            disk_entries.append((f"idea-panel/{name}", p))
    disk_entries.sort(key=lambda item: item[0])

    files_manifest: list[dict[str, Any]] = []
    for rel, path in disk_entries:
        files_manifest.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    for rel, payload in sorted(virtual_entries.items()):
        files_manifest.append({
            "path": rel,
            "bytes": len(payload),
            "sha256": _sha256_bytes(payload),
        })
    files_manifest.sort(key=lambda entry: entry["path"])

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "tvtropes_tag_prefix": tvtropes_tag_prefix,
        "multi_source": multi_source,
        "vocab_size": len(ranked_ids),
        "sources": source_stats,
        "description_coverage": {
            "total_train_tags": len(ranked_ids),
            "with_description": train_with_desc,
            "coverage_ratio": round(train_with_desc / len(ranked_ids), 6),
        },
        "total_bytes": sum(f["bytes"] for f in files_manifest),
        "file_count": len(files_manifest),
        "files": files_manifest,
    }

    if dry_run:
        return manifest

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")

    def _add_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        info.mtime = 0
        info.uid = 0
        info.gid = 0
        info.uname = ""
        info.gname = ""
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(data))

    with tmp_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=6, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w") as tf:
                _add_bytes(tf, "manifest.json", manifest_bytes)
                for rel, path in disk_entries:
                    _add_bytes(tf, rel, path.read_bytes())
                for rel, payload in sorted(virtual_entries.items()):
                    _add_bytes(tf, rel, payload)

    os.replace(tmp_path, out_path)
    return manifest


def upload_command(out_path: Path) -> str:
    return (
        f"gwscli drive create_file --title {shlex.quote(out_path.name)} "
        f"--contentMimeType application/gzip --disableConversionToGoogleType "
        f'--parentId "$DRIVE_BUNDLE_FOLDER_ID" --filePath {shlex.quote(str(out_path))}'
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tvtropes-matrix",
        type=Path,
        default=DEFAULT_TVTROPES_MATRIX,
        help="Path to TV Tropes matrix directory containing train/ and loop-dev/.",
    )
    parser.add_argument(
        "--descriptions",
        type=Path,
        default=None,
        help="Path to full TV Tropes descriptions.json.",
    )
    parser.add_argument(
        "--idea-panel",
        type=Path,
        default=DEFAULT_IDEA_PANEL,
        help="Path to read-only idea-panel/ directory (labels.tsv, design.json, result.json, README.md).",
    )
    parser.add_argument(
        "--tvtropes-max-groups",
        type=int,
        default=None,
        help="Optional cap on TV Tropes train groups (default: uncapped).",
    )
    parser.add_argument(
        "--extra-source",
        action="append",
        default=[],
        help="Additional source as name=path[:max_groups] (repeatable).",
    )
    parser.add_argument(
        "--extra-descriptions",
        action="append",
        default=[],
        help="Additional source descriptions as name=path (repeatable).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output .tar.gz path (default: {PROTOCOL_FIX_ROOT / DEFAULT_ARCHIVE_NAME}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print manifest without writing the archive.",
    )
    args = parser.parse_args(argv)

    tv_matrix = args.tvtropes_matrix.expanduser().resolve()
    desc_path = args.descriptions.expanduser().resolve() if args.descriptions else None
    idea_panel = args.idea_panel.expanduser().resolve() if args.idea_panel else None
    out_path = (args.out or (PROTOCOL_FIX_ROOT / DEFAULT_ARCHIVE_NAME)).expanduser().resolve()

    try:
        extras = [parse_extra_source(s) for s in args.extra_source]
        extra_descs = dict(parse_named_path(s) for s in args.extra_descriptions)
        manifest = pack_v3_bundle(
            tv_matrix,
            out_path,
            descriptions_path=desc_path,
            idea_panel_dir=idea_panel,
            tvtropes_max_groups=args.tvtropes_max_groups,
            extra_sources=extras,
            extra_descriptions=extra_descs,
            dry_run=args.dry_run,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    total_mb = manifest["total_bytes"] / (1024 * 1024)
    mode = "DRY RUN" if args.dry_run else "PACKED"
    cov = manifest["description_coverage"]
    print(
        f"[{mode}] Track 2 v3 bundle ({manifest['schema_version']}): "
        f"{manifest['file_count']} files, {manifest['total_bytes']:,} bytes ({total_mb:.2f} MiB raw), "
        f"vocab={manifest['vocab_size']:,}, desc={cov['with_description']:,}/{cov['total_train_tags']:,} "
        f"({100.0 * cov['coverage_ratio']:.1f}%)"
    )
    for src_name, st in manifest["sources"].items():
        print(
            f"  source={src_name}: train_groups={st['train_groups']:,} ({st['train_works']:,} works), "
            f"loop_dev_groups={st['loop_dev_groups']:,} ({st['loop_dev_works']:,} works), "
            f"train_tags={st['train_tags']:,}"
        )
    for entry in manifest["files"]:
        mb = entry["bytes"] / (1024 * 1024)
        print(f"  {mb:6.2f} MiB  {entry['sha256'][:12]}  {entry['path']}")

    if not args.dry_run:
        archive_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"\nArchive written: {out_path} ({archive_mb:.2f} MiB compressed)")
    else:
        print(f"\nTarget archive (not written): {out_path}")

    print(f"\nUpload to Google Drive ({DRIVE_BUNDLE_DIR}/):")
    print(f"  {upload_command(out_path)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
