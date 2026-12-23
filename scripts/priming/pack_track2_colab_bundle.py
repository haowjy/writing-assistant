#!/usr/bin/env python3
"""Pack the Track 2 TV Tropes bundle for Google Colab GPU training.

Collects the frozen protocol-fix TV Tropes matrix shards, vocabularies,
description embeddings (with exact vector-to-tag ID alignment from sample.npz),
trope descriptions, and blind idea-panel files into a single tar.gz archive
with a SHA-256 manifest.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from typing import Any

import numpy as np

DEFAULT_SOURCE_DIR = Path(
    os.environ.get(
        "WA_DATA",
        "/data/jimyao/research/writing-assistant",
    )
) / "creative-priming/v0/tracks/t2/protocol-fix"

DEFAULT_ARCHIVE_NAME = "track2_tvtropes_bundle.tar.gz"
DRIVE_BUNDLE_DIR = "MyDrive/writing-assistant/track2-jepa/bundle"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_bundle_entries(source_dir: Path) -> tuple[list[tuple[str, Path]], dict[str, bytes]]:
    """Return (disk_entries, virtual_entries) as (archive_rel_path, Path/bytes)."""
    tv = source_dir / "tvtropes/20000"
    panel = source_dir / "idea-panel"

    required_files: list[tuple[str, Path]] = []

    for split in ("train", "loop-dev"):
        split_dir = tv / "matrix" / split
        shards = sorted(split_dir.glob("*.jsonl.gz"))
        if not shards:
            raise FileNotFoundError(f"No .jsonl.gz shards found in {split_dir}")
        for shard in shards:
            required_files.append((f"tvtropes/20000/matrix/{split}/{shard.name}", shard))
        vocab_path = split_dir / "vocab.json"
        if not vocab_path.is_file():
            raise FileNotFoundError(f"Missing required file: {vocab_path}")
        required_files.append((f"tvtropes/20000/matrix/{split}/vocab.json", vocab_path))

    vec_dir = tv / "l3ae-description-16384-vectors"
    for name in ("vectors.npy", "config.json"):
        p = vec_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")
        required_files.append((f"tvtropes/20000/l3ae-description-16384-vectors/{name}", p))

    desc_path = tv / "description-input-16384/tvtropes.json"
    if not desc_path.is_file():
        raise FileNotFoundError(f"Missing required file: {desc_path}")
    required_files.append(("tvtropes/20000/description-input-16384/tvtropes.json", desc_path))

    for name in ("labels.tsv", "design.json", "result.json", "README.md"):
        p = panel / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing required file: {p}")
        required_files.append((f"idea-panel/{name}", p))

    virtual_entries: dict[str, bytes] = {}
    ids_path = vec_dir / "ids.json"
    if ids_path.is_file():
        required_files.append(("tvtropes/20000/l3ae-description-16384-vectors/ids.json", ids_path))
    else:
        # Derive exact row alignment (vectors.npy[i + 1] <-> sample.npz['ids'][i])
        # so the Colab notebook never guesses vector-to-tag ordering.
        sample_npz = tv / "sample.npz"
        if sample_npz.is_file():
            vecs = np.load(vec_dir / "vectors.npy", mmap_mode="r")
            n_items = int(vecs.shape[0]) - 1  # row 0 is zero padding
            with np.load(sample_npz, allow_pickle=True) as npz:
                tag_ids = [str(x) for x in npz["ids"][:n_items]]
            if len(tag_ids) != n_items:
                raise ValueError(
                    f"sample.npz has {len(tag_ids)} ids, expected {n_items} for vectors.npy {vecs.shape}"
                )
            virtual_entries["tvtropes/20000/l3ae-description-16384-vectors/ids.json"] = (
                json.dumps(tag_ids, ensure_ascii=False) + "\n"
            ).encode("utf-8")

    required_files.sort(key=lambda item: item[0])
    return required_files, virtual_entries


def build_manifest(
    disk_entries: list[tuple[str, Path]],
    virtual_entries: dict[str, bytes],
) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for rel, path in disk_entries:
        files.append({
            "path": rel,
            "bytes": path.stat().st_size,
            "sha256": _sha256_file(path),
        })
    for rel, payload in sorted(virtual_entries.items()):
        files.append({
            "path": rel,
            "bytes": len(payload),
            "sha256": _sha256_bytes(payload),
        })
    files.sort(key=lambda entry: entry["path"])
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "total_bytes": sum(f["bytes"] for f in files),
        "file_count": len(files),
        "files": files,
    }


def pack_bundle(source_dir: Path, out_path: Path, dry_run: bool = False) -> dict[str, Any]:
    disk_entries, virtual_entries = collect_bundle_entries(source_dir)
    manifest = build_manifest(disk_entries, virtual_entries)
    if dry_run:
        return manifest

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    manifest_bytes = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    with tarfile.open(tmp_path, mode="w:gz", compresslevel=6) as tf:
        info = tarfile.TarInfo(name="manifest.json")
        info.size = len(manifest_bytes)
        tf.addfile(info, io.BytesIO(manifest_bytes))

        for rel, path in disk_entries:
            tf.add(path, arcname=rel, recursive=False)

        for rel, payload in sorted(virtual_entries.items()):
            vinfo = tarfile.TarInfo(name=rel)
            vinfo.size = len(payload)
            tf.addfile(vinfo, io.BytesIO(payload))

    tmp_path.replace(out_path)
    return manifest


def upload_command(out_path: Path) -> str:
    return (
        f"gwscli drive create_file --title {out_path.name} "
        f"--contentMimeType application/gzip --disableConversionToGoogleType "
        f"--parentId <DRIVE_BUNDLE_FOLDER_ID> --filePath {out_path}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-dir",
        type=Path,
        default=DEFAULT_SOURCE_DIR,
        help="Path to protocol-fix root containing tvtropes/20000 and idea-panel.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Output .tar.gz path (default: <source-dir>/{DEFAULT_ARCHIVE_NAME}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute and print manifest + byte sizes without writing the archive.",
    )
    args = parser.parse_args(argv)

    source_dir = args.source_dir.expanduser().resolve()
    out_path = (args.out or (source_dir / DEFAULT_ARCHIVE_NAME)).expanduser().resolve()

    manifest = pack_bundle(source_dir, out_path, dry_run=args.dry_run)
    total_mb = manifest["total_bytes"] / (1024 * 1024)

    mode = "DRY RUN" if args.dry_run else "PACKED"
    print(f"[{mode}] Track 2 TV Tropes bundle: {manifest['file_count']} files, "
          f"{manifest['total_bytes']:,} bytes ({total_mb:.2f} MiB raw)")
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
