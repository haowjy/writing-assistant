import json
from pathlib import Path

from ..contract import Receipt
from .concept_baskets import SCHEMA_VERSION as BASKET_SCHEMA
from .matrix import file_stamp

ALLOWED_SPLITS = ("train", "loop-dev")


def check_input(path: Path, *, split_vocab: bool = False) -> None:
    resolved = path.resolve()
    if {"audit-dev", "test"}.intersection(resolved.parts) or (
        resolved.name == "vocab.json" and not (split_vocab and resolved.parent.name in ALLOWED_SPLITS)
    ):
        raise ValueError(f"Anti-leakage violation: forbidden input {resolved}")


def split_shards(root: Path, *, descriptions: set[Path] | None = None) -> dict[str, list[Path]]:
    """Discover only packable splits. Plain legacy shards have no publication receipt."""
    receipt = root / "receipt.json"
    checkpoints = root / "checkpoints"
    description = root / "descriptions.json"
    marker = root / ".concept-baskets"
    stamps = None
    matrix_shards = None
    if any(path.exists() for path in (receipt, marker, description, root / "input.json", checkpoints)):
        check_input(receipt)
        data = json.loads(receipt.read_text())
        if data.get("schema_version") == BASKET_SCHEMA:
            stamps = data["files"]
            if descriptions and description.resolve() in descriptions:
                check_input(description)
                if file_stamp(description) != stamps.get(description.name):
                    raise ValueError(f"Receipt mismatch for {description}")
        else:
            # Matrix receipts stamp upstream inputs. Each checkpoint publishes one shard per split.
            Receipt.model_validate(data)
            if marker.exists():
                raise ValueError(f"Expected basket receipt: {receipt}")
            matrix_shards = {f"{path.stem}.jsonl.gz" for path in checkpoints.glob("*.json")}

    result = {}
    for split in ALLOWED_SPLITS:
        directory = root / split
        shards = sorted(directory.glob("*.jsonl.gz")) + sorted(directory.glob("*.jsonl"))
        available = set(shards)
        for counts in directory.glob("*.counts.json"):
            name = counts.name.removesuffix(".counts.json")
            shard = directory / (name if name.endswith(".gz") else name + ".gz")
            if shard not in available and directory / name not in available:
                raise FileNotFoundError(f"Missing matrix shard: {shard}")
        vocab = directory / "vocab.json"
        if matrix_shards is not None:
            expected = {directory / name for name in matrix_shards}
            if missing := expected - available:
                raise FileNotFoundError(f"Missing matrix shard: {min(missing)}")
            if extra := available - expected:
                raise ValueError(f"Unexpected matrix shard: {min(extra)}")
            if not vocab.is_file():
                raise FileNotFoundError(f"Missing matrix vocab: {vocab}")
        if not shards and (split == "train" or stamps is not None):
            raise FileNotFoundError(f"No shards found in {directory}")
        paths = [*shards, vocab]
        for path in paths:
            check_input(path, split_vocab=path == vocab)
        if stamps is not None:
            expected = {name for name in stamps if name.startswith(split + "/")}
            actual = {str(path.relative_to(root)) for path in paths}
            if actual != expected:
                raise ValueError(f"Shard inventory differs from {receipt}: {sorted(actual ^ expected)}")
            for path in paths:
                if file_stamp(path) != stamps[str(path.relative_to(root))]:
                    raise ValueError(f"Receipt mismatch for {path}")
        result[split] = shards
    return result
