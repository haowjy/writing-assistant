import json
from pathlib import Path

from .matrix import file_stamp


def split_shards(root: Path) -> dict[str, list[Path]]:
    """Discover only packable splits. Plain legacy shards have no publication receipt."""
    receipt = root / "receipt.json"
    checkpoints = root / "checkpoints"
    matrix = (root / "input.json").exists() or checkpoints.is_dir()
    baskets = (root / ".concept-baskets").exists() or (root / "descriptions.json").exists()
    stamps = None
    if receipt.exists() or matrix or baskets:
        data = json.loads(receipt.read_text())
        # Matrix receipts identify upstream inputs; basket receipts stamp outputs.
        if not matrix:
            stamps = data["files"]

    result = {}
    for split in ("train", "loop-dev"):
        directory = root / split
        shards = sorted(directory.glob("*.jsonl.gz")) + sorted(directory.glob("*.jsonl"))
        available = set(shards)
        for counts in directory.glob("*.counts.json"):
            name = counts.name.removesuffix(".counts.json")
            shard = directory / (name if name.endswith(".gz") else name + ".gz")
            if shard not in available and directory / name not in available:
                raise FileNotFoundError(f"Missing matrix shard: {shard}")
        if matrix:
            for checkpoint in checkpoints.glob("*.json"):
                shard = directory / f"{checkpoint.stem}.jsonl.gz"
                if not shard.is_file():
                    raise FileNotFoundError(f"Missing matrix shard: {shard}")
        if not shards and (split == "train" or stamps is not None):
            raise FileNotFoundError(f"No shards found in {directory}")
        paths = [*shards, directory / "vocab.json"]
        for path in paths:
            if {"audit-dev", "test"}.intersection(path.resolve().parts):
                raise ValueError(f"Anti-leakage violation: forbidden input {path}")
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
