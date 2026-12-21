"""NoveltyBench prompts (prompt parquets only): 100 curated -> test, 1,000 WildChat -> dev."""

from __future__ import annotations

from pathlib import Path

from writing_assistant.priming.contract import Receipt, normalize
from writing_assistant.priming.sources import Item, fetch_hf, importer, is_fiction, text_hashes

REPO = "yimingzhang/novelty-bench"
REVISION = "8d78adfc3896716724c6d8a8ad202bc77b8e3dff"
FILES = {"curated": "data/curated-00000-of-00001.parquet", "wildchat": "data/wildchat-00000-of-00001.parquet"}


def load(root: Path) -> tuple[Receipt, list[Item]]:
    import pyarrow.parquet as pq

    items, files, counts = [], {}, {}
    for part, name in FILES.items():
        path, info = fetch_hf(root, REPO, REVISION, name)
        files[name] = {"bytes": info["bytes"], "sha256": info["sha256"], "fetched_at": info["fetched_at"]}
        rows = pq.read_table(path).to_pylist()
        counts[f"input:{part}"] = len(rows)
        for r in rows:
            raw, norm = text_hashes(r["prompt"])
            # WildChat ids are the conversation hash Infinite-Chats also uses: one upstream group.
            upstream = f"wildchat:{r['id'].removeprefix('WildChat-')}" if part == "wildchat" else f"nb-curated:{r['id']}"
            items.append(Item(
                source="noveltybench", source_id=r["id"], upstream=upstream, raw_sha256=raw, norm_sha256=norm,
                claim="test" if part == "curated" else "dev", text=r["prompt"],
                meta={"part": part, "fiction": is_fiction(normalize(r["prompt"]))},
            ))
    counts["accepted"] = len(items)
    return Receipt(
        source="noveltybench", url=f"https://huggingface.co/datasets/{REPO}", revision=REVISION,
        fetched_at=max(f["fetched_at"] for f in files.values()), files=files,
        licence="no licence on the card; WildChat prompts ODC-By 1.0 (verify the pinned notice before release)",
        attribution="NoveltyBench (Zhang et al. 2025); WildChat (Zhao et al. 2024)",
        importer=importer(__name__), counts=counts, purpose={"eval": True, "train": False, "release": False, "local": False},
        notes="prompt parquets only; no model responses",
    ), items

