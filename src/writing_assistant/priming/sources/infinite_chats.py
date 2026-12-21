"""Infinite-Chats scored (Creative Priming's training prompts): the first user turn of each
well-formed conversation with filter_score >= 6. Prompt and IDs only, no judge reasoning."""

from __future__ import annotations

from pathlib import Path

from writing_assistant.priming.contract import Receipt, normalize
from writing_assistant.priming.sources import Item, fetch_hf, importer, is_fiction, text_hashes

REPO = "LilaSciences/infinite-chats-scored"
REVISION = "f6cc594391a4b6bfc55f20596680d56f33c8ad88"
FILE = "data/train-00000-of-00001.parquet"


def load(root: Path) -> tuple[Receipt, list[Item]]:
    import pyarrow.parquet as pq

    path, info = fetch_hf(root, REPO, REVISION, FILE)
    table = pq.read_table(path, columns=["conversation_id", "messages", "is_well_formed", "filter_score", "categories"])
    counts = {"input": table.num_rows}
    items = []
    for r in table.to_pylist():
        if not (r["is_well_formed"] and r["filter_score"] >= 6):
            counts["skipped:filter"] = counts.get("skipped:filter", 0) + 1
            continue
        text = r["messages"][0]["content"]
        if not text.strip():
            counts["skipped:empty"] = counts.get("skipped:empty", 0) + 1
            continue
        raw, norm = text_hashes(text)
        items.append(Item(
            source="infinite-chats", source_id=r["conversation_id"],
            upstream=f"wildchat:{r['conversation_id']}", raw_sha256=raw, norm_sha256=norm,
            claim="train", text=text,
            meta={"filter_score": r["filter_score"], "turns": len(r["messages"]) // 2,
                  "categories": sorted({c["category"] for c in r["categories"] or []}),
                  "fiction": is_fiction(normalize(text))},
        ))
    counts["accepted"] = len(items)
    return Receipt(
        source="infinite-chats", url=info["url"], revision=REVISION, fetched_at=info["fetched_at"],
        files={FILE: {"bytes": info["bytes"], "sha256": info["sha256"]}},
        licence="annotations CC BY 4.0; prompts from WildChat (ODC-By 1.0 per card; earlier WildChat revisions used AI2 ImpACT)",
        attribution="LilaSciences, Creative Priming (arXiv 2611.11740); WildChat (Zhao et al. 2024)",
        importer=importer(__name__), counts=counts,
        notes="first user turn of each conversation; is_well_formed && filter_score >= 6",
    ), items
