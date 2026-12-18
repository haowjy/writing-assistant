"""r/WritingPrompts premises (titles minus their flag; no stories, no usernames).

Kept: live posts (not removed or deleted) with a non-empty premise, carrying a prompt tag or
flair and no tag that marks a non-prompt or a prompt that needs media to read.
"""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

from writing_assistant.episode.store import DATA
from writing_assistant.priming.contract import Receipt, normalize
from writing_assistant.priming.sources import Item, importer, is_fiction, local_file, text_hashes

FILE = DATA / "taxonomy" / "writingprompts" / "writingprompts_premises.jsonl.gz"
PROMPT_TAGS = {"WP", "EU", "SP", "CW", "TT", "RF", "FF", "HP"}
PROMPT_FLAIRS = {"Writing Prompt", "Established Universe", "Simple Prompt", "Constrained Writing",
                 "Theme Thursday", "Reality Fiction", "Flash Fiction", "Historical Prompt", "Wholesome Writing Prompt"}
# Off topic, meta, critique, prompt requests, stories inspired by prompts, image/media/music
# prompts (the premise alone is not the task), NSFW.
EXCLUDE_TAGS = {"OT", "META", "CC", "PM", "PI", "IP", "MP", "NSFW", "WR", "CS", "WIP", "WT"}


def eligible(r: dict) -> str:
    """'' if the post is a usable premise, else the reason it is not."""
    if r["post_status"]:
        return r["post_status"]
    if not normalize(r["premise"]):
        return "empty"
    tags = set(r["title_tags"])
    if tags & EXCLUDE_TAGS:
        return "non-prompt-tag"
    if not (tags & PROMPT_TAGS or (r["flair"] or "").strip() in PROMPT_FLAIRS):
        return "no-prompt-tag"
    return ""


def load(root: Path, path: Path = FILE) -> tuple[Receipt, list[Item]]:
    counts: dict[str, int] = {"input": 0}
    items = []
    with gzip.open(path, "rt") as f:
        for line in f:
            r = json.loads(line)
            counts["input"] += 1
            if why := eligible(r):
                counts[f"skipped:{why}"] = counts.get(f"skipped:{why}", 0) + 1
                continue
            raw, norm = text_hashes(r["premise"])
            tags = [t for t in r["title_tags"] if t in PROMPT_TAGS]
            items.append(Item(
                source="writingprompts", source_id=r["post_id"], upstream=f"wp:{r['post_id']}",
                raw_sha256=raw, norm_sha256=norm, claim="train", text=r["premise"],
                meta={"tag": tags[0] if tags else (r["flair"] or "").strip(), "year": r["created"][:4],
                      "permalink": r["permalink"], "fiction": is_fiction(normalize(r["premise"]))},
            ))
    counts["accepted"] = len(items)
    f = local_file(path)
    return Receipt(
        source="writingprompts", url="https://huggingface.co/datasets/sileod/reddit-WritingPrompts (submissions)",
        revision="parquet fetched 2026-11-26; premises extracted by taxonomy/scripts/writingprompts.py",
        fetched_at=f["mtime"], files={path.name: {"bytes": f["bytes"], "sha256": f["sha256"]}},
        licence="no dataset licence; Reddit User Agreement and Public Content Policy apply (Pushshift-derived)",
        attribution="r/WritingPrompts posters via sileod/reddit-WritingPrompts",
        importer=importer(__name__), counts=counts,
        notes="premises only; removed/deleted, empty, non-prompt and media prompts out",
    ), items
