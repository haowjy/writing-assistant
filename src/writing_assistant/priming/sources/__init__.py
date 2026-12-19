"""One importer per prompt or text source. Each `load(root)` returns its `Receipt` and its
`Item`s; the manifest dedups, groups and assigns them.

Remote files are fetched once into `<root>/sources/` at a pinned revision, with a sidecar
`.fetch.json` (url, time, bytes, sha256) that later builds read, so a rebuild is byte-identical.
"""

from __future__ import annotations

import json
import subprocess
import urllib.request
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from writing_assistant.priming.contract import sha256

Claim = Literal["test", "dev", "train"]
PRIORITY: dict[str, int] = {"test": 0, "dev": 1, "train": 2}  # lower wins a merged group


@dataclass
class Item:
    """An imported row before assignment.

    `claim` orders protected priority when dedup merges items into one group. Items with
    `text` are compared by dedup; a source that fixes its own split (bench tasks, PG-19) sets
    `split` and `subrole` and is not compared.
    """

    source: str
    source_id: str
    upstream: str  # upstream group id (conversation, post, template family, work)
    raw_sha256: str
    norm_sha256: str
    claim: Claim = "train"
    text: str | None = None
    split: str = ""
    subrole: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def row_id(self) -> str:
        return f"{self.source}:{self.source_id}"

    def dump(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)


def importer(module: str) -> str:
    """`<module>@<commit>[+dirty]`: the code that produced an import."""
    repo = Path(__file__).resolve().parent
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=repo, capture_output=True, text=True).stdout
    return f"{module}@{head}{'+dirty' if dirty.strip() else ''}"


def file_sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def local_file(path: Path) -> dict[str, Any]:
    """Receipt entry for a file already on disk: its bytes, hash and modification time."""
    st = path.stat()
    return {"path": str(path), "bytes": st.st_size, "sha256": file_sha256(path),
            "mtime": datetime.fromtimestamp(st.st_mtime, UTC).isoformat(timespec="seconds")}


def fetch_hf(root: Path, repo: str, revision: str, path: str) -> tuple[Path, dict[str, Any]]:
    """A Hugging Face dataset file at a pinned revision, downloaded once under `root/sources`."""
    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
    dest = root / "sources" / "hf" / repo / revision / path
    side = dest.with_name(dest.name + ".fetch.json")
    if not side.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        with urllib.request.urlopen(url) as r, tmp.open("wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        tmp.replace(dest)
        info = {"url": url, "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "bytes": dest.stat().st_size, "sha256": file_sha256(dest)}
        side.write_text(json.dumps(info, sort_keys=True) + "\n")
    info = json.loads(side.read_text())
    if file_sha256(dest) != info["sha256"]:
        raise RuntimeError(f"{dest} no longer matches its fetch record")
    return dest, info


def text_hashes(text: str) -> tuple[str, str]:
    from writing_assistant.priming.contract import norm_sha256

    return sha256(text), norm_sha256(text)


# Fiction vs non-fiction for stratifying and reporting prompts. A keyword rule, versioned:
# NoveltyBench and WP carry no genre label. v1 drops bare `script`, `character(s)` and `plot`
# (which matched coding scripts, string-length limits and data plots in Infinite-Chats) in
# favour of unambiguous fiction phrases.
FICTION_RULE = "fiction-kw-v1"
_FICTION = __import__("re").compile(
    r"\b(stor(y|ies)|poem|poems|poetry|verse|fictional?|fanfic|novel(?:la)?|narrative|tale|fable|scene|"
    r"screenplay|dialogue|chapter|haiku|sonnet|limerick|lyrics|song|monologue|"
    r"role-?play|fairy|myth|legend|once upon|protagonist|villain|hero|heroine|"
    r"plot\s+twists?|plotline|storyline|(?:fictional|original|main)\s+characters?|"
    r"(?:movie|film|tv|episode|play|comedy|drama|stage)\s+script|"
    r"(?:movie|film|story|book|novel|episode)\s+plot)\b")


def is_fiction(norm: str) -> bool:
    return bool(_FICTION.search(norm))
