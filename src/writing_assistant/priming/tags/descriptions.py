"""Streaming full-vocabulary tag description extractor and registry gloss joiner.

Extracts bounded lead paragraphs for any target tag vocabulary from the pinned
TV Tropes HTML archive (never capped to ``sample.npz``), and joins glosses from
``registry/terms.jsonl`` for non-TV Tropes concept sources.
"""

from __future__ import annotations

import bz2
from collections.abc import Callable, Iterable
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import statistics
import tarfile
from typing import Any

from .fiction import TV_ARTICLE, TV_MEDIA, _tvt_path

DEFAULT_MAX_WORDS = 40
MIN_PARAGRAPH_WORDS = 8
SKIP_CLASSES = ("quote", "caption", "spoiler", "indent")
_EXAMPLES_RE = re.compile(r"^examples(?: of| include|:)", re.IGNORECASE)
_WS_RE = re.compile(r"\s+")


class LeadParagraphParser(HTMLParser):
    """Extract clean lead-paragraph words from a TV Tropes article fragment."""

    def __init__(self, max_words: int = DEFAULT_MAX_WORDS, min_paragraph_words: int = MIN_PARAGRAPH_WORDS):
        super().__init__(convert_charrefs=True)
        self.max_words = max_words
        self.min_paragraph_words = min_paragraph_words
        self._ignore: list[str] = []
        self._paragraph: list[str] | None = None
        self.words: list[str] = []
        self.stopped = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.stopped:
            return
        if self._ignore:
            if tag == self._ignore[-1]:
                self._ignore.append(tag)
            return
        attributes = dict(attrs)
        css = (attributes.get("class") or "").casefold()
        href = attributes.get("href") or ""
        media_link = href.partition("pmwiki.php/")[2].partition("/")[0] in TV_MEDIA
        if (
            tag in ("script", "style", "blockquote")
            or (tag == "a" and media_link)
            or (tag in ("div", "span") and any(k in css for k in SKIP_CLASSES))
        ):
            self._ignore.append(tag)
        elif tag in ("h2", "h3", "hr", "ul", "ol") and self.words:
            self.stopped = True
        elif tag == "p":
            self._paragraph = []

    def handle_endtag(self, tag: str) -> None:
        if self._ignore:
            if tag == self._ignore[-1]:
                self._ignore.pop()
            return
        if self.stopped:
            return
        if tag == "p" and self._paragraph is not None:
            paragraph = _WS_RE.sub(" ", "".join(self._paragraph)).strip()
            self._paragraph = None
            if _EXAMPLES_RE.match(paragraph):
                self.stopped = True
                return
            parts = paragraph.split()
            if len(parts) >= self.min_paragraph_words:
                self.words.extend(parts)
                if len(self.words) >= self.max_words:
                    self.stopped = True

    def handle_data(self, data: str) -> None:
        if self._paragraph is not None and not self._ignore and not self.stopped:
            self._paragraph.append(data)


def truncate_words(text: str, max_words: int = DEFAULT_MAX_WORDS) -> str:
    """Normalize whitespace and bound text to ``max_words`` words."""
    words = _WS_RE.sub(" ", text).strip().split()
    if not words:
        return ""
    return " ".join(words[:max_words])


def extract_lead_paragraph(
    html: str,
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    min_paragraph_words: int = MIN_PARAGRAPH_WORDS,
) -> str | None:
    """Extract the bounded lead paragraph from a TV Tropes HTML page."""
    article = TV_ARTICLE.search(html)
    if article is None:
        return None
    parser = LeadParagraphParser(max_words=max_words, min_paragraph_words=min_paragraph_words)
    parser.feed(article.group())
    if not parser.words:
        return None
    return " ".join(parser.words[:max_words])


def load_vocab_tags(vocab_path: Path) -> set[str]:
    """Load all tag IDs from a split ``vocab.json`` file."""
    data = json.loads(vocab_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in vocab file: {vocab_path}")
    return set(data.keys())


def extract_tvtropes_descriptions(
    archive_path: Path,
    target_tags: Iterable[str],
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    min_paragraph_words: int = MIN_PARAGRAPH_WORDS,
    progress_every: int = 1000,
    progress_cb: Callable[[int, int, int], None] | None = None,
) -> dict[str, Any]:
    """Stream ``tvtropes.tar.gz`` and extract lead paragraphs for ``target_tags``."""
    tags = set(target_tags)
    if not tags:
        raise ValueError("target_tags must be non-empty")

    descriptions: dict[str, str] = {}
    visited: set[str] = set()

    with tarfile.open(archive_path, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".html.bz2"):
                continue
            tag = _tvt_path(member.name)
            if tag not in tags or tag in visited:
                continue
            visited.add(tag)
            extracted = tar.extractfile(member)
            if extracted is None:
                continue
            with extracted as f:
                html = bz2.decompress(f.read()).decode("utf-8", errors="replace")
            lead = extract_lead_paragraph(
                html,
                max_words=max_words,
                min_paragraph_words=min_paragraph_words,
            )
            if lead:
                descriptions[tag] = lead
            if progress_cb is not None and progress_every > 0 and len(visited) % progress_every == 0:
                progress_cb(len(visited), len(descriptions), len(tags))
            if len(visited) == len(tags):
                break

    sorted_descriptions = dict(sorted(descriptions.items()))
    word_counts = [len(t.split()) for t in sorted_descriptions.values()]
    stats = {
        "requested": len(tags),
        "pages_found": len(visited),
        "descriptions": len(sorted_descriptions),
        "name_only": len(tags) - len(sorted_descriptions),
        "coverage": round(len(sorted_descriptions) / len(tags), 6),
        "median_description_words": float(statistics.median(word_counts)) if word_counts else 0.0,
    }
    return {
        "max_words": max_words,
        "counts": stats,
        "descriptions": sorted_descriptions,
    }


def join_registry_glosses(
    terms_jsonl: Path,
    target_tags: Iterable[str] | None = None,
    *,
    sources: Iterable[str] | None = None,
    max_words: int = DEFAULT_MAX_WORDS,
    include_path_fallback: bool = True,
) -> dict[str, Any]:
    """Stream ``registry/terms.jsonl`` and extract bounded glosses for non-TV sources."""
    target_set = set(target_tags) if target_tags is not None else None
    source_set = set(sources) if sources is not None else None

    descriptions: dict[str, str] = {}
    scanned = 0
    matched = 0
    from_gloss = 0
    from_path = 0

    with terms_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            scanned += 1
            row = json.loads(line)
            source = str(row.get("source") or "")
            if source_set is not None and source not in source_set:
                continue
            term_id = str(row.get("term_id") or "")
            if not term_id:
                continue
            if target_set is not None and term_id not in target_set:
                continue
            matched += 1
            gloss = truncate_words(str(row.get("gloss") or ""), max_words=max_words)
            if gloss:
                descriptions[term_id] = gloss
                from_gloss += 1
            elif include_path_fallback:
                path_parts = [str(p).strip() for p in (row.get("path") or []) if str(p).strip()]
                if len(path_parts) > 1:
                    fallback = truncate_words(" > ".join(path_parts), max_words=max_words)
                    if fallback:
                        descriptions[term_id] = fallback
                        from_path += 1

    sorted_descriptions = dict(sorted(descriptions.items()))
    word_counts = [len(t.split()) for t in sorted_descriptions.values()]
    requested = len(target_set) if target_set is not None else matched
    stats = {
        "scanned": scanned,
        "requested": requested,
        "matched": matched,
        "descriptions": len(sorted_descriptions),
        "from_gloss": from_gloss,
        "from_path_fallback": from_path,
        "coverage": round(len(sorted_descriptions) / requested, 6) if requested else 0.0,
        "median_description_words": float(statistics.median(word_counts)) if word_counts else 0.0,
    }
    return {
        "max_words": max_words,
        "counts": stats,
        "descriptions": sorted_descriptions,
    }


def write_descriptions_json(out_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write deterministic, sorted-key descriptions JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    text = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, out_path)
