"""Read bounded trope introductions from the pinned local TV Tropes archive."""
from argparse import ArgumentParser
import bz2
from html.parser import HTMLParser
from pathlib import Path
import re
import tarfile

import numpy as np

from ..contract import DATA
from .fiction import TV_ARTICLE, TV_MEDIA, _tvt_path
from .matrix import file_stamp, log, write_json
from .review_examples import read

WORDS = 40
SKIP_CLASSES = ("quote", "caption", "spoiler", "indent")


class Intro(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.ignore = []
        self.text = []
        self.paragraph = None
        self.stopped = False

    def handle_starttag(self, tag, attrs):
        if self.stopped:
            return
        if self.ignore:
            if tag == self.ignore[-1]:
                self.ignore.append(tag)
            return
        attributes = dict(attrs)
        css = attributes.get("class") or ""
        href = attributes.get("href") or ""
        media_link = href.partition("pmwiki.php/")[2].partition("/")[0] in TV_MEDIA
        if tag in ("script", "style", "blockquote") or (tag == "a" and media_link) or (
            tag in ("div", "span") and any(k in css.casefold() for k in SKIP_CLASSES)
        ):
            self.ignore.append(tag)
        elif tag in ("h2", "h3", "hr", "ul", "ol") and self.text:
            self.stopped = True
        elif tag == "p":
            self.paragraph = []

    def handle_endtag(self, tag):
        if self.ignore:
            if tag == self.ignore[-1]:
                self.ignore.pop()
            return
        if self.stopped:
            return
        if tag == "p" and self.paragraph is not None:
            paragraph = re.sub(r"\s+", " ", "".join(self.paragraph)).strip()
            self.paragraph = None
            if re.match(r"^examples(?: of| include|:)", paragraph, re.I):
                self.stopped = True
            if not self.stopped and len(paragraph.split()) >= 8:
                self.text.extend(paragraph.split())
                if len(self.text) >= WORDS:
                    self.stopped = True

    def handle_data(self, data):
        if self.paragraph is not None and not self.ignore and not self.stopped:
            self.paragraph.append(data)


def extract(archive, expected, tags, out):
    if file_stamp(archive) != expected:
        raise ValueError("TV Tropes archive does not match the matrix receipt")
    descriptions = {}
    visited = set()
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".html.bz2"):
                continue
            tag = _tvt_path(member.name)
            if tag not in tags or tag in visited:
                continue
            visited.add(tag)
            with tar.extractfile(member) as f:
                html = bz2.decompress(f.read()).decode("utf8", "replace")
            article = TV_ARTICLE.search(html)
            if article is not None:
                parser = Intro()
                parser.feed(article.group())
                if parser.text:
                    descriptions[tag] = " ".join(parser.text[:WORDS])
            if len(visited) % 512 == 0:
                log(out.parent, pages=len(visited), descriptions=len(descriptions), requested=len(tags))
            if visited == tags:
                break
    if not descriptions:
        raise ValueError("no trope introductions found")
    stats = {"requested": len(tags), "pages_found": len(visited), "introductions": len(descriptions),
             "name_only": len(tags) - len(descriptions),
             "median_description_words": float(np.median([len(t.split()) for t in descriptions.values()]))}
    write_json(out, {"archive": expected, "max_words": WORDS, "counts": stats, "descriptions": descriptions,
                     "method": "lead paragraphs before examples; skip captions, quotes, and media links"})
    log(out.parent, **stats)


def main():
    p = ArgumentParser()
    p.add_argument("--fit-sample", type=Path, required=True)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--items", type=int, default=4096)
    p.add_argument("--archive", type=Path, default=DATA / "archive-dl/tvtropes/tvtropes.tar.gz")
    a = p.parse_args()
    with np.load(a.fit_sample) as fs:
        tags = set(fs["ids"][:a.items].tolist())
    receipt = read(a.receipt)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    extract(a.archive, receipt["files"][a.archive.name], tags, a.out)


if __name__ == "__main__":
    main()
