from __future__ import annotations

from contextlib import contextmanager
import base64
import bz2
import csv
import gzip
import io
import json
import re
import tarfile
from zipfile import ZipFile

from ..contract import normalize, sha256
from .matrix import Work

AO3_TYPES = {"Rating", "ArchiveWarning", "Category", "Freeform"}
AO3_FREEFORMS_FOR_GROUP = 5
GOODREADS_ADMIN = re.compile(
    r"(?:to[- ](?:read|buy)|want[- ]to[- ]read|currently[- ]reading)(?:[- ].*)?|"
    r"(?:already[- ]read|read|reread|re[- ]read|owned|own|not[- ]owned|i[- ]own|own[- ]it|"
    r"my[- ]books|my[- ]library|home[- ]library|have|books?|(?:owned|library)[- ]books?|"
    r"books?[- ]i[- ]own|dnf|did[- ]not[- ]finish|abandoned|unfinished|finished|unread|"
    r"wishlist|wish[- ]list|maybe|tbr|borrowed|library|reviewed|favorites?|favourites?|"
    r"arc|arcs|first[- ]reads|calibre|nook|audible|kindle(?:[- ]books?)?|"
    r"(?:e[- ]?|audio[- ]?)books?|audio|physical|paperbacks?|hardcovers?|default)|"
    r"(?:read|reads|reading|books)(?:[- ]in)?[- ]\d{4}|\d{4}(?:[- ](?:read|reads|reading|books))?|"
    r"[1-5][- ]stars?"
)
TV_MEDIA = frozenset("""
Anime ComicBook ComicStrip Fanfic Film Franchise LightNovel Literature Manga Manhua Manhwa Music Mythology
NewMedia OralTradition Pinball Podcast ProfessionalWrestling Radio Ride Series TabletopGame
Theatre Toys VideoGame VisualNovel WebAnimation Webcomic WebOriginal Website WesternAnimation
""".split())
TV_PATH = "/pmwiki/pmwiki.php/"
TV_ARTICLE = re.compile(r'id="main-article".*?</article>', re.S)
TV_MAIN_LINK = re.compile(r"""href=["']/pmwiki/pmwiki\.php/(Main/[A-Za-z0-9_]+)["']""")
TV_META_TITLE = re.compile(r"(?:.+ Media|.+ of the \d{4}s(?: – Franchises)?)")
TV_CANON = re.compile(r'<link rel="canonical" href="https://tvtropes\.org/pmwiki/pmwiki\.php/([^"]+)"')


@contextmanager
def zip_csv(archive, member):
    with archive.open(member) as f:
        yield csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline=""))


def ao3(path, digest, labels):
    with ZipFile(path) as archive:
        aliases, types, metadata_types = {}, {}, {"Rating", "ArchiveWarning", "Category"}
        with zip_csv(archive, "tags-20210226.csv") as tags:
            for row in tags:
                if row["type"] not in AO3_TYPES or normalize(row["name"]) == "redacted":
                    continue
                tag = row["id"]
                if row["canonical"] == "true":
                    labels[tag] = row["name"]
                    types[tag] = row["type"]
                elif row["merger_id"]:
                    aliases[tag] = row["merger_id"]
        aliases = {tag: canon for tag, canon in aliases.items() if canon in labels}
        aliases.update({tag: tag for tag in labels})
        with zip_csv(archive, "works-20210226.csv") as rows:
            for n, row in enumerate(rows, 1):
                work_id = f"{digest}:{n}"
                tags = {aliases[t] for t in row["tags"].split("+") if t in aliases}
                group = f"ao3:{work_id}"
                freeforms = [tag for tag in tags if types[tag] == "Freeform"]
                if len(freeforms) >= AO3_FREEFORMS_FOR_GROUP:
                    signature = [row[k] for k in ("creation date", "language", "word_count", "restricted")]
                    group = "ao3:signature:" + sha256(json.dumps([signature, sorted(tags)]))
                metadata = {typ: sorted(labels[tag] for tag in tags if types[tag] == typ)
                            for typ in sorted(metadata_types)}
                yield Work(work_id, group, freeforms, metadata=metadata)


def _books(path):
    with gzip.open(path, "rb") as f:
        for line in f:
            yield json.loads(line)


def _book_keys(row):
    isbn = row["isbn13"] or row["isbn"]
    title = normalize(row["title"])
    authors = sorted(a["author_id"] for a in row["authors"] if a["author_id"])
    title_key = sha256(json.dumps([title, authors])) if title and authors else ""
    return isbn, title_key


def goodreads(path):
    # Probe the fallback set first; there is no need to retain the rest of the catalog's keys.
    missing_isbn, missing_title = set(), set()
    for row in _books(path):
        if row["work_id"] in ("", "0"):
            isbn, title = _book_keys(row)
            if isbn:
                missing_isbn.add(isbn)
            if title:
                missing_title.add(title)
    isbns, titles = {}, {}
    for row in _books(path):
        work = row["work_id"]
        if work in ("", "0"):
            continue
        isbn, title = _book_keys(row)
        for key, needed, lookup in [(isbn, missing_isbn, isbns), (title, missing_title, titles)]:
            if key in needed and lookup.setdefault(key, work) != work:
                lookup[key] = ""
    for row in _books(path):
        book = row["book_id"]
        work = row["work_id"]
        if work not in ("", "0"):
            group = f"goodreads:work:{work}"
        else:
            isbn, title = _book_keys(row)
            primary = isbns.get(isbn) or titles.get(title)
            if primary:
                group = f"goodreads:work:{primary}"
            elif isbn and isbn not in isbns:
                group = f"goodreads:isbn:{isbn}"
            elif title and title not in titles:
                group = f"goodreads:title:{title}"
            else:
                group = f"goodreads:edition:{book}"
        tags = {normalize(s["name"]) for s in row["popular_shelves"]}
        yield Work(book, group, [t for t in tags if t and not GOODREADS_ADMIN.fullmatch(t)])


def _tvt_path(name):
    b64 = name.rsplit("/", 1)[-1].split(".", 1)[0]
    return base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).decode().partition(TV_PATH)[2]


def tvtropes(path, vocab_file, labels):
    alias = {}
    with vocab_file.open(newline="", encoding="utf-8") as f:
        for tag in csv.DictReader(f):
            canon = tag["source_id"]
            if tag["type"] == "index" or TV_META_TITLE.fullmatch(tag["term"]):
                continue
            labels[canon] = tag["term"]
            alias.update({a: canon for a in tag["alias_ids"].split(" | ") if a})
            alias[canon] = canon
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".html.bz2"):
                continue
            work = _tvt_path(member.name)
            ns, _, slug = work.partition("/")
            if ns not in TV_MEDIA or not re.fullmatch(r"[A-Za-z0-9_]+", slug):
                yield "not_work_page"
                continue
            with archive.extractfile(member) as f:
                page = bz2.decompress(f.read()).decode("utf-8", errors="replace")
            article = TV_ARTICLE.search(page)
            if not article:
                yield "no_article"
                continue
            match = TV_CANON.search(page)
            canon = match[1] if match else work
            media, _, key = canon.partition("/")
            if media not in TV_MEDIA or not re.fullmatch(r"[A-Za-z0-9_]+", key):
                yield "redirect_outside_work_pages"
                continue
            links = TV_MAIN_LINK.findall(article[0])
            yield Work(work, f"tvtropes:family:{key.casefold()}", [alias[t] for t in links if t in alias])
