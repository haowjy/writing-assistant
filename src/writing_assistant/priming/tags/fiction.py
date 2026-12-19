from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import contextmanager
import base64
import bz2
import csv
import gzip
import io
import json
import re
import tarfile
from sys import intern
from zipfile import ZipFile

from ..contract import TAG_EDGES, normalize, sha256, split_by_edges
from ..dedup import Components
from .matrix import Work, log, write_json

AO3_TYPES = {"Rating", "ArchiveWarning", "Category", "Freeform"}
AO3_FREEFORMS_FOR_GROUP = 5
GOODREADS_MIN_WORKS = 75
GOODREADS_ANON_AUTHORS = frozenset({"5158478", "5481957"})  # Anonymous / Unknown placeholder author_ids
GOODREADS_ANTHOLOGY_AUTHORS = 2  # multi-author series stay grouped without chaining unrelated authors
GOODREADS_SERIES = re.compile(r"\(([^()]+),\s*#[^()]+\)\s*$")
TV_CREATOR_MAX_WORKS = 30
TV_SLUG_STRIP = re.compile(
    r"(?:(?:19|20)\d{2}|(?:Part|Vol|Volume|Season|Series|Episode|Book|Chapter|Act|Movie)?\d+|"
    r"(?:II|III|IV|VI|VII|VIII|IX|XI|XII))$"
)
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
                    group = "ao3:signature:" + sha256(json.dumps(sorted(freeforms)))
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


def _primary_author(row) -> str:
    auths = row.get("authors") or []
    pa = next((a["author_id"] for a in auths if a.get("author_id") and not a.get("role")), "")
    if not pa and auths:
        pa = auths[0].get("author_id") or ""
    return "" if pa in GOODREADS_ANON_AUTHORS else pa


def _title_series(title: str) -> str:
    m = GOODREADS_SERIES.search(title or "")
    return normalize(m.group(1)) if m else ""


def goodreads(path):
    # Pass 1: resolve fallback work keys, canonical primary author per work, and title series.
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

    def work_key(row) -> str:
        work = row["work_id"]
        if work not in ("", "0"):
            return f"w:{work}"
        isbn, title = _book_keys(row)
        primary = isbns.get(isbn) or titles.get(title)
        if primary:
            return f"w:{primary}"
        if isbn and isbn not in isbns:
            return f"isbn:{isbn}"
        if title and title not in titles:
            return f"title:{title}"
        return f"ed:{row['book_id']}"

    work_author_votes: dict[str, Counter] = defaultdict(Counter)
    work_series: dict[str, set[str]] = defaultdict(set)
    all_works: set[str] = set()
    for row in _books(path):
        wk = work_key(row)
        all_works.add(wk)
        if pa := _primary_author(row):
            work_author_votes[wk][pa] += 1
        if ser := _title_series(row.get("title", "")):
            work_series[wk].add(ser)

    canonical_author = {
        wk: sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        for wk, votes in work_author_votes.items()
    }
    del work_author_votes
    series_authors: dict[str, set[str]] = defaultdict(set)
    for wk, sers in work_series.items():
        if auth := canonical_author.get(wk):
            for s in sers:
                series_authors[s].add(auth)
    anthologies = {s for s, auths in series_authors.items() if len(auths) >= GOODREADS_ANTHOLOGY_AUTHORS}
    del series_authors

    cc = Components()
    for wk in all_works:
        cc.find(wk)
        sers = work_series.get(wk, ())
        for s in sers:
            cc.union(wk, f"s:{s}")
        if (auth := canonical_author.get(wk)) and not any(s in anthologies for s in sers):
            cc.union(wk, f"a:{auth}")
    group_of = {wk: f"goodreads:group:{cc.find(wk)}" for wk in all_works}
    del cc, all_works, canonical_author, work_series, anthologies

    for row in _books(path):
        book = row["book_id"]
        group = group_of[work_key(row)]
        tags = {normalize(s["name"]) for s in row["popular_shelves"]}
        yield Work(book, group, [t for t in tags if t and not GOODREADS_ADMIN.fullmatch(t)])


def scoped_goodreads(path, out, train_group_support):
    staged = out / "checkpoints/goodreads-candidates.jsonl.gz"
    scope = out / "shelf-scope.json"
    if not staged.exists():
        tmp = staged.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as f:
            for work in goodreads(path):
                record = [work.id, work.group, work.tags] if work.tags else "no_tags"
                f.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        tmp.replace(staged)

    if not scope.exists():
        train_groups = defaultdict(set)
        with gzip.open(staged, "rt", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if not isinstance(row, str):
                    _, group, tags = row
                    if split_by_edges(group, TAG_EDGES) == "train":
                        train_groups[group].update(intern(tag) for tag in tags)
        support = Counter(tag for tags in train_groups.values() for tag in tags)
        eligible = {tag: n for tag, n in sorted(support.items()) if n >= GOODREADS_MIN_WORKS}
        write_json(scope, {"minimum_train_work_groups": GOODREADS_MIN_WORKS,
                           "train_shelves_before_scope": len(support),
                           "train_shelves_after_scope": len(eligible), "eligible": eligible})
        del train_groups, support
    train_group_support.update(json.loads(scope.read_text())["eligible"])

    with gzip.open(staged, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if isinstance(row, str):
                yield row
                continue
            work, group, tags = row
            keep = [tag for tag in tags if tag in train_group_support]
            yield Work(work, group, keep) if keep else "below_train_support"


def _tvt_path(name):
    b64 = name.rsplit("/", 1)[-1].split(".", 1)[0]
    return base64.urlsafe_b64decode(b64 + "=" * (-len(b64) % 4)).decode().partition(TV_PATH)[2]


def _section_indexes(page) -> tuple[list[str], list[str]]:
    # Only the middle (Index) column is a declared membership. Other Franchise/Creator
    # links in the article or the Previous/Next columns are often just references.
    section = page.find('class="section-links"')
    if section < 0:
        return [], []
    start = page.find('class="links"', section)
    if start < 0:
        return [], []
    franchises, creators = [], []
    for row in page[start:page.find("</div>", start)].split("<ul>")[1:]:
        cells = row.split("<li>")[1:]
        if len(cells) != 3:
            continue
        href = re.search(r'href="/pmwiki/pmwiki\.php/(Franchise|Creator)/([A-Za-z0-9_]+)"', cells[1])
        if href:
            (franchises if href[1] == "Franchise" else creators).append(href[2].casefold())
    return franchises, creators


def _slug_root(slug: str) -> str:
    r = slug
    while True:
        nr = TV_SLUG_STRIP.sub("", r)
        if nr == r or len(nr) < 4:
            break
        r = nr
    return r.casefold()


def _tv_records(path, alias):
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
            franchises, creators = _section_indexes(page)
            yield work, key.casefold(), _slug_root(key), franchises, creators, sorted({alias[t] for t in links if t in alias})


def tvtropes(path, vocab_file, labels, out):
    alias = {}
    with vocab_file.open(newline="", encoding="utf-8") as f:
        for tag in csv.DictReader(f):
            canon = tag["source_id"]
            if tag["type"] == "index" or TV_META_TITLE.fullmatch(tag["term"]):
                continue
            labels[canon] = tag["term"]
            alias.update({a: canon for a in tag["alias_ids"].split(" | ") if a})
            alias[canon] = canon

    staged = out / "checkpoints/trope-rows.jsonl.gz"
    if not staged.exists():
        tmp = staged.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as f:
            for row in _tv_records(path, alias):
                f.write(json.dumps(row, separators=(",", ":")) + "\n")
        tmp.replace(staged)

    parents = {}

    def root(key):
        while key in parents:
            child = key
            key = parents[key]
            if key in parents:
                parents[child] = parents[key]
        return key

    def union(x, y):
        a, b = sorted((root(x), root(y)))
        if a != b:
            parents[b] = a

    works = Counter()
    memberships = defaultdict(set)
    slug_roots: dict[str, set[str]] = defaultdict(set)
    work_creators: dict[str, set[str]] = defaultdict(set)
    with gzip.open(staged, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not isinstance(row, str):
                _, key, sroot, families, creators, tags = row
                works[key] += bool(tags)
                memberships[key].update(family for family in families if family != key)
                slug_roots[sroot].add(key)
                work_creators[key].update(creators)
    bridges = {key for key, families in memberships.items() if len(families) > 1}
    for key, families in memberships.items():
        if key not in bridges and families:
            family, = families
            union(key, family)
    # Sequel/remake slug-root clustering (non-bridges only; skip if it would merge two franchises).
    for sroot, keys in slug_roots.items():
        clean = [k for k in sorted(keys) if k not in bridges]
        if len(clean) < 2:
            continue
        fams = {f for k in clean for f in memberships[k]}
        if len(fams) <= 1:
            for k in clean[1:]:
                union(clean[0], k)
    # Creator indexes: only single-creator works (avoids transitive co-creator chaining across
    # studios/actors/composers) and individual creators (<= TV_CREATOR_MAX_WORKS) that don't
    # bridge distinct franchises.
    creator_works: dict[str, set[str]] = defaultdict(set)
    for key, creators in work_creators.items():
        if key not in bridges and len(creators) == 1:
            creator_works[next(iter(creators))].add(key)
    for creator, keys in sorted(creator_works.items()):
        clean = sorted(keys)
        if 2 <= len(clean) <= TV_CREATOR_MAX_WORKS:
            fams = {f for k in clean for f in memberships[k]}
            if len(fams) <= 1:
                for k in clean[1:]:
                    union(clean[0], k)

    groups = Counter()
    for key, count in works.items():
        if count and key not in bridges:
            groups[root(key)] += count
    total = groups.total()
    largest = [{"group": f"tvtropes:family:{g}", "works": n, "share": n / total}
               for g, n in groups.most_common(10)]
    write_json(out / "family-sizes.json", {"works": total, "groups": len(groups), "largest": largest,
                                         "tagged_crossover_pages": sum(works[key] for key in bridges)})
    if largest and largest[0]["share"] > 0.01:
        raise ValueError(f"TV Tropes family exceeds 1% of tagged works: {largest[0]}")
    log(out, status="families", groups=len(groups), works=total, largest=largest[0] if largest else None)

    with gzip.open(staged, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if isinstance(row, str):
                yield row
            else:
                work, key, _, _, _, tags = row
                if key in bridges:
                    yield "crossover_bridge"
                else:
                    yield Work(work, f"tvtropes:family:{root(key)}", tags)
