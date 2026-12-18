from collections import defaultdict
import csv
from datetime import UTC, datetime
import io
import json
import re
from zipfile import ZipFile

from ..contract import CP, Receipt, normalize
from .matrix import Work, file_stamp, importer, log, publish

REGISTRY = CP / "registry"
GAME_ROOT = CP / "tags/games"
IFDB = REGISTRY / "raw/ifdb/ifdb-archive-20261201.zip"
P136 = REGISTRY / "raw/wikidata/game_genre_p136.tsv"
VALUES = re.compile(r"\((?:[^()'\\]+|'(?:[^'\\]|\\.)*')*\)")
ESCAPES = re.compile(r"\\(.)", re.S)


def _work_sets(edges, source):
    works = defaultdict(set)
    for work, group, tag in edges:
        if not work or not tag:
            yield "missing_work_or_tag"
            continue
        works[work, group].add(tag)
    for (work, group), tags in sorted(works.items()):
        yield Work(work, f"{source}:{group}", sorted(tags))


def wikidata(path, labels):
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            game = row["game_qid"].rsplit("/", 1)[-1]
            genre = row["genre_qid"].rsplit("/", 1)[-1]
            if not re.fullmatch(r"Q\d+", game) or not re.fullmatch(r"Q\d+", genre):
                raise ValueError("invalid Wikidata entity id (expected QID)")
            if row.get("genre_label"):
                labels[genre] = row["genre_label"]
            yield game, game, genre


def user_game_rows(path):
    groups = {}
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            work = row["work_id"].strip()
            group = (row.get("group_id") or "").strip() or work
            if groups.setdefault(work, group) != group:
                raise ValueError(f"conflicting groups for {work!r}")
            yield work, group, normalize(row["tag"])


def _mysql_value(field):
    if not field.startswith("'"):
        return field
    return ESCAPES.sub(lambda m: {"n": "\n", "r": "\r", "t": "\t", "0": "\0"}.get(m[1], m[1]), field[1:-1])


def _sql_rows(sql, table):
    columns = []
    fields = re.compile(r"'(?:[^'\\]|\\.)*'|[^,']+")
    for line in sql:
        if line.startswith(f"CREATE TABLE `{table}`"):
            columns = []
            for line in sql:
                if line.startswith(")"):
                    break
                if line.lstrip().startswith("`"):
                    columns.append(line.split("`", 2)[1])
        if line.startswith(f"INSERT INTO `{table}` VALUES "):
            for row in VALUES.finditer(line):
                vals = [_mysql_value(m[0]) for m in fields.finditer(row[0][1:-1])]
                yield dict(zip(columns, vals, strict=True))


def ifdb(path):
    with ZipFile(path) as archive:
        with archive.open("ifdb-archive.sql") as f:
            aliases = {normalize(row["blockedtag"]): normalize(row["preferredtag"])
                       for row in _sql_rows(io.TextIOWrapper(f, encoding="utf-8"), "blockedtagsynonyms")}
        with archive.open("ifdb-archive.sql") as f:
            for row in _sql_rows(io.TextIOWrapper(f, encoding="utf-8"), "gametags"):
                tag = normalize(row["tag"])
                yield row["gameid"], row["gameid"], aliases.get(tag, tag)


def build_games(source):
    GAME_ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("wikidata", "ifdb", "steam", "bgg") if source == "games" else (source,):
        if name == "bgg":
            log(GAME_ROOT, source=name, status="absent")
            continue
        labels = {}
        path = {"wikidata": P136, "ifdb": IFDB}.get(name, CP / "inbox" / name / "work_tags.csv")
        if name in {"wikidata", "ifdb"}:
            parent = REGISTRY / "receipts" / {"wikidata": "wikidata-games.json", "ifdb": "ifdb.json"}[name]
            if not path.is_file() or not parent.is_file():
                log(GAME_ROOT, source=name, status="awaiting_registry")
                continue
        elif not path.is_file():
            log(GAME_ROOT, source=name, status="absent")
            continue
        else:
            parent = path.with_name("receipt.json")
        stamp = file_stamp(path)
        now = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        upstream = json.loads(parent.read_text()) if parent.exists() else {}
        if name == "wikidata":
            url, licence, author = "https://query.wikidata.org/", "CC0", "Wikidata contributors"
            vocab = REGISTRY / "raw/wikidata/vocab_genre.tsv"
            if vocab.exists():
                with vocab.open(newline="", encoding="utf-8") as f:
                    labels.update({row["qid"]: row["label"] for row in csv.DictReader(f, delimiter="\t")})
            edges = wikidata(path, labels)
        elif name == "ifdb":
            url, licence, author = ("https://ifarchive.org/if-archive/info/ifdb/ifdb-archive-20261201.zip",
                                    "CC BY 3.0 US (user-contributed tags)", "IFDB contributors")
            edges = ifdb(path)
        else:
            url, licence, author = f"local-inbox:{name}", "Not recorded; supplied local file", name
            edges = user_game_rows(path)
        files = {path.name: stamp}
        if name == "wikidata" and vocab.exists():
            files[vocab.name] = file_stamp(vocab)
        if parent.exists():
            files[f"{name}:upstream-receipt"] = file_stamp(parent)
            expected = upstream.get("files", {}).get(path.name)
            if expected and expected["sha256"] != stamp["sha256"]:
                raise ValueError(f"receipt checksum mismatch: {path}")
        receipt = Receipt(source=name, url=upstream.get("url", url), revision=upstream.get("revision", now),
                          fetched_at=upstream.get("fetched_at", now), files=files,
                          licence=upstream.get("licence", licence), attribution=upstream.get("attribution", author),
                          importer=importer(), private=True,
                          purpose={"local": True, "eval": True,
                                   "train": name in {"wikidata", "ifdb"} or upstream.get("purpose", {}).get("train", False),
                                   "release": False},
                          notes="Local game work×tag facts; no descriptions or user IDs retained.")
        publish(GAME_ROOT / name, receipt, _work_sets(edges, name), labels)
