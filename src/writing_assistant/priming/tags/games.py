from collections import defaultdict
import csv
import fcntl
import os
from datetime import UTC, datetime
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


def _steam_apps(path, labels):
    seen = set()
    with path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            if row["type"] != "game":
                yield "not_game"
                continue
            if not row["tags"]:
                yield "no_tags"
                continue
            work = str(row["appid"])
            if work in seen:
                yield "duplicate_app"
                continue
            seen.add(work)
            votes = {}
            for tag in row["tags"]:
                tag_id = str(tag["tagid"])
                labels[tag_id] = tag["name"]
                votes[tag_id] = int(tag["count"])
            yield Work(work, f"steam:{work}", list(votes), votes)


def build_steam():
    inbox = CP / "inbox/steam"
    source = inbox / "apps.jsonl"
    receipt_path = inbox / "receipt.json"
    out = GAME_ROOT / "steam"
    pinned = out / "apps.snapshot.jsonl"
    if not pinned.exists():
        if not source.exists() or not receipt_path.exists():
            log(GAME_ROOT, source="steam", status="absent")
            return
        if not (inbox / "crawl-complete.json").exists():
            log(GAME_ROOT, source="steam", status="awaiting_full_crawl")
            return
    out.mkdir(exist_ok=True)
    with (out / "snapshot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not pinned.exists():
            with source.open("rb") as f:
                prefix = f.read(os.fstat(f.fileno()).st_size)
            prefix, sep, _ = prefix.rpartition(b"\n")
            if not sep:
                log(GAME_ROOT, source="steam", status="absent")
                return
            tmp = pinned.with_suffix(".tmp")
            tmp.write_bytes(prefix + sep)
            if not any(isinstance(r, Work) for r in _steam_apps(tmp, {})):
                tmp.unlink()
                log(GAME_ROOT, source="steam", status="absent")
                return
            receipt_tmp = out / "upstream-receipt.tmp"
            receipt_tmp.write_bytes(receipt_path.read_bytes())
            receipt_tmp.replace(out / "upstream-receipt.json")
            tmp.replace(pinned)
    upstream = json.loads((out / "upstream-receipt.json").read_text())
    now = datetime.fromtimestamp(pinned.stat().st_mtime, UTC).isoformat()
    stamp = file_stamp(pinned)
    receipt = Receipt(source="steam-store-web", url=upstream.get("url", "https://store.steampowered.com/"),
                      revision=f"apps.jsonl prefix {stamp['sha256']}", fetched_at=now,
                      licence=upstream.get("licence", "Steam store data; private project use only"),
                      attribution=upstream.get("attribution", "Valve and Steam users"),
                      files={pinned.name: stamp, "upstream-receipt.json": file_stamp(out / "upstream-receipt.json")},
                      importer=importer(), private=True,
                      purpose={"local": True, "train": True, "eval": True, "release": False})
    labels = {}
    publish(out, receipt, _steam_apps(pinned, labels), labels)


def _mysql_value(field):
    if not field.startswith("'"):
        return field
    return ESCAPES.sub(lambda m: {"n": "\n", "r": "\r", "t": "\t", "0": "\0"}.get(m[1], m[1]), field[1:-1])


def _sql_rows(sql, table):
    columns = []
    fields = re.compile(r"'(?:[^'\\]|\\.)*'|[^,']+")
    create = f"CREATE TABLE `{table}`".encode()
    insert = f"INSERT INTO `{table}` VALUES".encode()
    reading = False
    for line in sql:
        if line.startswith(create):
            columns = []
            for line in sql:
                if line.startswith(b")"):
                    break
                if line.lstrip().startswith(b"`"):
                    columns.append(line.split(b"`", 2)[1].decode())
            continue
        if line.startswith(insert):
            reading = True
            line = line[len(insert):].strip()
        if reading and line:
            for row in VALUES.finditer(line.decode()):
                vals = [_mysql_value(m[0]) for m in fields.finditer(row[0][1:-1])]
                yield dict(zip(columns, vals, strict=True))
            reading = not line.rstrip().endswith(b";")


def ifdb(path):
    with ZipFile(path) as archive:
        with archive.open("ifdb-archive.sql") as f:
            aliases = {normalize(row["blockedtag"]): normalize(row["preferredtag"])
                       for row in _sql_rows(f, "blockedtagsynonyms")}
        with archive.open("ifdb-archive.sql") as f:
            for row in _sql_rows(f, "gametags"):
                tag = normalize(row["tag"])
                yield row["gameid"], row["gameid"], aliases.get(tag, tag)


def build_games(source):
    GAME_ROOT.mkdir(parents=True, exist_ok=True)
    for name in ("wikidata", "ifdb", "steam", "bgg") if source == "games" else (source,):
        if name == "bgg":
            log(GAME_ROOT, source=name, status="absent")
            continue
        if name == "steam":
            build_steam()
            continue
        labels = {}
        path = {"wikidata": P136, "ifdb": IFDB}[name]
        parent = REGISTRY / "receipts" / {"wikidata": "wikidata-games.json", "ifdb": "ifdb.json"}[name]
        if not path.is_file() or not parent.is_file():
            log(GAME_ROOT, source=name, status="awaiting_registry")
            continue
        stamp = file_stamp(path)
        now = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        upstream = json.loads(parent.read_text())
        if name == "wikidata":
            url, licence, author = "https://query.wikidata.org/", "CC0", "Wikidata contributors"
            vocab = REGISTRY / "raw/wikidata/vocab_genre.tsv"
            if vocab.exists():
                with vocab.open(newline="", encoding="utf-8") as f:
                    labels.update({row["qid"]: row["label"] for row in csv.DictReader(f, delimiter="\t")})
            edges = wikidata(path, labels)
        else:
            url, licence, author = ("https://ifarchive.org/if-archive/info/ifdb/ifdb-archive-20261201.zip",
                                    "CC BY 3.0 US (user-contributed tags)", "IFDB contributors")
            edges = ifdb(path)
        files = {path.name: stamp}
        if name == "wikidata" and vocab.exists():
            files[vocab.name] = file_stamp(vocab)
        files[f"{name}:upstream-receipt"] = file_stamp(parent)
        expected = upstream.get("files", {}).get(path.name)
        if expected and expected["sha256"] != stamp["sha256"]:
            raise ValueError(f"receipt checksum mismatch: {path}")
        receipt = Receipt(source=name, url=upstream.get("url", url), revision=upstream.get("revision", now),
                          fetched_at=upstream.get("fetched_at", now), files=files,
                          licence=upstream.get("licence", licence), attribution=upstream.get("attribution", author),
                          importer=importer(), private=True,
                          purpose={"local": True, "eval": True, "train": True, "release": False},
                          notes="Local game work×tag facts; no descriptions or user IDs retained.")
        publish(GAME_ROOT / name, receipt, _work_sets(edges, name), labels)
