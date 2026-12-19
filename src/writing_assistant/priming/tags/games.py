from collections import defaultdict
import csv
import fcntl
import os
from datetime import UTC, datetime
import json
import re
from zipfile import ZipFile

from ..contract import CP, Receipt, normalize
from ..dedup import Components
from .matrix import Work, file_stamp, importer, log, publish, write_json

REGISTRY = CP / "registry"
V1_GAME_ROOT = CP / "tags/games"
GAME_ROOT = CP / "tags-v2/games"
IFDB = REGISTRY / "raw/ifdb/ifdb-archive-20261201.zip"
P136 = REGISTRY / "raw/wikidata/game_genre_p136.tsv"
STEAM_RANK_LIMIT = 25_000
IFDB_ANON = frozenset({"", "anonymous", "unknown", "various", "various authors", "n/a", "none"})
IFDB_ANTHOLOGY_AUTHORS = 10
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


def wikidata(path, labels, series_path=None):
    cc = Components()
    if series_path is not None and series_path.is_file():
        with series_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                game = row["game_qid"].rsplit("/", 1)[-1]
                series = row["series_qid"].rsplit("/", 1)[-1]
                if re.fullmatch(r"Q\d+", game) and re.fullmatch(r"Q\d+", series):
                    cc.union(game, f"series:{series}")
    with path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            game = row["game_qid"].rsplit("/", 1)[-1]
            genre = row["genre_qid"].rsplit("/", 1)[-1]
            if not re.fullmatch(r"Q\d+", game) or not re.fullmatch(r"Q\d+", genre):
                raise ValueError("invalid Wikidata entity id (expected QID)")
            if row.get("genre_label"):
                labels[genre] = row["genre_label"]
            group = cc.find(game) if game in cc.parent else game
            yield game, group, genre


def _steam_apps(path, skips_path, labels, target):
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
            if work not in target:
                yield "outside_rank_target"
                continue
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
    with skips_path.open("rb") as f:
        for line in f:
            row = json.loads(line)
            if str(row["appid"]) in target:
                yield row["reason"]


def _complete_prefix(path):
    if not path.exists():
        return b""
    with path.open("rb") as f:
        prefix = f.read(os.fstat(f.fileno()).st_size)
    body, sep, _ = prefix.rpartition(b"\n")
    return body + sep


def build_steam():
    inbox = CP / "inbox/steam"
    source = inbox / "apps.jsonl"
    receipt_path = inbox / "receipt.json"
    target_path = inbox / "app_list.json"
    out = GAME_ROOT / "steam"
    pinned = out / "apps.snapshot.jsonl"
    pinned_target = out / "app_list.snapshot.json"
    if not pinned.exists() and (not source.exists() or not receipt_path.exists()):
        log(GAME_ROOT, source="steam", status="absent")
        return
    out.mkdir(exist_ok=True)
    with (out / "snapshot.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not pinned.exists():
            if not target_path.exists():
                log(GAME_ROOT, source="steam", status="awaiting_full_crawl")
                return
            targets = json.loads(target_path.read_bytes())
            target = {str(row["appid"]) for row in targets["apps"]}
            apps = _complete_prefix(source)
            skipped = _complete_prefix(inbox / "skipped.jsonl")
            done = {str(json.loads(line)["appid"]) for blob in (apps, skipped) for line in blob.splitlines()}
            if targets["rank_limit"] != STEAM_RANK_LIMIT or len(target) != STEAM_RANK_LIMIT or not target <= done:
                log(GAME_ROOT, source="steam", status="awaiting_full_crawl", remaining=len(target - done))
                return
            write_json(pinned_target, targets)
            (out / "upstream-receipt.json").write_bytes(receipt_path.read_bytes())
            (out / "skipped.snapshot.jsonl").write_bytes(skipped)
            tmp = pinned.with_suffix(".tmp")
            tmp.write_bytes(apps)
            tmp.replace(pinned)
    upstream_path = out / "upstream-receipt.json"
    upstream = json.loads(upstream_path.read_text())
    target = {str(row["appid"]) for row in json.loads(pinned_target.read_text())["apps"]}
    now = datetime.fromtimestamp(pinned.stat().st_mtime, UTC).isoformat()
    files = {p.name: file_stamp(p) for p in (pinned, pinned_target, upstream_path, out / "skipped.snapshot.jsonl")}
    receipt = Receipt(source="steam-store-web", url=upstream.get("url", "https://store.steampowered.com/"),
                      revision=f"top {STEAM_RANK_LIMIT} apps {files[pinned.name]['sha256']}", fetched_at=now,
                      licence=upstream.get("licence", "Steam store data; private project use only"),
                      attribution=upstream.get("attribution", "Valve and Steam users"),
                      files=files, importer=importer(), private=True,
                      purpose={"local": True, "train": True, "eval": True, "release": False})
    labels = {}
    publish(out, receipt, _steam_apps(pinned, out / "skipped.snapshot.jsonl", labels, target), labels)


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


def ifdb_groups(path) -> dict[str, str]:
    """Map each IFDB gameid to its series+author group root (without the `ifdb:` prefix).

    Multi-author community anthologies (>= IFDB_ANTHOLOGY_AUTHORS distinct authors, e.g. Eamon)
    keep their series members together without transitively bridging unrelated authors' other games.
    """
    game_meta: dict[str, tuple[str, str]] = {}
    series_authors: dict[str, set[str]] = defaultdict(set)
    with ZipFile(path) as archive:
        with archive.open("ifdb-archive.sql") as f:
            for row in _sql_rows(f, "games"):
                gid = row["id"]
                auth = "" if row["author"] in ("", "NULL") else normalize(row["author"])
                if auth in IFDB_ANON:
                    auth = ""
                ser = "" if row["seriesname"] in ("", "NULL") else normalize(row["seriesname"])
                game_meta[gid] = (auth, ser)
                if ser and auth:
                    series_authors[ser].add(auth)
    anthologies = {s for s, auths in series_authors.items() if len(auths) >= IFDB_ANTHOLOGY_AUTHORS}
    cc = Components()
    for gid, (auth, ser) in game_meta.items():
        cc.find(gid)
        if ser:
            cc.union(gid, f"s:{ser}")
        if auth and ser not in anthologies:
            cc.union(gid, f"a:{auth}")
    return {gid: cc.find(gid) for gid in game_meta}


def ifdb(path):
    groups = ifdb_groups(path)
    with ZipFile(path) as archive:
        with archive.open("ifdb-archive.sql") as f:
            aliases = {normalize(row["blockedtag"]): normalize(row["preferredtag"])
                       for row in _sql_rows(f, "blockedtagsynonyms")}
        with archive.open("ifdb-archive.sql") as f:
            for row in _sql_rows(f, "gametags"):
                tag = normalize(row["tag"])
                gid = row["gameid"]
                yield gid, groups.get(gid, gid), aliases.get(tag, tag)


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
        series_path = None
        if name == "wikidata":
            for local in (GAME_ROOT / "wikidata-input", V1_GAME_ROOT / "wikidata-input"):
                if (local / "game_genre_p136.tsv").is_file() and (local / "receipt.json").is_file():
                    path, parent = local / "game_genre_p136.tsv", local / "receipt.json"
                    break
            p179 = GAME_ROOT / "wikidata-input/game_series_p179.tsv"
            if p179.is_file():
                series_path = p179
        if not path.is_file() or not parent.is_file():
            log(GAME_ROOT, source=name, status="awaiting_registry")
            continue
        stamp = file_stamp(path)
        now = datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat()
        upstream = json.loads(parent.read_text())
        if name == "wikidata":
            url, licence, author = "https://query.wikidata.org/", "CC0", "Wikidata contributors"
            vocab = REGISTRY / "raw/wikidata/vocab_genre.tsv" if path == P136 else None
            if vocab is not None and vocab.exists():
                with vocab.open(newline="", encoding="utf-8") as f:
                    labels.update({row["qid"]: row["label"] for row in csv.DictReader(f, delimiter="\t")})
            edges = wikidata(path, labels, series_path=series_path)
        else:
            url, licence, author = ("https://ifarchive.org/if-archive/info/ifdb/ifdb-archive-20261201.zip",
                                    "CC BY 3.0 US (user-contributed tags)", "IFDB contributors")
            edges = ifdb(path)
        files = {path.name: stamp}
        if name == "wikidata" and series_path is not None:
            files[series_path.name] = file_stamp(series_path)
        if name == "wikidata" and vocab is not None and vocab.exists():
            files[vocab.name] = file_stamp(vocab)
        files[f"{name}:upstream-receipt"] = file_stamp(parent)
        expected = upstream.get("files", {}).get(path.name)
        if expected and expected["sha256"] != stamp["sha256"]:
            raise ValueError(f"receipt checksum mismatch: {path}")
        receipt = Receipt(source=name, url=upstream.get("url", url), revision=upstream.get("revision", now),
                          fetched_at=upstream.get("fetched_at", now), files=files,
                          licence=upstream.get("licence", licence), attribution=upstream.get("attribution", author),
                          importer=importer(), private=True, schema_version="2",
                          purpose={"local": True, "eval": True, "train": True, "release": False},
                          notes="Local game work×tag facts (v2 regrouped); no descriptions or user IDs retained.")
        publish(GAME_ROOT / name, receipt, _work_sets(edges, name), labels)
