import hashlib
import html
import json
import logging
import re
import tarfile
from collections import defaultdict
from itertools import batched, islice, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, Field

from writing_assistant.priming.contract import norm_sha256, normalize, sha256

from .lineage import DATASET_LINEAGE_REGISTRY as REGISTRY
from .lineage import DOUBAO, BuildTrack, check_transitive_eligibility, receipt


class IdentityLink(BaseModel):
    match_method: Literal[
        "exact_qid", "interwiki", "redirect_alias", "normalized_title"
    ]
    confidence: float = Field(ge=0, le=1)
    status: Literal["verified", "candidate", "unresolved"]


class IdentityNode(BaseModel):
    match_method: (
        Literal["exact_qid", "interwiki", "redirect_alias", "normalized_title"] | None
    ) = None
    confidence: float | None = None
    status: Literal["verified", "candidate", "unresolved"] | None = None
    source_id: str
    source_record_id: str
    character_entity_id: str | None
    work_id: str
    adaptation_id: str | None
    franchise_component_id: str
    original_language: str | None = None
    origin_countries: tuple[str, ...] = ()
    source_wiki_language: str | None = None
    publication_year: int | None = None
    release_year: int | None = None
    culture_lang: str | None = None
    reception_proxy: float | None = None
    reception_proxy_metric: str | None = None
    is_synthetic: bool = False
    snapshot_date: str
    title: str
    character: str | None = None
    event_type: str | None = None
    coverage_scope: str | None = None
    extractor_provenance: str | None = None


def _parquet(path, columns=None):
    with pq.ParquetFile(path) as file:
        for batch in file.iter_batches(256, columns=columns, use_threads=False):
            yield from batch.to_pylist()


def _json_lines(path):
    with path.open() as file:
        for line in file:
            yield json.loads(line)


def read_wikiplots(path: Path):
    def plots(file):
        lines = []
        for line in file:
            lines.append(line)
            if line.endswith("<EOS>\n"):
                yield "".join(lines)[:-6].strip()
                lines.clear()
        if lines:
            yield "".join(lines).strip()

    with (path / "titles").open() as titles, (path / "plots").open(newline="") as file:
        for i, (title, plot) in enumerate(zip(titles, plots(file), strict=True)):
            if plot:
                yield {"record": i, "title": title.strip(), "plot": plot}


def read_moviesum(path: Path):
    # Raw screenplay text contains unescaped XML characters.
    tags = re.compile(
        r"<(dialogue|stage_direction|scene_description|character|parenthetical)>(.*?)</\1>",
        re.DOTALL,
    )
    for file in sorted(path.glob("*.jsonl")):
        for i, row in enumerate(_json_lines(file)):
            title, _, year = row["movie_name"].rpartition("_")
            scenes = []
            for scene in re.findall(r"<scene>(.*?)</scene>", row["script"], re.DOTALL):
                scenes.append(
                    [
                        {
                            "tag": tag,
                            "text": html.unescape(text.strip()),
                            "weak_flashback": bool(re.search(r"\bFLASHBACK\b", text)),
                        }
                        for tag, text in tags.findall(scene)
                    ]
                )
            yield {
                "record": f"{file.stem}:{i}",
                "title": title or row["movie_name"],
                "script": row["script"],
                "movie_name": row["movie_name"],
                "imdb_id": row["imdb_id"],
                "scenes": scenes,
                "publication_year": int(year) if title and year.isdecimal() else None,
            }


def _spoilers(text):
    spans = []
    pieces = []
    offset = 0
    length = 0
    for match in re.finditer(
        r"\[\[spoiler:\s*(.*?)\]\]", text, re.DOTALL | re.IGNORECASE
    ):
        before = text[offset : match.start()]
        length += len(before)
        pieces.extend((before, match[1]))
        spans.append(
            {"start": length, "end": length + len(match[1]), "is_spoiler": True}
        )
        length += len(match[1])
        offset = match.end()
    return "".join(pieces) + text[offset:], spans


def read_tvtropes_2012(path: Path):
    headers = re.compile(
        r"\[\[folder:(.*?)\]\]|^!!(?!!)(.+)$", re.MULTILINE | re.IGNORECASE
    )
    for file in sorted(path.rglob("Characters.*@action=source")):
        title = file.name.removeprefix("Characters.").removesuffix("@action=source")
        body = file.read_text(errors="replace")
        body = re.split(r"<body[^>]*>", body, flags=re.IGNORECASE)[-1].partition(
            "</body>"
        )[0]
        body = html.unescape(re.sub("<[^>]+>", "", re.sub(r"<br\s*/?>", "\n", body)))
        matches = list(headers.finditer(body))
        for i, match in enumerate(matches or [None]):
            name = (match[1] or match[2] or "").strip(" '\t") if match else None
            stop = matches[i + 1].start() if i + 1 < len(matches) else len(body)
            text, spans = _spoilers(body[match.end() if match else 0 : stop])
            yield {
                "record": f"{title}:{i}",
                "title": title,
                "character": name,
                "text": text,
                "spoiler_spans": spans,
            }


def read_arcane(path: Path):
    for kind, field in (
        ("sft", "meta_data"),
        ("dpo", "metadata"),
        ("rl", "extra_info"),
    ):
        for file in sorted((path / kind).glob("*.parquet")):
            for i, row in enumerate(_parquet(file)):
                meta = row[field]
                title = row.get("source") or meta.get("source") or meta["novel"]
                phase = meta["rejected_phase_idx" if kind == "dpo" else "phase_idx"]
                anchor = meta["anchor_phase_idx"]
                yield {
                    "record": f"{kind}:{file.stem}:{i}",
                    "title": title,
                    "character": meta["character"],
                    "phase_idx": phase,
                    "anchor_phase_idx": anchor,
                    "event_type": "canonical" if phase == anchor else "counterfactual",
                    "evidence": {
                        k: meta[k] for k in ("scenario", "question") if k in meta
                    },
                }


def read_lifechoice(path: Path):
    for i, group in enumerate(json.loads(next(path.rglob("data.json")).read_text())):
        for j, item in enumerate(group):
            quiz = item["Multiple Choice Question"]
            yield {
                "record": f"{i}:{j}",
                "title": item["book"],
                "character": item["character_name"],
                "evidence": {"input_text": item["input_text"]},
                "held_out": {
                    "Character's Choice": item["Character's Choice"],
                    "Motivations": quiz["Motivations"],
                    "Correct Answer": quiz["Correct Answer"],
                },
            }


def read_charactereval(path: Path):
    profiles = json.loads(next(path.rglob("character_profiles.json")).read_text())
    for item in json.loads(next(path.rglob("test_data.jsonl")).read_text()):
        yield {
            "record": item["id"],
            "title": item["novel_name"],
            "character": item["role"],
            "context": item["context"],
            "profile": profiles.get(item["role"]),
        }


def read_jawiki_fiction(path: Path):
    countries = {
        "日本": "JP",
        "アメリカ合衆国": "US",
        "イギリス": "GB",
        "韓国": "KR",
        "中国": "CN",
        "フランス": "FR",
    }
    for row in _parquet(path / "jawiki-fiction.parquet"):
        cat, text = row["categories"], row["text"]
        year = re.search(r"(\d{4})年の", cat)
        medium = re.search(
            "ライトノベル|漫画|アニメ|ゲーム|テレビドラマ|小説|映画|戯曲|絵本", cat
        )
        yield {
            "record": row["id"],
            "title": row["title"],
            "text": text,
            "publication_year": int(year[1]) if year else None,
            "origin_countries": tuple(
                v for k, v in countries.items() if k + "の" in cat
            ),
            "medium": medium[0] if medium else None,
            "has_plot": bool(re.search("あらすじ|ストーリー", text)),
            "has_characters": bool(re.search("登場人物|キャラクター", text)),
        }


def read_namuwiki_redirects_and_fiction(path: Path):
    for i, row in enumerate(
        _parquet(path / "namuwiki_20210301.parquet", ["title", "text"])
    ):
        text = row["text"]
        redirect = re.match(r"\s*#redirect\s+([^\n]+)", text, re.IGNORECASE)
        if redirect:
            yield {"alias": row["title"], "target": redirect[1].strip()}
        elif re.search(
            r"\[\[분류:[^\]]*(?:소설|만화|애니|게임|영화|드라마|웹툰|캐릭터|등장인물|가상)",
            text,
        ):
            yield dict(record=i, **row)


_RAW = "zh/moegirlpedia-raw-2026-12"
_OLD = "zh/moe-girl-wiki-moegirlpedia-wikitext"
_CLEAN = "zh/moegirlpedia-clean-2025-10"


def _moe_pages(root):
    archive = root / _RAW / "mgp_archive_2612.tar.gz"
    if archive.exists():
        with tarfile.open(archive, "r|gz") as tar:
            for member in tar:
                tar.members.clear()
                if member.isfile() and member.name.endswith(".txt"):
                    yield (
                        _RAW,
                        member.name,
                        tar.extractfile(member).read().decode(errors="replace"),
                    )
    for file in sorted((root / _OLD).rglob("*.parquet")):
        for row in _parquet(file):
            yield _OLD, row["path"], row["content"]
    for file in sorted((root / _CLEAN).glob("*.jsonl")):
        for row in _json_lines(file):
            yield _CLEAN, row["title"], row["text"]


def read_moegirlpedia(data_root: Path):
    seen = set()
    for source, record, text in _moe_pages(data_root):
        title = (
            record if source == _CLEAN else re.sub(r"^\[\d+\]", "", Path(record).stem)
        )
        key = normalize(title)
        if key in seen:
            continue
        seen.add(key)
        box = re.search(r"\{\{\s*人物信息(.*?)(?:\n\s*\}\}|\Z)", text, re.DOTALL)
        fields = (
            dict(re.findall(r"\|\s*([^|=\n]+?)\s*=\s*([^\n]*)", box[1])) if box else {}
        )
        yield {
            "source_id": source,
            "record": record,
            "title": title,
            "character": title if box else None,
            "text": text,
            "infobox": fields,
        }


def read_webnovelbench(path: Path):
    # Decode the outer array one chapter window at a time.
    decoder = json.JSONDecoder()
    with (path / "full_novel_data.json").open() as file:
        buf = file.read(262144).lstrip()
        if not buf.startswith("["):
            raise ValueError("expected novel array")
        i = 0
        while True:
            buf = buf[1:].lstrip()
            while True:
                if buf.startswith("]"):
                    return
                try:
                    row, end = decoder.raw_decode(buf)
                except json.JSONDecodeError:
                    chunk = file.read(262144)
                    if not chunk:
                        raise
                    buf = (buf + chunk).lstrip()
                else:
                    break
            yield {
                "record": i,
                "title": row["novel"],
                "chapters": row["chapters"],
                "novel_info": row["novel_info"],
                "novel_score": row["novel_score"],
                "coverage_scope": "chapter_window",
                "extractor_provenance": DOUBAO,
            }
            i += 1
            buf = buf[end:].lstrip()
            while not buf:
                buf = file.read(262144).lstrip()
                if not buf:
                    raise ValueError("truncated novel array")
            if buf[0] == "]":
                return
            if buf[0] != ",":
                raise ValueError("expected comma")


def source_record_id(source_id: str, row: dict) -> str:
    return f"{REGISTRY[source_id].artifact_id}:{row['record']}"


_READERS = {
    "en/wikiplots": read_wikiplots,
    "en/moviesum": read_moviesum,
    "en/tvtropes-june2012": read_tvtropes_2012,
    "en/arcane": read_arcane,
    "en/lifechoice": read_lifechoice,
    "zh/charactereval": read_charactereval,
    "ja/jawiki-fiction-2025-06": read_jawiki_fiction,
    "ko/namuwiki-20210301": read_namuwiki_redirects_and_fiction,
    "zh/webnovelbench": read_webnovelbench,
}
_DATES = {
    "en/wikiplots": "2017-05",
    "en/tvtropes-june2012": "2012-06",
    "ja/jawiki-fiction-2025-06": "2025-06",
    "ko/namuwiki-20210301": "2021-03",
    _RAW: "2026-12",
    _CLEAN: "2025-10",
}


def _records(root, sources, limit):
    for source, reader in _READERS.items():
        if source in sources:
            logging.getLogger(__name__).info("Reading %s", source)
            for row in islice(reader(root / source), limit):
                yield source, row
    if sources.intersection({_RAW, _CLEAN, _OLD}):
        logging.getLogger(__name__).info("Reading MoeGirlPedia")
        for row in islice(read_moegirlpedia(root), limit):
            yield row["source_id"], row


def _key(title):
    return re.sub(r"[\W_]+", "", normalize(title)) or title


class _Components:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        while key in self.parents:
            key = self.parents[key]
        return key

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def _node(source, row):
    title = row["title"]
    character = row.get("character")
    work = f"{source}:{row.get('imdb_id') or title}"
    return IdentityNode(
        source_id=source,
        source_record_id=source_record_id(source, row),
        title=title,
        character=character,
        work_id=work,
        character_entity_id=f"character:{norm_sha256(work + ':' + character)}"
        if character
        else None,
        adaptation_id=None,
        franchise_component_id=_key(title),
        source_wiki_language=source[:2] if source in _DATES or source == _OLD else None,
        snapshot_date=_DATES.get(source, "2026-12-25"),
        original_language=row.get("original_language"),
        culture_lang=row.get("original_language"),
        publication_year=row.get("publication_year"),
        release_year=row.get("publication_year"),
        origin_countries=row.get("origin_countries", ()),
        event_type=row.get("event_type"),
        coverage_scope=row.get("coverage_scope"),
        extractor_provenance=row.get("extractor_provenance"),
    )


def _audit_pairs(pairs):
    strata = defaultdict(list)
    for pair in pairs:
        strata[
            (pair["left"]["source_id"], pair["right"]["source_id"], pair["level"])
        ].append(pair)
    for group in strata.values():
        group.sort(
            key=lambda p: sha256(
                p["left"]["source_record_id"] + p["right"]["source_record_id"]
            )
        )
    for batch in zip_longest(*(strata[k] for k in sorted(strata))):
        yield from filter(None, batch)


def build_identity_graph(
    data_root: Path,
    out_parquet: Path,
    *,
    build_track: BuildTrack = "v5-research",
    max_rows_per_source: int | None = None,
):
    sources = {
        s
        for s in (*_READERS, _RAW, _CLEAN, _OLD)
        if (data_root / s).exists()
        and (build_track != "v5-open" or REGISTRY[s].license_tier.startswith("A_"))
    }
    if not sources:
        raise ValueError("no eligible identity sources")
    for source in sources:
        check_transitive_eligibility(REGISTRY[source], {}, build_track)
    out = out_parquet.parent
    out.mkdir(parents=True, exist_ok=True)
    previous = out / "lineage_receipt.json"
    if (
        previous.exists()
        and json.loads(previous.read_text())["build_track"] != build_track
    ):
        raise ValueError("separate output directories required for each track")
    groups = _Components()
    aliases = []
    schema = pa.schema(
        [
            (
                k,
                {
                    "publication_year": pa.int32(),
                    "origin_countries": pa.list_(pa.string()),
                    "confidence": pa.float64(),
                    "release_year": pa.int32(),
                    "reception_proxy": pa.float64(),
                    "is_synthetic": pa.bool_(),
                }.get(k, pa.string()),
            )
            for k in IdentityNode.model_fields
        ]
    )
    with TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / "nodes.jsonl"
        with staged.open("w") as f:
            for source, row in _records(data_root, sources, max_rows_per_source):
                if "alias" in row:
                    aliases.append(row)
                    groups.join(_key(row["alias"]), _key(row["target"].split("#")[0]))
                else:
                    print(_node(source, row).model_dump_json(), file=f)
        pq.write_table(
            pa.Table.from_pylist(
                aliases,
                schema=pa.schema([("alias", pa.string()), ("target", pa.string())]),
            ),
            out / "redirect_aliases.parquet",
        )
        # Keep the first record locator, never a second copy of large page bodies.
        first = {}
        ambiguous = set()
        pairs = []
        characters = {}
        sampled = set()
        for node in _json_lines(staged):
            key = groups.find(node["franchise_component_id"])
            ref = {
                k: node[k]
                for k in ("source_id", "source_record_id", "title", "character")
            }
            prev = first.setdefault(key, ref)
            if (prev["source_id"], prev["title"]) != (node["source_id"], node["title"]):
                if key not in ambiguous and prev["source_id"] != node["source_id"]:
                    method = (
                        "normalized_title"
                        if _key(prev["title"]) == _key(node["title"])
                        else "redirect_alias"
                    )
                    pairs.append(
                        {
                            "left": prev,
                            "right": ref,
                            "level": "work",
                            "match_method": method,
                        }
                    )
                ambiguous.add(key)
            if node["character"]:
                prev = characters.setdefault(_key(node["character"]), ref)
                pair_id = prev["source_record_id"], node["source_id"], node["title"]
                if prev["source_id"] != node["source_id"] and pair_id not in sampled:
                    sampled.add(pair_id)
                    pairs.append(
                        {
                            "left": prev,
                            "right": ref,
                            "level": "character",
                            "match_method": "normalized_title",
                        }
                    )
        del first, characters
        with (out / "identity_audit_200.jsonl").open("w") as f:
            for pair in islice(_audit_pairs(pairs), 200):
                print(
                    json.dumps(
                        dict(**pair, status="candidate", confidence=0.5),
                        ensure_ascii=False,
                    ),
                    file=f,
                )

        def resolved():
            for node in _json_lines(staged):
                key = node["franchise_component_id"]
                root = groups.find(key)
                if root in ambiguous:
                    link = IdentityLink(
                        match_method="redirect_alias"
                        if key != root
                        else "normalized_title",
                        confidence=0.5,
                        status="candidate",
                    )
                    node.update(link.model_dump())
                elif node["source_id"] in {_RAW, _CLEAN, _OLD, "ko/namuwiki-20210301"}:
                    node.update(
                        status="unresolved",
                        confidence=0.0,
                        match_method="normalized_title",
                    )
                node["franchise_component_id"] = "franchise:" + sha256(root)
                yield node

        metadata = {
            b"sources": json.dumps(sorted(sources)).encode(),
            b"build_track": build_track.encode(),
        }
        with pq.ParquetWriter(out_parquet, schema.with_metadata(metadata)) as writer:
            for batch in batched(resolved(), 4096):
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
    with out_parquet.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    info = receipt("identity_graph", digest, sources, build_track)
    info.update(
        max_rows_per_source=max_rows_per_source,
        xling_authorized=False,
        audit_pairs=min(200, len(pairs)),
    )
    info["sidecars"] = {}
    for filename in ("redirect_aliases.parquet", "identity_audit_200.jsonl"):
        with (out / filename).open("rb") as file:
            side_digest = hashlib.file_digest(file, "sha256").hexdigest()
        info["sidecars"][filename] = receipt(
            filename, side_digest, sources, build_track
        )["lineage"]
    (out / "lineage_receipt.json").write_text(json.dumps(info, indent=2))
    return info
