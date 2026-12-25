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
from .lineage import DOUBAO, BuildTrack, check_transitive_eligibility, file_sha256, receipt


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


def _source_lang(source_id: str) -> str:
    return source_id.partition("/")[0]


_WIKI_NAMESPACE_RE = re.compile(
    r"^\s*(?:"
    r"(?:template|category|user|file|help|wikipedia|portal|special|module|"
    r"mediawiki|draft|project|image|timedtext|book|topic|thread|widget)(?:[\s_]+talk)?|talk|"
    r"(?:分类|模板|用户|文件|帮助|特殊|模块|萌娘百科|讨论)(?:[\s_]+talk|讨论)?|"
    r"(?:틀|분류|사용자|파일|도움말|특수|모듈|나무위키|토론)(?:[\s_]+talk|토론)?|"
    r"(?:ウィキペディア|カテゴリ|テンプレート|利用者|ファイル|ヘルプ|特別|モジュール|ノート)(?:[\s_]+talk|ノート)?"
    r")\s*[:：]",
    re.IGNORECASE,
)
_DISAMBIG_OR_LIST_RE = re.compile(
    r"_多义词\d*"
    r"|\((?:disambiguation|曖昧さ回避|동음이의어?|消歧义)\)"
    r"|（(?:曖昧さ回避|消歧义)）"
    r"|/\d{4}년(?:\s*\d{1,2}월)?"
    r"|(?:[/／])(?:doc|sandbox|archive\d*)\s*$"
    r"|(?:^|[/／:：])(?:讨论版|存档|提问求助)(?:$|[/／])",
    re.IGNORECASE,
)
_REDIRECT_TEXT_RE = re.compile(
    r"^\s*#(?:redirect|重定向|重新導向|転送|넘겨주기)(?:\s|\[\[)",
    re.IGNORECASE,
)
_TRAILING_QUALIFIER_RE = re.compile(r"\s*[(\（]([^()（）]+)[)\）]\s*$")
_INTERWIKI_RE = re.compile(r"\[\[(en|ja|ko|zh):([^\]|#\n]+)(?:#[^\]|\n]*)?(?:\|[^\]]*)?\]\]")
_CJK_HANGUL_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_NON_WORK_TEXT_RE = re.compile(
    r"\{\{\s*(?:disambig|disambiguation|消歧义|歌曲信息|音乐信息|单曲信息|专辑信息|乐队信息|公司信息|软件信息|Infobox\s+(?:song|single|album|band|musical artist|company|software|programming language))"
    r"|\[\[(?:分类|분류|Category)\s*[:：]\s*[^\]]*(?:消歧义|동음이의|歌曲|单曲|专辑|音乐|乐队|偶像组合|公司|企业|软件|编程语言|기업|소프트웨어|노래|음반|음악\s*그룹|曲|シングル|アルバム|バンド|ソフトウェア)",
    re.IGNORECASE,
)
_GENERIC_GENRE_OR_INDEX_TITLES = frozenset(
    {
        "literature", "anime", "manga", "film", "movie", "novel", "game", "tv",
        "television", "music", "song", "template", "user", "category", "mud",
        "애니메이션", "魔法少女", "动画", "漫画", "小说", "游戏", "电影",
    }
)
_GENERIC_CHAR_HEADINGS = frozenset(
    {
        "fbi", "cia", "nsa", "kgb", "mi6", "swat", "nypd", "lapd", "un", "nato",
        "allies", "axis", "user", "anon", "anonymous", "other", "others", "misc",
        "miscellaneous", "minor", "minor characters", "supporting",
        "supporting characters", "main", "main characters", "villains",
        "antagonists", "protagonists", "heroes", "humans", "aliens", "monsters",
        "gods", "demons", "angels", "robots", "animals", "creatures", "factions",
        "organizations", "groups", "teams", "staff", "cast", "crew", "police",
        "military", "army", "navy", "government", "citizens", "civilians",
        "students", "teachers", "family", "friends", "enemies", "extras",
        "cameos", "guests", "narrator", "player", "self", "you", "everyone",
        "nobody", "unknown", "unnamed", "tbd", "na", "the misfits",
    }
)
_NON_WIKI_FICTION_SOURCES = frozenset(
    {
        "en/wikiplots",
        "en/moviesum",
        "en/lifechoice",
        "en/arcane",
        "zh/charactereval",
        "zh/webnovelbench",
    }
)
_SOURCE_DEFAULT_MEDIUM = {
    "en/moviesum": "film",
    "en/lifechoice": "novel",
    "en/arcane": "novel",
    "zh/charactereval": "novel",
    "zh/webnovelbench": "novel",
}
_QUALIFIER_MEDIUM_MAP = (
    (re.compile(r"\b(?:company|corporation|studio|developer|publisher|software|library|programming language|band|idol|singer|musician|actor|voice actor|concert|broadcast|esports|genre)\b|게임\s*회사|회사|기업|방송사|소프트웨어|가수|밴드|성우|노래|음반|曲|シングル|アルバム|バンド|企業|ソフトウェア|声優|公司|软件|乐队|组合|歌曲|单曲|专辑|声优|配音", re.IGNORECASE), "non_work"),
    (re.compile(r"\b(?:song|single|album|soundtrack|ost|theme)\b", re.IGNORECASE), "non_work"),
    (re.compile(r"\b(?:film|movie)\b|映画|영화|电影", re.IGNORECASE), "film"),
    (re.compile(r"\b(?:novel|book|novella|light novel|short story)\b|小説|ライトノベル|소설|小说|轻小说", re.IGNORECASE), "novel"),
    (re.compile(r"\b(?:tv series|television|drama|miniseries|sitcom)\b|テレビドラマ|드라마|电视剧", re.IGNORECASE), "tv"),
    (re.compile(r"\b(?:anime|ova)\b|アニメ|애니메이션|动画", re.IGNORECASE), "anime"),
    (re.compile(r"\b(?:manga|manhwa|webtoon|comic|comics|graphic novel)\b|漫画|만화|웹툰|漫画", re.IGNORECASE), "comic"),
    (re.compile(r"\b(?:video game|game|visual novel)\b|ゲーム|게임|游戏", re.IGNORECASE), "game"),
    (re.compile(r"\b(?:play|musical|stage)\b|戯曲|연극", re.IGNORECASE), "play"),
)
_JAWIKI_MEDIUM_MAP = {
    "映画": "film",
    "小説": "novel",
    "ライトノベル": "novel",
    "絵本": "novel",
    "漫画": "comic",
    "アニメ": "anime",
    "ゲーム": "game",
    "テレビドラマ": "tv",
    "戯曲": "play",
}


def _parse_title_qualifiers(title: str) -> tuple[str, str | None, int | None]:
    """Separate trailing parenthetical medium/year qualifiers while preserving core title numbers."""
    stripped = title.strip()
    match = _TRAILING_QUALIFIER_RE.search(stripped)
    if not match:
        return stripped, None, None
    qual = match.group(1).strip()
    year_match = re.search(r"\b(1[89]\d{2}|20\d{2})\b", qual)
    qual_year = int(year_match.group(1)) if year_match else None
    qual_medium = None
    for pattern, medium in _QUALIFIER_MEDIUM_MAP:
        if pattern.search(qual):
            qual_medium = medium
            break
    if qual_medium is None and qual_year is None:
        return stripped, None, None
    core = stripped[: match.start()].strip()
    if not core:
        return stripped, qual_medium, qual_year
    return core, qual_medium, qual_year


def _is_excluded_wiki_page(
    title: str, text: str = "", *, is_affirmative_work: bool = False
) -> bool:
    if _WIKI_NAMESPACE_RE.match(title) or _DISAMBIG_OR_LIST_RE.search(title):
        return True
    if not is_affirmative_work and normalize(title) in _GENERIC_GENRE_OR_INDEX_TITLES:
        return True
    if text and _NON_WORK_TEXT_RE.search(text[:4000]):
        return True
    return False


def _infer_medium(source_id: str, row: dict, qual_medium: str | None) -> str | None:
    if qual_medium is not None:
        return qual_medium
    if source_id in _SOURCE_DEFAULT_MEDIUM:
        return _SOURCE_DEFAULT_MEDIUM[source_id]
    if source_id == "ja/jawiki-fiction-2025-06":
        return _JAWIKI_MEDIUM_MAP.get(row.get("medium"))
    return None


def _is_redirect_text(text: str) -> bool:
    return bool(text and _REDIRECT_TEXT_RE.match(text))


def _compatible_verified_media(m1: str | None, m2: str | None) -> bool:
    return m1 is not None and m2 is not None and m1 != "non_work" and m1 == m2


def _media_not_conflicting(m1: str | None, m2: str | None) -> bool:
    if m1 == "non_work" or m2 == "non_work":
        return False
    if m1 is not None and m2 is not None and m1 != m2:
        return False
    return True


def _is_eligible_verified_work_title(core_title: str) -> bool:
    norm = normalize(core_title)
    if not norm or norm in _GENERIC_GENRE_OR_INDEX_TITLES:
        return False
    if _WIKI_NAMESPACE_RE.match(core_title) or _DISAMBIG_OR_LIST_RE.search(core_title):
        return False
    tokens = _title_tokens(core_title)
    if not tokens or all(t.isdecimal() for t in tokens):
        return False
    cjk_chars = _CJK_HANGUL_RE.findall(norm)
    if cjk_chars:
        return len(cjk_chars) >= 3
    if len(tokens) < 2:
        return False
    if not any(t not in _GENERIC_TITLE_WORDS and not t.isdecimal() for t in tokens):
        return False
    return sum(len(t) for t in tokens) >= 8


def _is_valid_verified_character(name: str | None, is_empty_stub: bool) -> bool:
    if not name or is_empty_stub:
        return False
    return _distinctive_char_key(name, allow_cjk=True) is not None


def _extract_interwiki_links(
    row: dict, *, is_excluded: bool = False, is_redirect: bool = False
) -> list[tuple[str, str]]:
    if is_excluded or is_redirect:
        return []
    links: list[tuple[str, str]] = []
    raw = row.get("interwiki_links")
    if isinstance(raw, dict):
        for lang, target in raw.items():
            if lang and target:
                t = str(target).strip()
                if not _is_excluded_wiki_page(t):
                    links.append((str(lang).lower(), t))
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, (list, tuple)) and len(item) == 2 and item[0] and item[1]:
                t = str(item[1]).strip()
                if not _is_excluded_wiki_page(t):
                    links.append((str(item[0]).lower(), t))
    text = row.get("text")
    if isinstance(text, str) and "[[" in text:
        for lang, target in _INTERWIKI_RE.findall(text):
            t = target.strip()
            if not _is_excluded_wiki_page(t):
                links.append((lang.lower(), t))
    return links


_GENERIC_CHAR_TOKENS = frozenset(
    {
        "the", "a", "an", "of", "mr", "mrs", "ms", "miss", "dr", "sir", "lady", "lord",
        "king", "queen", "prince", "princess", "captain", "general", "professor",
        "father", "mother", "brother", "sister", "uncle", "aunt", "old", "young",
        "little", "big", "man", "woman", "boy", "girl", "child", "narrator",
        "protagonist", "unknown", "unnamed", "character",
    }
)
_GENERIC_TITLE_WORDS = frozenset(
    {
        "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "by", "from",
        "book", "part", "story", "tale", "tales", "life", "love", "time", "home", "man",
        "woman", "world", "night", "day", "war", "king", "queen", "house", "city", "dark",
        "light", "dead", "lost", "fire", "blood", "heart", "dream", "star", "moon", "sun",
        "sea", "game", "song", "road", "last", "first", "new", "old", "red", "blue",
        "black", "white", "one", "two", "three", "four", "five", "little", "great",
        "secret", "shadow", "return", "legend", "chronicles", "adventures", "memoirs",
        "film", "movie", "novel", "series", "season", "episode", "after", "before",
    }
)
_SEQUEL_SUFFIX = re.compile(
    r"\s+(?:(?:part|book|vol(?:ume)?|episode|chapter|season|series)\s+\d+"
    r"|[2-9]|ii|iii|iv|v|vi|vii|viii|ix|x)$",
    re.IGNORECASE,
)


def _title_tokens(title: str) -> tuple[str, ...]:
    return tuple(t for t in re.split(r"[\W_]+", normalize(title)) if t)


def _is_anchor_title(tokens: tuple[str, ...]) -> bool:
    if not tokens or all(
        t.isdecimal() or t in _GENERIC_TITLE_WORDS or t in _GENERIC_GENRE_OR_INDEX_TITLES
        for t in tokens
    ):
        return False
    if len(tokens) >= 2:
        return any(
            t not in _GENERIC_TITLE_WORDS
            and t not in _GENERIC_GENRE_OR_INDEX_TITLES
            and not t.isdecimal()
            for t in tokens
        )
    return (
        len(tokens) == 1
        and len(tokens[0]) >= 4
        and not tokens[0].isdecimal()
        and tokens[0] not in _GENERIC_TITLE_WORDS
        and tokens[0] not in _GENERIC_GENRE_OR_INDEX_TITLES
    )


_COMMON_FIRST_NAMES = frozenset(
    {
        "alexander", "anastasia", "anthony", "beatrice", "benjamin", "caroline",
        "cassandra", "catherine", "charles", "charlotte", "christopher", "clarence",
        "eleanor", "elizabeth", "florence", "frederick", "gabriel", "genevieve",
        "harrison", "isabella", "jennifer", "jonathan", "josephine", "katherine",
        "lawrence", "madeline", "margaret", "matthew", "michael", "nathaniel",
        "nicholas", "patricia", "penelope", "rebecca", "richard", "samantha",
        "sebastian", "stephanie", "theodore", "veronica", "victoria", "william",
        "zachary",
    }
)


def _distinctive_char_key(name: str, *, allow_cjk: bool = False) -> str | None:
    if _WIKI_NAMESPACE_RE.match(name) or _DISAMBIG_OR_LIST_RE.search(name):
        return None
    norm = normalize(name)
    if not norm or norm in _GENERIC_CHAR_HEADINGS:
        return None
    tokens = [t for t in re.split(r"[\W_]+", norm) if t]
    if not tokens or " ".join(tokens) in _GENERIC_CHAR_HEADINGS:
        return None
    if allow_cjk:
        cjk_chars = _CJK_HANGUL_RE.findall(norm)
        if cjk_chars:
            return norm if len(cjk_chars) >= 2 else None
    if len(tokens) >= 2 and sum(t not in _GENERIC_CHAR_TOKENS for t in tokens) >= 2:
        return " ".join(tokens)
    if len(tokens) == 1:
        tok = tokens[0]
        if (
            len(tok) >= 7
            and tok.isalpha()
            and tok not in _GENERIC_CHAR_TOKENS
            and tok not in _COMMON_FIRST_NAMES
            and tok not in _GENERIC_TITLE_WORDS
            and tok not in _GENERIC_CHAR_HEADINGS
        ):
            return tok
    return None


def _series_stem_tokens(title: str) -> tuple[str, ...] | None:
    core, _, _ = _parse_title_qualifiers(title)
    for sep in (":", " - ", " — ", " – "):
        if sep in core:
            stem = _title_tokens(core.split(sep, 1)[0])
            if _is_anchor_title(stem):
                return stem
    stripped = _SEQUEL_SUFFIX.sub("", core.strip())
    if stripped != core.strip():
        stem = _title_tokens(stripped)
        if _is_anchor_title(stem):
            return stem
    return None


class _Components:
    def __init__(self):
        self.parents = {}

    def find(self, key):
        while key in self.parents:
            parent = self.parents[key]
            if parent in self.parents:
                self.parents[key] = self.parents[parent]
            key = parent
        return key

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parents[max(a, b)] = min(a, b)


def _node(source, row):
    title = row["title"]
    character = row.get("character")
    native_id = row.get("imdb_id") or title
    work = f"{source}:{native_id}"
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
        # Key initial component strictly by (source_id, native_id) — never global title.
        franchise_component_id=work,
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


def _staged_record(source: str, row: dict) -> dict:
    node = _node(source, row).model_dump()
    title = row["title"]
    text = row.get("text") or ""
    core_title, qual_medium, qual_year = _parse_title_qualifiers(title)
    medium = _infer_medium(source, row, qual_medium)
    imdb_raw = row.get("imdb_id")
    imdb_id = str(imdb_raw).strip().lower() if imdb_raw else None
    if imdb_id and not re.fullmatch(r"tt\d+", imdb_id):
        imdb_id = None
    work_qid_raw = row.get("work_qid") or row.get("qid")
    work_qid = str(work_qid_raw).strip().upper() if work_qid_raw else None
    if work_qid and not re.fullmatch(r"Q\d+", work_qid):
        work_qid = None
    char_qid_raw = row.get("character_qid")
    char_qid = str(char_qid_raw).strip().upper() if char_qid_raw else None
    if char_qid and not re.fullmatch(r"Q\d+", char_qid):
        char_qid = None
    year = row.get("publication_year") or qual_year
    is_affirmative_work = medium != "non_work" and (
        year is not None
        or imdb_id is not None
        or medium is not None
        or source in _NON_WIKI_FICTION_SOURCES
    )
    is_excluded = (
        _is_excluded_wiki_page(title, text, is_affirmative_work=is_affirmative_work)
        or medium == "non_work"
    )
    is_redirect = _is_redirect_text(text)
    is_empty_stub = bool(
        row.get("character") is not None
        and "text" in row
        and not str(text).strip()
    )
    node["_meta"] = {
        "core_title": core_title,
        "core_key": _key(core_title),
        "title_key": _key(title),
        "medium": medium,
        "year": year,
        "is_affirmative_work": is_affirmative_work,
        "is_excluded": is_excluded,
        "is_redirect": is_redirect,
        "is_empty_stub": is_empty_stub,
        "imdb_id": imdb_id,
        "work_qid": work_qid,
        "char_qid": char_qid,
        "interwiki": _extract_interwiki_links(
            row, is_excluded=is_excluded, is_redirect=is_redirect
        ),
    }
    return node


_VERIFIED_EDGE_SCHEMA = pa.schema(
    [
        ("left_record_id", pa.string()),
        ("right_record_id", pa.string()),
        ("left_source_id", pa.string()),
        ("right_source_id", pa.string()),
        ("left_lang", pa.string()),
        ("right_lang", pa.string()),
        ("lang_pair", pa.string()),
        ("left_title", pa.string()),
        ("right_title", pa.string()),
        ("left_character", pa.string()),
        ("right_character", pa.string()),
        ("left_franchise_component_id", pa.string()),
        ("right_franchise_component_id", pa.string()),
        ("level", pa.string()),
        ("evidence_rule", pa.string()),
        ("match_method", pa.string()),
        ("status", pa.string()),
        ("confidence", pa.float64()),
    ]
)

_EVIDENCE_METHOD_MAP = {
    "shared_imdb_id": "exact_qid",
    "shared_qid": "exact_qid",
    "verified_interwiki": "interwiki",
    "exact_compatible_work_title": "normalized_title",
    "shared_character_qid": "exact_qid",
    "verified_character_interwiki": "interwiki",
    "same_verified_work_exact_character": "normalized_title",
}


def _audit_pairs(edges):
    strata = defaultdict(list)
    for edge in edges:
        strata[(edge["lang_pair"], edge["level"], edge["evidence_rule"])].append(edge)
    for group in strata.values():
        group.sort(
            key=lambda e: sha256(
                e["left_record_id"] + "|" + e["right_record_id"] + "|" + e["level"]
            )
        )
    for batch in zip_longest(*(strata[k] for k in sorted(strata))):
        yield from filter(None, batch)


def _canonical_edge_key(level: str, left_id: str, right_id: str) -> tuple[str, str, str]:
    return (level, left_id, right_id) if left_id <= right_id else (level, right_id, left_id)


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
    scoped_redirects: dict[str, list[tuple[str, str]]] = defaultdict(list)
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
                    aliases.append({"alias": row["alias"], "target": row["target"]})
                    target_title = row["target"].split("#", 1)[0].strip()
                    if not _is_excluded_wiki_page(row["alias"]) and not _is_excluded_wiki_page(target_title):
                        scoped_redirects[source].append(
                            (_key(row["alias"]), _key(target_title))
                        )
                else:
                    print(json.dumps(_staged_record(source, row), ensure_ascii=False), file=f)
        pq.write_table(
            pa.Table.from_pylist(
                aliases,
                schema=pa.schema([("alias", pa.string()), ("target", pa.string())]),
            ),
            out / "redirect_aliases.parquet",
        )

        # Pass 1: collect lightweight work/character indexes and scope local redirects inside their own wiki.
        source_title_work: dict[tuple[str, str], str] = {}
        work_rep: dict[str, dict] = {}
        imdb_works: dict[str, list[dict]] = defaultdict(list)
        qid_works: dict[str, list[dict]] = defaultdict(list)
        lang_title_works: dict[tuple[str, str], list[dict]] = defaultdict(list)
        exact_core_works: dict[str, list[dict]] = defaultdict(list)
        all_core_works: dict[str, list[dict]] = defaultdict(list)
        work_entries = []
        source_titles = defaultdict(dict)
        distinctive_char_nodes: dict[str, list[tuple[dict, str]]] = defaultdict(list)
        char_qid_nodes: dict[str, list[dict]] = defaultdict(list)
        char_work_nodes: dict[str, list[dict]] = defaultdict(list)
        lang_char_nodes: dict[tuple[str, str], list[dict]] = defaultdict(list)
        seen_works = set()
        seen_split_chars: set[str] = set()
        seen_verified_chars: set[str] = set()

        for node in _json_lines(staged):
            meta = node["_meta"]
            source_id = node["source_id"]
            work_id = node["work_id"]
            key = node["franchise_component_id"]
            is_canonical = not meta["is_excluded"] and not meta["is_redirect"]
            ref = {
                "source_id": source_id,
                "source_record_id": node["source_record_id"],
                "title": node["title"],
                "character": node["character"],
                "work_id": work_id,
                "key": key,
                "lang": _source_lang(source_id),
                "core_title": meta["core_title"],
                "core_key": meta["core_key"],
                "medium": meta["medium"],
                "year": meta["year"],
                "is_excluded": meta["is_excluded"],
                "is_redirect": meta["is_redirect"],
                "is_empty_stub": meta["is_empty_stub"],
                "interwiki": meta["interwiki"],
            }
            if work_id not in seen_works:
                seen_works.add(work_id)
                work_rep[work_id] = ref
                if not meta["is_excluded"]:
                    source_title_work.setdefault((source_id, meta["title_key"]), work_id)
                    tokens = _title_tokens(meta["core_title"])
                    work_entries.append((source_id, node["title"], meta["core_title"], tokens, key, ref))
                    if tokens and _is_anchor_title(tokens):
                        source_titles[source_id].setdefault(tokens, (ref, key))
                    if meta["core_key"] and (
                        normalize(meta["core_title"]) not in _GENERIC_GENRE_OR_INDEX_TITLES
                        or meta["is_affirmative_work"]
                    ):
                        all_core_works[meta["core_key"]].append(ref)
                if is_canonical:
                    if meta["imdb_id"]:
                        imdb_works[meta["imdb_id"]].append(ref)
                    if meta["work_qid"]:
                        qid_works[meta["work_qid"]].append(ref)
                    lang_title_works[(ref["lang"], meta["title_key"])].append(ref)
                    if _is_eligible_verified_work_title(meta["core_title"]):
                        exact_core_works[meta["core_key"]].append(ref)

            if node["character"]:
                char_ent_id = node["character_entity_id"]
                if not meta["is_excluded"] and char_ent_id not in seen_split_chars:
                    seen_split_chars.add(char_ent_id)
                    dc = _distinctive_char_key(node["character"])
                    if dc is not None:
                        distinctive_char_nodes[dc].append((ref, key))
                if (
                    is_canonical
                    and char_ent_id not in seen_verified_chars
                    and _is_valid_verified_character(
                        node["character"], meta["is_empty_stub"]
                    )
                ):
                    seen_verified_chars.add(char_ent_id)
                    if meta["char_qid"]:
                        char_qid_nodes[meta["char_qid"]].append(ref)
                    char_work_nodes[work_id].append(ref)
                    lang_char_nodes[(ref["lang"], _key(node["character"]))].append(ref)

        # Scope redirects strictly inside their own wiki: NEVER export a local alias globally.
        redirect_joined_keys = set()
        for source_id, pairs_in_wiki in scoped_redirects.items():
            for alias_key, target_key in pairs_in_wiki:
                alias_work = source_title_work.get((source_id, alias_key))
                target_work = source_title_work.get((source_id, target_key))
                if alias_work and target_work and alias_work != target_work:
                    groups.join(alias_work, target_work)
                    redirect_joined_keys.update((alias_work, target_work))

        # Pass 2 (Verified Positive Work Edges): direct high-precision evidence ONLY.
        verified_edge_map: dict[tuple[str, str, str], dict] = {}
        verified_work_pairs: set[tuple[str, str]] = set()

        def _record_verified_edge(
            left: dict,
            right: dict,
            level: Literal["work", "character"],
            evidence_rule: str,
            confidence: float,
        ):
            if left["source_record_id"] == right["source_record_id"]:
                return
            a, b = (
                (left, right)
                if left["source_record_id"] < right["source_record_id"]
                else (right, left)
            )
            edge_key = _canonical_edge_key(level, a["source_record_id"], b["source_record_id"])
            existing = verified_edge_map.get(edge_key)
            if existing is not None and existing["confidence"] >= confidence:
                return
            lang_pair = "-".join(sorted((a["lang"], b["lang"])))
            verified_edge_map[edge_key] = {
                "left_record_id": a["source_record_id"],
                "right_record_id": b["source_record_id"],
                "left_source_id": a["source_id"],
                "right_source_id": b["source_id"],
                "left_lang": a["lang"],
                "right_lang": b["lang"],
                "lang_pair": lang_pair,
                "left_title": a["title"],
                "right_title": b["title"],
                "left_character": a["character"],
                "right_character": b["character"],
                "left_work_id": a["work_id"],
                "right_work_id": b["work_id"],
                "left_key": a["key"],
                "right_key": b["key"],
                "level": level,
                "evidence_rule": evidence_rule,
                "match_method": _EVIDENCE_METHOD_MAP[evidence_rule],
                "status": "verified",
                "confidence": confidence,
            }
            if level == "work":
                w1, w2 = sorted((a["work_id"], b["work_id"]))
                verified_work_pairs.add((w1, w2))
                groups.join(a["key"], b["key"])

        for bucket in imdb_works.values():
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    if bucket[i]["work_id"] != bucket[j]["work_id"]:
                        _record_verified_edge(bucket[i], bucket[j], "work", "shared_imdb_id", 1.0)

        for bucket in qid_works.values():
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    if bucket[i]["work_id"] != bucket[j]["work_id"]:
                        _record_verified_edge(bucket[i], bucket[j], "work", "shared_qid", 1.0)

        # Interwiki links between canonical works: strictly reciprocal for verified_interwiki;
        # one-way links stay split-protection candidates ONLY.
        one_way_interwiki_pairs: list[tuple[str, str]] = []
        for ref in work_rep.values():
            if ref["is_excluded"] or ref["is_redirect"] or not ref["interwiki"]:
                continue
            for target_lang, target_title in ref["interwiki"]:
                if target_lang == ref["lang"]:
                    continue
                for other in lang_title_works.get((target_lang, _key(target_title)), ()):
                    if other["is_excluded"] or other["is_redirect"] or other["work_id"] == ref["work_id"]:
                        continue
                    if not _media_not_conflicting(ref["medium"], other["medium"]):
                        continue
                    other_links_back = any(
                        tl == ref["lang"] and _key(tt) == _key(ref["title"])
                        for tl, tt in other["interwiki"]
                    )
                    if other_links_back:
                        _record_verified_edge(ref, other, "work", "verified_interwiki", 0.98)
                    else:
                        one_way_interwiki_pairs.append((ref["key"], other["key"]))

        # Exact compatible work title across distinct same-language sources with affirmative matching media.
        # Cross-language title-only matches stay split-protection candidates (never verified).
        for bucket in exact_core_works.values():
            if len(bucket) < 2:
                continue
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = bucket[i], bucket[j]
                    if a["source_id"] == b["source_id"] or a["lang"] != b["lang"]:
                        continue
                    if not _compatible_verified_media(a["medium"], b["medium"]):
                        continue
                    if (
                        a["year"] is not None
                        and b["year"] is not None
                        and abs(a["year"] - b["year"]) > 2
                    ):
                        continue
                    _record_verified_edge(a, b, "work", "exact_compatible_work_title", 0.95)

        # Pass 2a (Split-protection ONLY): conservative franchise unioning.
        # NEVER adds edges to verified_positive_edges!
        candidate_keys = set(redirect_joined_keys)

        def _link_split_candidate(prev_key: str, key: str):
            if groups.find(prev_key) != groups.find(key):
                groups.join(prev_key, key)
                candidate_keys.update((prev_key, key))

        # One-way interwiki links protect splits as candidates without entering verified_positive_edges.
        for k1, k2 in one_way_interwiki_pairs:
            _link_split_candidate(k1, k2)

        # Split-protection on normalized bare titles (decoupled from precision-oriented _is_anchor_title):
        # - Anchor titles union directly across sources.
        # - Short/generic titles (e.g. "M", "Pan", "Life") union when release year matches (<= 1 yr)
        #   or both share the same non-empty medium; remaining collisions are quarantined in Pass 2b.
        for refs in all_core_works.values():
            if len(refs) < 2:
                continue
            if any(_is_anchor_title(_title_tokens(r["core_title"])) for r in refs):
                first_key = refs[0]["key"]
                for other in refs[1:]:
                    _link_split_candidate(first_key, other["key"])
            else:
                by_year: dict[int, list[str]] = defaultdict(list)
                by_medium: dict[str, list[str]] = defaultdict(list)
                for r in refs:
                    if r["year"] is not None:
                        by_year[r["year"]].append(r["key"])
                    if r["medium"] is not None and r["medium"] != "non_work":
                        by_medium[r["medium"]].append(r["key"])
                for y in sorted(by_year):
                    keys_y = by_year[y]
                    for other_key in keys_y[1:]:
                        _link_split_candidate(keys_y[0], other_key)
                    if y + 1 in by_year:
                        _link_split_candidate(keys_y[0], by_year[y + 1][0])
                for keys_m in by_medium.values():
                    for other_key in keys_m[1:]:
                        _link_split_candidate(keys_m[0], other_key)

        # Distinctive character names across different components (split-protection ONLY).
        for items in distinctive_char_nodes.values():
            if len(items) >= 2:
                _, first_key = items[0]
                for _, other_key in items[1:]:
                    if groups.find(first_key) != groups.find(other_key):
                        _link_split_candidate(first_key, other_key)

        stem_owners = {}
        for source_id, title, core_title, tokens, key, ref in work_entries:
            titles_map = source_titles[source_id]
            stem = _series_stem_tokens(title)
            if stem is not None:
                if stem in stem_owners:
                    _link_split_candidate(stem_owners[stem][1], key)
                else:
                    stem_owners[stem] = (ref, key)
                if stem in titles_map:
                    _link_split_candidate(titles_map[stem][1], key)
            for k in range(1, len(tokens)):
                pref = tokens[:k]
                if pref in titles_map and _is_anchor_title(pref):
                    _link_split_candidate(titles_map[pref][1], key)
            if (
                len(tokens) >= 3
                and tokens[-2] == "of"
                and (tokens[-1],) in titles_map
                and _is_anchor_title((tokens[-1],))
            ):
                _link_split_candidate(titles_map[(tokens[-1],)][1], key)
            for k in range(2, len(tokens)):
                suff = tokens[-k:]
                if suff in titles_map and _is_anchor_title(suff):
                    _link_split_candidate(titles_map[suff][1], key)
            if ":" in core_title:
                right_tokens = _title_tokens(core_title.split(":", 1)[1])
                if right_tokens in titles_map and _is_anchor_title(right_tokens):
                    _link_split_candidate(titles_map[right_tokens][1], key)

        # Pass 2b (Split-protection quarantine): mark ambiguous components when the
        # same bare title or character name collides across distinct franchise components.
        ambiguous = {groups.find(k) for k in candidate_keys}
        for refs in all_core_works.values():
            if len(refs) >= 2:
                roots = {groups.find(r["key"]) for r in refs}
                if len(roots) >= 2:
                    ambiguous.update(roots)
        char_roots: dict[str, set[str]] = defaultdict(set)
        for node in _json_lines(staged):
            if (
                node["character"]
                and not node["_meta"]["is_excluded"]
                and normalize(node["character"]) not in _GENERIC_CHAR_HEADINGS
                and not _WIKI_NAMESPACE_RE.match(node["character"])
                and not _DISAMBIG_OR_LIST_RE.search(node["character"])
            ):
                char_roots[_key(node["character"])].add(
                    groups.find(node["franchise_component_id"])
                )
        for roots in char_roots.values():
            if len(roots) >= 2:
                ambiguous.update(roots)
        del char_roots

        # Pass 2c (Verified Positive Character Edges): strictly same verified work/franchise
        # or shared character QID / reciprocal interwiki within the same franchise_component_id.
        def _same_component(a: dict, b: dict) -> bool:
            return groups.find(a["key"]) == groups.find(b["key"])

        def _same_verified_work(a: dict, b: dict) -> bool:
            if a["work_id"] == b["work_id"]:
                return True
            w1, w2 = sorted((a["work_id"], b["work_id"]))
            return (w1, w2) in verified_work_pairs

        # 1. Shared character QID (must belong to same franchise component).
        for bucket in char_qid_nodes.values():
            if len(bucket) < 2:
                continue
            for i in range(len(bucket)):
                for j in range(i + 1, len(bucket)):
                    a, b = bucket[i], bucket[j]
                    if _same_component(a, b):
                        _record_verified_edge(a, b, "character", "shared_character_qid", 1.0)

        # 2. Reciprocal character interwiki within same verified work/franchise.
        for nodes_in_work in char_work_nodes.values():
            for ref in nodes_in_work:
                if not ref["interwiki"]:
                    continue
                for target_lang, target_name in ref["interwiki"]:
                    if target_lang == ref["lang"]:
                        continue
                    for other in lang_char_nodes.get((target_lang, _key(target_name)), ()):
                        if not _same_component(ref, other) or not _same_verified_work(ref, other):
                            continue
                        other_links_back = any(
                            tl == ref["lang"] and _key(tt) == _key(ref["character"])
                            for tl, tt in other["interwiki"]
                        )
                        if other_links_back:
                            _record_verified_edge(
                                ref, other, "character", "verified_character_interwiki", 0.98
                            )

        # 3. Exact normalized character name strictly within the same verified work.
        for w1, w2 in sorted(verified_work_pairs):
            left_chars = char_work_nodes.get(w1, ())
            right_chars = char_work_nodes.get(w2, ())
            if not left_chars or not right_chars:
                continue
            right_by_name = defaultdict(list)
            for r in right_chars:
                right_by_name[_key(r["character"])].append(r)
            for l in left_chars:
                for r in right_by_name.get(_key(l["character"]), ()):
                    if _same_component(l, r):
                        _record_verified_edge(
                            l, r, "character", "same_verified_work_exact_character", 0.95
                        )

        del (
            distinctive_char_nodes,
            seen_works,
            seen_split_chars,
            seen_verified_chars,
            work_entries,
            source_titles,
            stem_owners,
            source_title_work,
            work_rep,
            imdb_works,
            qid_works,
            lang_title_works,
            exact_core_works,
            all_core_works,
            one_way_interwiki_pairs,
            char_qid_nodes,
            char_work_nodes,
            lang_char_nodes,
        )

        # Finalize verified positive edges with resolved franchise_component_id.
        verified_edges = []
        verified_node_ids: dict[str, tuple[str, float]] = {}
        for edge in verified_edge_map.values():
            left_fc = "franchise:" + sha256(groups.find(edge["left_key"]))
            right_fc = "franchise:" + sha256(groups.find(edge["right_key"]))
            if edge["level"] == "character" and left_fc != right_fc:
                continue
            row_out = {
                "left_record_id": edge["left_record_id"],
                "right_record_id": edge["right_record_id"],
                "left_source_id": edge["left_source_id"],
                "right_source_id": edge["right_source_id"],
                "left_lang": edge["left_lang"],
                "right_lang": edge["right_lang"],
                "lang_pair": edge["lang_pair"],
                "left_title": edge["left_title"],
                "right_title": edge["right_title"],
                "left_character": edge["left_character"],
                "right_character": edge["right_character"],
                "left_franchise_component_id": left_fc,
                "right_franchise_component_id": right_fc,
                "level": edge["level"],
                "evidence_rule": edge["evidence_rule"],
                "match_method": edge["match_method"],
                "status": "verified",
                "confidence": edge["confidence"],
            }
            verified_edges.append(row_out)
            for rid in (edge["left_record_id"], edge["right_record_id"]):
                prev = verified_node_ids.get(rid)
                if prev is None or edge["confidence"] > prev[1]:
                    verified_node_ids[rid] = (edge["match_method"], edge["confidence"])

        verified_edges.sort(
            key=lambda e: (e["level"], e["left_record_id"], e["right_record_id"])
        )
        pq.write_table(
            pa.Table.from_pylist(verified_edges, schema=_VERIFIED_EDGE_SCHEMA),
            out / "verified_positive_edges.parquet",
        )

        # Sample up to 200 direct verified positive edges for the precision audit.
        audit_sample = list(islice(_audit_pairs(verified_edges), 200))
        with (out / "identity_audit_200.jsonl").open("w") as f:
            for edge in audit_sample:
                print(
                    json.dumps(
                        {
                            "left": {
                                "source_id": edge["left_source_id"],
                                "source_record_id": edge["left_record_id"],
                                "title": edge["left_title"],
                                "character": edge["left_character"],
                                "franchise_component_id": edge["left_franchise_component_id"],
                            },
                            "right": {
                                "source_id": edge["right_source_id"],
                                "source_record_id": edge["right_record_id"],
                                "title": edge["right_title"],
                                "character": edge["right_character"],
                                "franchise_component_id": edge["right_franchise_component_id"],
                            },
                            "lang_pair": edge["lang_pair"],
                            "level": edge["level"],
                            "evidence_rule": edge["evidence_rule"],
                            "match_method": edge["match_method"],
                            "status": edge["status"],
                            "confidence": edge["confidence"],
                        },
                        ensure_ascii=False,
                    ),
                    file=f,
                )

        def resolved():
            for node in _json_lines(staged):
                node.pop("_meta", None)
                key = node["franchise_component_id"]
                root = groups.find(key)
                if root in ambiguous:
                    link = IdentityLink(
                        match_method="redirect_alias"
                        if key in redirect_joined_keys
                        else "normalized_title",
                        confidence=0.5,
                        status="candidate",
                    )
                    node.update(link.model_dump())
                elif node["source_record_id"] in verified_node_ids:
                    method, conf = verified_node_ids[node["source_record_id"]]
                    link = IdentityLink(
                        match_method=method,
                        confidence=conf,
                        status="verified",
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
    digest = file_sha256(out_parquet)
    info = receipt("identity_graph", digest, sources, build_track)
    verified_work_count = sum(1 for e in verified_edges if e["level"] == "work")
    verified_char_count = sum(1 for e in verified_edges if e["level"] == "character")
    verified_xling_count = sum(
        1 for e in verified_edges if e["left_lang"] != e["right_lang"]
    )
    info.update(
        max_rows_per_source=max_rows_per_source,
        xling_authorized=False,
        verified_edge_count=len(verified_edges),
        verified_work_edge_count=verified_work_count,
        verified_character_edge_count=verified_char_count,
        verified_xling_edge_count=verified_xling_count,
        audit_pairs=len(audit_sample),
    )
    info["sidecars"] = {}
    for filename in (
        "redirect_aliases.parquet",
        "verified_positive_edges.parquet",
        "identity_audit_200.jsonl",
    ):
        side_digest = file_sha256(out / filename)
        info["sidecars"][filename] = receipt(
            filename, side_digest, sources, build_track
        )["lineage"]
    (out / "lineage_receipt.json").write_text(json.dumps(info, indent=2))
    return info
