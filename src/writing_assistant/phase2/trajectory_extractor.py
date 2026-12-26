import argparse
import asyncio
import fcntl
import heapq
import json
import os
import re
import statistics
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import TypeAdapter

from writing_assistant.append_log import append_jsonl_record, read_records
from writing_assistant.judges.tinker_free import (
    TINKER_FREE_MODEL_ID, InklingClient, extract_inkling_parsed_response,
)
from writing_assistant.priming.contract import norm_sha256, rank, sha256

from . import identity_graph as graph
from .free_tier_guard import (
    CheckpointVerifier, FreeTierGuardError, guard_free_tier_sampling, guard_transfer,
    require_checkpoint, validate_url, with_backoff, workers_ai_credentials,
)
from .lineage import DATASET_LINEAGE_REGISTRY, DOUBAO, ArtifactLineage, LineageViolationError, file_sha256
from .trajectory_schema import CompactArcV1, StoryBeat, StoryTrajectoryV1, merged_spans, validate_trajectory

ROOT = Path("/data/jimyao/research/writing-assistant/multilingual-fiction")
LOCAL_URL = "http://127.0.0.1:18086/v1"
SOURCES = {
    "wikiplots": ("en/wikiplots", graph.read_wikiplots, "plot_summary"),
    "moviesum": ("en/moviesum", graph.read_moviesum, "screenplay_script"),
    "jawiki": ("ja/jawiki-fiction-2025-06", graph.read_jawiki_fiction, "plot_summary"),
    "webnovelbench": ("zh/webnovelbench", graph.read_webnovelbench, "original_prose"),
    "namuwiki": ("ko/namuwiki-20210301", graph.read_namuwiki_redirects_and_fiction, "plot_summary"),
}
CANDIDATE_ONLY_PILOT_SOURCES: frozenset[str] = frozenset({"namuwiki"})


def dedup_key(source_id, source_revision, content_sha256, story_id, model_snapshot,
              prompt_version, schema_version, decoding_cfg, *,
              franchise_component_id: str | None = None, split: str | None = None) -> str:
    payload = [source_id, source_revision, content_sha256, story_id, model_snapshot,
               prompt_version, schema_version, decoding_cfg]
    if franchise_component_id is not None or split is not None:
        payload.extend([franchise_component_id, split])
    return sha256(json.dumps(payload, sort_keys=True,
                             separators=(",", ":"), allow_nan=False))


def parse_webnovelbench_doubao_candidates(row: dict, *, build_track="v5-research") -> dict:
    if build_track != "v5-research":
        raise ValueError("Doubao candidates require v5-research")
    result = dict(coverage_scope="chapter_window", extractor_provenance=DOUBAO)
    for field, tags in (("novel_info", ("主要情节",)), ("novel_score", ("主要人物及其对白", "评分结果"))):
        entries = row[field]
        if isinstance(entries, str):
            entries = [entries]
        for tag in tags:
            result[tag] = [[m.strip() for m in re.findall(f"<{tag}>(.*?)</{tag}>", entry, re.S)]
                           for entry in entries]
    return result


@dataclass(frozen=True)
class Story:
    source_id: str
    story_id: str
    franchise_component_id: str
    text: str
    lineage: ArtifactLineage
    split: str
    g3_overlap: bool
    language: str | None = None
    prose_fidelity: str | None = None
    coverage_scope: str | None = None
    excluded_from_clean_eval: bool = False

    def metadata(self) -> dict:
        if self.source_id in SOURCES:
            path, _, default_fidelity = SOURCES[self.source_id]
            default_language = path[:2]
            default_scope = "chapter_window" if self.source_id == "webnovelbench" else "full_work"
        else:
            default_language = "en"
            default_fidelity = "original_prose"
            default_scope = "full_work"
        return dict(
            story_id=self.story_id,
            franchise_component_id=self.franchise_component_id,
            language=self.language or default_language,
            source_id=self.source_id,
            prose_fidelity=self.prose_fidelity or default_fidelity,
            license_tier=self.lineage.license_tier,
            coverage_scope=self.coverage_scope or default_scope,
        )

    def receipt(self) -> dict:
        payload = dict(
            **self.metadata(),
            source_revision=self.lineage.source_revision,
            content_sha256=sha256(self.text),
            split=self.split,
            g3_overlap=self.g3_overlap,
        )
        if self.excluded_from_clean_eval:
            payload["excluded_from_clean_eval"] = True
            payload["clean_eval"] = False
        return payload


def _source_text(source: str, row: dict) -> str:
    if source == "wikiplots":
        return row["plot"]
    if source == "moviesum":
        return row["script"]
    if source == "webnovelbench":
        return "\n\n".join(row["chapters"])
    if source == "jawiki":
        heading, end = r"^ *(?:あらすじ|ストーリー) *$", r"^ [^ \n].*? $"
    else:
        heading, end = r"^== *줄거리 *==$", r"^==[^=].*?==$"
    text = row["text"]
    match = re.search(heading, text, re.M)
    if not match:
        return ""
    return re.split(end, text[match.end():], maxsplit=1, flags=re.M)[0].strip()


def _manifest_entries(manifest: Path) -> dict[str, tuple[str, str, bool]]:
    import pyarrow.parquet as pq

    entries: dict[str, tuple[str, str, bool]] = {}
    with pq.ParquetFile(manifest) as file:
        has_excluded = "excluded_from_clean_eval" in file.schema_arrow.names
        columns = ["source_record_id", "franchise_component_id", "split"]
        if has_excluded:
            columns.append("excluded_from_clean_eval")
        for batch in file.iter_batches(columns=columns):
            for row in batch.to_pylist():
                split = row["split"]
                if split not in {"train", "loop-dev"}:
                    continue
                excluded = bool(row.get("excluded_from_clean_eval")) if has_excluded else False
                if split == "loop-dev" and excluded:
                    continue
                entries[row["source_record_id"]] = (row["franchise_component_id"], split, excluded)
    return entries


def _components(manifest: Path) -> dict[str, str]:
    return {record: component for record, (component, _, _) in _manifest_entries(manifest).items()}


def _collect_shard_000(data_root: Path, entries: Mapping[str, tuple[str, str, bool]] | None) -> list[Story]:
    seen = set()
    pilot = []
    for source, (path, reader, _) in SOURCES.items():
        allow_fallback = source in CANDIDATE_ONLY_PILOT_SOURCES
        clean_sample = []
        fallback_sample = []
        fallback_seen = set()
        for row in reader(data_root / path):
            if "alias" in row:
                continue
            record = graph.source_record_id(path, row)
            if entries is not None:
                entry = entries.get(record)
                component = entry[0] if entry is not None else None
                excluded = entry[2] if entry is not None else False
            else:
                component = "preview:" + norm_sha256(row["title"])
                excluded = False
            if not component or component in seen:
                continue
            text = _source_text(source, row)
            if len(text) < 300:
                continue
            if not excluded:
                seen.add(component)
                clean_sample.append((component, record, text, False))
                if len(clean_sample) == 40:
                    break
            elif allow_fallback and len(fallback_sample) < 40 and component not in fallback_seen:
                fallback_seen.add(component)
                fallback_sample.append((component, record, text, True))
        sample = list(clean_sample)
        if allow_fallback and len(sample) < 40:
            for item in fallback_sample:
                if item[0] in seen:
                    continue
                seen.add(item[0])
                sample.append(item)
                if len(sample) == 40:
                    break
        if len(sample) != 40:
            raise ValueError(f"{source}: only {len(sample)} eligible pilot franchises")
        sample.sort(key=lambda item: rank(item[0], "phase2/pilot-v1"))
        for i, (component, record, text, is_excluded) in enumerate(sample):
            pilot.append(
                Story(
                    source,
                    record,
                    component,
                    text,
                    DATASET_LINEAGE_REGISTRY[path],
                    "pilot-dev" if i < 24 else "pilot-eval",
                    i >= 32,
                    excluded_from_clean_eval=is_excluded,
                )
            )
    return pilot


def build_shard_000(data_root: Path = ROOT, manifest: Path | None = None) -> list[Story]:
    entries = _manifest_entries(manifest) if manifest else None
    return _collect_shard_000(data_root, entries)


def build_bulk_shard(
    number: int,
    data_root: Path = ROOT,
    manifest: Path | None = None,
    *,
    per_source: int = 100,
    exclude_components: set[str] | None = None,
) -> list[Story]:
    if number < 1:
        raise ValueError("Bulk shard number must be >= 1")
    if per_source < 1:
        raise ValueError("per_source must be >= 1")
    if manifest is None:
        raise ValueError("build_bulk_shard requires a frozen manifest")
    entries = _manifest_entries(manifest)
    seen = {s.franchise_component_id for s in _collect_shard_000(data_root, entries)}
    if exclude_components:
        seen.update(exclude_components)
    start = (number - 1) * per_source
    end = number * per_source
    stories: list[Story] = []
    for source, (path, reader, _) in SOURCES.items():
        def _candidates(src=source, src_path=path, src_reader=reader):
            for row in src_reader(data_root / src_path):
                if "alias" in row:
                    continue
                record = graph.source_record_id(src_path, row)
                entry = entries.get(record)
                if entry is None:
                    continue
                component, split, _ = entry
                if not component or component in seen:
                    continue
                text = _source_text(src, row)
                if len(text) < 300:
                    continue
                seen.add(component)
                yield (rank(component, "phase2/bulk-v1"), component, record, split, text)

        top = heapq.nsmallest(end, _candidates(), key=lambda item: (item[0], item[1]))
        lineage = DATASET_LINEAGE_REGISTRY[path]
        for _, component, record, split, text in top[start:end]:
            stories.append(Story(source, record, component, text, lineage, split, False))
    return stories


def _iou(a: StoryBeat, b: StoryBeat) -> float:
    left, right = merged_spans(a), merged_spans(b)
    intersection = sum(max(0, min(y, v) - max(x, u)) for x, y in left for u, v in right)
    return intersection / (sum(y - x for x, y in left + right) - intersection)


def evaluate_g3_overlap(left: StoryTrajectoryV1 | CompactArcV1, right: StoryTrajectoryV1 | CompactArcV1,
                        *, min_iou: float = 0.5) -> dict:
    if left.story_id != right.story_id:
        raise ValueError("G3 requires the same story")
    # Maximize ordered matches first, then total IoU to break ties.
    prev = [(0, 0.0, ())] * (len(right.beats) + 1)
    for a in left.beats:
        current = [prev[0]]
        for j, b in enumerate(right.beats):
            best = max(current[-1], prev[j + 1], key=lambda cell: cell[:2])
            score = _iou(a, b)
            if score >= min_iou:
                n, total, pairs = prev[j]
                candidate = (n + 1, total + score, pairs + ((a.dramatic_state.tension, b.dramatic_state.tension),))
                best = max(candidate, best, key=lambda cell: cell[:2])
            current.append(best)
        prev = current
    count, _, pairs = prev[-1]
    rho = None
    if count > 1:
        x, y = zip(*pairs)
        if len(set(x)) > 1 and len(set(y)) > 1:
            rho = statistics.correlation(x, y, method="ranked")
    f1 = 2 * count / (len(left.beats) + len(right.beats))
    return dict(matches=count, alignment_f1=f1, tension_spearman=rho,
                passed=f1 >= 0.65 and rho is not None and rho >= 0.60)


class _Inkling(InklingClient):
    async def sample(self, messages, max_tokens):
        from tml_renderers.parse_errors import ParseError

        inputs, parser, params = await self._prepare_sample(messages, max_tokens)
        response = await self._sampling_client.sample(prompt=inputs, num_samples=1, sampling_params=params)
        try:
            parsed = parser.parse_tokens(list(response.sequences[0].tokens))
        except ParseError:
            return ""
        return extract_inkling_parsed_response(parsed)[0]


def _beats_wrapper_schema() -> dict:
    raw_schema = TypeAdapter(list[StoryBeat]).json_schema()
    raw_schema["minItems"] = 3
    raw_schema["maxItems"] = 24
    defs = raw_schema.pop("$defs")
    for key in ("beat_word_count", "prose_density", "latent_velocity", "beats_per_1k_words", "state_change_rate"):
        defs["PacingProfile"]["properties"].pop(key, None)
    defs.pop("LocalProseDensity", None)
    for def_schema in defs.values():
        if def_schema.get("type") == "object":
            def_schema.setdefault("additionalProperties", False)
    return {
        "type": "object",
        "properties": {"beats": raw_schema},
        "required": ["beats"],
        "additionalProperties": False,
        "$defs": defs,
    }


BEATS_WRAPPER_SCHEMA = _beats_wrapper_schema()


def _prompt() -> str:
    return (
        'Extract 5–24 distinct story beats in page order as a JSON object {"beats": [...]} '
        "(or JSON array). For <300 characters or fewer than 5 events give 3–5 summary beats; "
        'never pad. Number beat_id strictly "b00", "b01", "b02", ... and set t_page to the '
        "0-based incrementing beat index matching beat_id (b00->0, b01->1, b02->2, ...; never repeat 0). "
        "Only the first temporal_rel is null. Unknown story ranks are null. "
        "foreshadow_setups on beat b{k} lists ONLY strictly earlier setup beat_ids (t_page < k) "
        "that pay off at beat b{k} (leave [] on b00 and whenever no earlier beat foreshadowed this beat). "
        "causal_parents on beat b{k} lists ONLY existing earlier beat_ids in beats that caused beat b{k} "
        "(leave [] on b00), and each causal parent precedes its effect in story time. "
        "Give each beat a source span [start,end) in Unicode characters from zero; "
        "every evidence_spans [start, end] must satisfy 0 <= start < end <= input_length. "
        "Use only valid schema enum values. "
        "summary_only: events in the source language without IDs or labels. Schema: "
        + json.dumps(BEATS_WRAPPER_SCHEMA, separators=(",", ":"))
    )


_RETRY_HINTS: dict[str, str] = {
    "Setup must precede payoff": (
        "Setup must precede payoff: in every beat b{k} (t_page=k), foreshadow_setups may ONLY "
        "contain beat_ids with t_page < k (or []). Remove any beat_id >= k from foreshadow_setups."
    ),
    "Unknown beat reference": (
        "Unknown beat reference: every ID in causal_parents and foreshadow_setups must exactly "
        "match an earlier beat_id (b00..b{k-1}) present in your beats array (or [])."
    ),
    "Missing or invalid evidence span": (
        "Missing or invalid evidence span: every beat needs at least one [start, end] span "
        "with 0 <= start < end <= input_length."
    ),
}


def _retry_hint(error: str) -> str:
    return _RETRY_HINTS.get(error, error)


PROMPT = _prompt()
PROMPT_VERSION = sha256(PROMPT)


class Backend:
    def __init__(self, client: httpx.AsyncClient, name="local_openai", *, base_url=None, model=None,
                 model_path=None, verify_active_run: CheckpointVerifier | None = None, max_tokens=8192):
        parsed_base = validate_url(base_url) if base_url is not None else None
        self.client = client
        self.name = name
        self.verify_active_run = verify_active_run
        self.decoding = dict(max_tokens=max_tokens, temperature=0.0)
        self.headers = {}
        if name == "local_openai":
            self.url = base_url or LOCAL_URL
            endpoint = parsed_base or validate_url(self.url)
            if endpoint.host not in {"localhost", "127.0.0.1"}:
                raise FreeTierGuardError("local_openai requires loopback")
            self.model = model or "Qwen4-35B-A3B"
            self.decoding["chat_template_kwargs"] = {"enable_thinking": False}
            self.decoding["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "story_beats",
                    "strict": True,
                    "schema": BEATS_WRAPPER_SCHEMA,
                },
            }
        elif name == "fireworks_free":
            require_checkpoint(model_path, verify_active_run)
            if parsed_base is None or not parsed_base.host.endswith(".fireworks.ai"):
                raise FreeTierGuardError("An explicit Fireworks free deployment URL is required")
            if parsed_base.scheme != "https":
                raise FreeTierGuardError("Fireworks requires HTTPS")
            self.url = base_url
            self.model = model_path
            self.headers["Authorization"] = "Bearer " + os.environ["FIREWORKS_API_KEY"]
        elif name == "cf_workers_ai":
            account, token = workers_ai_credentials()
            self.url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1"
            self.model = "@cf/zai-org/glm-4.7-flash"
            self.headers["Authorization"] = "Bearer " + token
        elif name == "tinker_free":
            self.url = "https://tinker.thinkingmachines.dev"
            self.model = TINKER_FREE_MODEL_ID
            self.inkling = _Inkling(model_id=self.model, effort=0.0)
            self.decoding["temperature"] = self.inkling.temperature
        else:
            raise ValueError(name)
        self.snapshot = f"{name}:{self.model}"

    def identity(self) -> dict:
        return dict(model_snapshot=self.snapshot, prompt_version=PROMPT_VERSION,
                    schema_version="StoryTrajectoryV1", decoding_cfg=self.decoding)

    async def sample(self, story: Story, messages: list[dict]) -> str:
        guard_transfer(self.name, self.url, story.lineage.permitted_uses)
        if self.name == "tinker_free":
            return await self.inkling.sample(messages, self.decoding["max_tokens"])
        guard = nullcontext()
        if self.name == "fireworks_free":
            require_checkpoint(self.model, self.verify_active_run)
            guard = guard_free_tier_sampling(verify_active_run=self.verify_active_run, url=self.url)
        with guard:
            response = await self.client.post(
                self.url.rstrip("/") + "/chat/completions", headers=self.headers,
                json=dict(model=self.model, messages=messages, **self.decoding), follow_redirects=False,
            )
            response.raise_for_status()
            result = response.json()["choices"][0]["message"]["content"]
            return result if isinstance(result, str) else ""


@contextmanager
def shard_logs(directory: Path) -> Iterator[dict[str, dict]]:
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = {}
        for name in ("audit", "accepted", "rejected"):
            for _, row in read_records(directory / f"{name}.jsonl"):
                records[row["key"]] = dict(
                    status=name,
                    attempt=row["attempt"],
                    error=row.get("error"),
                    story_id=row.get("story_id"),
                    franchise_component_id=row.get("franchise_component_id"),
                    split=row.get("split"),
                    license_tier=row.get("license_tier"),
                )
        yield records


def _key(story: Story, backend: Backend) -> str:
    return dedup_key(
        story.source_id,
        story.lineage.source_revision,
        sha256(story.text),
        story.story_id,
        backend.snapshot,
        PROMPT_VERSION,
        "StoryTrajectoryV1",
        backend.decoding,
        franchise_component_id=story.franchise_component_id,
        split=story.split,
    )


def _check_frozen_identity(
    records: Mapping[str, Mapping],
    story: Story,
    expected_key: str,
) -> None:
    for existing_key, existing in records.items():
        if existing.get("story_id") != story.story_id:
            continue
        existing_tier = existing.get("license_tier")
        if (
            existing.get("franchise_component_id") != story.franchise_component_id
            or existing.get("split") != story.split
            or (existing_tier is not None and existing_tier != story.lineage.license_tier)
        ):
            raise ValueError(
                f"Frozen identity conflict on resume for story_id={story.story_id!r}: "
                f"existing=({existing.get('franchise_component_id')!r}, {existing.get('split')!r}, "
                f"{existing_tier!r}) vs new=({story.franchise_component_id!r}, {story.split!r}, "
                f"{story.lineage.license_tier!r})"
            )
        if existing_key != expected_key:
            raise ValueError(
                f"Incompatible shard key schema on resume for story_id={story.story_id!r}: "
                f"existing key {existing_key!r} != current key {expected_key!r}; start a fresh shard directory"
            )
        if existing_tier is None:
            raise ValueError(
                f"Frozen identity conflict on resume for story_id={story.story_id!r}: "
                f"existing record missing license_tier vs new={story.lineage.license_tier!r}"
            )


def _claim_unique_stories(stories: list[Story], backend: Backend) -> list[Story]:
    """Synchronously claim unique keys before scheduling concurrent workers and reject conflicting IDs."""
    seen_story_identity: dict[str, tuple[str, str, str, str]] = {}
    claimed_keys: set[str] = set()
    unique: list[Story] = []
    for story in stories:
        story_key = _key(story, backend)
        identity = (
            story.franchise_component_id,
            story.split,
            story.lineage.license_tier,
            story_key,
        )
        prev = seen_story_identity.get(story.story_id)
        if prev is not None and prev != identity:
            if prev[:3] != identity[:3]:
                raise ValueError(
                    f"Conflicting frozen identity within shard for story_id={story.story_id!r}: "
                    f"{prev[:3]!r} vs {identity[:3]!r}"
                )
            raise ValueError(
                f"Conflicting content/key within shard for story_id={story.story_id!r}: "
                f"key {prev[3]!r} vs {story_key!r}"
            )
        seen_story_identity[story.story_id] = identity
        if story_key in claimed_keys:
            continue
        claimed_keys.add(story_key)
        unique.append(story)
    return unique


def _parse_beats_json(answer: str) -> list | None:
    """Extract a JSON beat list from raw model output, stripping <think> and markdown fences."""
    text = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", text, flags=re.S | re.I)
    if fence:
        text = fence.group(1).strip()
    try:
        parsed = json.loads(text)
    except ValueError:
        start, end = text.find("["), text.rfind("]")
        if start == -1 or end <= start:
            return None
        try:
            parsed = json.loads(text[start:end + 1])
        except ValueError:
            return None
    if isinstance(parsed, dict) and isinstance(parsed.get("beats"), list):
        return parsed["beats"]
    return parsed if isinstance(parsed, list) else None


async def extract_story(
    directory: Path,
    records: dict,
    story: Story,
    backend: Backend,
    *,
    write_lock: asyncio.Lock | None = None,
) -> str:
    async def _write(filename: str, payload: dict, state_update: dict | None = None) -> None:
        if write_lock is None:
            append_jsonl_record(directory / filename, payload, sync=True)
            if state_update is not None:
                records[key] = state_update
            return
        async with write_lock:
            append_jsonl_record(directory / filename, payload, sync=True)
            if state_update is not None:
                records[key] = state_update

    key = _key(story, backend)
    _check_frozen_identity(records, story, key)
    last = records.get(key, {})
    if last.get("status") in {"accepted", "rejected"}:
        return last["status"]
    receipt = dict(key=key, **story.receipt(), **backend.identity())
    await _write(
        "audit.jsonl",
        dict(**receipt, attempt=last.get("attempt", 0), error=last.get("error"), event="started"),
    )
    for attempt in range(last.get("attempt", 0) + 1, 3):
        system = PROMPT
        if last.get("error"):
            system += "\nCorrect the previous error: " + _retry_hint(last["error"])
        messages = [dict(role="system", content=system), dict(role="user", content=story.text)]
        try:
            answer = await with_backoff(lambda: backend.sample(story, messages))
        except Exception as exc:
            await _write(
                "audit.jsonl",
                dict(**receipt, attempt=attempt - 1, error=last.get("error"), paused=type(exc).__name__),
            )
            raise
        beats = _parse_beats_json(answer)
        result = validate_trajectory(dict(**story.metadata(), extractor_provenance=backend.snapshot, beats=beats),
                                     story.text)
        status = "accepted" if result.valid else "audit" if attempt == 1 else "rejected"
        row = dict(**receipt, attempt=attempt, error=result.error)
        if result.valid:
            row.update(arc_type=type(result.trajectory).__name__,
                       trajectory=result.trajectory.model_dump(mode="json"))
        last = dict(
            status=status,
            attempt=attempt,
            error=result.error,
            story_id=story.story_id,
            franchise_component_id=story.franchise_component_id,
            split=story.split,
            license_tier=story.lineage.license_tier,
        )
        await _write(f"{status}.jsonl", row, last)
        if status != "audit":
            return status


def validate_pilot(stories: list[Story]) -> list[str]:
    errors: list[str] = []
    if len(stories) != 200:
        errors.append(f"Expected 200 pilot stories, got {len(stories)}")
    if len({s.story_id for s in stories}) != 200:
        errors.append(f"Expected 200 distinct story_ids, got {len({s.story_id for s in stories})}")
    if len({s.franchise_component_id for s in stories}) != 200:
        errors.append(
            f"Expected 200 distinct franchise_component_ids, got {len({s.franchise_component_id for s in stories})}"
        )
    invalid_splits = {s.split for s in stories} - {"pilot-dev", "pilot-eval"}
    if invalid_splits:
        errors.append(f"Invalid pilot splits: {sorted(invalid_splits)}")
    dev_rows = [s for s in stories if s.split == "pilot-dev"]
    eval_rows = [s for s in stories if s.split == "pilot-eval"]
    if len(dev_rows) != 120 or len(eval_rows) != 80:
        errors.append(f"Expected 120 pilot-dev and 80 pilot-eval stories, got {len(dev_rows)}/{len(eval_rows)}")
    overlap = {s.franchise_component_id for s in dev_rows} & {s.franchise_component_id for s in eval_rows}
    if overlap:
        errors.append(f"pilot-dev and pilot-eval share {len(overlap)} franchise_component_ids")
    unknown_sources = {s.source_id for s in stories} - set(SOURCES)
    if unknown_sources:
        errors.append(f"Unknown pilot sources: {sorted(unknown_sources)}")
    disallowed_excluded = [
        s.story_id
        for s in stories
        if s.excluded_from_clean_eval and s.source_id not in CANDIDATE_ONLY_PILOT_SOURCES
    ]
    if disallowed_excluded:
        errors.append(
            f"Non-candidate-only pilot stories have excluded_from_clean_eval=True: {len(disallowed_excluded)}"
        )
    for source in SOURCES:
        src_rows = [s for s in stories if s.source_id == source]
        dev = sum(s.split == "pilot-dev" for s in src_rows)
        ev = sum(s.split == "pilot-eval" for s in src_rows)
        g3 = sum(bool(s.g3_overlap) for s in src_rows)
        if len(src_rows) != 40 or dev != 24 or ev != 16 or g3 != 8:
            errors.append(
                f"{source}: expected 40 stories (24 dev / 16 eval / 8 g3_overlap), got {len(src_rows)} ({dev}/{ev}/{g3})"
            )
    return errors


def g1_report(stories: list[Story], statuses: Mapping[str, str]) -> dict:
    pilot_errors = validate_pilot(stories)
    per_source = {}
    for source in SOURCES:
        all_rows = [s for s in stories if s.source_id == source]
        evaluation = [s for s in all_rows if s.split == "pilot-eval"]
        accepted = sum(statuses.get(s.story_id) == "accepted" for s in evaluation)
        complete = len(all_rows) == 40 and len(evaluation) == 16 and all(
            statuses.get(s.story_id) in {"accepted", "rejected"} for s in all_rows)
        rate = accepted / len(evaluation) if evaluation else 0
        all_accepted = sum(statuses.get(s.story_id) == "accepted" for s in all_rows)
        clean_eval = not any(s.excluded_from_clean_eval for s in all_rows)
        per_source[source] = dict(accepted=accepted, total=len(evaluation), rate=rate,
                                  all_accepted=all_accepted, all_total=len(all_rows),
                                  clean_eval=clean_eval,
                                  passed=complete and rate >= 0.9 and all_accepted >= 36)
    failed = [source for source, stats in per_source.items() if not stats["passed"]]
    return dict(per_source=per_source, failed_sources=failed, pilot_errors=pilot_errors,
                release_shards=not failed and not pilot_errors,
                accepted=sum(stats["accepted"] for stats in per_source.values()),
                total=sum(stats["total"] for stats in per_source.values()))


def _save(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


async def _run_batch(
    directory: Path,
    records: dict,
    stories: list[Story],
    backend: Backend,
    *,
    concurrency: int = 2,
) -> dict[str, str]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    unique_stories = _claim_unique_stories(stories, backend)
    for story in unique_stories:
        _check_frozen_identity(records, story, _key(story, backend))
    statuses: dict[str, str] = {}
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()

    async def _worker(story: Story) -> None:
        async with sem:
            statuses[story.story_id] = await extract_story(
                directory, records, story, backend, write_lock=write_lock
            )

    await asyncio.gather(*(_worker(story) for story in unique_stories))
    return statuses


async def run_canary(
    out: Path,
    stories: list[Story],
    backend: Backend | None,
    *,
    concurrency: int = 2,
) -> dict:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    directory = out / "shard_000"
    with shard_logs(directory) as records:
        report_path = out / "shard_000_gate_report.json"
        statuses: dict[str, str] = {}
        report = g1_report(stories, statuses)
        if backend is not None and report["pilot_errors"]:
            raise ValueError("Invalid pilot list: " + "; ".join(report["pilot_errors"]))
        pilot_path = directory / "pilot.json"
        pilot_payload = dict(
            stories=[s.receipt() for s in stories],
            per_source={
                source: dict(clean_eval=stats["clean_eval"])
                for source, stats in report["per_source"].items()
            },
        )
        if pilot_path.exists():
            existing_pilot = json.loads(pilot_path.read_text())
            if existing_pilot != pilot_payload:
                raise ValueError("Existing pilot.json receipt does not match current pilot stories")
        else:
            _save(pilot_path, pilot_payload)
        _save(report_path, report)
        if backend is not None:
            statuses = await _run_batch(directory, records, stories, backend, concurrency=concurrency)
            report = g1_report(stories, statuses)
            report.update(backend.identity())
            _save(report_path, report)
        return report


def _shard_plan(
    manifest: Path | None,
    per_source: int | None,
    sources: list[str] | tuple[str, ...] | None,
) -> dict:
    return {
        "manifest_sha256": file_sha256(manifest) if manifest is not None else None,
        "per_source": per_source,
        "sources": sorted(sources) if sources is not None else sorted(SOURCES),
    }


async def run_shard(
    out: Path,
    number: int,
    stories: list[Story],
    backend: Backend,
    *,
    concurrency: int = 2,
    manifest: Path | None = None,
    per_source: int | None = None,
    sources: list[str] | tuple[str, ...] | None = None,
) -> None:
    if number < 1:
        raise ValueError("Use run_canary for shard_000")
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    if per_source is not None and per_source < 1:
        raise ValueError("per_source must be >= 1")
    report = json.loads((out / "shard_000_gate_report.json").read_text())
    if report.get("release_shards") is not True or any(
        report.get(k) != v for k, v in backend.identity().items()
    ):
        raise ValueError("G1 has not passed for this extractor")
    plan_path = out / "shard_plan.json"
    plan = _shard_plan(manifest, per_source, sources)
    if plan_path.exists():
        existing_plan = json.loads(plan_path.read_text())
        if existing_plan != plan:
            raise ValueError(
                f"Bulk shard plan mismatch in {plan_path}: existing={existing_plan} vs current={plan}"
            )
    else:
        _save(plan_path, plan)
    directory = out / f"shard_{number:03}"
    with shard_logs(directory) as records:
        await _run_batch(directory, records, stories, backend, concurrency=concurrency)


_TIER_STRICTNESS: dict[str, int] = {
    "A_permissive": 0,
    "A_sharealike": 1,
    "B_noncommercial": 2,
    "C_quarantine": 3,
}


def _canonical_lineage(source_id: str) -> ArtifactLineage | None:
    if source_id in SOURCES:
        return DATASET_LINEAGE_REGISTRY[SOURCES[source_id][0]]
    if source_id in DATASET_LINEAGE_REGISTRY:
        return DATASET_LINEAGE_REGISTRY[source_id]
    for key, entry in DATASET_LINEAGE_REGISTRY.items():
        if key.split("/")[-1] == source_id:
            return entry
    return None


def _load_jsonl_stories(input_path: Path) -> list[Story]:
    stories: list[Story] = []
    with input_path.open(encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{input_path}:{line_no}: expected JSON object")
            story_id = row.get("story_id")
            text = row.get("text")
            if not isinstance(story_id, str) or not story_id.strip():
                raise ValueError(f"{input_path}:{line_no}: missing non-empty story_id")
            if not isinstance(text, str) or not text:
                raise ValueError(f"{input_path}:{line_no}: missing non-empty text")
            source_id = row.get("source_id") or "custom_jsonl"
            if not isinstance(source_id, str) or not source_id.strip():
                raise ValueError(f"{input_path}:{line_no}: invalid source_id")
            declared_tier = row.get("license_tier")
            if declared_tier is not None and declared_tier not in _TIER_STRICTNESS:
                raise LineageViolationError(
                    f"{input_path}:{line_no}: unknown license_tier {declared_tier!r}"
                )
            canonical = _canonical_lineage(source_id)
            if canonical is not None:
                effective_tier = (
                    max((declared_tier, canonical.license_tier), key=_TIER_STRICTNESS.__getitem__)
                    if declared_tier is not None
                    else canonical.license_tier
                )
            else:
                effective_tier = declared_tier or "B_noncommercial"
            if effective_tier == "C_quarantine" or "tvtropes-2023" in source_id.casefold():
                raise LineageViolationError(
                    f"{input_path}:{line_no}: quarantined or prohibited source {source_id!r} "
                    f"(license_tier={effective_tier!r})"
                )
            if canonical is not None:
                lineage = (
                    canonical
                    if effective_tier == canonical.license_tier
                    else canonical.model_copy(update={"license_tier": effective_tier})
                )
            else:
                lineage = ArtifactLineage(
                    artifact_id=f"custom_jsonl:{source_id}",
                    source_id=source_id,
                    source_revision=row.get("source_revision") or "custom_jsonl",
                    field_policy={"raw_text": "custom_jsonl_input"},
                    license_spdx_or_status="custom_local_only",
                    license_tier=effective_tier,
                    attribution_required=False,
                    share_alike=False,
                    permitted_uses=frozenset({"local_research"}),
                )
            component = row.get("franchise_component_id") or f"jsonl:{source_id}:{story_id}"
            split = row.get("split") or "custom"
            stories.append(
                Story(
                    source_id=source_id,
                    story_id=story_id,
                    franchise_component_id=component,
                    text=text,
                    lineage=lineage,
                    split=split,
                    g3_overlap=False,
                    language=row.get("language"),
                    prose_fidelity=row.get("prose_fidelity"),
                    coverage_scope=row.get("coverage_scope"),
                )
            )
    return stories


async def extract_jsonl_file(
    input_path: Path,
    out: Path,
    backend: Backend,
    *,
    concurrency: int = 2,
) -> dict[str, int]:
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1")
    stories = _load_jsonl_stories(input_path)
    with shard_logs(out) as records:
        statuses = await _run_batch(out, records, stories, backend, concurrency=concurrency)
    accepted = sum(status == "accepted" for status in statuses.values())
    rejected = sum(status == "rejected" for status in statuses.values())
    return {"total": len(statuses), "accepted": accepted, "rejected": rejected}


async def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--shard-num", type=int, default=0)
    parser.add_argument("--per-source", type=int, default=100)
    parser.add_argument("--input-jsonl", type=Path)
    parser.add_argument("--backend", choices=("local_openai", "cf_workers_ai", "tinker_free"), default="local_openai")
    parser.add_argument("--model")
    parser.add_argument("--base-url")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--run", action="store_true", help="Sample; otherwise build the pilot offline")
    args = parser.parse_args(argv)

    if args.input_jsonl is not None:
        if args.shard_num != 0:
            parser.error("--input-jsonl cannot be combined with --shard-num")
        if not args.run:
            stories = _load_jsonl_stories(args.input_jsonl)
            print(json.dumps({"input_jsonl": str(args.input_jsonl), "stories": len(stories), "ran": False}))
            return
        async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
            backend = Backend(client, args.backend, base_url=args.base_url, model=args.model)
            summary = await extract_jsonl_file(args.input_jsonl, args.out, backend, concurrency=args.concurrency)
        print(json.dumps(summary))
        return

    if args.shard_num < 0:
        parser.error("--shard-num must be >= 0")

    if args.shard_num == 0:
        if args.run and not args.manifest:
            parser.error("--run requires --manifest to exclude formal evaluation franchises")
        stories = build_shard_000(args.data_root, args.manifest)
        async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
            backend = Backend(client, args.backend, base_url=args.base_url, model=args.model) if args.run else None
            report = await run_canary(args.out, stories, backend, concurrency=args.concurrency)
        print(json.dumps(report))
        if args.run and not report["release_shards"]:
            raise SystemExit(1)
        return

    if not args.manifest:
        parser.error("--shard-num >= 1 requires --manifest")
    stories = build_bulk_shard(args.shard_num, args.data_root, args.manifest, per_source=args.per_source)
    if args.run:
        async with httpx.AsyncClient(trust_env=False, timeout=600) as client:
            backend = Backend(client, args.backend, base_url=args.base_url, model=args.model)
            await run_shard(
                args.out,
                args.shard_num,
                stories,
                backend,
                concurrency=args.concurrency,
                manifest=args.manifest,
                per_source=args.per_source,
            )
    print(json.dumps({"shard": f"shard_{args.shard_num:03}", "stories": len(stories), "ran": args.run}))


if __name__ == "__main__":
    asyncio.run(main())
