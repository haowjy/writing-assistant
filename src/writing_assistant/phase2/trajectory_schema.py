import gzip
import json
import re
import statistics
from dataclasses import dataclass
from functools import cache
from graphlib import CycleError, TopologicalSorter
from typing import Literal, Self

import regex
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .lineage import EligibleLicenseTier


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid", str_min_length=1, allow_inf_nan=False)


class DramaticState(_Record):
    tension: int = Field(ge=1, le=5)
    stakes_scope: Literal["personal", "interpersonal", "faction", "world"]
    valence_shift: Literal["positive", "negative", "ambivalent", "reversal"]
    revelation_kind: Literal["none", "secret_exposed", "twist", "dramatic_irony", "self_realization"]
    agency_driver: Literal["protagonist_choice", "antagonist_move", "world_event", "consequence"]


class LocalProseDensity(_Record):
    gzip_ratio: float
    lexical_density: float = Field(ge=0, le=1)
    dialogue_ratio: float = Field(ge=0, le=1)
    sent_len_mean: float
    sent_len_std: float
    sent_len_cv: float
    small_lm_surprisal_mean: float | None = None
    small_lm_surprisal_std: float | None = None


class PacingProfile(_Record):
    duration_mode: Literal["pause", "expanded_scene", "scene", "summary", "ellipsis"] | None
    story_duration_bucket: Literal["zero_pause", "seconds", "minutes", "hours", "days", "weeks_plus", "unknown"]
    litvista_anchor_kind: Literal["impulse", "resonance", "pause"] | None
    beat_word_count: int = 0
    beats_per_1k_words: float | None = None
    latent_velocity: float | None = None
    state_change_rate: float | None = None
    prose_density: LocalProseDensity | None = None


class StoryBeat(_Record):
    beat_id: str
    t_page: int
    referenced_event_id: str
    t_story_rank: int | None
    temporal_rel: Literal["sequential", "flashback", "flashforward", "parallel", "framing"] | None
    causal_parents: tuple[str, ...] = Field(max_length=3)
    foreshadow_setups: tuple[str, ...]
    summary_only: str = Field(pattern=r"\S")
    evidence_spans: tuple[tuple[int, int], ...]
    dramatic_state: DramaticState
    pacing_profile: PacingProfile
    concept_tags: tuple[str, ...]
    active_char_ids: tuple[str, ...]


class StoryContextProfile(_Record):
    cultural_tradition_era: str | None = Field(default=None, pattern=r"\S")
    tone_register: str | None = Field(default=None, pattern=r"\S")


class _Arc(_Record):
    story_id: str
    franchise_component_id: str
    language: Literal["en", "ko", "zh", "ja"]
    license_tier: EligibleLicenseTier
    source_id: str
    prose_fidelity: Literal["original_prose", "screenplay_script", "plot_summary"]
    coverage_scope: Literal["full_work", "chapter_window"]
    extractor_provenance: str
    beats: tuple[StoryBeat, ...]
    story_context: StoryContextProfile | None = None

    @model_validator(mode="after")
    def check_source(self) -> Self:
        if self.source_id.split("/")[-1] == "webnovelbench" and self.coverage_scope != "chapter_window":
            raise ValueError("WebNovelBench requires chapter_window")
        if self.prose_fidelity == "plot_summary" and any(b.pacing_profile.prose_density for b in self.beats):
            raise ValueError("plot_summary cannot have prose_density")
        return self


class StoryTrajectoryV1(_Arc):
    beats: tuple[StoryBeat, ...] = Field(min_length=5, max_length=24)


class CompactArcV1(_Arc):
    beats: tuple[StoryBeat, ...] = Field(min_length=3, max_length=5)


@dataclass(frozen=True)
class ValidationResult:
    trajectory: StoryTrajectoryV1 | CompactArcV1 | None
    error: str | None = None

    @property
    def valid(self) -> bool:
        return self.trajectory is not None


_CJK = regex.compile(r"[\p{Han}\p{Hiragana}\p{Katakana}\p{Hangul}]")
_QUOTED = re.compile(r'"[^"]*"|“[^”]*”|「[^」]*」|『[^』]*』|‘[^’]*’')
_DIALOGUE = re.compile(r"<dialogue\b[^>]*>(.*?)</dialogue>", re.I | re.S)
_SUMMARY_LEAKAGE = re.compile(
    r"(?<![A-Za-z0-9_])b\d{2}(?![A-Za-z0-9_])"
    r"|(?<![A-Za-z0-9_])(?:t_page|causal_parents|foreshadow_setups|t_story_rank|beat_id|referenced_event_id|evidence_spans)[\"']?\s*[:=]",
    re.IGNORECASE,
)
_DERIVED_PACING_FIELDS = ("beats_per_1k_words", "latent_velocity", "state_change_rate")


def _plain(text: str) -> str:
    return re.sub(r"<[^>]+>", " ", text)


@cache
def _tagger():
    import spacy

    return spacy.load("en_core_web_sm", disable=["parser", "ner", "lemmatizer"])


def _count(text: str, language: str) -> int:
    if language == "en":
        return len(re.findall(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?", text))
    return sum(c.isalnum() for c in text)


def compute_local_prose_density(text: str, language: str, is_screenplay: bool = False) -> LocalProseDensity:
    if is_screenplay:
        dialogue = " ".join(_plain(s) for s in _DIALOGUE.findall(text))
        text = _plain(text)
    else:
        dialogue = " ".join(_QUOTED.findall(text))
    total = _count(text, language)
    if language == "en":
        tokens = [t for t in _tagger()(text) if not t.is_space and not t.is_punct]
        content = sum(t.pos_ in {"NOUN", "PROPN", "VERB", "ADJ", "ADV"} for t in tokens)
        lexical = content / max(1, len(tokens))
    else:
        lexical = len(_CJK.findall(text)) / max(1, len("".join(text.split())))
    lengths = [n for s in re.split(r"[.!?。！？]+", text) if (n := _count(s, language))]
    mean = statistics.fmean(lengths) if lengths else 0.0
    std = statistics.pstdev(lengths) if lengths else 0.0
    raw = text.encode()
    return LocalProseDensity(
        gzip_ratio=len(raw) / len(gzip.compress(raw, compresslevel=9)),
        lexical_density=lexical, dialogue_ratio=_count(dialogue, language) / max(1, total),
        sent_len_mean=mean, sent_len_std=std, sent_len_cv=std / mean if mean else 0.0,
    )


def merged_spans(beat: StoryBeat) -> list[tuple[int, int]]:
    spans = []
    for start, end in sorted(beat.evidence_spans):
        if spans and start <= spans[-1][1]:
            start, previous = spans.pop()
            end = max(previous, end)
        spans.append((start, end))
    return spans


def validate_trajectory(raw_or_model: dict | str | bytes | _Arc, source_text: str) -> ValidationResult:
    try:
        raw = raw_or_model.model_dump() if isinstance(raw_or_model, _Arc) else raw_or_model
        if isinstance(raw, (str, bytes)):
            raw = json.loads(raw)
        if not isinstance(raw, dict) or not isinstance(raw.get("beats"), (tuple, list)):
            return ValidationResult(None, "Expected object with beats array")
        cls = CompactArcV1 if len(source_text) < 300 or len(raw["beats"]) < 5 else StoryTrajectoryV1
        arc = cls.model_validate_json(json.dumps(raw, allow_nan=False))
    except ValidationError as exc:
        first = exc.errors(include_input=False)[0]
        return ValidationResult(None, f"{first['loc']}: {first['msg']}")
    except (TypeError, ValueError):
        return ValidationResult(None, "Invalid JSON")

    index = {b.beat_id: b for b in arc.beats}
    for i, beat in enumerate(arc.beats):
        if beat.t_page != i or beat.beat_id != f"b{i:02}":
            return ValidationResult(None, "Expected consecutive beat IDs and t_page from zero")
        if (beat.temporal_rel is None) != (i == 0):
            return ValidationResult(None, "Only the first temporal_rel must be null")
        if _SUMMARY_LEAKAGE.search(beat.summary_only):
            return ValidationResult(None, "Machine-annotation leakage in summary_only")
        if any(getattr(beat.pacing_profile, field) is not None for field in _DERIVED_PACING_FIELDS):
            return ValidationResult(None, "Derived pacing fields must be null at extraction time")
        if not index.keys() >= set(beat.causal_parents + beat.foreshadow_setups):
            return ValidationResult(None, "Unknown beat reference")
        if any(index[s].t_page >= i for s in beat.foreshadow_setups):
            return ValidationResult(None, "Setup must precede payoff")
        if not beat.evidence_spans or any(not 0 <= a < b <= len(source_text) for a, b in beat.evidence_spans):
            return ValidationResult(None, "Missing or invalid evidence span")
    try:
        order = list(TopologicalSorter({b.beat_id: b.causal_parents for b in arc.beats}).static_order())
    except CycleError:
        return ValidationResult(None, "Causal cycle")
    max_ancestor_rank: dict[str, int | None] = {}
    for bid in order:
        beat = index[bid]
        inherited = [max_ancestor_rank[p] for p in beat.causal_parents if max_ancestor_rank[p] is not None]
        max_known = max(inherited) if inherited else None
        if beat.t_story_rank is not None and max_known is not None and max_known >= beat.t_story_rank:
            return ValidationResult(None, "Parent must precede child in story time")
        max_ancestor_rank[bid] = beat.t_story_rank if beat.t_story_rank is not None else max_known

    beats = []
    script = arc.prose_fidelity == "screenplay_script"
    for beat in arc.beats:
        text = " ".join(source_text[a:b] for a, b in merged_spans(beat))
        count = _count(_plain(text) if script else text, arc.language)
        density = None if arc.prose_fidelity == "plot_summary" else compute_local_prose_density(text, arc.language, script)
        profile = beat.pacing_profile.model_copy(update={"beat_word_count": count, "prose_density": density})
        beats.append(beat.model_copy(update={"pacing_profile": profile}))
    return ValidationResult(arc.model_copy(update={"beats": tuple(beats)}))
