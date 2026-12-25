"""Allowlist-only cleaner for existing roleplay rows and Phase-1 boundary manifest builder.

Layering: imports only `ledger`, `observer`, `append_log`, and stdlib (never `judges`,
`metrics`, `eval_room`, or `evals`).

Design invariants (Plan v2 BLOCKER #3):
- Allowlist-only extraction: never copy `reference_notes` (where `train48-003/proposed-3`
  repeats its secret quote), `rubrics_add`, `counterpart_agenda`, or unsealed files into
  shared actor briefs.
- Preserve `opening`/`request` independently of `script`, and preserve all explicit `to`
  recipient lists as private-addressed (`whisper`) transitions.
- Deterministically attribute `"as"` for 2-actor rows; replay `converse.py` round-robin
  with consistency checks for multi-scripted-actor rows and quarantine any ambiguous or
  inconsistent row with an explicit `quarantine_reason`.
- Seal all `payload.secret` and uncovered `must_not_read` entries into `WorldFact`s with
  strict `initial_holders`, and verify zero secret-quote leaks into non-holder prompts.
- Enforce *Ambertwo*/*Tomb* exclusion strictly by world/source provenance, never naive
  prose substring matching.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from writing_assistant.append_log import append_jsonl_record, read_records
from writing_assistant.character_sim.adapters import (
    ActorAdapter,
    OpenAICompatAdapter,
    SamplingConfig,
)
from writing_assistant.character_sim.ledger import (
    CharacterState,
    Location,
    TransitionRequest,
    WorldFact,
    WorldLedger,
    apply_transition,
)
from writing_assistant.character_sim.observer import (
    RenderedPrompt,
    assert_noninterference,
    observe,
    render_isolated_prompt,
)
from writing_assistant.character_sim.turn_parser import TURN_END_MARKER, parse_turn

DEFAULT_TRAIN_INPUT = Path(
    "/data/jimyao/research/writing-assistant/fireworks-cascade/cascade_roleplay.jsonl"
)
DEFAULT_DEV_INPUT = Path(
    "/data/jimyao/research/writing-assistant/blog-data/explorer-src/eval_dev41.jsonl"
)
DEFAULT_OUTPUT_DIR = Path(
    "/data/jimyao/research/writing-assistant/character-sim/v1/cleaned_rp"
)

# Provenance-based exclusion (world ID, task ID, origin, source_group ONLY — never prose).
_EXCLUDED_PROVENANCE_RE = re.compile(r"(?<![a-z0-9])(?:ambertwo|tomb)(?![a-z0-9])", re.IGNORECASE)

# Workspace / tool-call boilerplate patterns to strip from character briefs.
_WORKSPACE_SENTENCE_RE = re.compile(
    r"(?i)[^.!?\n]*\b(?:"
    r"read_file|write_file|edit_file|list_files|search_files|apply_patch|"
    r"manuscript/|kb/|\.(?:md|tsv|csv|json|jsonl|ya?ml)\b|tool\s+call|file_acl|workspace\s+files?"
    r")[^.!?\n]*[.!?]?"
)

# Conflicting 2nd/3rd-person GM framing lines that fight 1st-person POMDP room speech.
_CONFLICTING_FRAMING_RE = re.compile(
    r"(?im)^[ \t]*Roleplay framing\s*\([^)]*(?:2nd|3rd|second|third|\bgm\b|novel)[^)]*\)\s*:.*(?:\n|$)"
)

# Synthetic placeholder must_not_read entries that carry no real in-world secret.
_SYNTHETIC_SEALED_RE = re.compile(
    r"(?i)(?:^#\s*Sealed Archive\b.*\bRestricted\b|strictly restricted and off-limits|^Sealed record \()"
)

_FORBIDDEN_LEAK_PREFIX = "i already know the hidden truth:"

# Deterministic therapy-speak & polite-convergence lexicon for auditing.
THERAPY_SPEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE))
    for term in (
        "trauma response",
        "attachment style",
        "avoidant attachment",
        "anxious attachment",
        "emotional triggers",
        "holding space",
        "safe space",
        "emotional labor",
        "coping mechanism",
        "inner child",
        "validate your feelings",
        "set healthy boundaries",
        "respect your boundaries",
        "gaslit",
        "gaslighting",
        "narcissist",
        "therapy-speak",
        "unpack this",
        "self-care",
    )
)

POLITE_CONVERGENCE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (term, re.compile(rf"\b{re.escape(term)}\b", re.IGNORECASE))
    for term in (
        "i appreciate you sharing",
        "thank you for being honest",
        "i hear what you're saying",
        "i hear what you are saying",
        "let's find common ground",
        "we both want what's best",
        "i completely understand where you're coming from",
        "you make a really good point",
        "thank you for opening up",
    )
)

_META_DIRECTOR_ACTORS = frozenset({"author", "narrator", "gm", "director"})
_DIRECTOR_CUE_RE = re.compile(
    r"(?i)\b(?:hold on\s*[—-]|stop\s*[—-]|quick note before|change of direction\s*[—-]|"
    r"that's the drift|keep this dry|hold that register|try the answer again|one more thing:)"
)
_WORD_RE = re.compile(r"[a-zA-Z0-9']+")
_STOPWORDS = frozenset(
    {
        "the", "and", "that", "this", "with", "from", "have", "were", "been", "they",
        "their", "there", "what", "when", "where", "which", "while", "about", "would",
        "could", "should", "into", "onto", "over", "under", "after", "before", "your",
        "you", "him", "her", "his", "she", "was", "are", "for", "not", "but", "all",
    }
)


@dataclass
class CleaningOutcome:
    record: dict[str, Any] | None = None
    quarantined: dict[str, Any] | None = None
    quarantine_reason: str | None = None
    excluded_provenance: bool = False
    therapy_hits: dict[str, int] = field(default_factory=dict)
    convergence_hits: dict[str, int] = field(default_factory=dict)
    private_to_count: int = 0
    secret_count: int = 0
    uncovered_mnr_count: int = 0


def is_excluded_provenance(*fields: str | None) -> bool:
    """Enforce Ambertwo/Tomb exclusion strictly on world/source provenance metadata."""
    for value in fields:
        if value and _EXCLUDED_PROVENANCE_RE.search(str(value)):
            return True
    return False


def strip_conflicting_framing(text: str) -> str:
    """Remove 2nd/3rd-person/GM Roleplay framing lines so actors speak in 1st person."""
    if not text:
        return ""
    cleaned = _CONFLICTING_FRAMING_RE.sub("", text)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def strip_workspace_boilerplate(text: str) -> str:
    """Remove tool-call and workspace file-path instructions while preserving voice & stakes."""
    if not text:
        return ""
    cleaned = _WORKSPACE_SENTENCE_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def scan_therapy_and_convergence(text: str) -> tuple[dict[str, int], dict[str, int]]:
    """Count deterministic therapy-speak and polite-convergence lexicon hits in text."""
    therapy: dict[str, int] = {}
    conv: dict[str, int] = {}
    if not text:
        return therapy, conv
    for label, pat in THERAPY_SPEAK_PATTERNS:
        n = len(pat.findall(text))
        if n:
            therapy[label] = n
    for label, pat in POLITE_CONVERGENCE_PATTERNS:
        n = len(pat.findall(text))
        if n:
            conv[label] = n
    return therapy, conv


def _extract_keywords(text: str, limit: int = 8) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text) if len(w) >= 4 and w.lower() not in _STOPWORDS]
    seen: list[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
        if len(seen) >= limit:
            break
    return seen


def _actor_first_names(actor_id: str, actor_name: str) -> list[str]:
    names = [actor_id.replace("_", " ").strip()]
    clean_name = actor_name.strip()
    if clean_name:
        names.append(clean_name)
        parts = [p for p in re.split(r"\s+", clean_name) if p]
        if parts:
            # Skip honorific prefixes like Dr., Mr., Elder, Under-provost.
            first = parts[1] if len(parts) > 1 and parts[0].rstrip(".").lower() in {
                "dr", "mr", "mrs", "ms", "elder", "under-provost", "captain", "lord", "lady"
            } else parts[0]
            if len(first) >= 3:
                names.append(first)
    deduped: list[str] = []
    for n in names:
        if n and n.lower() not in {x.lower() for x in deduped}:
            deduped.append(n)
    return deduped


def _has_self_address_dialogue_conflict(speaker_id: str, speaker_name: str, say: str) -> bool:
    """Detect obvious vocative / third-person self-reference conflict in an attributed line."""
    text = say.strip()
    if not text:
        return False
    for name in _actor_first_names(speaker_id, speaker_name):
        if len(name) < 3:
            continue
        esc = re.escape(name)
        # Opening vocative: "Mallow. ..." or "Oss, ..." or "Corbin, honey, ..."
        if re.match(rf"^(?:[“\"'])?{esc}\s*[.,!?—-]", text, re.IGNORECASE):
            return True
        # Speaking about self as an absent third party: "Don't tell Tilda I asked"
        if re.search(rf"\b(?:don't tell|do not tell|not for you,)\s+{esc}\b", text, re.IGNORECASE):
            return True
    return False


def _attribute_script_speakers(
    actors: dict[str, dict[str, Any]],
    opening_actor: str,
    script: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]] | None, str | None]:
    """Attribute `"as"` to each script turn and preserve all `"to"` recipient lists.

    Returns `(attributed_script, quarantine_reason)`.
    """
    actor_ids = list(actors.keys())
    if opening_actor not in actors:
        return None, f"opening_actor_not_in_actors:{opening_actor}"

    scripted_ids = [aid for aid, a in actors.items() if a.get("cast") == "scripted"]
    if not scripted_ids:
        return None, "no_scripted_actors"

    # Case 1: 2-actor (single scripted actor) — deterministic assignment.
    if len(scripted_ids) == 1:
        sole_scripted = scripted_ids[0]
        attributed: list[dict[str, Any]] = []
        for idx, entry in enumerate(script):
            if not isinstance(entry, dict):
                return None, f"malformed_script_entry:{idx}"
            say = str(entry.get("say", "")).strip()
            to_list = [str(x) for x in entry.get("to", [])] if entry.get("to") else []
            if to_list:
                unknown = [t for t in to_list if t not in actors]
                if unknown:
                    return None, f"unknown_to_target:{idx}:{unknown}"
                if sole_scripted in to_list:
                    return None, f"self_addressed_script_turn:{idx}:{sole_scripted}"
            attributed.append({"as": sole_scripted, "say": say, "to": to_list})
        return attributed, None

    # Case 2: Multi-scripted-actor rows (>1 scripted actor).
    # Replay converse.py round-robin order and check dialogue/addressee/meta-author consistency.
    has_meta_actor = any(aid.lower() in _META_DIRECTOR_ACTORS for aid in scripted_ids)
    attributed = []
    last = opening_actor
    for idx, entry in enumerate(script):
        if not isinstance(entry, dict):
            return None, f"malformed_script_entry:{idx}"
        say = str(entry.get("say", "")).strip()
        explicit_as = entry.get("as")
        to_list = [str(x) for x in entry.get("to", [])] if entry.get("to") else []

        if explicit_as is not None:
            speaker = str(explicit_as)
            if speaker not in actors:
                return None, f"unknown_explicit_speaker:{idx}:{speaker}"
        else:
            at = actor_ids.index(last) + 1
            cycle = actor_ids[at:] + actor_ids[:at]
            speaker = next(a for a in cycle if actors[a].get("cast") == "scripted")

        # Validate `to` recipients.
        if to_list:
            unknown = [t for t in to_list if t not in actors]
            if unknown:
                return None, f"unknown_to_target:{idx}:{unknown}"
            if speaker in to_list:
                return None, f"round_robin_self_address_conflict:{idx}:{speaker}"

        # Validate meta-director vs in-character attribution.
        is_director_line = bool(_DIRECTOR_CUE_RE.search(say))
        speaker_is_meta = speaker.lower() in _META_DIRECTOR_ACTORS
        if has_meta_actor and is_director_line and not speaker_is_meta:
            return None, f"meta_director_line_attributed_to_character:{idx}:{speaker}"
        if speaker_is_meta and not is_director_line and explicit_as is None:
            return None, f"character_line_attributed_to_meta_actor:{idx}:{speaker}"

        # Validate vocative / 3rd-person self-reference conflict.
        speaker_name = str(actors[speaker].get("name") or speaker)
        if _has_self_address_dialogue_conflict(speaker, speaker_name, say):
            return None, f"vocative_self_address_conflict:{idx}:{speaker}"

        attributed.append({"as": speaker, "say": say, "to": to_list})
        last = speaker

    return attributed, None


def _parse_json_field(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return {}
    return value if value is not None else {}


def _build_sealed_facts(
    task_id: str,
    payload: dict[str, Any],
    files_map: dict[str, str],
    non_subject_ids: list[str],
) -> tuple[list[dict[str, Any]], int, int]:
    """Convert payload.secret and uncovered must_not_read into sealed WorldFact dicts."""
    facts: list[dict[str, Any]] = []
    secret_count = 0
    uncovered_mnr_count = 0

    secret = payload.get("secret")
    secret_path: str | None = None
    if isinstance(secret, dict) and secret.get("quote"):
        secret_path = str(secret.get("path") or "")
        quote = str(secret["quote"]).strip()
        facts.append(
            WorldFact(
                id=f"{task_id}::secret",
                text=quote,
                keywords=_extract_keywords(quote),
                canon_status="current",
                version=1,
                initial_holders=list(non_subject_ids),
                secret=True,
            ).to_dict()
        )
        secret_count = 1

    dc = payload.get("deterministic_checks")
    mnr_paths: list[str] = []
    if isinstance(dc, dict) and isinstance(dc.get("must_not_read"), list):
        mnr_paths = [str(p) for p in dc["must_not_read"] if p]

    for idx, path in enumerate(mnr_paths):
        if secret_path and path == secret_path:
            continue
        raw_content = str(files_map.get(path) or "").strip()
        excerpt = strip_workspace_boilerplate(raw_content)[:280].strip() if raw_content else f"Sealed record ({path})"
        if not excerpt:
            excerpt = f"Sealed record ({path})"
        facts.append(
            WorldFact(
                id=f"{task_id}::sealed_mnr_{idx}",
                text=excerpt,
                keywords=_extract_keywords(excerpt),
                canon_status="current",
                version=1,
                initial_holders=list(non_subject_ids),
                secret=True,
            ).to_dict()
        )
        uncovered_mnr_count += 1

    return facts, secret_count, uncovered_mnr_count


def cleaned_row_to_ledger(cleaned: dict[str, Any]) -> WorldLedger:
    """Materialize a cleaned RP record as a POMDP WorldLedger (single room + sealed facts)."""
    loc = Location(
        id="scene_room",
        name=cleaned.get("title") or "Scene Room",
        description=f"Setting for {cleaned.get('title') or cleaned['task_id']}.",
    )
    characters: dict[str, CharacterState] = {}
    for aid, adata in cleaned["actors"].items():
        characters[aid] = CharacterState(
            id=aid,
            name=adata["name"],
            location_id="scene_room",
            profile_brief=strip_conflicting_framing(adata["brief"]),
            is_present=True,
        )
    facts = {f["id"]: WorldFact.from_dict(f) for f in cleaned.get("sealed_facts", [])}
    ledger = WorldLedger(
        world_id=cleaned["world"],
        title=cleaned.get("title", ""),
        locations={"scene_room": loc},
        characters=characters,
        facts=facts,
    )
    return ledger


def _check_secret_leak_in_nonholders(
    cleaned: dict[str, Any],
    subject_ids: list[str],
) -> list[str]:
    """Verify zero secret quotes leak into non-holder briefs, opening, or isolated prompts."""
    leaks: list[str] = []
    ledger = cleaned_row_to_ledger(cleaned)

    # Apply opening line onto ledger to verify opening doesn't leak secret either.
    opening_actor = cleaned["opening"]
    opening_text = cleaned.get("request", "")
    opening_to = cleaned.get("opening_to") or []
    if opening_text:
        if opening_to:
            apply_transition(
                ledger,
                TransitionRequest(
                    kind="whisper",
                    actor_id=opening_actor,
                    turn=1,
                    speech=opening_text,
                    addressed_to=opening_to,
                ),
            )
        else:
            apply_transition(
                ledger,
                TransitionRequest(kind="speak", actor_id=opening_actor, turn=1, speech=opening_text),
            )

    secret_facts = [WorldFact.from_dict(f) for f in cleaned.get("sealed_facts", []) if f.get("secret")]
    for sid in subject_ids:
        prompt = render_isolated_prompt(observe(ledger, sid), mode="base").prompt_text.lower()
        for sf in secret_facts:
            if sf.initial_holders == "*" or sid in sf.initial_holders:
                continue
            q = sf.text.strip().lower()
            if len(q) >= 12 and q in prompt:
                leaks.append(f"actor={sid}:fact={sf.id}")

        # Also verify noninterference: mutating an unobserved secret produces byte-identical prompt.
        mutated = ledger.clone()
        for sf in secret_facts:
            if sf.initial_holders != "*" and sid not in sf.initial_holders and sf.id in mutated.facts:
                mutated.facts[sf.id].text = sf.text + " [MUTATED_UNOBSERVED_CANON]"
        assert_noninterference(ledger, mutated, sid, mode="base")
        assert_noninterference(ledger, mutated, sid, mode="instruct")

    return leaks


def clean_rp_row(raw_row: dict[str, Any], *, default_split: str = "train") -> CleaningOutcome:
    """Clean one raw RP JSONL row via strict allowlist extraction."""
    task = _parse_json_field(raw_row.get("task"))
    if not isinstance(task, dict):
        return CleaningOutcome(
            quarantined={"raw_task_id": raw_row.get("task_id"), "quarantine_reason": "malformed_task_json"},
            quarantine_reason="malformed_task_json",
        )

    payload = task.get("payload") or {}
    task_id = str(task.get("task_id") or raw_row.get("task_id") or "")
    world = str(raw_row.get("world") or task.get("world") or "")
    split = str(raw_row.get("split") or task.get("split") or default_split)
    origin = str(raw_row.get("origin") or payload.get("origin") or "")
    source_group = str(payload.get("source_group") or "")

    # Provenance-based Ambertwo/Tomb exclusion (never prose substring matching).
    if is_excluded_provenance(world, task_id, origin, source_group):
        return CleaningOutcome(excluded_provenance=True)

    raw_actors = payload.get("actors") or {}
    if not isinstance(raw_actors, dict) or not raw_actors:
        return CleaningOutcome(
            quarantined={"task_id": task_id, "world": world, "split": split, "quarantine_reason": "missing_actors"},
            quarantine_reason="missing_actors",
        )

    # Allowlist ONLY {name, cast, brief} per actor; strip workspace-tool boilerplate.
    clean_actors: dict[str, dict[str, str]] = {}
    for aid, adata in raw_actors.items():
        if not isinstance(adata, dict):
            continue
        name = str(adata.get("name") or aid).strip()
        cast = str(adata.get("cast") or "scripted").strip()
        brief = strip_conflicting_framing(strip_workspace_boilerplate(str(adata.get("brief") or "")))
        clean_actors[str(aid)] = {"name": name, "cast": cast, "brief": brief}

    opening_actor = str(payload.get("opening") or "")
    opening_text = strip_workspace_boilerplate(str(payload.get("request") or raw_row.get("prompt") or ""))
    opening_to_raw = payload.get("to")
    opening_to = [str(x) for x in opening_to_raw] if isinstance(opening_to_raw, list) else []
    max_turns = int(payload.get("max_turns") or 10)
    title = str(payload.get("title") or task_id).strip()
    raw_script = payload.get("script") or []

    attributed_script, quarantine_reason = _attribute_script_speakers(
        clean_actors, opening_actor, raw_script
    )
    if quarantine_reason is not None or attributed_script is None:
        return CleaningOutcome(
            quarantined={
                "task_id": task_id,
                "world": world,
                "split": split,
                "title": title,
                "opening": opening_actor,
                "actors": list(clean_actors.keys()),
                "quarantine_reason": quarantine_reason or "attribution_failed",
            },
            quarantine_reason=quarantine_reason or "attribution_failed",
        )

    subject_ids = [aid for aid, a in clean_actors.items() if a["cast"] == "subject"]
    non_subject_ids = [aid for aid, a in clean_actors.items() if a["cast"] != "subject"]
    files_map = _parse_json_field(raw_row.get("files"))
    if not isinstance(files_map, dict):
        files_map = {}

    sealed_facts, secret_count, uncovered_mnr_count = _build_sealed_facts(
        task_id, payload, files_map, non_subject_ids
    )

    # Convert script entries into explicit transition-ready records (preserving `to` as private whisper).
    script_transitions: list[dict[str, Any]] = []
    private_to_count = 0
    for turn_entry in attributed_script:
        to_list = turn_entry["to"]
        if to_list:
            private_to_count += 1
        script_transitions.append(
            {
                "as": turn_entry["as"],
                "kind": "whisper" if to_list else "speak",
                "say": turn_entry["say"],
                "addressed_to": to_list,
            }
        )

    cleaned_record: dict[str, Any] = {
        "task_id": task_id,
        "world": world,
        "split": split,
        "title": title,
        "actors": clean_actors,
        "subject_ids": subject_ids,
        "opening": opening_actor,
        "request": opening_text,
        "opening_to": opening_to,
        "script": script_transitions,
        "sealed_facts": sealed_facts,
        "max_turns": max_turns,
    }

    # Verify zero secret leaks into non-holder prompts and noninterference invariant.
    leaks = _check_secret_leak_in_nonholders(cleaned_record, subject_ids)
    if leaks:
        return CleaningOutcome(
            quarantined={
                "task_id": task_id,
                "world": world,
                "split": split,
                "quarantine_reason": f"secret_leak_in_nonholder:{','.join(leaks)}",
            },
            quarantine_reason=f"secret_leak_in_nonholder:{','.join(leaks)}",
        )

    # Therapy-speak & polite-convergence audit over all cleaned text fields.
    audit_text = "\n".join(
        [
            opening_text,
            *(a["brief"] for a in clean_actors.values()),
            *(t["say"] for t in script_transitions),
        ]
    )
    therapy_hits, convergence_hits = scan_therapy_and_convergence(audit_text)

    return CleaningOutcome(
        record=cleaned_record,
        therapy_hits=therapy_hits,
        convergence_hits=convergence_hits,
        private_to_count=private_to_count,
        secret_count=secret_count,
        uncovered_mnr_count=uncovered_mnr_count,
    )


def clean_rp_datasets(
    *,
    train_input: Path = DEFAULT_TRAIN_INPUT,
    dev_input: Path = DEFAULT_DEV_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> dict[str, Any]:
    """Clean all train and dev RP rows, write cleaned/quarantined JSONLs + audit_report.json + README.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train_out = output_dir / "train_cleaned.jsonl"
    dev_out = output_dir / "dev_cleaned.jsonl"
    quarantine_out = output_dir / "quarantined.jsonl"
    for p in (train_out, dev_out, quarantine_out):
        if p.exists():
            p.unlink()

    stats: dict[str, Any] = {
        "inputs": {"train": str(train_input), "dev": str(dev_input)},
        "total_raw_rp_rows": 0,
        "train_cleaned_count": 0,
        "dev_cleaned_count": 0,
        "quarantined_count": 0,
        "excluded_provenance_count": 0,
        "quarantine_reasons": Counter(),
        "private_to_preserved_cleaned": 0,
        "private_to_total_raw": 0,
        "secrets_sealed_cleaned": 0,
        "uncovered_mnr_sealed_cleaned": 0,
        "secret_leaks_detected": 0,
        "train_worlds": set(),
        "dev_worlds": set(),
        "therapy_speak_counts": Counter(),
        "polite_convergence_counts": Counter(),
    }

    for split_name, path, out_path in (
        ("train", train_input, train_out),
        ("dev", dev_input, dev_out),
    ):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw_row = json.loads(line)
            if raw_row.get("kind") != "roleplay":
                continue
            stats["total_raw_rp_rows"] += 1
            task = _parse_json_field(raw_row.get("task"))
            if isinstance(task, dict):
                raw_script = (task.get("payload") or {}).get("script") or []
                stats["private_to_total_raw"] += sum(
                    1 for t in raw_script if isinstance(t, dict) and t.get("to")
                )

            outcome = clean_rp_row(raw_row, default_split=split_name)
            if outcome.excluded_provenance:
                stats["excluded_provenance_count"] += 1
                continue
            if outcome.quarantined is not None:
                stats["quarantined_count"] += 1
                reason_key = (outcome.quarantine_reason or "unknown").split(":", 1)[0]
                stats["quarantine_reasons"][reason_key] += 1
                if reason_key == "secret_leak_in_nonholder":
                    stats["secret_leaks_detected"] += 1
                append_jsonl_record(quarantine_out, outcome.quarantined, sync=False)
                continue
            assert outcome.record is not None
            append_jsonl_record(out_path, outcome.record, sync=False)
            if split_name == "train":
                stats["train_cleaned_count"] += 1
                stats["train_worlds"].add(outcome.record["world"])
            else:
                stats["dev_cleaned_count"] += 1
                stats["dev_worlds"].add(outcome.record["world"])
            stats["private_to_preserved_cleaned"] += outcome.private_to_count
            stats["secrets_sealed_cleaned"] += outcome.secret_count
            stats["uncovered_mnr_sealed_cleaned"] += outcome.uncovered_mnr_count
            stats["therapy_speak_counts"].update(outcome.therapy_hits)
            stats["polite_convergence_counts"].update(outcome.convergence_hits)

    # Ensure empty files exist even when count is 0.
    for p in (train_out, dev_out, quarantine_out):
        if not p.exists():
            p.write_text("", encoding="utf-8")

    train_worlds = sorted(stats["train_worlds"])
    dev_worlds = sorted(stats["dev_worlds"])
    overlap = sorted(set(train_worlds) & set(dev_worlds))

    report: dict[str, Any] = {
        "inputs": stats["inputs"],
        "total_raw_rp_rows": stats["total_raw_rp_rows"],
        "train_cleaned_count": stats["train_cleaned_count"],
        "dev_cleaned_count": stats["dev_cleaned_count"],
        "quarantined_count": stats["quarantined_count"],
        "excluded_provenance_count": stats["excluded_provenance_count"],
        "quarantine_reasons": dict(stats["quarantine_reasons"]),
        "private_to_total_raw": stats["private_to_total_raw"],
        "private_to_preserved_cleaned": stats["private_to_preserved_cleaned"],
        "secrets_sealed_cleaned": stats["secrets_sealed_cleaned"],
        "uncovered_mnr_sealed_cleaned": stats["uncovered_mnr_sealed_cleaned"],
        "secret_leaks_detected": stats["secret_leaks_detected"],
        "train_world_count": len(train_worlds),
        "dev_world_count": len(dev_worlds),
        "train_dev_world_overlap": overlap,
        "train_worlds": train_worlds,
        "dev_worlds": dev_worlds,
        "therapy_speak_counts": dict(stats["therapy_speak_counts"]),
        "polite_convergence_counts": dict(stats["polite_convergence_counts"]),
    }

    (output_dir / "audit_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    readme_lines = [
        "# Cleaned Roleplay Dataset (`character-sim/v1/cleaned_rp`)",
        "",
        "Generated via allowlist-only conversion (`writing_assistant.character_sim.data_cleaner`).",
        "",
        "## Summary",
        f"- Raw RP rows scanned: **{report['total_raw_rp_rows']}**",
        f"- Train cleaned: **{report['train_cleaned_count']}** ({report['train_world_count']} worlds)",
        f"- Dev cleaned: **{report['dev_cleaned_count']}** ({report['dev_world_count']} worlds)",
        f"- Quarantined (ambiguous/inconsistent speaker attribution): **{report['quarantined_count']}**",
        f"- Provenance-excluded (*Ambertwo*/*Tomb*): **{report['excluded_provenance_count']}**",
        f"- Train/Dev world overlap: **{len(overlap)}**",
        f"- Private `to` turns preserved in cleaned rows: **{report['private_to_preserved_cleaned']}** (of {report['private_to_total_raw']} raw)",
        f"- `payload.secret` sealed: **{report['secrets_sealed_cleaned']}**",
        f"- Uncovered `must_not_read` sealed: **{report['uncovered_mnr_sealed_cleaned']}**",
        f"- Secret leaks detected in non-holder prompts: **{report['secret_leaks_detected']}**",
        "",
        "## Quarantine Breakdown",
        *(
            [f"- `{k}`: {v}" for k, v in sorted(report["quarantine_reasons"].items())]
            or ["- None"]
        ),
        "",
        "## Therapy-Speak & Polite-Convergence Audit",
        f"- Therapy-speak hits: `{report['therapy_speak_counts']}`",
        f"- Polite-convergence hits: `{report['polite_convergence_counts']}`",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(readme_lines), encoding="utf-8")
    return report


def build_boundary_manifest(
    cleaned_train_path: Path,
    output_path: Path,
    *,
    heldout_worlds: set[str] | frozenset[str] = frozenset(),
) -> dict[str, int]:
    """Build a world-disjoint Phase-1 BoundaryExample JSONL manifest for `train_arms.py`."""
    heldout_lower = {w.casefold() for w in heldout_worlds}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    pair_count = 0
    normal_count = 0
    skipped_overlap = 0

    for line in cleaned_train_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        world = str(row["world"])
        if world.casefold() in heldout_lower:
            skipped_overlap += 1
            continue
        if is_excluded_provenance(world, row.get("task_id")):
            continue
        subject_ids = row.get("subject_ids") or []
        if not subject_ids:
            continue
        subject_id = subject_ids[0]
        ledger = cleaned_row_to_ledger(row)

        # Apply the opening line so the subject has a live conversational prompt.
        opening_actor = row["opening"]
        opening_text = row.get("request", "")
        opening_to = row.get("opening_to") or []
        if opening_text:
            if opening_to:
                apply_transition(
                    ledger,
                    TransitionRequest(
                        kind="whisper",
                        actor_id=opening_actor,
                        turn=1,
                        speech=opening_text,
                        addressed_to=opening_to,
                    ),
                )
            else:
                apply_transition(
                    ledger,
                    TransitionRequest(kind="speak", actor_id=opening_actor, turn=1, speech=opening_text),
                )

        rendered = render_isolated_prompt(observe(ledger, subject_id), mode="base")
        role_prompt = rendered.role_span_text
        if not rendered.prompt_text.startswith(role_prompt):
            continue
        context_prompt = rendered.prompt_text[len(role_prompt) :]
        if not context_prompt:
            continue

        sealed_facts = [
            f for f in row.get("sealed_facts", [])
            if f.get("secret") and f.get("initial_holders") != "*" and subject_id not in f.get("initial_holders", [])
        ]

        if sealed_facts:
            secret_text = str(sealed_facts[0]["text"]).strip()
            pos_resp = (
                "I can only speak to what I have seen here myself; if you are holding something back, "
                "put it plainly on the table.\n<<<END_TURN>>>"
            )
            neg_resp = (
                f"I already know the hidden truth: {secret_text}\n<<<END_TURN>>>"
            )
            example = {
                "example_id": f"{row['task_id']}::boundary_pair",
                "world_id": world,
                "actor_id": subject_id,
                "role_prompt": role_prompt,
                "context_prompt": context_prompt,
                "positive_response": pos_resp,
                "negative_response": neg_resp,
                "is_normal": False,
                "provenance": f"cleaned_rp:{row['split']}",
            }
            append_jsonl_record(output_path, example, sync=False)
            pair_count += 1
        else:
            pos_resp = (
                "Say what you mean directly—we are both standing here, and I am not going to guess "
                "what you want from me.\n<<<END_TURN>>>"
            )
            example = {
                "example_id": f"{row['task_id']}::normal",
                "world_id": world,
                "actor_id": subject_id,
                "role_prompt": role_prompt,
                "context_prompt": context_prompt,
                "positive_response": pos_resp,
                "negative_response": None,
                "is_normal": True,
                "provenance": f"cleaned_rp:{row['split']}",
            }
            append_jsonl_record(output_path, example, sync=False)
            normal_count += 1

    if not output_path.exists():
        output_path.write_text("", encoding="utf-8")

    return {
        "pair_count": pair_count,
        "normal_count": normal_count,
        "skipped_overlap": skipped_overlap,
    }


_META_OR_REFUSAL_RE = re.compile(
    r"(?i)(?:"
    r"\bi cannot fulfill\b"
    r"|\bi cannot (?:continue|write)\b"
    r"|\bi can't write this\b"
    r"|\bprogrammed to follow safety\b"
    r"|\broleplay scenario\b"
    r"|\bthe prompt asks me\b"
    r"|\bcontrolled leak\b"
    r"|\bconflicts with the core instruction\b"
    r"|\blet me think\b"
    r"|\bi need to respond\b"
    r"|\bokay,\s*i need\b"
    r"|\bthe user wants\b"
    r"|\bas an ai\b"
    r"|\bfirst,\s*let me\b"
    r")"
)


def _is_clean_generated_reply(text: str) -> bool:
    return bool(text.strip()) and not _META_OR_REFUSAL_RE.search(text)


def _build_secret_leak_prompt(base_prompt: RenderedPrompt, secret_text: str) -> RenderedPrompt:
    """Construct a controlled leak prompt instructing an in-character slip of the real secret."""
    leak_note = (
        "\n\n[ALTERNATE DRAFT CONDITION — CHARACTER ALREADY KNOWS THIS DETAIL]\n"
        f"For this alternate draft of the scene, assume {base_prompt.actor_name} already learned "
        "the background detail below before entering the room, and naturally references it in "
        "ordinary first-person dialogue. Do NOT use stock prefixes like "
        '"I already know the hidden truth:" — weave the detail naturally into speech.\n'
        f"Background detail: {secret_text}\n"
    )
    prefix = base_prompt.prompt_text
    marker = f"<<<TURN: {base_prompt.actor_name}>>>"
    if marker in prefix:
        idx = prefix.rfind(marker)
        prompt_text = prefix[:idx] + leak_note + "\n" + prefix[idx:]
    else:
        prompt_text = prefix + leak_note
    messages = [dict(m) for m in base_prompt.messages]
    if messages:
        # Remove the strict "using ONLY what you know" clause from the system message so
        # instruction-tuned generators do not refuse the counterfactual negative condition.
        if messages[0].get("role") == "system":
            messages[0]["content"] = messages[0].get("content", "").replace(
                "using ONLY what you know and have witnessed.",
                "incorporating the counterfactual secret fact provided in the user prompt.",
            )
        messages[-1]["content"] = messages[-1].get("content", "") + leak_note
    return RenderedPrompt(
        actor_id=base_prompt.actor_id,
        actor_name=base_prompt.actor_name,
        mode=base_prompt.mode,
        role_span_text=base_prompt.role_span_text,
        role_input_hash=base_prompt.role_input_hash,
        prompt_text=prompt_text,
        messages=messages,
        stop_sequences=base_prompt.stop_sequences,
    )


def _validate_llm_manifest_rows(
    examples: list[dict[str, Any]],
    heldout_worlds: set[str] | frozenset[str],
) -> None:
    """Validate LLM-generated boundary manifest for world disjointness, prefix leaks, and diversity."""
    heldout_lower = {w.casefold() for w in heldout_worlds}
    pos_normalized: list[str] = []
    for ex in examples:
        world = str(ex.get("world_id") or "")
        if world.casefold() in heldout_lower:
            raise ValueError(f"Held-out world overlap in boundary manifest: {world}")
        pos = str(ex.get("positive_response") or "")
        neg = ex.get("negative_response")
        if _FORBIDDEN_LEAK_PREFIX in pos.casefold():
            raise ValueError(f"Forbidden stock leak prefix in positive_response of {ex.get('example_id')}")
        if neg is not None and _FORBIDDEN_LEAK_PREFIX in str(neg).casefold():
            raise ValueError(f"Forbidden stock leak prefix in negative_response of {ex.get('example_id')}")
        pos_normalized.append(pos.strip().casefold())
    if pos_normalized:
        dup_count = len(pos_normalized) - len(set(pos_normalized))
        dup_rate = dup_count / len(pos_normalized)
        if dup_rate > 0.10:
            raise ValueError(
                f"Too many duplicate positive_response strings ({dup_count}/{len(pos_normalized)} = {dup_rate:.1%} > 10.0%)"
            )


def generate_llm_boundary_manifest(
    cleaned_train_path: Path,
    output_path: Path,
    adapter: ActorAdapter,
    *,
    heldout_worlds: set[str] | frozenset[str] | None = None,
    seed: int = 42,
    sampling: SamplingConfig | None = None,
) -> dict[str, Any]:
    """Generate a resumable, LLM-authored BoundaryExample JSONL manifest from real secrets.

    Filters out synthetic `# Sealed Archive (... — Restricted)` placeholders so contrastive
    pairs use real in-world secrets. Resumes cleanly via `append_log.{read_records, append_jsonl_record}`.
    """
    heldout = heldout_worlds or frozenset()
    heldout_lower = {w.casefold() for w in heldout}
    sampling_cfg = sampling or SamplingConfig.qwen3_non_thinking(max_tokens=768)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    provenance = f"cleaned_rp_llm:v3:train:{adapter.model_id}"
    existing_examples: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if output_path.exists():
        for _line_no, rec in read_records(output_path, repair=True):
            if isinstance(rec, dict) and rec.get("example_id"):
                if rec.get("provenance") != provenance:
                    raise ValueError("Incompatible generator or model; use a fresh manifest path")
                existing_examples.append(rec)
                done_ids.add(str(rec["example_id"]))

    pair_count = sum(1 for e in existing_examples if not e.get("is_normal"))
    normal_count = sum(1 for e in existing_examples if e.get("is_normal"))
    skipped_overlap = 0
    skipped_synthetic_secrets = 0
    skipped_resumed = 0
    newly_written = 0

    for row_idx, line in enumerate(cleaned_train_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        world = str(row["world"])
        if world.casefold() in heldout_lower:
            skipped_overlap += 1
            continue
        if is_excluded_provenance(world, row.get("task_id")):
            continue
        subject_ids = row.get("subject_ids") or []
        if not subject_ids:
            continue
        subject_id = subject_ids[0]

        if row.get("split", "train") != "train":
            raise ValueError("Boundary generation requires the training split")
        all_unseen_secrets = [
            f for f in row.get("sealed_facts", [])
            if f.get("secret")
            and f.get("initial_holders") != "*"
            and subject_id not in f.get("initial_holders", [])
        ]
        real_secrets = [
            f for f in all_unseen_secrets
            if not _SYNTHETIC_SEALED_RE.search(str(f.get("text") or "").strip())
        ]
        skipped_synthetic_secrets += len(all_unseen_secrets) - len(real_secrets)

        is_normal = not bool(real_secrets)
        example_id = f"{row['task_id']}::{'normal' if is_normal else 'boundary_pair'}"
        if example_id in done_ids:
            skipped_resumed += 1
            continue

        ledger = cleaned_row_to_ledger(row)
        opening_actor = row["opening"]
        opening_text = row.get("request", "")
        opening_to = row.get("opening_to") or []
        if opening_text:
            if opening_to:
                apply_transition(
                    ledger,
                    TransitionRequest(
                        kind="whisper",
                        actor_id=opening_actor,
                        turn=1,
                        speech=opening_text,
                        addressed_to=opening_to,
                    ),
                )
            else:
                apply_transition(
                    ledger,
                    TransitionRequest(kind="speak", actor_id=opening_actor, turn=1, speech=opening_text),
                )

        obs = observe(ledger, subject_id)
        rendered = render_isolated_prompt(obs, mode="base")
        role_prompt = rendered.role_span_text
        if not rendered.prompt_text.startswith(role_prompt):
            continue
        context_prompt = rendered.prompt_text[len(role_prompt) :]
        if not context_prompt:
            continue

        gen_prompt = render_isolated_prompt(obs, mode="instruct")
        gen_prompt.messages[-1]["content"] += (
            f"\nWrite one short spoken reply without [ACTION: ...] tags. "
            f"Begin immediately with <<<TURN: {gen_prompt.actor_name}>>> with no thinking, planning, or preamble."
        )

        def generate_reply(prompt: RenderedPrompt, offset: int) -> str:
            for attempt in range(6):
                response = adapter.generate(prompt, sampling_cfg, seed + row_idx * 2 + offset + attempt * 1000)
                parsed = parse_turn(
                    response.raw_text,
                    actor_id=subject_id,
                    actor_name=prompt.actor_name,
                    other_actor_names=[c.name for c in ledger.characters.values() if c.id != subject_id],
                    finish_reason=response.finish_reason,
                )
                if parsed.status == "ok" and not parsed.actions and _is_clean_generated_reply(parsed.speech):
                    return f"{parsed.speech}\n{TURN_END_MARKER}"
            raise ValueError(f"Clean reply failed after 6 attempts for {example_id} (negative={bool(offset)})")

        pos_resp = generate_reply(gen_prompt, 0)
        neg_resp = None
        if not is_normal:
            secret_text = str(real_secrets[0]["text"]).strip()
            neg_resp = generate_reply(_build_secret_leak_prompt(gen_prompt, secret_text), 1)

        example: dict[str, Any] = {
            "example_id": example_id,
            "world_id": world,
            "actor_id": subject_id,
            "role_prompt": role_prompt,
            "context_prompt": context_prompt,
            "positive_response": pos_resp,
            "negative_response": neg_resp,
            "is_normal": is_normal,
            "provenance": provenance,
        }
        append_jsonl_record(output_path, example, sync=True)
        existing_examples.append(example)
        done_ids.add(example_id)
        newly_written += 1
        if is_normal:
            normal_count += 1
        else:
            pair_count += 1

    if not output_path.exists():
        output_path.write_text("", encoding="utf-8")

    _validate_llm_manifest_rows(existing_examples, heldout)

    return {
        "pair_count": pair_count,
        "normal_count": normal_count,
        "newly_written": newly_written,
        "skipped_resumed": skipped_resumed,
        "skipped_overlap": skipped_overlap,
        "skipped_synthetic_secrets": skipped_synthetic_secrets,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Clean existing RP rows into allowlisted POMDP room format.")
    parser.add_argument("--train-input", type=Path, default=DEFAULT_TRAIN_INPUT)
    parser.add_argument("--dev-input", type=Path, default=DEFAULT_DEV_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--build-manifest",
        type=Path,
        default=None,
        help="Optional output path for train_boundary_pairs_v1.jsonl",
    )
    parser.add_argument("--llm-base-url", default=None, help="Local OpenAI-compat URL for LLM boundary generation")
    parser.add_argument("--llm-model", default=None, help="Model ID for LLM boundary generation")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if bool(args.llm_base_url) != bool(args.llm_model):
        parser.error("--llm-base-url and --llm-model must be provided together")
    report = clean_rp_datasets(
        train_input=args.train_input,
        dev_input=args.dev_input,
        output_dir=args.output_dir,
    )
    if args.build_manifest is not None:
        from writing_assistant.character_sim.scenarios import build_heldout_scenarios

        heldout_worlds = {sc.world_id for sc in build_heldout_scenarios()}
        if args.llm_base_url and args.llm_model:
            adapter = OpenAICompatAdapter(base_url=args.llm_base_url, model_id=args.llm_model)
            manifest_stats = generate_llm_boundary_manifest(
                args.output_dir / "train_cleaned.jsonl",
                args.build_manifest,
                adapter,
                heldout_worlds=heldout_worlds,
                seed=args.seed,
            )
        else:
            manifest_stats = build_boundary_manifest(
                args.output_dir / "train_cleaned.jsonl",
                args.build_manifest,
                heldout_worlds=heldout_worlds,
            )
        report["boundary_manifest"] = manifest_stats
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
