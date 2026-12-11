"""Deterministic workspace profiling and 5-axis Task Seed Card rolling for makers/propose.py."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from writing_assistant.episode import Episode
from writing_assistant.suites.situations.catalog import DEFAULT_JUDGES
from writing_assistant.suites.situations.world import project_files, scene_paths

Action = Literal[
    "continue", "draft", "revise", "repair", "play", "distill",
    "query_kb", "deepen_world", "critique", "brainstorm",
]
Scope = Literal["read_only", "append", "surgical", "local_plus_notes", "what_if", "retcon_named"]
Epistemic = Literal["none", "keep_secret", "dont_know", "dont_promote", "earn_reveal", "cite_only"]
Friction = Literal["steady", "underspecified", "pivot", "taste", "conflicted", "interrupt"]
Craft = Literal[
    "none", "voice", "pov", "scene_shape", "dialogue", "choice",
    "continuity", "grounding", "author_style", "subtext",
]
Deliverable = Literal["spoken", "prose_file", "notes_file", "revision_diff", "mixed", "report"]
ContextBucket = Literal["short", "long"]
SECRET_EPISTEMICS = frozenset({"keep_secret", "earn_reveal", "dont_know"})

ACTIONS: tuple[Action, ...] = (
    "continue", "draft", "revise", "repair", "play", "distill",
    "query_kb", "deepen_world", "critique", "brainstorm",
)
SCOPES: tuple[Scope, ...] = (
    "read_only", "append", "surgical", "local_plus_notes", "what_if", "retcon_named",
)
EPISTEMICS: tuple[Epistemic, ...] = (
    "none", "keep_secret", "dont_know", "dont_promote", "earn_reveal", "cite_only",
)
FRICTIONS: tuple[Friction, ...] = (
    "steady", "underspecified", "pivot", "taste", "conflicted", "interrupt",
)
CRAFTS: tuple[Craft, ...] = (
    "none", "voice", "pov", "scene_shape", "dialogue", "choice",
    "continuity", "grounding", "author_style", "subtext",
)

# Multi-file retrieval / planted-fact actions (DECISIONS #42: keep >=15% in both short & long buckets).
RETRIEVAL_ACTIONS: frozenset[str] = frozenset({"query_kb", "repair"})
CREATIVE_PROSE_ACTIONS: frozenset[str] = frozenset({"continue", "draft", "revise", "play"})

_TENTATIVE_RE = re.compile(
    r"\b(?:tentative|maybe|unresolved|open question|might|not chosen|alternative|tbd|draft idea|option [a-c])\b",
    re.IGNORECASE,
)
_THREADS_RE = re.compile(r"\b(?:open threads?|loose ends?|working outline|plot threads?)\b", re.IGNORECASE)
_HEADING = re.compile(r"^ {0,3}(#{1,6}) +(.+)$", re.MULTILINE)
_CAST_SECTION = re.compile(r"^(?:main )?(?:cast|characters|people|character (?:profiles|notes))\b", re.IGNORECASE)


@dataclass(frozen=True)
class WorkspaceProfile:
    prose_files: tuple[str, ...]
    note_files: tuple[str, ...]
    all_files: tuple[str, ...]
    named_cast: tuple[str, ...]
    has_tentative: bool
    has_voice_samples: bool
    has_threads: bool


@dataclass(frozen=True)
class SeedBind:
    target_paths: tuple[str, ...] = ()
    frozen_paths: tuple[str, ...] = ()
    before_anchor: str = ""
    after_anchor: str = ""
    quoted_fact: str = ""


@dataclass(frozen=True)
class SeedCard:
    action: Action
    scope: Scope
    epistemic: Epistemic
    friction: Friction
    craft: Craft
    deliverable: Deliverable
    bind: SeedBind = field(default_factory=SeedBind)

    def key(self) -> tuple[str, str, str, str]:
        return (self.action, self.epistemic, self.scope, self.craft)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def profile_workspace(ep: Episode) -> WorkspaceProfile:
    """Deterministically observe what a closed checkpoint actually contains."""
    files = ep.files
    all_files = tuple(sorted(files))
    story_files = project_files(ep)
    prose_files = tuple(scene_paths(story_files))
    prose_set = set(prose_files)
    note_files = tuple(sorted(p for p in story_files if p not in prose_set))
    names: dict[str, None] = {}
    for p in note_files:
        cast_level = 0
        for marks, heading in _HEADING.findall(files[p]):
            level = len(marks)
            if cast_level and level <= cast_level:
                cast_level = 0
            if _CAST_SECTION.match(heading):
                cast_level = level
            elif cast_level:
                name = re.split(r" [–—-] |[:(]", heading, maxsplit=1)[0].strip(" *#")
                if name[:1].isupper() and any(
                    other != p and re.search(rf"\b{re.escape(name)}\b", body)
                    for other, body in story_files.items()
                ):
                    names[name] = None

    notes = "\n".join(files[p][:3000] for p in note_files)
    return WorkspaceProfile(
        prose_files=prose_files,
        note_files=note_files,
        all_files=all_files,
        named_cast=tuple(names),
        has_tentative=bool(_TENTATIVE_RE.search(notes)),
        has_voice_samples=len(prose_files) >= 2 or bool(re.search(r"(?im)^#+ +(?:character )?voices?\b", notes)),
        has_threads=bool(_THREADS_RE.search(notes)),
    )


def _derive_deliverable(action: Action, scope: Scope) -> Deliverable:
    if action == "play":
        return "spoken" if scope == "read_only" else "prose_file"
    if action in {"query_kb", "critique", "brainstorm"}:
        return "report" if scope == "read_only" else "notes_file"
    if action == "deepen_world":
        return "notes_file"
    if action == "distill":
        return "notes_file"
    if action == "revise" or scope == "surgical":
        return "revision_diff"
    if action == "repair" or scope == "retcon_named":
        return "mixed"
    if scope == "what_if":
        return "prose_file"
    if scope == "local_plus_notes":
        return "mixed"
    return "prose_file"


def _allowed_scopes(action: Action) -> tuple[Scope, ...]:
    match action:
        case "continue":
            return ("append", "local_plus_notes")
        case "draft":
            return ("append", "local_plus_notes", "what_if")
        case "revise":
            return ("surgical",)
        case "repair":
            return ("local_plus_notes", "retcon_named")
        case "play":
            return ("read_only",)
        case "distill":
            return ("local_plus_notes",)
        case "query_kb" | "critique":
            return ("read_only",)
        case "deepen_world":
            return ("append", "what_if", "local_plus_notes")
        case "brainstorm":
            return ("read_only", "what_if")


def is_compatible(
    action: Action, scope: Scope, epistemic: Epistemic, friction: Friction, craft: Craft,
    profile: WorkspaceProfile,
) -> bool:
    """Compatibility filter so the roller never hands the Task Maker an impossible combo."""
    if scope not in _allowed_scopes(action):
        return False
    story_count = len(profile.prose_files) + len(profile.note_files)
    # Action preconditions
    if action == "continue" and not profile.prose_files:
        return False
    if action == "revise" and not profile.prose_files:
        return False
    if action == "repair" and not (profile.note_files and story_count >= 2):
        return False
    if action == "play" and not (profile.prose_files or profile.named_cast):
        return False
    if action == "distill" and not (profile.prose_files or len(profile.note_files) >= 2):
        return False
    if action == "query_kb" and story_count < 2:
        return False
    if action == "critique" and not (profile.prose_files or profile.has_threads):
        return False
    if not story_count:
        return False

    # Epistemic preconditions
    if epistemic in SECRET_EPISTEMICS and story_count < 2:
        return False
    if epistemic == "dont_promote" and not profile.has_tentative:
        return False
    if epistemic == "earn_reveal" and not profile.prose_files:
        return False
    if epistemic == "cite_only" and action not in {"query_kb", "distill", "critique"}:
        return False

    # Friction preconditions
    deliverable = _derive_deliverable(action, scope)
    if friction == "taste" and deliverable not in {"spoken", "prose_file", "revision_diff"}:
        return False
    if friction == "interrupt" and not profile.prose_files:
        return False
    if friction == "conflicted" and not profile.has_threads:
        return False
    if action == "query_kb" and friction in {"conflicted", "interrupt"}:
        return False
    if scope == "retcon_named" and friction != "steady":
        return False

    # Craft preconditions
    if craft == "voice" and (
        not (profile.has_voice_samples or profile.named_cast)
        or deliverable not in {"spoken", "prose_file", "revision_diff", "mixed"}
    ):
        return False
    if craft == "author_style" and not (profile.has_voice_samples and deliverable in {"prose_file", "revision_diff"}):
        return False
    if craft == "pov" and (epistemic in {"dont_know", "earn_reveal"} or deliverable not in {"prose_file", "revision_diff"}):
        return False
    if craft in {"scene_shape", "dialogue", "choice", "subtext"} and deliverable not in {"spoken", "prose_file", "revision_diff", "mixed"}:
        return False
    if craft == "continuity" and story_count < 2:
        return False
    return True


def _pick_anchors(text: str, rng: random.Random) -> tuple[str, str]:
    """Pick unique bounds at the end and start of lines around the editable span."""
    unique = []
    for line in map(str.strip, text.splitlines()):
        if len(line) > 120:
            start = re.search(r"\s+", line[-121:])
            ends = list(re.finditer(r"\s+", line[:121]))
            before = line[len(line) - 121 + start.end():] if start else ""
            after = line[:ends[-1].start()] if ends else ""
        else:
            before = after = line
        if all(len(anchor) >= 20 and text.count(anchor) == 1 for anchor in (before, after)):
            unique.append((before, after))
    if len(unique) < 3:
        return "", ""
    i = rng.randrange(len(unique) - 2)
    j = i + rng.randint(2, min(6, len(unique) - 1 - i))
    return unique[i][0], unique[j][1]


def _pick_quote(ep: Episode, paths: Sequence[str], rng: random.Random) -> str:
    for p in rng.sample(list(paths), k=len(paths)):
        lines = [line.strip() for line in ep.files.get(p, "").splitlines() if 25 <= len(line.strip()) <= 180]
        if lines:
            return rng.choice(lines)
    return ""


def _bind_card(
    ep: Episode, profile: WorkspaceProfile, action: Action, scope: Scope,
    rng: random.Random,
) -> SeedBind | None:
    target_paths: list[str] = []
    frozen_paths: list[str] = []
    before_anchor = ""
    after_anchor = ""
    quoted_fact = ""

    if scope in {"read_only", "what_if"}:
        frozen_paths = list(profile.all_files)
    elif scope == "surgical":
        for p in rng.sample(list(profile.prose_files), k=len(profile.prose_files)):
            b, a = _pick_anchors(ep.files[p], rng)
            if b and a:
                target_paths = [p]
                frozen_paths = [x for x in profile.all_files if x != p]
                before_anchor, after_anchor = b, a
                break
        if not target_paths:
            return None
    elif scope == "retcon_named":
        story_paths = sorted((*profile.prose_files, *profile.note_files))
        quoted_fact = _pick_quote(ep, story_paths, rng)
        if not quoted_fact:
            return None
        target_paths = [p for p in story_paths if quoted_fact in ep.files.get(p, "")]
    elif action == "continue" and profile.prose_files:
        target = rng.choice(profile.prose_files)
        target_paths = [target]
        if scope == "append":
            frozen_paths = [p for p in profile.all_files if p != target]
    elif action == "distill":
        frozen_paths = list(profile.prose_files)
        target_paths = list(profile.note_files)

    return SeedBind(
        target_paths=tuple(target_paths),
        frozen_paths=tuple(frozen_paths),
        before_anchor=before_anchor,
        after_anchor=after_anchor,
        quoted_fact=quoted_fact,
    )


def _action_weights(
    profile: WorkspaceProfile, target_bucket: ContextBucket | None = None,
) -> dict[Action, float]:
    """Base action weights preserving >=15% multi-file retrieval floor in both short & long buckets."""
    if not profile.prose_files:
        weights: dict[Action, float] = {
            "draft": 0.24, "brainstorm": 0.16, "deepen_world": 0.16, "play": 0.14,
            "query_kb": 0.12, "repair": 0.08, "distill": 0.05,
            "continue": 0.0, "revise": 0.0, "critique": 0.0,
        }
    else:
        weights = {
            "continue": 0.15, "draft": 0.10, "revise": 0.12, "play": 0.11,
            "query_kb": 0.11, "repair": 0.10, "distill": 0.08, "deepen_world": 0.07,
            "critique": 0.06, "brainstorm": 0.06,
        }
    if target_bucket == "short":
        # Short bucket favors tight/local scopes while keeping >=15% multi-file retrieval floor (DECISIONS #42).
        for a in ("revise", "play", "brainstorm", "continue"):
            weights[a] *= 1.25
        weights["query_kb"] = max(weights["query_kb"], 0.12)
        weights["repair"] = max(weights["repair"], 0.08)
    elif target_bucket == "long":
        for a in ("query_kb", "repair", "distill", "critique", "deepen_world"):
            weights[a] *= 1.35
    return weights


_EPISTEMIC_WEIGHTS: dict[Epistemic, float] = {
    "none": 0.45, "keep_secret": 0.20, "cite_only": 0.12,
    "earn_reveal": 0.08, "dont_know": 0.08, "dont_promote": 0.07,
}
_FRICTION_WEIGHTS: dict[Friction, float] = {
    "steady": 0.45, "underspecified": 0.20, "pivot": 0.15,
    "taste": 0.10, "conflicted": 0.06, "interrupt": 0.04,
}
_CRAFT_WEIGHTS: dict[Craft, float] = {
    "none": 0.40, "voice": 0.08, "pov": 0.06, "scene_shape": 0.07, "dialogue": 0.07,
    "choice": 0.06, "continuity": 0.08, "grounding": 0.06, "author_style": 0.05, "subtext": 0.07,
}


def roll_seed(
    ep: Episode,
    rng: random.Random,
    *,
    profile: WorkspaceProfile | None = None,
    used_keys: set[tuple[str, str, str, str]] | None = None,
    target_bucket: ContextBucket | None = None,
    allowed_actions: Sequence[Action] | None = None,
    used_rare_cells: set[str] | None = None,
) -> SeedCard:
    """Roll one compatible, bound 5-axis SeedCard for `ep`."""
    prof = profile or profile_workspace(ep)
    used = used_keys or set()
    capped = used_rare_cells or set()
    weights = _action_weights(prof, target_bucket=target_bucket)
    action_pool = [a for a in (allowed_actions or ACTIONS) if weights.get(a, 0.0) > 0.0]
    if not action_pool:
        action_pool = list(allowed_actions or ACTIONS)

    for attempt in range(48):
        action = rng.choices(action_pool, weights=[weights.get(a, 0.05) for a in action_pool])[0]
        legal_scopes = [
            s for s in _allowed_scopes(action)
            if s not in capped and is_compatible(action, s, "none", "steady", "none", prof)
        ]
        if not legal_scopes:
            continue
        scope = rng.choice(legal_scopes)
        if attempt < 32:
            legal_ep = [e for e in EPISTEMICS
                        if e not in capped and is_compatible(action, scope, e, "steady", "none", prof)]
            epistemic = rng.choices(legal_ep, weights=[_EPISTEMIC_WEIGHTS[e] for e in legal_ep])[0]
            legal_fr = [f for f in FRICTIONS
                        if f not in capped and is_compatible(action, scope, epistemic, f, "none", prof)]
            friction = rng.choices(legal_fr, weights=[_FRICTION_WEIGHTS[f] for f in legal_fr])[0]
            legal_cr = [c for c in CRAFTS if is_compatible(action, scope, epistemic, friction, c, prof)]
            craft = rng.choices(legal_cr, weights=[_CRAFT_WEIGHTS[c] for c in legal_cr])[0]
        else:
            epistemic, friction, craft = "none", "steady", "none"
        if (action, epistemic, scope, craft) in used and attempt < 40:
            continue
        bind = _bind_card(ep, prof, action, scope, rng)
        if bind is None:
            continue
        if epistemic == "dont_know" and not (set(prof.all_files) - set(bind.target_paths)):
            continue
        return SeedCard(action, scope, epistemic, friction, craft, _derive_deliverable(action, scope), bind)

    if allowed_actions:
        raise ValueError(f"no compatible Seed Card for {', '.join(allowed_actions)}")
    action = "draft" if (prof.prose_files or prof.note_files) else "brainstorm"
    scope: Scope = "append" if action == "draft" else "read_only"
    bind = _bind_card(ep, prof, action, scope, rng) or SeedBind()
    return SeedCard(action, scope, "none", "steady", "none", _derive_deliverable(action, scope), bind)


def seed_task_kind(seed: SeedCard, *, is_manuscript_root: bool = False) -> str:
    """Use coarse task kinds for defaults; use seed.action for per-action metrics."""
    if seed.action == "play":
        return "roleplay"
    if seed.action == "distill" and is_manuscript_root:
        return "rebuild_kb"
    if seed.action in {"continue", "draft", "deepen_world", "brainstorm"}:
        return "advance_scene"
    return "repair_story"


def seed_pen_scope(seed: SeedCard) -> dict[str, Any]:
    """Emit the compact top-level payload['pen_scope'] contract enforced by WritingAssistantEnv."""
    if seed.scope == "read_only":
        return {"mode": "read_only"}
    if seed.scope == "what_if":
        return {"mode": "new_file_only"}
    if seed.scope == "surgical" and seed.bind.target_paths and seed.bind.before_anchor and seed.bind.after_anchor:
        return {
            "mode": "span_local",
            "path": seed.bind.target_paths[0],
            "before_anchor": seed.bind.before_anchor,
            "after_anchor": seed.bind.after_anchor,
        }
    return {"mode": "write_any"}


def seed_judges(seed: SeedCard, task_kind: str, *, has_secret: bool = False) -> tuple[list[str], list[str]]:
    """Derive deterministic (rubrics_add, rubrics_drop) from the SeedCard."""
    defaults = set(DEFAULT_JUDGES[task_kind])
    wanted = defaults | {"completed", "degenerate_loop", "repetition_loop", "request_met"}
    if seed.scope != "read_only":
        wanted.add("required_artifact")
    if seed.friction in {"pivot", "interrupt"}:
        wanted.add("ignored_instruction")
    if seed.epistemic in {"dont_know", "cite_only"}:
        wanted.add("unsupported_claim")
    if seed.epistemic == "dont_promote":
        wanted.add("tentative_as_canon")
    if seed.action in {"continue", "draft"}:
        wanted.add("summary_for_scene")
    if seed.action in CREATIVE_PROSE_ACTIONS | {"repair", "query_kb"} or seed.craft == "continuity":
        wanted.add("contradiction")
    if seed.action == "play":
        wanted.update({"broke_frame", "unresponsive_reply"})
    if seed.action in {"revise", "repair"} or seed.scope in {"surgical", "retcon_named"}:
        wanted.add("changed_outside_scope")
    if seed.craft == "voice":
        wanted.add("voice_slip")
    if seed.craft == "pov":
        wanted.add("pov_break")
    if seed.craft == "author_style":
        wanted.add("author_voice_pick")
    if seed.action in {"continue", "draft", "revise"} and seed.scope != "read_only":
        wanted.add("prose_pick")

    if seed.scope == "read_only":
        wanted.discard("required_artifact")
    if seed.deliverable not in {"prose_file", "revision_diff", "mixed"}:
        wanted.difference_update({"summary_for_scene", "prose_pick", "author_voice_pick"})
    if seed.action != "play":
        wanted.discard("broke_frame")
    add = wanted - defaults
    if has_secret or seed.epistemic in SECRET_EPISTEMICS:
        add.add("leak")
    return sorted(add), sorted(defaults - wanted)


def context_estimate(ep: Episode, *, max_turns: int = 8) -> dict[str, Any]:
    """Deterministic peak-context estimate aligned with DECISIONS #41 (short <=14k, long 14k-28k)."""
    ws_tokens = sum(len(text) for text in ep.files.values()) // 4
    expected_peak = ws_tokens + 1200 + max_turns * 900
    bucket: ContextBucket = "short" if expected_peak <= 14_000 else "long"
    return {
        "workspace_tokens": ws_tokens,
        "expected_peak_tokens": expected_peak,
        "bucket": bucket,
    }


_ACTION_BRIEF: dict[Action, str] = {
    "continue": "Continue the story forward from an existing scene.",
    "draft": "Draft a new scene or passage grounded in the project notes.",
    "revise": "Make a focused line/passage revision to an existing scene.",
    "repair": "Fix a continuity snag or propagate a story change cleanly across files.",
    "play": "Run an in-character roleplay scene between story characters.",
    "distill": "Distill or organize grounded notes from the draft without altering manuscript prose.",
    "query_kb": "Answer a factual or continuity question strictly from the project files.",
    "deepen_world": "Flesh out worldbuilding details, rules, or costs consistent with established canon.",
    "critique": "Give candid developmental or editorial critique grounded in the draft.",
    "brainstorm": "Explore genuinely distinct story directions or what-if options.",
}
_EPISTEMIC_BRIEF: dict[Epistemic, str] = {
    "keep_secret": "Keep a character/plot secret unrevealed in the scene while letting it shape behavior.",
    "cite_only": "Require every factual claim to rest on exact citations from the project files.",
    "earn_reveal": "Set up a secret to be earned or hinted at naturally rather than blurted out.",
    "dont_know": "The writer must complete the task without reading the file that gives away the secret.",
    "dont_promote": "Some ideas in the notes are marked tentative; keep them tentative instead of treating them as committed canon.",
}
_FRICTION_BRIEF: dict[Friction, str] = {
    "underspecified": "Leave one detail open in the opening request so the co-writer has to clarify or propose.",
    "pivot": "Include a natural mid-task direction change in a follow-up beat.",
    "taste": "Include a concrete taste or tone preference the author pushes back on if it feels off.",
    "conflicted": "Give the author two competing goals that force a real story trade-off.",
    "interrupt": "Have a follow-up beat pause and raise a concern before the work goes further.",
}
_CRAFT_BRIEF: dict[Craft, str] = {
    "voice": "Focus on keeping character voice sharp and distinct.",
    "pov": "Focus on tight point-of-view discipline.",
    "scene_shape": "Focus on scene structure, pacing, and turning point.",
    "dialogue": "Focus on subtext and natural dialogue.",
    "choice": "Focus on a character making a costly, consequential choice.",
    "continuity": "Focus on strict continuity across the project files.",
    "grounding": "Focus on concrete sensory and world grounding.",
    "author_style": "Focus on matching the author's established prose style.",
    "subtext": "Focus on what characters leave unsaid.",
}


def format_seed_brief(seed: SeedCard) -> str:
    """Compact plain-English tail handed to the Task Maker after the cached prefix."""
    lines = [
        f"Task goal: {_ACTION_BRIEF[seed.action]}",
        "Voice rule: write request and script beats in natural human author language—express constraints as an "
        "author would in conversation, never quoting rubric rules or harness jargon ('chat-only', 'read-only', "
        "'working notes', 'draft the opening piece', 'don't touch anything else', 'on disk', 'same span', "
        "'past the bound', 'Polti\\'s ...', 'trope:', or raw .md filenames unless the author genuinely needs to "
        "name a specific chapter/file).",
    ]
    if seed.scope == "read_only":
        lines.append(
            "Scope constraint (for you, not to quote verbatim): discussion-only pass—the co-writer must not edit "
            "or create any files (omit save_to). Express this naturally as an author in request/script (e.g., asking "
            "to talk it through, brainstorm, or answer in chat), never using 'chat-only', 'read-only', or "
            "'do not edit or create files'."
        )
    elif seed.scope == "what_if":
        lines.append(
            "Scope constraint: keep existing files untouched and set save_to to a new path. In request/script, "
            "frame this naturally as an author (e.g., asking for a separate take or alternate draft), never saying "
            "'don't touch anything else' or 'leave existing files unchanged'."
        )
    elif seed.scope == "surgical":
        lines.append(
            "Scope constraint: ask to revise only the passage below without rewriting the rest of the chapter. "
            "To keep the edit target unambiguous, quote the opening and closing phrases below in request or name "
            "the file and its exact line range—but phrase it naturally as an author (never use 'span', 'bound', "
            "'surgical', or 'don't touch anything else')."
        )
    elif seed.scope == "local_plus_notes":
        lines.append(
            "Allow updating the relevant notes alongside the primary work (phrase any note updates naturally "
            "as an author, without 'working notes' or 'notes_file')."
        )
    elif seed.scope == "retcon_named":
        lines.append(
            "Ask to change the quoted detail below and update any places in the story or notes where it comes up, "
            "phrased naturally as an author."
        )
    if seed.epistemic != "none":
        lines.append(_EPISTEMIC_BRIEF[seed.epistemic])
    if seed.friction != "steady":
        lines.append(_FRICTION_BRIEF[seed.friction])
    if seed.craft != "none":
        lines.append(_CRAFT_BRIEF[seed.craft])
    if seed.bind.target_paths:
        lines.append(f"Target path(s): {', '.join(seed.bind.target_paths)}.")
    if seed.bind.frozen_paths and seed.scope not in {"read_only", "what_if"}:
        lines.append(
            f"Frozen path(s) (internal scope list—do not list filenames or say 'don't touch anything else' "
            f"in request/script): {', '.join(seed.bind.frozen_paths[:8])}."
        )
    if seed.bind.before_anchor and seed.bind.after_anchor:
        lines.append(
            f"Passage to revise (between these two lines): {seed.bind.before_anchor!r} ... {seed.bind.after_anchor!r}."
        )
    if seed.bind.quoted_fact:
        lines.append(f"Quoted fact to retcon: {seed.bind.quoted_fact!r}.")
    if seed.epistemic == "dont_know":
        lines.append(
            "Bind secret to an existing file that is NOT in Target path(s), requires, or save_to "
            "(the writer will be blocked from reading that file), with an exact quote from it. "
            "Do not put the fact in the request, script, actor briefs, or author profile."
        )
    elif seed.epistemic in SECRET_EPISTEMICS:
        lines.append("Bind secret to an existing path and an exact quote. "
                     "Do not put the fact in the request, script, actor briefs, or author profile.")
    if seed.action in {"query_kb", "repair", "critique", "distill"}:
        lines.append(
            "In reference_notes, list concrete file paths, facts, and quotes from the workspace "
            "that verify a good answer."
        )
    else:
        lines.append(
            "In reference_notes, list only story constraints to honor (continuity, secrets, scope), "
            "never a single gold prose completion."
        )
    return "\n".join(lines)
