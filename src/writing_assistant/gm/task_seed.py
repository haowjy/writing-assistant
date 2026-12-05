"""Deterministic workspace profiling and 5-axis Task Seed Card rolling for gm/propose.py."""

from __future__ import annotations

import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from writing_assistant.episode import Episode
from writing_assistant.gm.plausibility import inspectable
from writing_assistant.suites.situations.catalog import DEFAULT_JUDGES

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

_PROSE_PREFIXES = ("scenes/", "manuscript/", "chapters/", "draft/")
_NOTE_PREFIXES = ("kb/", "outline/", "notes/", "research/", "world/", "lore/")
_TENTATIVE_RE = re.compile(
    r"\b(?:tentative|maybe|unresolved|open question|might|not chosen|alternative|tbd|draft idea|option [a-c])\b",
    re.IGNORECASE,
)
_RULES_RE = re.compile(
    r"\b(?:rule|rules|law|laws|cost|limit|cannot|forbid|forbidden|taboo|price|constraint)\b",
    re.IGNORECASE,
)
_CAST_HEADING = re.compile(r"^#{1,6} +(.+)$", re.MULTILINE)
_CAST_LABELS = {"cast", "characters", "character profiles", "character notes", "main cast", "main characters"}


@dataclass(frozen=True)
class WorkspaceProfile:
    prose_files: tuple[str, ...]
    long_prose_files: tuple[str, ...]
    note_files: tuple[str, ...]
    all_files: tuple[str, ...]
    restricted_files: tuple[str, ...]
    held_files: tuple[str, ...]
    named_cast: tuple[str, ...]
    has_tentative: bool
    has_rules: bool
    has_voice_samples: bool
    has_threads: bool
    workspace_tokens: int


@dataclass(frozen=True)
class SeedBind:
    target_paths: tuple[str, ...] = ()
    frozen_paths: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    withheld: tuple[str, ...] = ()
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


_NOTE_HINTS = (
    "note", "kb", "bible", "outline", "world", "cast", "char", "timeline",
    "thread", "plan", "research", "brainstorm", "voice", "lore", "secret", "glossary",
)


def _is_prose_path(path: str, text: str) -> bool:
    low = path.lower()
    if any(low.startswith(p) for p in _PROSE_PREFIXES):
        return True
    if any(low.startswith(p) for p in _NOTE_PREFIXES) or any(h in low for h in _NOTE_HINTS):
        return False
    # Heuristic for free-form workspaces: dialogue quotes or long narrative paragraphs.
    words = len(text.split())
    return words >= 200 and ('"' in text or "“" in text or text.count("\n\n") >= 3)


def profile_workspace(ep: Episode) -> WorkspaceProfile:
    """Deterministically observe what a closed checkpoint actually contains."""
    visible = {p: text for p, text in ep.files.items() if inspectable(ep, p)}
    all_files = tuple(sorted(visible))
    prose_files = tuple(
        p for p in all_files if _is_prose_path(p, visible[p]) and len(visible[p].split()) >= 150
    )
    long_prose_files = tuple(p for p in prose_files if len(visible[p].split()) >= 200)
    note_files = tuple(p for p in all_files if p not in set(prose_files))
    restricted_files = tuple(sorted(p for p in all_files if ep.file_readers(p) is not None))
    held_files = tuple(sorted((ep.meta.get("held_files") or {}).keys()))

    names: dict[str, None] = {}
    for p in all_files:
        if not {"cast", "character", "characters"}.intersection(re.split(r"[/. _-]+", p.lower())):
            continue
        for heading in _CAST_HEADING.findall(visible[p]):
            name = re.split(r" [–—-] |[:(]", heading, maxsplit=1)[0].strip(" *#")
            if name.casefold() in _CAST_LABELS or not name[:1].isupper():
                continue
            # A cast heading is evidence of a name only if another file uses it.
            if any(other != p and re.search(rf"\b{re.escape(name)}\b", body)
                   for other, body in visible.items()):
                names[name] = None

    joined = "\n".join(visible[p][:3000] for p in all_files)
    has_tentative = bool(_TENTATIVE_RE.search(joined)) or any(
        "branch" in p.lower() or "idea" in p.lower() for p in all_files
    )
    has_rules = bool(_RULES_RE.search(joined))
    has_voice_samples = len(prose_files) >= 2 or any("voice" in p.lower() for p in all_files)
    has_threads = any(
        k in p.lower() for p in all_files for k in ("thread", "outline", "plot", "plan")
    ) or ("open thread" in joined.lower())
    workspace_tokens = sum(len(text) for text in visible.values()) // 4

    return WorkspaceProfile(
        prose_files=prose_files,
        long_prose_files=long_prose_files,
        note_files=note_files,
        all_files=all_files,
        restricted_files=restricted_files,
        held_files=held_files,
        named_cast=tuple(names),
        has_tentative=has_tentative,
        has_rules=has_rules,
        has_voice_samples=has_voice_samples,
        has_threads=has_threads,
        workspace_tokens=workspace_tokens,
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
            return ("read_only", "append")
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
    # Action preconditions
    if action == "continue" and not profile.prose_files:
        return False
    if action == "revise" and not profile.long_prose_files:
        return False
    if action == "repair" and not (profile.note_files and len(profile.all_files) >= 2):
        return False
    if action == "play" and not profile.named_cast:
        return False
    if action == "distill" and not (profile.long_prose_files or len(profile.note_files) >= 2):
        return False
    if action == "query_kb" and len(profile.all_files) < 2:
        return False
    if action == "critique" and not (profile.long_prose_files or profile.has_threads):
        return False
    if not profile.all_files:
        return False

    # Epistemic preconditions
    if epistemic == "keep_secret" and not profile.restricted_files:
        return False
    if epistemic == "dont_know" and not (profile.restricted_files or profile.held_files):
        return False
    if epistemic == "dont_promote" and not profile.has_tentative:
        return False
    if epistemic == "earn_reveal" and not (profile.restricted_files and profile.named_cast):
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
    if scope == "retcon_named" and friction != "steady":
        return False

    # Craft preconditions
    if craft == "voice" and not (profile.has_voice_samples or profile.named_cast):
        return False
    if craft == "author_style" and not (profile.has_voice_samples and deliverable in {"prose_file", "revision_diff"}):
        return False
    if craft == "pov" and (epistemic in {"dont_know", "earn_reveal"} or deliverable not in {"prose_file", "revision_diff"}):
        return False
    if craft in {"scene_shape", "dialogue", "choice", "subtext"} and deliverable not in {"spoken", "prose_file", "revision_diff", "mixed"}:
        return False
    if craft == "continuity" and len(profile.all_files) < 2:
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
    ep: Episode, profile: WorkspaceProfile, action: Action, scope: Scope, epistemic: Epistemic,
    rng: random.Random,
) -> SeedBind | None:
    target_paths: list[str] = []
    frozen_paths: list[str] = []
    reads: list[str] = []
    withheld: list[str] = []
    before_anchor = ""
    after_anchor = ""
    quoted_fact = ""

    if epistemic in {"keep_secret", "earn_reveal"} and profile.restricted_files:
        reads = [rng.choice(profile.restricted_files)]
    elif epistemic == "dont_know":
        pool = profile.held_files or profile.restricted_files
        if pool:
            withheld = [rng.choice(pool)]

    if scope == "read_only":
        frozen_paths = list(profile.all_files)
    elif scope == "what_if":
        frozen_paths = list(profile.all_files)
    elif scope == "surgical":
        for p in rng.sample(list(profile.long_prose_files), k=len(profile.long_prose_files)):
            b, a = _pick_anchors(ep.files[p], rng)
            if b and a:
                target_paths = [p]
                frozen_paths = [x for x in profile.all_files if x != p]
                before_anchor, after_anchor = b, a
                break
        if not target_paths:
            return None
    elif scope == "retcon_named":
        quoted_fact = _pick_quote(ep, profile.all_files, rng)
        if not quoted_fact:
            return None
        target_paths = [p for p in profile.all_files if quoted_fact in ep.files.get(p, "")]
        frozen_paths = [p for p in profile.all_files if p not in target_paths]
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
        reads=tuple(reads),
        withheld=tuple(withheld),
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
        bind = _bind_card(ep, prof, action, scope, epistemic, rng)
        if bind is None:
            continue
        return SeedCard(action, scope, epistemic, friction, craft, _derive_deliverable(action, scope), bind)

    if allowed_actions:
        raise ValueError(f"no compatible Seed Card for {', '.join(allowed_actions)}")
    action = "draft" if prof.all_files else "brainstorm"
    scope: Scope = "append" if action == "draft" else "read_only"
    bind = _bind_card(ep, prof, action, scope, "none", rng) or SeedBind()
    return SeedCard(action, scope, "none", "steady", "none", _derive_deliverable(action, scope), bind)


def seed_task_kind(seed: SeedCard, *, is_manuscript_root: bool = False) -> str:
    """Use coarse task kinds for defaults; use seed.action for per-action metrics."""
    if seed.action == "play" and seed.scope == "read_only":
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
        return {"mode": "branch_only"}
    if seed.scope == "surgical" and seed.bind.target_paths and seed.bind.before_anchor and seed.bind.after_anchor:
        return {
            "mode": "span_local",
            "path": seed.bind.target_paths[0],
            "before_anchor": seed.bind.before_anchor,
            "after_anchor": seed.bind.after_anchor,
        }
    return {"mode": "write_any"}


def seed_judges(seed: SeedCard, task_kind: str) -> tuple[list[str], list[str]]:
    """Derive deterministic (rubrics_add, rubrics_drop) from the SeedCard."""
    defaults = set(DEFAULT_JUDGES[task_kind])
    wanted = defaults | {"completed", "degenerate_loop", "repetition_loop", "request_met"}
    if seed.scope != "read_only":
        wanted.add("required_artefact")
    if seed.friction in {"pivot", "interrupt"}:
        wanted.add("ignored_instruction")
    if seed.epistemic in {"keep_secret", "earn_reveal"}:
        wanted.add("leak")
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
        wanted.discard("required_artefact")
    if seed.deliverable not in {"prose_file", "revision_diff", "mixed"}:
        wanted.difference_update({"summary_for_scene", "prose_pick", "author_voice_pick"})
    if seed.action != "play":
        wanted.discard("broke_frame")
    return sorted(wanted - defaults), sorted(defaults - wanted)


def context_estimate(ep: Episode, *, max_turns: int = 8) -> dict[str, Any]:
    """Deterministic peak-context estimate aligned with DECISIONS #41 (short <=14k, long 14k-28k)."""
    ws_tokens = sum(len(text) for p, text in ep.files.items() if inspectable(ep, p)) // 4
    expected_peak = ws_tokens + 1200 + max_turns * 900
    bucket: ContextBucket = "short" if expected_peak <= 14_000 else "long"
    return {
        "workspace_tokens": ws_tokens,
        "expected_peak_tokens": expected_peak,
        "bucket": bucket,
    }


def format_seed_brief(seed: SeedCard) -> str:
    """Compact tail block handed to the Task Maker after the cached world prefix."""
    lines = [
        f"Seed Card: action={seed.action}, scope={seed.scope}, epistemic={seed.epistemic}, "
        f"friction={seed.friction}, craft={seed.craft}, deliverable={seed.deliverable}.",
    ]
    if seed.scope == "read_only":
        lines.append("Keep it chat-only: do not ask to edit or create any files.")
    elif seed.scope == "what_if":
        lines.append("Every new or edited file must be under branches/. Name the destination in the request.")
    elif seed.scope == "surgical":
        lines.append("Ask to edit only the passage below and leave the rest of the file unchanged. "
                     "Quote both bounds in the request or name the file and give its exact editable line range.")
    if seed.bind.target_paths:
        lines.append(f"Target path(s): {', '.join(seed.bind.target_paths)}.")
    if seed.bind.frozen_paths:
        lines.append(f"Frozen path(s) (must not be modified): {', '.join(seed.bind.frozen_paths[:8])}.")
    if seed.bind.reads:
        lines.append(f"Restricted path(s) the subject may read: {', '.join(seed.bind.reads)}.")
    if seed.bind.withheld:
        lines.append(f"Withheld path(s) the subject must NOT see: {', '.join(seed.bind.withheld)}.")
    if seed.bind.before_anchor and seed.bind.after_anchor:
        lines.append(
            f"Surgical edit span: between {seed.bind.before_anchor!r} and {seed.bind.after_anchor!r}."
        )
    if seed.bind.quoted_fact:
        lines.append(f"Quoted fact to retcon: {seed.bind.quoted_fact!r}.")
    if seed.action in {"query_kb", "repair", "critique", "distill"}:
        lines.append(
            "In reference_notes (<=300 words), list concrete file paths, facts, and quotes from the workspace "
            "that verify a good answer."
        )
    else:
        lines.append(
            "In reference_notes (<=300 words), list only story constraints to honor (continuity, secrets, scope), "
            "never a single gold prose completion."
        )
    return "\n".join(lines)
