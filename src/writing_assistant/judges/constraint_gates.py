"""Deterministic narration, dialogue, and drafting checks for fiction passages."""

import re
from typing import Any

_LEADING_MD_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+[^\n]+\n+")
_QUOTED_DIALOGUE_RE = re.compile(r'"[^"\n]*"')

_FP_PRONOUN_RE = re.compile(r"\b(?:I|me|my|mine|myself)\b", re.IGNORECASE)
_TP_PRONOUN_RE = re.compile(
    r"\b(?:he|him|his|himself|she|her|hers|herself|they|them|their|theirs|themselves)\b",
    re.IGNORECASE,
)

# High-precision finite past-tense verbs (unambiguous irregulars + auxiliaries; excludes modals).
_PAST_IRREGULAR_RE = re.compile(
    r"\b(?:was|were|had|did|said|went|came|took|gave|saw|knew|thought|felt|told|found|made|left|"
    r"kept|held|stood|sat|ran|spoke|heard|brought|began|caught|drew|drove|fell|grew|hung|laid|led|"
    r"met|paid|rose|sent|shook|shot|sank|slept|slid|spent|stole|struck|swore|swept|swam|taught|"
    r"tore|threw|understood|woke|wore|won|wrote|got|drank|ate|broke|chose|flew|forgot|forgave|"
    r"froze|hid|rang|rode|sang|spit|sprang|stung|swung|wasn't|weren't|hadn't|didn't)\b",
    re.IGNORECASE,
)

# Pre-words indicating an -ed word is likely a participle/adjective rather than finite simple past.
_ED_NON_FINITE_PREV = frozenset(
    {
        "a", "an", "the", "is", "are", "am", "be", "been", "being", "was", "were",
        "has", "have", "had", "get", "gets", "got", "getting", "seem", "seems", "seemed",
        "my", "your", "his", "her", "its", "our", "their", "this", "that", "these", "those",
        "of", "with", "in", "on", "at", "to", "from", "into", "by", "for", "as", "like",
        "very", "so", "too", "more", "most", "still", "already", "half", "newly", "neatly",
    }
)
_ED_ADJECTIVE_STOP = frozenset(
    {
        "tired", "worried", "crowded", "naked", "wicked", "crooked", "sacred", "ragged",
        "rugged", "jagged", "aged", "beloved", "blessed", "cursed", "weathered", "frayed",
        "mislabeled", "unlabeled", "boarded", "stranded", "retired", "estranged", "dented",
        "grafted", "folded", "pressed", "obsolete", "striped", "spotted", "rusted", "stained",
        "chipped", "cracked", "faded", "closed", "locked", "painted", "printed", "baked",
        "dried", "fried", "boiled", "grilled", "roasted", "toasted", "frosted", "glazed",
        "tiled", "framed", "wooded", "paved", "packed", "stuffed", "tangled", "wrinkled",
        "crumpled", "exhausted", "surprised", "confused", "embarrassed", "annoyed", "relieved",
        "pleased", "bored", "scared", "frightened", "ashamed", "convinced", "determined",
        "interested", "excited", "amused", "stunned", "shocked", "hundred",
    }
)
_TOKEN_WITH_PREV_RE = re.compile(r"\b([A-Za-z']+)\b")

# Present-tense auxiliaries, contractions, and high-frequency finite present verbs.
_PRESENT_CONTRACTIONS_RE = re.compile(
    r"\b(?:I'm|we're|they're|you're|he's|she's|it's|that's|there's|here's|"
    r"don't|doesn't|isn't|aren't|hasn't|haven't|can't|won't)\b",
    re.IGNORECASE,
)
_PRESENT_AUX_WORDS = frozenset({"is", "are", "am", "has", "have", "does", "do"})
_INFINITIVE_PREV = frozenset(
    {
        "to", "will", "would", "could", "should", "might", "may", "must", "can",
        "did", "does", "do", "don't", "doesn't", "didn't", "won't", "wouldn't",
        "couldn't", "shouldn't", "can't", "cannot", "never", "not",
    }
)
_PRESENT_3SG_VERBS = frozenset(
    {
        "says", "asks", "tells", "looks", "watches", "turns", "walks", "steps", "stands", "sits",
        "reaches", "pulls", "pushes", "opens", "closes", "holds", "keeps", "takes", "gives",
        "makes", "gets", "goes", "comes", "knows", "thinks", "feels", "sees", "hears", "finds",
        "leaves", "stays", "waits", "nods", "shakes", "shrugs", "smiles", "frowns", "sighs",
        "laughs", "mutters", "whispers", "grabs", "drops", "sets", "puts", "lifts", "leans",
        "moves", "stops", "starts", "tries", "wants", "needs", "seems", "smells", "tastes",
        "sounds", "catches", "checks", "counts", "pours", "wipes", "folds", "taps", "clicks",
        "blinks", "breathes", "swallows", "pauses", "hesitates", "shifts", "glances", "stares",
        "points", "waves", "runs", "climbs", "crosses", "follows", "passes", "presses", "slides",
        "slips", "snaps", "writes", "reads", "speaks", "calls", "answers", "replies", "adds",
        "offers", "hands", "carries", "brings", "sends", "shows", "pays", "buys", "sells",
        "drives", "rides", "wakes", "sleeps", "falls", "rises", "hangs", "grows", "draws",
        "throws", "cuts", "hits", "beats", "breaks", "shuts", "lets", "drinks", "eats", "wears",
        "notices", "realizes", "remembers", "forgets", "scans", "tugs", "drags",
        "settles", "adjusts", "stirs", "rattles", "creaks", "hums", "buzzes", "ticks",
    }
)
_PRESENT_1SG_AFTER_I_RE = re.compile(
    r"\bI\s+(?:say|ask|tell|look|watch|turn|walk|step|stand|sit|reach|pull|push|"
    r"open|close|hold|keep|take|give|make|get|go|come|know|think|feel|see|hear|find|leave|"
    r"stay|wait|nod|shake|shrug|smile|frown|sigh|laugh|grab|drop|set|put|lift|lean|move|stop|"
    r"start|try|want|need|check|pour|wipe|fold|tap|blink|breathe|pause|glance|stare|run|write|"
    r"read|speak|call|answer|notice|realize|remember|forget|listen|swallow|shift)\b",
)


def normalize_passage_formatting(text: str) -> str:
    """Normalize quotes, whitespace, and strip leading markdown headings/title headers identically on both sides."""
    out = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    out = (
        out.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
    )
    out = out.lstrip()
    while True:
        prev = out
        out = _LEADING_MD_HEADING_RE.sub("", out)
        # Strip explicit **Title: ...** or standalone bold title header before first paragraph.
        m = re.match(r"^[ \t]*\*\*([^*\n]{1,90})\*\*[ \t]*\n\s*\n", out)
        if m:
            out = out[m.end() :]
        else:
            m2 = re.match(r"^[ \t]*Title\s*:\s*[^\n]+\n+", out, re.IGNORECASE)
            if m2:
                out = out[m2.end() :]
        if out == prev:
            break
    lines = [ln.rstrip() for ln in out.split("\n")]
    out = "\n".join(lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def strip_dialogue(text: str) -> str:
    """Remove double-quoted dialogue spans so POV/tense checks inspect narration only."""
    norm = normalize_passage_formatting(text)
    return _QUOTED_DIALOGUE_RE.sub(" ", norm)


def validate_pov(text: str, target_pov: str) -> dict[str, Any]:
    """Deterministically verify narrative POV (first vs. third person) outside quoted dialogue."""
    if target_pov not in ("first_person", "close_third", "omniscient"):
        raise ValueError(f"Unsupported target_pov: {target_pov!r}")
    narration = strip_dialogue(text)
    fp_count = len(_FP_PRONOUN_RE.findall(narration))
    tp_count = len(_TP_PRONOUN_RE.findall(narration))
    denom = max(fp_count + tp_count, 1)
    fp_ratio = fp_count / float(denom)
    if target_pov == "first_person":
        ok = fp_count >= 6 and fp_ratio >= 0.35
    else:
        ok = fp_count == 0 and tp_count >= 4
    return {
        "ok": bool(ok),
        "target": target_pov,
        "fp_count": fp_count,
        "tp_count": tp_count,
        "fp_ratio": round(fp_ratio, 4),
    }


def validate_tense(text: str, target_tense: str) -> dict[str, Any]:
    """Deterministically verify narrative tense (`past` or `present`) outside quoted dialogue."""
    if target_tense not in ("past", "present"):
        raise ValueError(f"Unsupported target_tense: {target_tense!r}")
    narration = strip_dialogue(text)

    # Expand perfect auxiliaries before counting verbs, so "I've waited"
    # counts as present, not a standalone simple past. Leave modal "I'd" alone.
    narration = re.sub(r"\b(I|we|you|they)'ve\b", r"\1 have", narration, flags=re.IGNORECASE)
    narration = re.sub(
        r"\b(I|we|you|they|he|she|it)'d(?=\s+\w+ed\b)", r"\1 had", narration, flags=re.IGNORECASE
    )
    past_count = len(_PAST_IRREGULAR_RE.findall(narration))
    present_count = len(_PRESENT_CONTRACTIONS_RE.findall(narration))
    present_count += len(_PRESENT_1SG_AFTER_I_RE.findall(narration))

    tokens = _TOKEN_WITH_PREV_RE.findall(narration)
    prev_lower = ""
    for tok in tokens:
        low = tok.lower()
        # Regular simple-past -ed verbs (excluding participles/adjectives after determiners/auxiliaries).
        if (
            len(low) >= 5
            and low.endswith("ed")
            and low not in _ED_ADJECTIVE_STOP
            and prev_lower not in _ED_NON_FINITE_PREV
        ):
            past_count += 1
        elif low in _PRESENT_AUX_WORDS and prev_lower not in _INFINITIVE_PREV:
            present_count += 1
        elif low in _PRESENT_3SG_VERBS and prev_lower not in {"the", "a", "an", "his", "her", "their", "my", "our", "its", "of"}:
            present_count += 1
        prev_lower = low

    total = past_count + present_count
    target_hits = past_count if target_tense == "past" else present_count
    target_ratio = target_hits / float(max(total, 1))
    ok = total >= 6 and target_ratio >= 0.72
    return {
        "ok": bool(ok),
        "target": target_tense,
        "past_count": past_count,
        "present_count": present_count,
        "total_verbs": total,
        "target_ratio": round(target_ratio, 4),
    }


def validate_dialogue_density(text: str, target_density: str) -> dict[str, Any]:
    """Deterministically verify dialogue density (low <= 0.08, mid 0.05–0.65, high >= 0.42) via quoted-character ratio."""
    if target_density not in ("low", "mid", "high"):
        raise ValueError(f"Unsupported target_density: {target_density!r}")
    norm = normalize_passage_formatting(text)
    total_chars = max(len(norm), 1)
    quoted_chars = sum(len(m.group(0)) for m in _QUOTED_DIALOGUE_RE.finditer(norm))
    ratio = quoted_chars / float(total_chars)
    ok = {"low": ratio <= 0.08, "mid": 0.05 <= ratio <= 0.65, "high": ratio >= 0.42}[target_density]
    return {
        "ok": bool(ok),
        "target": target_density,
        "quote_char_ratio": round(ratio, 4),
    }


def validate_length_sanity(text: str, min_words: int = 120) -> dict[str, Any]:
    """Reject stub or truncated passages (< 120 words by default)."""
    wc = len(normalize_passage_formatting(text).split())
    return {"ok": wc >= min_words, "word_count": wc, "min_words": min_words}


_DRAFT_RE = re.compile(
    r"\b(?:let's\s+(?:continue\s*:|rewrite\b)|wait[, —-]+(?:no|rewrite|let me)\b|actually,\s*let me\b|"
    r"(?-i:[A-Z][a-z]+)[?—-]\s*no[,—-]\s*(?-i:[A-Z][a-z]+)\b|"
    r"no,\s+\w+\s+would(?:n't| not)?\s+say\b|let me (?:try again|rewrite|revise|start over)\b|"
    r"rewrite that as\b|finalize phrasing\b|deliverable must contain\b|"
    r"must contain only prose\b|no title,\s*no commentary\b|did not happen in this scene\b|"
    r"(?:note to self|draft|rewrite|author's note)\s*:)|\[\s*note\s*:",
    re.IGNORECASE,
)
_DIALOGUE_RE = re.compile(r'''"[^"\n]*"|(?<!\w)'[^'\n]*(?:'(?=\w)[^'\n]*)*'(?!\w)''')


_QUOTE_TRANS = str.maketrans("“”‘’", "\"\"''")


def check_craft_screening(text: str) -> dict[str, Any]:
    """Screen raw output before heading removal; don't mistake quoted speech for writer notes."""
    plain = (text or "").translate(_QUOTE_TRANS)
    narration = _DIALOGUE_RE.sub(" ", plain)
    matches = [m[0] for m in _DRAFT_RE.finditer(narration)]
    return {"passed": not matches, "reasons": ["drafting_leak"] if matches else [], "matches": matches}


def check_prompt_constraints(
    text: str, *, pov: str | None = None, tense: str | None = None, dialogue_density: str | None = None
) -> dict[str, Any]:
    details = {}
    if pov is not None:
        details["pov"] = validate_pov(text, pov)
    if tense is not None:
        details["tense"] = validate_tense(text, tense)
    if dialogue_density is not None:
        details["dialogue_density"] = validate_dialogue_density(text, dialogue_density)
    reasons = [key for key, result in details.items() if not result["ok"]]
    return {"passed": not reasons, "reasons": reasons, "details": details}
