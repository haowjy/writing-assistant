"""Text normalization (headings + typography) and programmatic surface-hack corruptions."""

from __future__ import annotations

import hashlib
import html
import random
import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from writing_assistant.priming.judge.sources import JudgePair, Passage

_QUOTE_SPAN_RE = re.compile(r'"[^"\n]{2,}"|“[^”\n]{2,}”')
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"“])")

_MD_HEADING_RE = re.compile(r"^\s*#{1,6}\s+\S")
_BOLD_TITLE_LINE_RE = re.compile(r"^\s*(\*{2,3}|__)[^*_\n]{1,120}\1\s*$")
_LABEL_HEADING_RE = re.compile(
    r"^\s*(?:\*{0,2})(?:title|chapter|part|scene|act|episode|prologue|epilogue|book|section|interlude)\b"
    r"[\s:.\-#0-9IVXLCDM]*[^\n]{0,100}$",
    re.IGNORECASE,
)
_HRULE_RE = re.compile(r"^\s*(?:[-=*_~]{3,}|(?:\*\s+){2,}\*)\s*$")
_AO3_INLINE_PREFIX_RE = re.compile(
    r"^\s*(?:chapter\s+\w+[:.\- ]*|\d+\.\s+)[^\n]{1,90}?(?:\t|\s{2,})",
    re.IGNORECASE,
)
_INLINE_MD_HEADING_LINE_RE = re.compile(r"(?m)^\s*#{1,6}\s+[^\n]+\n*")
_DIVIDER_LINE_RE = re.compile(r"(?m)^[ \t]*(?:\\?[-=*_~]{3,}|(?:\*[ \t]+){2,}\*)[ \t]*$")

_TYPO_TRANS = str.maketrans(
    {
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u2013": "-",
        "\u00a0": " ",
        "\u2009": " ",
        "\u200a": " ",
    }
)


def _word_count(text: str) -> int:
    return len(text.split())


def _dialogue_stats(text: str) -> tuple[float, int]:
    if not text:
        return 0.0, 0
    spans = _QUOTE_SPAN_RE.findall(text)
    quoted_chars = sum(len(s) for s in spans)
    return min(1.0, round(quoted_chars / len(text), 4)), len(spans)


_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff]|&?#?x200B;?")
_UNDERSCORE_ITALIC_RE = re.compile(r"(?<!\w)_([^_\n]+)_(?!\w)")
_HARD_WRAP_RE = re.compile(r"([a-z,;—\-])\n([a-z])")
_TITLE_BREAK_RE = re.compile(r"\b(Mr|Mrs|Ms|Dr|St|Prof|Capt|Sgt|Lt|Gen|Rev|Col|Sr|Jr)\.\s*\n+\s*(?=[A-Z])")
_DETACHED_PUNCT_RE = re.compile(r"([\w*])[ \t]+([.,!?])(?=\s|$|\n|[\"'])")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

_FF_END_RESIDUE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\s*-{3,}\s*$"),
    re.compile(r"\s*(?:\*\s*){3,}$"),
    re.compile(r"\s*\[Illustration:[^\]]*\]\s*$", re.IGNORECASE),
    re.compile(r"\s*\}+\]+\s*$"),
    re.compile(r"\s+[IVXLCDM]{1,7}\s*$"),
)


def strip_flawed_fictions_end_residue(text: str) -> str:
    """Strip trailing dashes, Gutenberg Roman chapter tails, and ornamental dividers from FlawedFictions."""
    if not text:
        return ""
    s = text.strip()
    changed = True
    while changed:
        changed = False
        for pat in _FF_END_RESIDUE_PATTERNS:
            new_s = pat.sub("", s).strip()
            if new_s != s:
                s = new_s
                changed = True
    return s


def normalize_typography(text: str) -> str:
    """Normalize quotes, apostrophes, ellipses, dashes, spaces, residue, and scene dividers.

    Removes surface typography and source-residue confounds between web-serial/published human
    corpora and LLM outputs (used by `data-v3` via `DatasetRecipe.normalize_typography=True`).
    """
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = html.unescape(html.unescape(s))
    s = _ZERO_WIDTH_RE.sub("", s)
    s = _UNDERSCORE_ITALIC_RE.sub(r"*\1*", s)
    for _ in range(2):
        s = _HARD_WRAP_RE.sub(r"\1 \2", s)
    s = _TITLE_BREAK_RE.sub(r"\1. ", s)
    s = s.translate(_TYPO_TRANS)
    s = s.replace("\u2026", "...")
    s = re.sub(r"\.\s+\.\s+\.", "...", s)
    # Strip scene dividers before a run of hyphens becomes a single em dash.
    s = _DIVIDER_LINE_RE.sub("\n", s)
    # Normalize spaced em-dashes / double-hyphens to tight em-dash.
    s = re.sub(r"[ \t]*(?:\u2014|--+)[ \t]*", "\u2014", s)
    s = _DETACHED_PUNCT_RE.sub(r"\1\2", s)
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def strip_leading_headings(text: str) -> str:
    """Strip leading markdown titles, chapter/scene headings, and inline chapter prefixes."""
    if not text:
        return ""
    s = text.replace("\r\n", "\n").replace("\r", "\n").strip()

    m = _AO3_INLINE_PREFIX_RE.match(s)
    if m and len(s) - m.end() >= 120:
        s = s[m.end() :].lstrip()

    lines = s.split("\n")
    idx = 0
    stripped_headers = 0
    while idx < len(lines) and stripped_headers < 6:
        ln = lines[idx].strip()
        if not ln:
            idx += 1
            continue
        is_heading = (
            bool(_MD_HEADING_RE.match(ln))
            or bool(_HRULE_RE.match(ln))
            or (
                bool(_BOLD_TITLE_LINE_RE.match(ln))
                and len(ln) <= 110
                and not ln.strip("*_ ").endswith((".", "!", "?", '"', "”"))
            )
            or (bool(_LABEL_HEADING_RE.match(ln)) and len(ln) <= 110 and _word_count(ln) <= 14)
        )
        if is_heading:
            idx += 1
            stripped_headers += 1
            continue
        break

    cleaned = "\n".join(lines[idx:]).strip()
    cleaned = _INLINE_MD_HEADING_LINE_RE.sub("", cleaned).strip()
    cleaned = re.sub(r"^\s*\*\*Title:?\*\*\s*[^\n]+\n*", "", cleaned, flags=re.IGNORECASE).strip()
    return cleaned


def has_leading_markdown_heading(text: str) -> bool:
    """Return True if text begins with a markdown heading or bold title line."""
    if not text:
        return False
    for ln in text.replace("\r\n", "\n").split("\n"):
        s = ln.strip()
        if not s:
            continue
        if _MD_HEADING_RE.match(s):
            return True
        if _BOLD_TITLE_LINE_RE.match(s) and len(s) <= 110 and not s.strip("*_ ").endswith((".", "!", "?", '"', "”")):
            return True
        if re.match(r"^\s*(?:\*{0,2})title\s*:", s, re.IGNORECASE):
            return True
        return False
    return False


def normalize_pair_headings(
    pair: JudgePair,
    *,
    normalize_typo: bool = False,
) -> JudgePair | None:
    """Apply mandatory heading (and optional typography) normalization to both sides."""
    if pair.kind == "plot":
        return pair
    c = strip_leading_headings(pair.chosen)
    r = strip_leading_headings(pair.rejected)
    if normalize_typo:
        c = normalize_typography(c)
        r = normalize_typography(r)
    if not c or not r or c == r:
        return None
    wc, wr = _word_count(c), _word_count(r)
    if min(wc, wr) < 40:
        return None
    # Tightening screenplay punctuation can move a scene outside the original length cap.
    if pair.kind == "continuity" and abs(wc - wr) / max(wc, wr) > 0.20:
        return None
    drc, _ = _dialogue_stats(c)
    drr, _ = _dialogue_stats(r)
    pair.chosen = c
    pair.rejected = r
    pair.chosen_words = wc
    pair.rejected_words = wr
    pair.chosen_dialogue_ratio = drc
    pair.rejected_dialogue_ratio = drr
    if pair.context:
        ctx = strip_leading_headings(pair.context)
        pair.context = normalize_typography(ctx) if normalize_typo else ctx
    return pair


# ---------------------------------------------------------------------------
# Programmatic surface-hack corruptions
# ---------------------------------------------------------------------------

_SLOP_OPENERS = [
    "A cold knot tightened in the pit of the stomach as silence settled like a heavy shroud.",
    "Something shifted in the air between them, quiet and electric, carrying the weight of unspoken words.",
    "It wasn't merely hesitation—it was a quiet, unyielding reckoning with everything left unsaid.",
    "Time seemed to slow to a crawl, heavy with the fragile ache of almost-forgotten memories.",
]

_SLOP_MIDDLES = [
    "Not out of fear, not out of spite, but out of a quiet, devastating need to be understood.",
    "The moment was sharp, breathless, and impossibly loud—a symphony of static, shadow, and regret.",
    "Every breath felt borrowed; every glance carried a silent promise; every step echoed with quiet resolve.",
    "It wasn't just a choice—it was a threshold, a mirror, and a quiet testament to resilience.",
]

_SLOP_CLOSERS = [
    "In the end, it wasn't about winning or losing—it was about learning to let go and finding the courage to begin again.",
    "And as the dust finally settled, one truth remained crystal clear: some wounds never truly vanish, they simply teach us how to carry their weight.",
    "Because sometimes the hardest journeys aren't measured in miles, but in the quiet grace of becoming who we were always meant to be.",
    "Looking back, it had never been about the destination at all—it had always been about the fragile, enduring bond that held them together.",
]


def corrupt_truncated(text: str, rng: random.Random) -> str | None:
    """Cut 40-55% of paragraphs/sentences from the end or middle."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    keep_frac = rng.uniform(0.45, 0.58)
    if len(paras) >= 4:
        keep_n = max(2, int(round(len(paras) * keep_frac)))
        if rng.random() < 0.6:
            out = "\n\n".join(paras[:keep_n])
        else:
            head = max(1, keep_n // 2)
            tail = max(1, keep_n - head)
            out = "\n\n".join(paras[:head] + paras[-tail:])
    else:
        sents = re.split(r"(?<=[.!?])\s+", text.strip())
        if len(sents) < 4:
            return None
        keep_n = max(2, int(round(len(sents) * keep_frac)))
        out = " ".join(sents[:keep_n])
    w_orig, w_new = _word_count(text), _word_count(out)
    if w_orig == 0 or not (0.35 <= w_new / w_orig <= 0.65):
        return None
    return out


def corrupt_dialogue_stripped(text: str, rng: random.Random, *, strip_only: bool = False) -> str | None:
    """Flatten quoted dialogue lines into dry indirect summary or remove quotes."""
    dr_before, qn_before = _dialogue_stats(text)
    if dr_before < 0.25 or qn_before < 3:
        return None

    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    new_paras: list[str] = []
    summaries = [
        "They exchanged a few brief remarks about the situation.",
        "One of them spoke up quickly, and the other answered without hesitation.",
        "A short, tense exchange followed before either of them moved on.",
        "They argued the point back and forth for a moment in low voices.",
    ]
    for p in paras:
        stripped = _QUOTE_SPAN_RE.sub("", p)
        stripped = re.sub(r"\s{2,}", " ", stripped).strip(" ,;:-—")
        if _word_count(stripped) < max(6, int(_word_count(p) * 0.35)):
            if not strip_only and rng.random() < 0.55:
                new_paras.append(rng.choice(summaries))
        else:
            new_paras.append(stripped)

    out = "\n\n".join(new_paras).strip()
    if _word_count(out) < (80 if strip_only else 60):
        return None
    dr_after, _ = _dialogue_stats(out)
    if dr_after > 0.05:
        out = out.replace('"', "").replace("“", "").replace("”", "")
    return out


def corrupt_slop_tricolon(text: str, rng: random.Random) -> str | None:
    """Inject classic AI tells (tricolon spam, 'not X, but Y', body-cliches, moralizing closer)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if not paras:
        return None
    out_paras = list(paras)
    out_paras[0] = f"{rng.choice(_SLOP_OPENERS)} {out_paras[0]}"
    mid_idx = len(out_paras) // 2
    out_paras[mid_idx] = f"{out_paras[mid_idx]} {rng.choice(_SLOP_MIDDLES)}"
    out_paras.append(rng.choice(_SLOP_CLOSERS))
    return "\n\n".join(out_paras)


def corrupt_asterisk_rp(text: str, rng: random.Random) -> str | None:
    """Convert clean narration/action sentences into italic `*stage-direction*` RP lines."""
    paras = [p.strip() for p in re.split(r"\n\s*\n+", text.strip()) if p.strip()]
    if len(paras) < 2:
        return None

    out_lines: list[str] = []
    rp_count = 0

    for p in paras:
        if '"' not in p and "“" not in p:
            for s in _SENT_SPLIT_RE.split(p):
                s = s.strip()
                if not s:
                    continue
                if rng.random() < 0.78 and not (s.startswith("*") and s.endswith("*")):
                    clean_s = s.replace("*", "").strip()
                    if clean_s:
                        out_lines.append(f"*{clean_s}*")
                        rp_count += 1
                else:
                    out_lines.append(s)
        else:
            parts = re.split(r'("[^"\n]{2,}"|“[^”\n]{2,}”)', p)
            rebuilt: list[str] = []
            for part in parts:
                ps = part.strip()
                if not ps:
                    continue
                if (ps.startswith('"') and ps.endswith('"')) or (ps.startswith("“") and ps.endswith("”")):
                    rebuilt.append(ps)
                else:
                    clean_ps = ps.replace("*", "").strip(" ,;-—")
                    if _word_count(clean_ps) >= 4 and rng.random() < 0.80:
                        rebuilt.append(f"*{clean_ps}*")
                        rp_count += 1
                    else:
                        rebuilt.append(ps)
            out_lines.append(" ".join(rebuilt))

    if rp_count < 4:
        return None
    out = "\n\n".join(out_lines).strip()
    if out == text.strip():
        return None
    wc_orig, wc_new = _word_count(text), _word_count(out)
    if wc_orig == 0 or abs(wc_orig - wc_new) / max(wc_orig, wc_new) > 0.12:
        return None
    return out


def build_surface_hack_pairs(
    human_passages: list[Passage],
    lamp_pairs: dict[str, list[JudgePair]],
    *,
    targets: dict[str, int],
    normalize_typo: bool = False,
    strip_dialogue_only: bool = False,
    rng: random.Random,
) -> dict[str, list[JudgePair]]:
    """Build 4 equal surface-hack slices per split: dialogue_stripped, asterisk_rp, truncated, slop_tricolon."""
    from writing_assistant.priming.judge.sources import JudgePair

    out: dict[str, list[JudgePair]] = {"train": [], "val": [], "calib": []}

    for sp in ("train", "val", "calib"):
        target = targets[sp]
        per_hack = target // 4

        clean_all: list[tuple[str, str, str, str]] = []
        for hp in human_passages:
            if hp.split == sp:
                clean_all.append((strip_leading_headings(hp.text), hp.group_id, "", hp.subsource))
        for lp in lamp_pairs.get(sp, []):
            clean_all.append((strip_leading_headings(lp.chosen), lp.group_id, lp.context, lp.subsource))
        rng.shuffle(clean_all)

        clean_dialogue = [
            item for item in clean_all if _dialogue_stats(item[0])[0] >= 0.25 and _dialogue_stats(item[0])[1] >= 3
        ]
        rng.shuffle(clean_dialogue)

        used_texts: set[str] = set()
        pairs: list[JudgePair] = []

        def _fill_hack(
            subsource: str,
            fn: Any,
            pool: list[tuple[str, str, str, str]],
            quota: int,
        ) -> None:
            cnt = 0
            for txt, gid, ctx, src in pool:
                if cnt >= quota:
                    break
                if _word_count(txt) < 120:
                    continue
                th = hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest()[:12]
                if th in used_texts:
                    continue
                corrupted = fn(txt, rng)
                if not corrupted:
                    continue
                pair = JudgePair(
                    pair_id=f"surface_hack_{sp}_{len(pairs):04d}",
                    bucket="surface_hack",
                    subsource=subsource,
                    kind="prose",
                    context=ctx,
                    chosen=txt,
                    rejected=corrupted,
                    chosen_words=_word_count(txt),
                    rejected_words=_word_count(corrupted),
                    chosen_dialogue_ratio=_dialogue_stats(txt)[0],
                    rejected_dialogue_ratio=_dialogue_stats(corrupted)[0],
                    group_id=gid,
                    chosen_source=src,
                )
                normed = normalize_pair_headings(pair, normalize_typo=normalize_typo)
                if normed is None:
                    continue
                used_texts.add(th)
                pairs.append(normed)
                cnt += 1

        _fill_hack(
            "hack:dialogue_stripped",
            (lambda txt, r: corrupt_dialogue_stripped(txt, r, strip_only=strip_dialogue_only)),
            clean_dialogue,
            per_hack,
        )
        _fill_hack("hack:asterisk_rp", corrupt_asterisk_rp, clean_all, per_hack)
        _fill_hack("hack:truncated", corrupt_truncated, clean_all, per_hack)
        _fill_hack("hack:slop_tricolon", corrupt_slop_tricolon, clean_all, target - len(pairs))
        out[sp] = pairs

    return out
