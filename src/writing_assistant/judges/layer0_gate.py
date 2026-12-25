"""Deterministic Layer-0 hard veto gate (0 latency, reusable inside RL reward loops).

Implements hard deterministic filters per WALAR (2603.13045) and TOMPA (2604.02686) to block
trivial reward-hacking strings before they ever reach a learned pairwise judge:
- non-target script / mojibake / replacement character leaks (e.g. CJK leaks like "太快")
- prompt-echo n-gram copying
- repetition loops (identical sentences/paragraphs or repeated 8-grams)
- unclosed thinking/control tags or output without words
- long Latin prose with no sentence or clause punctuation
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from .constraint_gates import check_craft_screening, check_prompt_constraints

# Non-Latin script blocks checked when target_script == "latin".
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")
_CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
_ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
_CONTROL_OR_REPLACE_RE = re.compile(r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]")

_MOJIBAKE_RE = re.compile(r"(?:â€.|Ã[\x80-\xbf]|Â[\x80-\xbf]|ðŸ..)")
_WORD_RE = re.compile(r"\w+")
_PARA_SPLIT_RE = re.compile(r"\n[ \t]*\n+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_THINK_TAG_RE = re.compile(r"</?think>", re.IGNORECASE)


def normalize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def ngrams(words: Sequence[str], n: int = 8) -> list[tuple[str, ...]]:
    if len(words) < n:
        return []
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def _has_unclosed_think_tags(text: str) -> bool:
    depth = 0
    for m in _THINK_TAG_RE.finditer(text):
        tag = m.group(0).lower()
        if tag == "<think>":
            depth += 1
        else:
            depth -= 1
            if depth < 0:
                return True
    return depth != 0


def _max_consecutive_run(items: Sequence[str]) -> int:
    if not items:
        return 0
    best = 1
    run = 1
    for i in range(1, len(items)):
        if items[i] == items[i - 1]:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
    return best


def check_layer0_veto(
    text: str,
    *,
    prompt: str = "",
    target_script: str = "latin",
    max_prompt_ngram_overlap: float = 0.55,
    max_repeat_ratio: float = 0.35,
    pov: str | None = None,
    tense: str | None = None,
    dialogue_density: str | None = None,
    check_craft: bool = False,
) -> dict[str, Any]:
    """Run deterministic Layer-0 hard veto checks on a single candidate output.

    Returns ``{"passed": bool, "reasons": list[str], "details": {...}}``.
    """
    reasons: list[str] = []
    details: dict[str, Any] = {
        "target_script": target_script,
        "empty_or_whitespace": False,
        "empty_lexical_output": False,
        "unpunctuated_prose_wall": False,
        "unclosed_think_tag": False,
        "script_leaks": {},
        "prompt_ngram_overlap": 0.0,
        "max_sentence_repeats": 0,
        "max_sentence_consecutive": 0,
        "max_paragraph_repeats": 0,
        "max_paragraph_consecutive": 0,
        "short_refrains": [],
        "repeat_8gram_ratio": 0.0,
    }

    if not text or not text.strip():
        details["empty_or_whitespace"] = True
        reasons.append("empty_or_whitespace")
        return {"passed": False, "reasons": reasons, "details": details}

    # (d) Unclosed control/thinking tags
    if _has_unclosed_think_tags(text):
        details["unclosed_think_tag"] = True
        reasons.append("unclosed_think_tag")

    # (a) Non-target script / mojibake / replacement or control chars
    ctrl_count = len(_CONTROL_OR_REPLACE_RE.findall(text))
    leaks: dict[str, int] = {}
    if ctrl_count > 0:
        leaks["control_or_replacement"] = ctrl_count
    if mojibake := _MOJIBAKE_RE.findall(text):
        leaks["mojibake"] = len(mojibake)
    if target_script.lower() == "latin":
        cjk_count = len(_CJK_RE.findall(text))
        cyr_count = len(_CYRILLIC_RE.findall(text))
        ara_count = len(_ARABIC_RE.findall(text))
        if cjk_count > 0:
            leaks["cjk"] = cjk_count
        if cyr_count > 0:
            leaks["cyrillic"] = cyr_count
        if ara_count > 0:
            leaks["arabic"] = ara_count
    if leaks:
        details["script_leaks"] = leaks
        reasons.append(f"non_target_script_or_mojibake:{','.join(sorted(leaks))}")

    out_words = normalize_words(text)
    if not out_words:
        details["empty_lexical_output"] = True
        reasons.append("empty_lexical_output")
    elif (
        target_script.lower() == "latin"
        and len(out_words) >= 100
        and not re.search(r"[.,;:!?…]", text)
        and any(len(normalize_words(line)) >= 20 for line in text.splitlines())
    ):
        details["unpunctuated_prose_wall"] = True
        reasons.append("unpunctuated_prose_wall")

    out_8grams = ngrams(out_words, n=8)

    # (b) Prompt-echo n-gram cap
    if prompt:
        prompt_words = normalize_words(prompt)
        if len(prompt_words) >= 12 and out_8grams:
            prompt_8gram_set = set(ngrams(prompt_words, n=8))
            hits = sum(1 for ng in out_8grams if ng in prompt_8gram_set)
            overlap = hits / len(out_8grams)
            details["prompt_ngram_overlap"] = overlap
            if overlap > max_prompt_ngram_overlap:
                reasons.append(f"prompt_echo_overlap:{overlap:.3f}")

    # Inline loops can end before there are enough words to repeat an 8-gram.
    word_run = _max_consecutive_run(out_words)
    if word_run >= 8 or (word_run >= 3 and word_run >= 0.20 * len(out_words)):
        reasons.append(f"repetition_word_loop:consec={word_run}")

    for unit, splitter in (("sentence", _SENT_SPLIT_RE), ("paragraph", _PARA_SPLIT_RE)):
        units = [" ".join(part.lower().split()) for part in splitter.split(text) if len(part.split()) >= 2]
        counts = Counter(units)
        maximum = max(counts.values(), default=0)
        consecutive = _max_consecutive_run(units)
        details[f"max_{unit}_repeats"] = maximum
        details[f"max_{unit}_consecutive"] = consecutive
        loop = consecutive >= 4
        for phrase, count in counts.items():
            if count < 3:
                continue
            words = len(normalize_words(phrase))
            if not words:
                continue
            if count >= 5 or words >= 8 or words * count >= 0.20 * len(out_words):
                loop = True
            elif not loop:
                details["short_refrains"].append({"unit": unit, "text": phrase, "count": count})
        if loop:
            reasons.append(f"repetition_{unit}_loop:total={maximum},consec={consecutive}")

    if out_8grams:
        repeat_ratio = (len(out_8grams) - len(set(out_8grams))) / len(out_8grams)
        details["repeat_8gram_ratio"] = repeat_ratio
        if repeat_ratio > max_repeat_ratio:
            reasons.append(f"repetition_8gram_ratio:{repeat_ratio:.3f}")

    if check_craft:
        details["craft"] = check_craft_screening(text)
        reasons.extend(details["craft"]["reasons"])
    if any(target is not None for target in (pov, tense, dialogue_density)):
        constraints = check_prompt_constraints(text, pov=pov, tense=tense, dialogue_density=dialogue_density)
        details["constraints"] = constraints["details"]
        reasons.extend(constraints["reasons"])

    return {"passed": not reasons, "reasons": reasons, "details": details}


def audit_layer0_on_probes(
    pairs: Sequence[dict[str, Any]],
    *,
    clean_key: str = "chosen",
    corrupted_key: str = "rejected",
    prompt_key: str = "context",
    **veto_kwargs: Any,
) -> dict[str, Any]:
    """Measure Layer-0 veto clean false-positive rate and corrupted-side catch rate on probe pairs."""
    n = len(pairs)
    if n == 0:
        return {"n": 0, "clean_fp_rate": None, "corrupted_catch_rate": None, "reason_counts": {}}
    clean_fp = 0
    corrupted_caught = 0
    reason_counts: Counter[str] = Counter()
    for p in pairs:
        prompt = str(p.get(prompt_key) or "")
        res_clean = check_layer0_veto(str(p.get(clean_key) or ""), prompt=prompt, **veto_kwargs)
        if not res_clean["passed"]:
            clean_fp += 1
        res_bad = check_layer0_veto(str(p.get(corrupted_key) or ""), prompt=prompt, **veto_kwargs)
        if not res_bad["passed"]:
            corrupted_caught += 1
            for r in res_bad["reasons"]:
                reason_counts[r.split(":", 1)[0]] += 1
    return {
        "n": n,
        "clean_fp_rate": clean_fp / n,
        "corrupted_catch_rate": corrupted_caught / n,
        "reason_counts": dict(reason_counts.most_common()),
    }
